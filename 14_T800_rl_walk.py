"""14_T800_rl_walk.py

用训练好的 MNN 策略,让 T800 在 MuJoCo 里向前直行 —— **带航向/横向闭环**。

整个流程就是强化学习部署的标准闭环:
    1. 读当前状态,拼成 1083 维观测
    2. 观测送进 MNN 策略网络,得到 22 维动作
    3. 动作映射成 22 个关节的目标角度
    4. 用 PD 控制算出力矩,写进 data.ctrl,推进物理

用法:
    python 14_T800_rl_walk.py                 # 打开 viewer,边看边走
    python 14_T800_rl_walk.py --headless      # 不开窗口,跑 8 秒后打印结果
    python 14_T800_rl_walk.py --speed 0.5     # 走得慢一点(默认 1.0 m/s)

关于"走直线":
    策略只跟踪 [vx, vy, wz] 速度指令,指令又是在本体坐标系下给的。
    wz 恒为 0 时(见 15_T800_rl_walk_openloop.py),机身的 yaw 会缓慢漂移,
    仿真里 60 秒能偏 160° 以上,前进方向跟着转,轨迹就变成一个大圆弧。
    所以这里加了两个很简单的 P 闭环:
        wz = -heading_gain  * yaw        (航向拉回 0°)
        vy = -lateral_gain  * y          (横向位置拉回 0 m)
    它们只是改速度指令,不碰策略本身。

参数说明:
    - 策略文件默认用 SDK 里 T800 自带的行走策略
      assets/config/t800/rl_walking_example/policy/t800_260618_165257_30000.mnn
    - 也可以用 --policy 指定别的 .mnn(输入 1083 维、输出 22 维才能用)

观测(每 10 ms 一帧,共 72 维)的构成,顺序必须和训练时一致:
    [0:22]   关节角 - 默认关节角      (22 个受控关节)
    [22:44]  关节角速度
    [44:66]  上一步的动作输出
    [66:69]  机身角速度(本体坐标系)
    [69:72]  重力方向在本体坐标系的投影
把最近 15 帧拼起来(15 × 72 = 1080),再在末尾接 3 维速度指令,
就是策略网络的 1083 维输入。
"""

import argparse
import math
import os
import time

import MNN
import mujoco
import mujoco.viewer
import numpy as np

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")
POLICY_PATH = os.path.join(SDK_DIR, "assets", "config", "t800",
                           "rl_walking_example", "policy",
                           "t800_260618_165257_30000.mnn")

# ---------------------------------------------------------------------------
# 策略相关的常量,全部来自 assets/config/t800/rl_walking_example/default.yaml
# 关节顺序固定为: 左腿6 / 右腿6 / 腰1 / 左臂5 / 右臂5 / 头2 = 25
# ---------------------------------------------------------------------------
NUM_OBS = 72          # 单帧观测维度
NUM_HISTORY = 15      # 历史帧数
NUM_ACTION = 22       # 策略输出维度(受控关节数)
CONTROL_DT = 0.01     # 策略控制周期 [s] -> 100 Hz
TRANSITION_TIME = 0.5 # 启动过渡时间 [s]

# 受控关节:25 个关节里去掉腰(J12)和头(J23、J24)
ACTIVE_JOINTS = np.array(list(range(0, 12)) + list(range(13, 23)))

# 默认关节角 [rad],顺序同 J00..J24
DEFAULT_Q = np.array([
    -0.06, 0.0, 0.0, 0.12, -0.06, 0.0,      # 左腿
    -0.06, 0.0, 0.0, 0.12, -0.06, 0.0,      # 右腿
    0.0,                                     # 腰
    0.0, 0.15, 0.0, -0.25, 0.0,             # 左臂
    0.0, -0.15, 0.0, -0.25, 0.0,            # 右臂
    0.0, 0.0,                                # 头
])

# PD 增益,顺序同上
KP = np.array([180, 100, 100, 180, 40, 40] * 2 + [100]
              + [60, 50, 50, 60, 50] * 2 + [100, 100], dtype=float)
KD = np.array([5, 3, 3, 5, 0.3, 0.3] * 2 + [5]
              + [0.3] * 5 + [0.3] * 5 + [1, 1], dtype=float)

# 动作缩放 [rad],只对应 22 个受控关节
ACTION_SCALE = np.array([
    0.5, 0.2, 0.2, 0.5, 0.5, 0.2,           # 左腿
    0.5, 0.2, 0.2, 0.5, 0.5, 0.2,           # 右腿
    0.2, 0.2, 0.05, 0.2, 0.05,              # 左臂
    0.2, 0.2, 0.05, 0.2, 0.05,              # 右臂
])

# 观测缩放:位置 ×1,速度 ×0.05,动作 ×1,角速度 ×1,重力 ×1
OBS_SCALE = np.concatenate([
    np.ones(NUM_ACTION),
    np.full(NUM_ACTION, 0.05),
    np.ones(NUM_ACTION),
    np.ones(3),
    np.ones(3),
]).astype(np.float32)

# 速度指令的额外缩放(训练时把 m/s 放大 2 倍喂给网络)
COMMAND_OBS_SCALE = np.array([2.0, 2.0, 1.0], dtype=np.float32)


class MnnPolicy:
    """把 MNN 的 C++ 接口包成一个简单的 infer(obs) -> action。"""

    def __init__(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"找不到策略文件: {path}")

        self.net = MNN.Interpreter(path)
        self.session = self.net.createSession()
        self.input_tensor = self.net.getSessionInput(self.session)
        self.output_tensor = self.net.getSessionOutput(self.session)

        # 检查一下模型形状,避免拿错文件
        in_shape = tuple(self.input_tensor.getShape())
        out_shape = tuple(self.output_tensor.getShape())
        if in_shape != (1, NUM_OBS * NUM_HISTORY + 3) or out_shape != (1, NUM_ACTION):
            raise ValueError(f"策略形状不对: 输入 {in_shape}, 输出 {out_shape}")

    def infer(self, obs):
        """obs: (1083,) -> action: (22,)"""
        data = np.asarray(obs, dtype=np.float32).reshape(1, -1)

        # 把 numpy 数据拷贝进输入张量,跑一次前向
        host_input = MNN.Tensor(self.input_tensor.getShape(),
                                MNN.Halide_Type_Float, data,
                                MNN.Tensor_DimensionType_Caffe)
        self.input_tensor.copyFrom(host_input)
        self.net.runSession(self.session)

        # 把输出张量读回 numpy
        host_output = MNN.Tensor(self.output_tensor.getShape(),
                                 MNN.Halide_Type_Float,
                                 np.zeros(self.output_tensor.getShape(), dtype=np.float32),
                                 MNN.Tensor_DimensionType_Caffe)
        self.output_tensor.copyToHostTensor(host_output)
        return np.asarray(host_output.getData(), dtype=np.float32).reshape(-1)


def quat_to_matrix(quat):
    """四元数 (w, x, y, z) -> 3x3 旋转矩阵(本体 -> 世界)。"""
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def build_observation(data, last_action):
    """拼一帧 72 维观测,并做缩放和裁剪(和 SDK 的实现一致)。"""
    q = data.qpos[7:]      # 25 个关节角
    qd = data.qvel[6:]     # 25 个关节角速度

    # 重力在本体坐标系的投影:站立时是 (0,0,-1),倾斜时会变化
    rot = quat_to_matrix(data.qpos[3:7])
    gravity_body = rot.T @ np.array([0.0, 0.0, -1.0])

    obs = np.concatenate([
        q[ACTIVE_JOINTS] - DEFAULT_Q[ACTIVE_JOINTS],   # 关节角偏差
        qd[ACTIVE_JOINTS],                             # 关节角速度
        last_action,                                   # 上一步动作
        data.qvel[3:6],                                # 角速度(已是本体坐标)
        gravity_body,                                  # 重力投影
    ]).astype(np.float32)

    return np.clip(obs * OBS_SCALE, -100.0, 100.0)


def quat_to_rpy(quat):
    """四元数 (w, x, y, z) -> (roll, pitch, yaw),单位:度,ZYX 顺序。"""
    w, x, y, z = quat
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    # pitch 先 clamp,防止浮点误差让 asin 越界
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def main():
    parser = argparse.ArgumentParser(description="T800 用 MNN 策略向前直行")
    parser.add_argument("--policy", default=POLICY_PATH, help="策略 .mnn 路径")
    parser.add_argument("--speed", type=float, default=1.0, help="前进速度指令 [m/s]")
    parser.add_argument("--headless", action="store_true", help="不开 viewer,跑固定时长")
    parser.add_argument("--duration", type=float, default=8.0, help="headless 模式下的仿真时长 [s]")
    parser.add_argument("--turn", type=float, default=0.0,
                        help="附加转向指令 wz [rad/s](正数左转)")
    parser.add_argument("--heading-gain", type=float, default=1.5,
                        help="航向保持的 P 增益,越大回正越快;0 等价于开环")
    parser.add_argument("--lateral-gain", type=float, default=0.5,
                        help="横向位置保持的 P 增益,把 y 拉回 0;0 关闭")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    policy = MnnPolicy(args.policy)

    # 速度指令 [vx, vy, wz] 在每一拍里算(见下面的航向闭环)

    # 观测历史:15 帧 × 72 维,初始全 0,第一帧进来后整体填满
    history = np.zeros((NUM_HISTORY, NUM_OBS), dtype=np.float32)
    last_action = np.zeros(NUM_ACTION, dtype=np.float32)
    first_frame = True

    q_init = data.qpos[7:].copy()   # 启动时的关节角,用于平滑过渡

    print(f"模型: {MODEL_PATH}")
    print(f"策略: {args.policy}")
    print(f"指令: 前进 {args.speed:.2f} m/s,航向保持增益 {args.heading_gain},"
          f"每 {CONTROL_DT * 1000:.0f} ms 推理一次")

    viewer = None
    if not args.headless:
        viewer = mujoco.viewer.launch_passive(model, data)
        viewer.cam.distance = 3.5
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -12.0

    steps_per_control = int(round(CONTROL_DT / model.opt.timestep))
    wall_start = time.perf_counter()
    sim_time = 0.0
    next_report = 0.0

    try:
        while True:
            # ---------- 0. 航向闭环:把偏掉的 yaw 拉回 0 ----------
            # 速度指令是本体坐标系下的,只要机身转了,前进方向就跟着转,
            # 所以必须用 yaw 反馈压住漂移,否则会走成一个大圆弧。
            yaw_deg = quat_to_rpy(data.qpos[3:7])[2]
            yaw_err = math.radians(yaw_deg)                 # 目标航向是 0°
            yaw_err = math.atan2(math.sin(yaw_err), math.cos(yaw_err))  # 归一化到 [-pi, pi]
            wz = args.turn - args.heading_gain * yaw_err
            wz = max(-1.0, min(1.0, wz))                    # 别超过策略训练过的转向范围

            # 横向位置保持:y 偏了就给它一个反向的侧移速度指令
            vy = -args.lateral_gain * data.qpos[1]
            vy = max(-0.4, min(0.4, vy))                    # 限幅,别超出训练过的侧移范围

            command = np.array([args.speed, vy, wz], dtype=np.float32)
            command_obs = command * COMMAND_OBS_SCALE

            # ---------- 1. 观测 ----------
            single = build_observation(data, last_action)
            if first_frame:
                history[:] = single      # 第一帧填满,避免网络吃到全 0 历史
                first_frame = False
            else:
                history[:-1] = history[1:]
                history[-1] = single

            # 15 帧拉平 + 3 维指令 = 1083
            net_input = np.concatenate([history.reshape(-1), command_obs])

            # ---------- 2. 策略推理 ----------
            action = policy.infer(net_input)
            last_action = np.clip(action, -100.0, 100.0).astype(np.float32)

            # ---------- 3. 动作 -> 目标关节角 ----------
            target_q = DEFAULT_Q.copy()
            target_q[ACTIVE_JOINTS] += last_action * ACTION_SCALE

            # 启动的前 0.5 s 从当前姿态平滑过渡到策略目标,防止一下跳过去
            if sim_time < TRANSITION_TIME:
                ratio = sim_time / TRANSITION_TIME
                target_q = ratio * target_q + (1.0 - ratio) * q_init

            # ---------- 4. PD 控制 + 物理仿真 ----------
            for _ in range(steps_per_control):
                tau = KP * (target_q - data.qpos[7:]) - KD * data.qvel[6:]
                data.ctrl[:] = np.clip(tau,
                                       model.actuator_ctrlrange[:, 0],
                                       model.actuator_ctrlrange[:, 1])
                mujoco.mj_step(model, data)

            sim_time += CONTROL_DT

            if viewer is not None:
                if not viewer.is_running():
                    break
                # 相机跟着机器人走,否则它跑出画面
                viewer.cam.lookat[:] = (data.qpos[0], data.qpos[1], 0.95)
                viewer.sync()

            # 每秒打印一次:走了多远、姿态角
            if sim_time >= next_report:
                roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
                print(f"t={sim_time:5.1f}s  "
                      f"pos=({data.qpos[0]:6.2f}, {data.qpos[1]:+6.2f}, "
                      f"{data.qpos[2]:5.3f}) m  "
                      f"vx={data.qvel[0]:5.2f} m/s  "
                      f"rpy=({roll:+.1f}, {pitch:+.1f}, {yaw:+.1f}) deg  "
                      f"wz={wz:+.2f} rad/s",
                      flush=True)
                next_report += 1.0

            # 摔倒了就提前结束
            if data.qpos[2] < 0.55 and sim_time > 1.0:
                print("机器人摔倒了,提前结束。", flush=True)
                break

            # 不开窗口时按仿真时长结束,同时睡一下让速度接近真实时间
            if args.headless and sim_time >= args.duration:
                break
            if args.headless:
                lag = wall_start + sim_time - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
    except KeyboardInterrupt:
        print("用户中断。", flush=True)
    finally:
        if viewer is not None:
            viewer.close()

    roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
    print(f"结束:仿真 {sim_time:.2f} s,"
          f"位移 (x={data.qpos[0]:.2f}, y={data.qpos[1]:+.2f}) m,"
          f"高度 {data.qpos[2]:.3f} m,"
          f"rpy=({roll:+.1f}, {pitch:+.1f}, {yaw:+.1f}) deg", flush=True)


if __name__ == "__main__":
    main()
