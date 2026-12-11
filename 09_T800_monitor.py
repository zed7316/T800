"""09_T800_monitor.py

在 03_T800_viewer.py 的基础上:一边在 viewer 里显示 T800,一边每 500 ms
打印一次机器人的关键状态(基座位置 pos、姿态角 rpy),关闭窗口后停止打印并退出。

用法:
    python 09_T800_monitor.py              # PD 站立 + 实时打印
    python 09_T800_monitor.py --free       # 不加 PD,让它自己倒下(也能看到姿态变化)
    python 09_T800_monitor.py --interval 0.2   # 改成每 200 ms 打印一次

说明:
    - 位置取浮动基座 LINK_BASE 的世界坐标,也就是 data.xpos[1]
    - 姿态取基座四元数 data.qpos[3:7],转成 roll / pitch / yaw(单位:度)
      约定是 ZYX:先绕 X 转 roll,再绕 Y 转 pitch,最后绕 Z 转 yaw
    - 打印节奏按"仿真时间"算,和 03 号一样 viewer 会按真实时间节流,
      所以两者基本一致
"""

import argparse
import math
import os
import time

import mujoco
import mujoco.viewer  # 子模块不会随 import mujoco 自动加载,显式导入
import numpy as np

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")

PRINT_INTERVAL = 0.5  # 打印间隔 [s](仿真时间)

# --- 站立目标与 PD 增益,同 03 号脚本,取自 assets/config/t800/pd_stand/default.yaml ---
TARGET_Q = np.array([
    -0.105, 0.105, 0.263, 0.145, -0.051, -0.074,     # 左腿 J00-J05
    -0.105, -0.105, -0.263, 0.145, -0.051, 0.074,    # 右腿 J06-J11
    0.0,                                             # 腰   J12
    0.0, 0.05, 0.0, -0.1, 0.0,                       # 左臂 J13-J17
    0.0, -0.05, 0.0, -0.1, 0.0,                      # 右臂 J18-J22
    0.0, 0.0,                                        # 头   J23-J24
])
KP = np.array([1080, 480, 880, 1000, 800, 100,
               1080, 480, 880, 1000, 800, 100,
               200,
               120, 120, 120, 120, 120,
               120, 120, 120, 120, 120,
               100, 100])
KD = np.array([25, 25, 25, 25, 2, 2,
               25, 25, 25, 25, 2, 2,
               1,
               1, 1, 1, 1, 0.2,
               1, 1, 1, 1, 0.2,
               1, 1])


def pd_stand_control(model, data):
    """简易 PD 站立: tau = Kp*(q_target - q) - Kd*qd,按电机限幅裁剪。"""
    q = data.qpos[7:]
    qd = data.qvel[6:]
    tau = KP * (TARGET_Q - q) - KD * qd
    data.ctrl[:] = np.clip(tau, model.actuator_ctrlrange[:, 0],
                           model.actuator_ctrlrange[:, 1])


def quat_to_rpy(quat):
    """四元数 (w, x, y, z) -> (roll, pitch, yaw),单位弧度,ZYX 顺序。"""
    w, x, y, z = quat
    # roll: 绕 X 轴
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    # pitch: 绕 Y 轴,先 clamp 防止浮点误差让 asin 越界
    sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sin_pitch)
    # yaw: 绕 Z 轴
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def print_header():
    print("-" * 72)
    print(f"{'时间[s]':>8} | {'x[m]':>9} {'y[m]':>9} {'z[m]':>9} | "
          f"{'roll[°]':>9} {'pitch[°]':>9} {'yaw[°]':>9}")
    print("-" * 72)


def print_state(data, base_id):
    x, y, z = data.xpos[base_id]
    roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
    print(f"{data.time:8.3f} | {x:9.4f} {y:9.4f} {z:9.4f} | "
          f"{math.degrees(roll):9.2f} {math.degrees(pitch):9.2f} "
          f"{math.degrees(yaw):9.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="T800 仿真状态监视(viewer + 打印)")
    parser.add_argument("--free", action="store_true", help="不加 PD 控制,让机器人自由倒下")
    parser.add_argument("--interval", type=float, default=PRINT_INTERVAL,
                        help=f"打印间隔 [s],默认 {PRINT_INTERVAL}")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "LINK_BASE")
    if base_id < 0:
        raise RuntimeError("模型里找不到 LINK_BASE")

    print(f"模型: {MODEL_PATH}")
    print(f"MuJoCo {mujoco.__version__}: {model.nbody - 1} 个 body, "
          f"{model.njnt - 1} 个关节, {model.nu} 个电机")
    print(f"控制: {'无(--free, 自由下落)' if args.free else 'PD 站立保持'}, "
          f"每 {args.interval * 1000:.0f} ms 打印一次,关闭窗口退出")

    viewer = mujoco.viewer.launch_passive(model, data)
    viewer.cam.lookat[:] = (0.0, 0.0, 0.85)
    viewer.cam.distance = 3.2
    viewer.cam.azimuth = 135.0
    viewer.cam.elevation = -15.0

    print_header()

    wall_start = time.perf_counter()
    next_print_time = args.interval

    # 先打印 t = 0 时的初始状态,再进入循环
    print_state(data, base_id)

    try:
        while viewer.is_running():
            if not args.free:
                pd_stand_control(model, data)

            mujoco.mj_step(model, data)
            viewer.sync()

            # 每 500 ms(仿真时间)打印一次状态
            if data.time + 1e-12 >= next_print_time:
                print_state(data, base_id)
                next_print_time += args.interval

            # 让仿真时间跟上真实时间
            lag = wall_start + data.time - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
    except KeyboardInterrupt:
        print("用户中断(Ctrl+C)。", flush=True)
    finally:
        viewer.close()

    print("-" * 72)
    print(f"窗口已关闭,停止打印并退出。共仿真 {data.time:.3f} s。", flush=True)


if __name__ == "__main__":
    main()
