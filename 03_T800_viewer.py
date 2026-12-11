"""03_T800_viewer.py

用 MuJoCo 的 viewer 把 T800 机器人显示到窗口里。

默认行为:
    加载模型 -> 用一组简单的 PD 力矩把机器人"扶住"站立 -> 在 viewer 中
    实时显示 -> 你关闭窗口(或按 Esc)后程序退出。

用法:
    python 03_T800_viewer.py           # 站立保持
    python 03_T800_viewer.py --free    # 不加控制,看它在重力下自己倒下

说明:
    - 模型文件: engineai_robotics_native_sdk-main/assets/resource/t800.xml
      (自动 include 机器人 serial_t800.xml 和地面 ground.xml)
    - T800 有 25 个电机,模型里每个电机直接驱动一个关节,
      所以这里直接把 PD 力矩写进 data.ctrl,不需要并联踝解算。
    - 站立目标位姿和 Kp/Kd 取自 assets/config/t800/pd_stand/default.yaml,
      为了不依赖 PyYAML,数值直接写在下面的常量里(顺序 J00..J24)。
"""

import argparse
import os
import time

import mujoco
import mujoco.viewer  # 子模块不会随 import mujoco 自动加载,显式导入
import numpy as np

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")

# --- 站立目标关节角 [rad] -----------------------------------------------------
# 分组顺序: 左腿 6 / 右腿 6 / 腰 1 / 左臂 5 / 右臂 5 / 头 2
TARGET_Q = np.array([
    -0.105, 0.105, 0.263, 0.145, -0.051, -0.074,     # 左腿 J00-J05
    -0.105, -0.105, -0.263, 0.145, -0.051, 0.074,    # 右腿 J06-J11
    0.0,                                             # 腰   J12
    0.0, 0.05, 0.0, -0.1, 0.0,                       # 左臂 J13-J17
    0.0, -0.05, 0.0, -0.1, 0.0,                      # 右臂 J18-J22
    0.0, 0.0,                                        # 头   J23-J24
])

# --- PD 增益 ----------------------------------------------------------------
KP = np.array([
    1080, 480, 880, 1000, 800, 100,                  # 左腿
    1080, 480, 880, 1000, 800, 100,                  # 右腿
    200,                                             # 腰
    120, 120, 120, 120, 120,                         # 左臂
    120, 120, 120, 120, 120,                         # 右臂
    100, 100,                                        # 头
])

KD = np.array([
    25, 25, 25, 25, 2, 2,                            # 左腿
    25, 25, 25, 25, 2, 2,                            # 右腿
    1,                                               # 腰
    1, 1, 1, 1, 0.2,                                 # 左臂
    1, 1, 1, 1, 0.2,                                 # 右臂
    1, 1,                                            # 头
])


def pd_stand_control(model, data):
    """简易 PD 站立: tau = Kp*(q_target - q) - Kd*qd,按电机限幅裁剪。"""
    q = data.qpos[7:]    # 前 7 个是浮动基座(3 位置 + 4 四元数)
    qd = data.qvel[6:]   # 前 6 个是浮动基座的线速度 + 角速度
    tau = KP * (TARGET_Q - q) - KD * qd
    low = model.actuator_ctrlrange[:, 0]
    high = model.actuator_ctrlrange[:, 1]
    data.ctrl[:] = np.clip(tau, low, high)


def main():
    parser = argparse.ArgumentParser(description="在 MuJoCo viewer 中显示 T800")
    parser.add_argument("--free", action="store_true",
                        help="不加 PD 控制,让机器人自由倒下")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    print(f"模型: {MODEL_PATH}", flush=True)
    print(f"MuJoCo {mujoco.__version__}: {model.nbody - 1} 个 body,"
          f"{model.nu} 个电机,{model.njnt - 1} 个关节", flush=True)
    print("窗口已打开,关闭窗口或按 Esc 退出。", flush=True)

    # launch_passive: 由我们自己的循环推进物理,窗口只负责渲染
    viewer = mujoco.viewer.launch_passive(model, data)

    # 设置一个能从斜前方看到整机的相机
    viewer.cam.lookat[:] = (0.0, 0.0, 0.85)
    viewer.cam.distance = 3.2
    viewer.cam.azimuth = 135.0
    viewer.cam.elevation = -15.0

    wall_start = time.perf_counter()

    try:
        while viewer.is_running():
            if not args.free:
                pd_stand_control(model, data)

            mujoco.mj_step(model, data)
            viewer.sync()

            # 让仿真时间跟上真实时间,否则 0.002 s 的步长会跑得飞快
            lag = wall_start + data.time - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
    except KeyboardInterrupt:
        print("用户中断。", flush=True)
    finally:
        viewer.close()

    print("窗口已关闭,退出。", flush=True)


if __name__ == "__main__":
    main()
