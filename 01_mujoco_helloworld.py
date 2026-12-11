"""01_mujoco_helloworld.py

MuJoCo 入门示例:一块木块从 8 m 高处自由落体,一直落到地面(高度 0 m)。
每 200 ms(仿真时间)打印一次木块当前离地高度。

用法:
    python 01_mujoco_helloworld.py              # 无界面运行,只打印
    python 01_mujoco_helloworld.py --viewer     # 打开 MuJoCo 可视化窗口
    python 01_mujoco_helloworld.py --realtime   # 按真实时间节流(约 1.3 s 落完)

说明:
    - 木块用密度 600 kg/m^3 的立方体几何体表示(木头密度量级)。
    - "高度"指木块底面离地面的高度:8.000 m -> 0.000 m。
    - 打印的时间为仿真时间;加 --realtime 时仿真速度与真实时间一致。
    - 使用 --viewer 时,木块落地后窗口不会自动关闭,由你关闭窗口或按 Esc 退出。
"""

import argparse
import math
import time

import mujoco

# ---------------------------------------------------------------------------
# 模型参数(SI 单位:米、千克、秒)
# ---------------------------------------------------------------------------
BLOCK_HALF_X = 0.15      # 木块 x 方向半边长 [m]
BLOCK_HALF_Y = 0.15      # 木块 y 方向半边长 [m]
BLOCK_HALF_Z = 0.10      # 木块 z 方向半高 [m](决定"木块高度"的基准)
START_HEIGHT = 8.0       # 木块底面初始离地高度 [m]
GRAVITY = 9.81           # 重力加速度大小 [m/s^2]
PRINT_INTERVAL = 0.20    # 打印间隔 [s],即每 200 ms 打印一次
TIMESTEP = 0.0005        # 物理步长 [s],越小下落末段数值穿透越小
MAX_SIM_TIME = 10.0      # 安全上限,防止意外情况下死循环 [s]

# 木块按自由落体从 8 m 落地所需时间 / 落地速度(仅用于对照打印)
FALL_TIME_THEORY = math.sqrt(2.0 * START_HEIGHT / GRAVITY)
IMPACT_SPEED_THEORY = math.sqrt(2.0 * GRAVITY * START_HEIGHT)

# MuJoCo 模型用 MJCF(XML)字符串直接描述,便于单文件运行
MODEL_XML = f"""
<mujoco model="falling_wood_block">
  <option timestep="{TIMESTEP}" gravity="0 0 -{GRAVITY}"/>

  <!-- 视觉和材质 -->
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="120" elevation="-20"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.85 0.85 0.85" rgb2="0.95 0.95 0.95" mark="edge" markrgb="1 1 1"/>
    <material name="grid" texture="grid" texrepeat="6 6" reflectance="0.05"/>
    <material name="wood" rgba="0.76 0.55 0.30 1" specular="0.2" shininess="0.3"/>
  </asset>

  <worldbody>
    <light name="sun" pos="0 0 5" dir="0 0 -1" directional="true"/>
    <geom name="ground" type="plane" size="6 6 0.1" material="grid"/>
    <body name="wood_block" pos="0 0 {START_HEIGHT + BLOCK_HALF_Z}">
      <freejoint name="block_free"/>
      <geom name="wood_geom" type="box" friction="0.8 0.02 0.001" density="60"
            material="wood" size="{BLOCK_HALF_X} {BLOCK_HALF_Y} {BLOCK_HALF_Z}"/>
    </body>
  </worldbody>-
</mujoco>
"""


def block_height(model, data, body_id):
    """返回木块底面到地面的高度 [m](地面平面位于 z = 0)。"""
    center_z = float(data.xpos[body_id][2])
    return center_z - BLOCK_HALF_Z


def main():
    parser = argparse.ArgumentParser(description="MuJoCo 木块自由落体示例")
    parser.add_argument("--viewer", action="store_true", help="打开 MuJoCo 可视化窗口")
    parser.add_argument("--realtime", action="store_true", help="按真实时间节流打印")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(MODEL_XML) # 加载模型
    data = mujoco.MjData(model) # 创建数据结构,存储仿真状态

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wood_block")
    if body_id < 0:
        raise RuntimeError("模型里找不到 wood_block 这个 body")

    # 更新一次派生量(xpos 等),让 t = 0 时刻就能读到正确位置
    mujoco.mj_forward(model, data)

    print("MuJoCo 木块自由落体")
    print(f"  mujoco 版本 : {mujoco.__version__}")
    print(f"  木块尺寸    : {2 * BLOCK_HALF_X:.2f} x {2 * BLOCK_HALF_Y:.2f} x "
          f"{2 * BLOCK_HALF_Z:.2f} m,质量 {model.body_mass[body_id]:.2f} kg")
    print(f"  初始高度    : {START_HEIGHT:.3f} m,重力 {GRAVITY:.2f} m/s^2")
    print(f"  理论落地    : {FALL_TIME_THEORY:.3f} s,落地速度 {IMPACT_SPEED_THEORY:.2f} m/s")
    print(f"  打印间隔    : 每 {PRINT_INTERVAL * 1000:.0f} ms 输出一次高度")
    print("-" * 62)
    print(f"{'时间 t [s]':>10} | {'离地高度 [m]':>12} | {'竖直速度 [m/s]':>14}")
    print("-" * 62)

    viewer = None
    if args.viewer:
        # 只有需要窗口时才导入;用 import_module 避免把模块名绑成局部变量
        import importlib

        mj_viewer = importlib.import_module("mujoco.viewer")
        viewer = mj_viewer.launch_passive(model, data)

    # 有窗口时默认按真实时间播放,否则窗口一闪而过
    realtime = args.realtime or args.viewer

    next_print_time = 0.0
    wall_start = time.perf_counter()
    landed = False
    window_closed = False
    vz_approach = 0.0  # 触地前一瞬间的竖直速度(碰撞后会被冲量削弱)

    def pace():
        """让仿真时间跟上墙钟时间,--realtime / --viewer 时才真正等待。"""
        if realtime:
            lag = wall_start + data.time - time.perf_counter()
            if lag > 0:
                time.sleep(lag)

    try:
        # ---------------- 第一阶段:自由落体,每 200 ms 打印一次 ----------------
        while data.time <= MAX_SIM_TIME:
            height = block_height(model, data, body_id)
            vz = float(data.qvel[2])  # free joint 的 z 方向线速度

            # 每 200 ms(仿真时间)打印一次
            if data.time + 1e-12 >= next_print_time:
                print(f"{data.time:10.3f} | {max(height, 0.0):12.3f} | {vz:14.3f}")
                next_print_time += PRINT_INTERVAL

            if height <= 0.0 and data.time > 0.0:
                landed = True
                break

            vz_approach = vz
            mujoco.mj_step(model, data)

            if viewer is not None:
                if not viewer.is_running():
                    window_closed = True
                    break
                viewer.sync()

            pace()

        print("-" * 62)
        if landed:
            height = max(block_height(model, data, body_id), 0.0)
            print(f"落地:高度 = {height:.3f} m,仿真用时 {data.time:.3f} s,"
                  f"触地速度 {abs(vz_approach):.2f} m/s")
            print(f"对照:理论自由落体用时 {FALL_TIME_THEORY:.3f} s,"
                  f"理论落地速度 {IMPACT_SPEED_THEORY:.2f} m/s")
        elif window_closed:
            print(f"窗口已关闭,仿真结束(仿真时间 {data.time:.3f} s)。")
        else:
            print(f"仿真结束(未落地),仿真时间 {data.time:.3f} s。")

        # ---------------- 第二阶段:落地后保持窗口,由用户决定何时退出 ----------------
        if landed and viewer is not None:
            print("木块已落地,窗口保持打开。关闭窗口或按 Esc 即可退出。")
            while viewer.is_running():
                mujoco.mj_step(model, data)  # 继续算,让木块稳稳停在地面上
                viewer.sync()
                pace()
    except KeyboardInterrupt:
        print("\n用户中断。")
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
