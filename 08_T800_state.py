"""08_T800_state.py

打印 T800 模型的关键维度(nq / nv / nu)以及仿真数据里
qpos、qvel、ctrl 三个数组的长度和初始内容。

用法:
    python 08_T800_state.py

三个数组的含义(MuJoCo 约定):
    qpos [nq]  广义位置: 浮动基座占 7 维(位置 3 + 四元数 4), 后面是 25 个关节角
    qvel [nv]  广义速度: 浮动基座占 6 维(线速度 3 + 角速度 3), 后面是 25 个关节角速度
    ctrl [nu]  执行器输入: T800 是 25 个力矩电机, 单位 N·m

注意 qpos 比 qvel 多 1:四元数用 4 个数表示 3 个转动自由度。
"""

import os

import mujoco
import numpy as np

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")


def dump(name, values, per_line=4):
    """按行打印一维数组,每行 per_line 个元素,带下标。"""
    print(f"===== {name} (长度 {len(values)}) =====")
    for start in range(0, len(values), per_line):
        row = values[start:start + per_line]
        cells = "   ".join(f"[{start + i:2d}] {v:+9.4f}" for i, v in enumerate(row))
        print("  " + cells)
    print()


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # 算出 xpos 等派生量

    print(f"模型: {MODEL_PATH}")
    print(f"MuJoCo 版本: {mujoco.__version__}")
    print()

    print("===== 维度 =====")
    print(f"nq = {model.nq:3d}   广义位置维度(qpos 长度)")
    print(f"nv = {model.nv:3d}   广义速度维度(qvel 长度)")
    print(f"nu = {model.nu:3d}   执行器数量(ctrl 长度)")
    print(f"nbody = {model.nbody}, njnt = {model.njnt}, ngeom = {model.ngeom}")
    print()

    # 直接用 data 里的数组,验证长度和 nq / nv / nu 一致
    qpos = np.asarray(data.qpos)
    qvel = np.asarray(data.qvel)
    ctrl = np.asarray(data.ctrl)

    print(f"len(data.qpos) = {len(qpos)}, len(data.qvel) = {len(qvel)}, "
          f"len(data.ctrl) = {len(ctrl)}")
    print()

    dump("data.qpos", qpos)
    print("  分段: [0:3] 基座位置 xyz, [3:7] 基座四元数 wxyz, "
          "[7:] 25 个关节角")
    print()

    dump("data.qvel", qvel)
    print("  分段: [0:3] 基座线速度, [3:6] 基座角速度, [6:] 25 个关节角速度")
    print()

    dump("data.ctrl", ctrl)
    print("  25 个力矩电机(J00..J24)的控制量, 初始为 0 表示没有输出力矩")
    print()

    # 总结初始状态
    print("===== 初始状态小结 =====")
    print(f"仿真时间 data.time = {data.time:.3f} s")
    print(f"基座位置 = ({qpos[0]:+.4f}, {qpos[1]:+.4f}, {qpos[2]:+.4f}) m")
    print(f"基座四元数 = ({qpos[3]:+.4f}, {qpos[4]:+.4f}, {qpos[5]:+.4f}, {qpos[6]:+.4f})")
    print(f"关节角范围 = [{qpos[7:].min():+.4f}, {qpos[7:].max():+.4f}] rad")
    print(f"qvel 是否全 0: {np.allclose(qvel, 0.0)}")
    print(f"ctrl 是否全 0: {np.allclose(ctrl, 0.0)}")


if __name__ == "__main__":
    main()
