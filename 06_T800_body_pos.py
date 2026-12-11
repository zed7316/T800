"""06_T800_body_pos.py

获取 T800 每个 body(连杆)的位置并打印出来。

默认打印"世界坐标"(data.xpos):模型加载并做一次正运动学后,
每个连杆原点在世界坐标系中的位置。

用法:
    python 06_T800_body_pos.py            # 世界坐标(默认)
    python 06_T800_body_pos.py --local    # 相对父连杆的安装位置(model.body_pos)

说明:
    - 模型: engineai_robotics_native_sdk-main/assets/resource/t800.xml
    - body 的世界位姿在 MuJoCo 里由 mj_forward / mj_step 计算,
      结果存在 data.xpos(位置)和 data.xmat(姿态)里,
      所以读之前必须先调用一次 mujoco.mj_forward。
    - 当前是初始位姿(所有关节角为 0),所以位置就是模型里摆好的站姿。
"""

import argparse
import os

import mujoco

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")


def display_width(text):
    """按显示宽度算(中文算 2 个字符宽),用于对齐表格。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def pad(text, width):
    return text + " " * max(0, width - display_width(text))


def body_name(model, body_id):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    return name if name else "(world)"


def main():
    parser = argparse.ArgumentParser(description="打印 T800 每个 body 的位置")
    parser.add_argument("--local", action="store_true",
                        help="打印相对父连杆的位置(默认打印世界坐标)")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    # 关键:算一次正运动学,data.xpos 才有正确的世界坐标
    mujoco.mj_forward(model, data)

    mode = "相对父连杆(model.body_pos)" if args.local else "世界坐标(data.xpos)"
    print(f"模型: {MODEL_PATH}")
    print(f"坐标系: {mode}, 共 {model.nbody - 1} 个 body(不含 world)")
    print()

    header = (
        pad("序号", 6) + pad("连杆名称", 26)
        + pad("X [m]", 12) + pad("Y [m]", 12) + pad("Z [m]", 12)
    )
    print(header)
    print("-" * display_width(header))

    lowest = None
    for bid in range(1, model.nbody):
        pos = model.body_pos[bid] if args.local else data.xpos[bid]
        x, y, z = pos
        name = body_name(model, bid)

        if not args.local and (lowest is None or z < lowest[1]):
            lowest = (name, z)

        print(
            pad(f"[{bid}]", 6) + pad(name, 26)
            + pad(f"{x:+10.4f}", 12)
            + pad(f"{y:+10.4f}", 12)
            + pad(f"{z:+10.4f}", 12)
        )

    print()
    if args.local:
        print("说明: 相对位置是模型里写死的安装偏置,不随关节角变化。")
    else:
        print("说明: 世界坐标随关节角变化,当前是初始站姿(关节角全 0)。")
        print(f"浮动基座 LINK_BASE 高度: {data.xpos[1][2]:.4f} m")
        if lowest:
            print(f"最低的连杆原点: {lowest[0]} (z = {lowest[1]:.4f} m)")


if __name__ == "__main__":
    main()
