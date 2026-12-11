"""04_T800_joints.py

打印 T800 机器人的所有关节:名称、类型、qpos 地址、限位、对应电机和力矩上限。

用法:
    python 04_T800_joints.py          # 限位用弧度
    python 04_T800_joints.py --deg    # 限位用角度

说明:
    - 模型: engineai_robotics_native_sdk-main/assets/resource/t800.xml
    - T800 的关节共 26 个: 1 个浮动基座 freejoint(6 自由度) + 25 个驱动关节
      (左腿 6 / 右腿 6 / 腰 1 / 左臂 5 / 右臂 5 / 头 2)
    - freejoint 没有名字、没有限位,也不对应电机,表格里单独列出
"""

import argparse
import math
import os

import mujoco

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")

# 关节类型编号 -> 名字(freejoint 是 0,后面依次是 ball / slide / hinge)
JOINT_TYPE_NAMES = {
    mujoco.mjtJoint.mjJNT_FREE: "free",
    mujoco.mjtJoint.mjJNT_BALL: "ball",
    mujoco.mjtJoint.mjJNT_SLIDE: "slide",
    mujoco.mjtJoint.mjJNT_HINGE: "hinge",
}

# 按序号划分部位,仅用于打印分组信息
PARTS = [
    ("左腿", "J00_HIP_PITCH_L", "J05_ANKLE_ROLL_L"),
    ("右腿", "J06_HIP_PITCH_R", "J11_ANKLE_ROLL_R"),
    ("腰", "J12_TORSO_YAW", "J12_TORSO_YAW"),
    ("左臂", "J13_SHOULDER_PITCH_L", "J17_ELBOW_YAW_L"),
    ("右臂", "J18_SHOULDER_PITCH_R", "J22_ELBOW_YAW_R"),
    ("头", "J23_HEAD_PITCH", "J24_HEAD_YAW"),
]


def display_width(text):
    """按显示宽度算(中文算 2 个字符宽),用于对齐表格。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def pad(text, width, align="left"):
    """按显示宽度补空格。"""
    spaces = max(0, width - display_width(text))
    return (text + " " * spaces) if align == "left" else (" " * spaces + text)


def joint_name(model, joint_id):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
    return name if name else "(freejoint)"


def part_of(name):
    """根据关节名判断属于哪个部位。"""
    for part, first, last in PARTS:
        if first <= name <= last:
            return part
    return "-"


def main():
    parser = argparse.ArgumentParser(description="打印 T800 的所有关节")
    parser.add_argument("--deg", action="store_true", help="限位用角度(度)表示")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)

    # 关节 -> 电机 的映射: actuator 的 trnid 指向被驱动的关节
    actuator_of_joint = {}
    for act in range(model.nu):
        actuator_of_joint[model.actuator_trnid[act, 0]] = act

    print(f"模型: {MODEL_PATH}")
    print(f"关节总数 {model.njnt}(含浮动基座),驱动关节 {model.njnt - 1},"
          f"电机 {model.nu},qpos 维度 {model.nq},qvel 维度 {model.nv}")
    print()

    header = (
        pad("序号", 6) + pad("关节名称", 24) + pad("类型", 8)
        + pad("qpos", 8) + pad("限位", 26) + pad("部位", 8)
        + pad("电机", 30) + "力矩上限"
    )
    print(header)
    print("-" * display_width(header))

    for jid in range(model.njnt):
        name = joint_name(model, jid)
        jtype = JOINT_TYPE_NAMES[model.jnt_type[jid]]
        qpos_adr = model.jnt_qposadr[jid]

        # 限位:只有 jnt_limited 为真的关节才有效
        if model.jnt_limited[jid]:
            low, high = model.jnt_range[jid]
            if args.deg:
                limits = f"[{math.degrees(low):+7.1f}, {math.degrees(high):+7.1f}] deg"
            else:
                limits = f"[{low:+6.3f}, {high:+6.3f}] rad"
        else:
            limits = "-"

        # 电机及其力矩上限(ctrlrange)
        if jid in actuator_of_joint:
            act = actuator_of_joint[jid]
            act_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act)
            torque = f"±{model.actuator_ctrlrange[act, 1]:.0f} N·m"
        else:
            act_name, torque = "-", "-"

        print(
            pad(f"[{jid}]", 6) + pad(name, 24) + pad(jtype, 8)
            + pad(f"[{qpos_adr}]", 8) + pad(limits, 26)
            + pad(part_of(name), 8) + pad(act_name, 30) + torque
        )

    # 按部位统计
    print()
    counts = {}
    for jid in range(model.njnt):
        name = joint_name(model, jid)
        if name == "(freejoint)":
            continue
        part = part_of(name)
        counts[part] = counts.get(part, 0) + 1
    print("按部位统计: " + "  ".join(f"{k} {v}" for k, v in counts.items()))

    # 当前关节角(加载后还没仿真,应该都是 0)
    angles = model.qpos0[model.jnt_qposadr[1]:]
    print(f"初始关节角: 全部为 {angles.min():.1f} ~ {angles.max():.1f} rad(尚未仿真)")


if __name__ == "__main__":
    main()
