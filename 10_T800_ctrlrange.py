"""10_T800_ctrlrange.py

遍历 T800 身上的所有关节电机(actuator),打印每个电机的 ctrlrange。

用法:
    python 10_T800_ctrlrange.py

说明:
    - 模型: engineai_robotics_native_sdk-main/assets/resource/t800.xml
    - T800 的 25 个电机都是力矩电机(gear = 1),所以 ctrlrange 就是
      该关节的力矩上下限,单位 N·m;data.ctrl[i] 被裁剪到这个区间里。
    - ctrlrange 定义在 serial_actuators.xml 里,这个脚本直接从加载后的
      模型 model.actuator_ctrlrange 读取,能验证 XML 是否被正确解析。
    - actuator_ctrlrange 每行是 [下限, 上限];ctrllimited 为 false 的电机
      不受限(本模型全部为 true)。
"""

import os

import mujoco

SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")

# 按关节序号划分部位,仅用于分组统计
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


def pad(text, width):
    return text + " " * max(0, width - display_width(text))


def part_of(joint_name):
    for part, first, last in PARTS:
        if first <= joint_name <= last:
            return part
    return "-"


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)

    print(f"模型: {MODEL_PATH}")
    print(f"电机数量 nu = {model.nu}, 每个电机驱动一个关节")
    print()

    header = (
        pad("序号", 6) + pad("电机名", 30) + pad("关节名", 24)
        + pad("ctrlrange [N·m]", 24) + pad("限幅", 8) + pad("gear", 6) + "部位"
    )
    print(header)
    print("-" * display_width(header))

    for act in range(model.nu):
        act_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act)
        joint_id = model.actuator_trnid[act, 0]
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)

        low, high = model.actuator_ctrlrange[act]
        limited = "是" if model.actuator_ctrllimited[act] else "否"
        gear = model.actuator_gear[act, 0]

        print(
            pad(f"[{act}]", 6) + pad(act_name, 30) + pad(joint_name, 24)
            + pad(f"[{low:+.0f}, {high:+.0f}]", 24)
            + pad(limited, 8) + pad(f"{gear:.0f}", 6) + part_of(joint_name)
        )

    print()

    # 按部位汇总,看看各部位力矩上限的分布
    print("按部位汇总(关节力矩上限 [N·m]):")
    for part, first, last in PARTS:
        values = []
        for act in range(model.nu):
            joint_id = model.actuator_trnid[act, 0]
            joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            if first <= joint_name <= last:
                values.append(model.actuator_ctrlrange[act, 1])
        text = "  ".join(f"{v:.0f}" for v in values)
        print(f"  {pad(part, 6)}{text}")

    # 全局统计
    highs = model.actuator_ctrlrange[:, 1]
    print()
    print(f"最大力矩上限: {highs.max():.0f} N·m,"
          f"最小力矩上限: {highs.min():.0f} N·m,"
          f"平均: {highs.mean():.1f} N·m")
    print(f"是否全部受 ctrlrange 限制: {bool(model.actuator_ctrllimited.all())}")


if __name__ == "__main__":
    main()
