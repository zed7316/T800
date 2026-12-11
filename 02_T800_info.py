"""02_T800_info.py

用 MuJoCo 加载 T800 的模型文件,打印模型的基本结构信息:
身体部件(body)数量、电机(actuator)数量、关节(joint)数量。

用法:
    python 02_T800_info.py

说明:
    - 模型路径相对于本脚本所在目录,即
      engineai_robotics_native_sdk-main/assets/resource/t800.xml
    - MuJoCo 的统计口径:
        * nbody 包含 worldbody(世界),所以真实部件数 = nbody - 1
        * njnt 包含浮动基座的 freejoint,所以驱动关节数 = njnt - 1
        * nu 是执行器(motor)数量,与驱动关节一一对应
"""

import os

import mujoco

# 模型文件:与本脚本同级的 SDK 目录下
SDK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "engineai_robotics_native_sdk-main")
MODEL_PATH = os.path.join(SDK_DIR, "assets", "resource", "t800.xml")


def main():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"找不到模型文件: {MODEL_PATH}")

    print(f"模型文件: {MODEL_PATH}")
    print(f"MuJoCo 版本: {mujoco.__version__}")
    print("-" * 56)

    # 加载 MJCF(会自动解析文件里的 <include>,包括机器人和地面)
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)

    # 物体数量:nbody 把 worldbody 也算一个
    num_bodies = model.nbody - 1

    # 关节:1 个 freejoint(浮动基座) + 25 个驱动关节
    num_joints = model.njnt - 1

    # 电机数量:每个驱动关节对应一个 motor
    num_actuators = model.nu

    print(f"身体部件数量 (body)  : {num_bodies:>3}  (model.nbody={model.nbody}, 不含 world)")
    print(f"关节数量     (joint) : {num_joints:>3}  (model.njnt={model.njnt}, 不含浮动基座 freejoint)")
    print(f"电机数量 (actuator)  : {num_actuators:>3}  (model.nu)")
    print("-" * 56)

    # 再补充几个常看的量,方便确认模型加载正确
    print(f"位置维度 nq          : {model.nq}  = 7(浮动基座:位置 3 + 四元数 4) + {model.nq - 7}(关节角)")
    print(f"速度维度 nv          : {model.nv}  = 6(浮动基座:线速度 3 + 角速度 3) + {model.nv - 6}(关节角速度)")
    print(f"几何体数量 (geom)    : {model.ngeom}")
    print(f"整机质量             : {model.body_subtreemass[1]:.2f} kg")
    print(f"仿真步长             : {model.opt.timestep * 1000:.1f} ms")

    # 前几个驱动关节名字,确认读到的确实是 T800
    print("-" * 56)
    print("驱动关节列表(前 5 个,已跳过浮动基座 freejoint):")
    shown = 0
    for i in range(model.njnt):
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        print(f"  [{i}] {name}")
        shown += 1
        if shown >= 5:
            break


if __name__ == "__main__":
    main()
