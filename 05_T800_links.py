"""05_T800_links.py

打印 T800 机器人的所有连杆(link / body)信息:
名称、父连杆、相对父连杆的安装位置、质量、所带关节、几何体数量,
最后按运动学树打印一遍层级结构。

用法:
    python 05_T800_links.py

说明:
    - 模型: engineai_robotics_native_sdk-main/assets/resource/t800.xml
    - MuJoCo 里连杆叫 body。model.nbody 把 worldbody 也算一个,
      所以真实连杆数是 nbody - 1 = 30,和 URDF 里的 30 个 <link> 一致。
    - 脚底、手腕末端这类 body 质量只有 1e-3 kg,是"占位体":
      它们只挂接触几何和力传感器 site,真实质量算在上一级连杆里。
"""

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


def joint_names_of_body(model, body_id):
    """返回该 body 上挂的关节名列表。"""
    names = []
    for k in range(model.body_jntadr[body_id],
                   model.body_jntadr[body_id] + model.body_jntnum[body_id]):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, k)
        names.append(name if name else "freejoint")
    return names


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)

    print(f"模型: {MODEL_PATH}")
    print(f"连杆总数 {model.nbody - 1}(不含 world),"
          f"几何体 {model.ngeom},整机质量 {model.body_subtreemass[1]:.2f} kg")
    print()

    header = (
        pad("序号", 6) + pad("连杆名称", 26) + pad("父连杆", 26)
        + pad("相对位置 [m]", 26) + pad("质量 [kg]", 11)
        + pad("关节", 30) + "几何体"
    )
    print(header)
    print("-" * display_width(header))

    for bid in range(1, model.nbody):
        name = body_name(model, bid)
        parent = body_name(model, model.body_parentid[bid])
        px, py, pz = model.body_pos[bid]
        mass = model.body_mass[bid]
        joints = ",".join(joint_names_of_body(model, bid)) or "-"
        ngeom = model.body_geomnum[bid]

        print(
            pad(f"[{bid}]", 6) + pad(name, 26) + pad(parent, 26)
            + pad(f"[{px:+.3f}, {py:+.3f}, {pz:+.3f}]", 26)
            + pad(f"{mass:7.3f}", 11) + pad(joints, 30) + str(ngeom)
        )

    # 把质量加起来自检一下,应该等于整机质量
    total = sum(model.body_mass[1:])
    print()
    print(f"各连杆质量之和: {total:.2f} kg")

    # 按运动学树打印一遍(缩进表示层级)
    print()
    print("运动学树:")

    def children_of(parent_id):
        return [b for b in range(1, model.nbody) if model.body_parentid[b] == parent_id]

    def print_tree(parent_id, prefix=""):
        children = children_of(parent_id)
        for i, child in enumerate(children):
            is_last = (i == len(children) - 1)
            print(prefix + ("└─ " if is_last else "├─ ") + body_name(model, child))
            print_tree(child, prefix + ("    " if is_last else "│   "))

    print_tree(0)


if __name__ == "__main__":
    main()
