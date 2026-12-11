import mujoco
import numpy as np

from scripts.convert_g2_to_mjcf import (
    GRIPPER_CLOSED_POSITION,
    GRIPPER_OPEN_POSITION,
    INITIAL_JOINT_POSITIONS,
    _set_initial_joint_positions,
)


def _gripper_model():
    joint_bodies = []
    for joint_name in INITIAL_JOINT_POSITIONS:
        joint_bodies.append(
            f'''<body name="body_{joint_name}">
      <joint name="{joint_name}" type="hinge" axis="0 0 1" />
      <geom type="sphere" size="0.005" />
    </body>'''
        )
    model = mujoco.MjModel.from_xml_string(
        f"""<mujoco model="g2_gripper_configuration">
  <worldbody>
    {''.join(joint_bodies)}
  </worldbody>
</mujoco>"""
    )
    return model


def test_initial_g2_gripper_positions_are_open():
    assert GRIPPER_OPEN_POSITION == INITIAL_JOINT_POSITIONS["idx31_gripper_l_inner_joint1"]
    assert GRIPPER_OPEN_POSITION == INITIAL_JOINT_POSITIONS["idx71_gripper_r_inner_joint1"]
    assert GRIPPER_OPEN_POSITION < GRIPPER_CLOSED_POSITION

    model = _gripper_model()
    data = mujoco.MjData(model)
    _set_initial_joint_positions(model, data)

    left_joint = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "idx31_gripper_l_inner_joint1",
    )
    right_joint = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "idx71_gripper_r_inner_joint1",
    )

    assert data.qpos[model.jnt_qposadr[left_joint]] == GRIPPER_OPEN_POSITION
    assert data.qpos[model.jnt_qposadr[right_joint]] == GRIPPER_OPEN_POSITION

    _set_initial_joint_positions(model, data)
    np.testing.assert_allclose(
        data.qpos[[model.jnt_qposadr[left_joint], model.jnt_qposadr[right_joint]]],
        (GRIPPER_OPEN_POSITION, GRIPPER_OPEN_POSITION),
    )
