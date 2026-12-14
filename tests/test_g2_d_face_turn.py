import math
import os
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from cube_kinematics import KinematicCube, verify_turn_facelets
from scripts.compare_g2_grasp_contact import GraspTrial
from scripts.g2_d_face_turn import run_d2
from scripts.run_g2_handoff import HandoffTrial
from scripts.run_g2_contact_turn import measure_facelets
from scripts.run_g2_layered_tabletop import TabletopTurn, build_layered_tabletop
from scripts.switchable_cube_layer import SwitchableCubeLayer


@pytest.mark.parametrize(
    ("support_hand", "touching_geom", "cube_geom", "expected"),
    [
        ("left", 4, 10, set()),
        ("right", 1, 10, set()),
        ("left", 1, 10, {"left_arm_touches_rotating_layer"}),
        ("right", 4, 10, {"right_arm_touches_rotating_layer"}),
        ("left", 6, 10, {"geom_10/geom_6"}),
        ("right", 3, 10, {"geom_10/geom_3"}),
        ("left", 4, 11, {"geom_11/geom_4"}),
        ("right", 1, 11, {"geom_1/geom_11"}),
    ],
)
def test_turn_contacts_respect_the_hands_roles(support_hand, touching_geom, cube_geom, expected, monkeypatch):
    monkeypatch.setattr(HandoffTrial, "_contacts", lambda self, data, collisions: (np.zeros(4), False))
    controller = TabletopTurn.__new__(TabletopTurn)
    controller.support_hand = support_hand
    controller.arm_geoms = {"left": {1, 2, 3}, "right": {4, 5, 6}}
    controller.left_tips = {1, 2}
    controller.right_tips = {4, 5}
    controller.left_geoms = controller.arm_geoms["left"]
    controller.right_geoms = controller.arm_geoms["right"]
    controller.layer = 10
    controller.pickup = SimpleNamespace(cube_geom=11)
    controller.turn_in_progress = True
    controller.torso_pairs = ()
    controller.model = SimpleNamespace(
        geom=lambda geom: SimpleNamespace(name=f"geom_{geom}"),
    )
    collisions = set()
    data = SimpleNamespace(
        ncon=1,
        contact=[SimpleNamespace(geom=(touching_geom, cube_geom))],
    )

    controller._contacts(data, collisions)

    assert collisions == expected


def test_contact_phase_detects_support_loss_after_last_step(monkeypatch):
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <option timestep=".001" />
          <worldbody>
            <body><joint name="jaw" /><geom size=".01" /></body>
          </worldbody>
          <actuator><position joint="jaw" /></actuator>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    controller = HandoffTrial.__new__(HandoffTrial)
    controller.model = model
    controller.pickup = SimpleNamespace(base=1, master_qpos=0, master_dof=0, cube_qpos=0)
    controller.left_base = 0
    controller.cube_body = 1
    monkeypatch.setattr(
        controller, "_contacts",
        lambda state, collisions: (np.array([1., 1., 1., float(state.time == 0.)]), False),
    )
    indices = np.array([0])
    _, evidence, reason = controller._advance_phase(
        data, data.qpos.copy(), "overlap", .001, data.qpos.copy(),
        (indices, indices, indices), require_left=True, require_right=True,
    )

    assert reason == "overlap_lost_right_bilateral_support"
    assert evidence["samples"] == 1
    assert evidence["end_tip_loads_n"] == [1., 1., 1., 0.]
    assert evidence["end_right_bilateral"] is False
    assert evidence["end_support_verified"] is False


def test_d2_from_prepared_g2_workcell():
    """Exercise both D turns with live RGB-D and contact on the prepared scene."""
    asset_dir = os.environ.get("RUA_G2_D2_TEST_ASSETS")
    if not asset_dir:
        pytest.skip("set RUA_G2_D2_TEST_ASSETS to the prepared D workcell directory")
    assets = Path(asset_dir)
    model = build_layered_tabletop(assets / "d_placed_scene_wsl.xml")
    pickup = GraspTrial(model)
    data = mujoco.MjData(model)
    with np.load(assets / "d_workcell_wsl.npz") as state:
        data.qpos[:] = state["qpos"]
        data.qvel[:] = state["qvel"]
        data.ctrl[:] = state["ctrl"]
        data.time = float(state["time"])
        held_command = state["command"]
        center_hint = state["read_center"]
    data.eq_active[pickup.loops] = False
    mujoco.mj_forward(model, data)
    command = data.qpos.copy()
    for joint_id in range(model.njnt):
        if "_gripper_l_" in model.joint(joint_id).name:
            index = model.jnt_qposadr[joint_id]
            command[index] = held_command[index]

    controller = TabletopTurn(pickup)
    layers = SwitchableCubeLayer(model, data)
    before = measure_facelets(model, data)
    layers.select("D", verified_facelets=before)
    for tip, index in controller.tip_index.items():
        model.geom_friction[tip, 0] = 2.0
        if index < 2:
            model.geom_condim[tip] = 4
            model.geom_friction[tip, 1] = 0.015
    model.geom_contype[list(controller.left_geoms)] |= 2
    model.geom_conaffinity[list(controller.right_geoms)] |= 2
    mujoco.mj_setConst(model, mujoco.MjData(model))
    servo = controller._position_servos()

    def advance(name, duration, target, **kwargs):
        updated, evidence, reason = controller._advance_phase(
            data, command, name, duration, target, servo, **kwargs,
        )
        command[:] = updated
        if reason:
            raise ValueError(reason)
        return evidence

    outcome = run_d2(controller, data, command, advance, layers, before, center_hint=center_hint)

    assert outcome["success"], outcome["reason"]
    assert len(outcome["quarters"]) == 2
    expected = before
    for turn in outcome["quarters"]:
        assert turn["verified"]
        vision = turn["post_turn_vision"]
        assert vision["verified"]
        expected = verify_turn_facelets(expected, "D", vision["partial_facelets"])
    assert layers.facelets() == expected == KinematicCube.from_facelets(before).apply_move("D2").facelets
    assert abs(outcome["angle_rad"] + math.pi) < 0.035
    assert abs(outcome["quarters"][-1]["angular_speed_rad_s"]) < 0.04

    spin_count = 0
    for name, phase in outcome["phases"].items():
        assert phase["left_bilateral_samples"] == phase["samples"]
        assert not phase["table_samples"]
        assert not phase["collision_pairs"]
        if "_spin_" in name:
            assert phase["right_bilateral_samples"] == phase["samples"] == 280
            spin_count += phase["samples"]
    assert spin_count == 5600
