import math
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from cube_kinematics import KinematicCube, verify_turn_facelets
from scripts.compare_g2_grasp_contact import GraspTrial
from scripts.g2_d_face_turn import run_d2
from scripts.run_g2_contact_turn import measure_facelets
from scripts.run_g2_layered_tabletop import TabletopTurn, build_layered_tabletop
from scripts.switchable_cube_layer import SwitchableCubeLayer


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
