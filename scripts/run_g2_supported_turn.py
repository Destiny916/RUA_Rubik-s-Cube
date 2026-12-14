"""Twist a passive top layer with the right G2 hand while the left holds the cube."""

from __future__ import annotations

import argparse
from copy import copy
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cube_facelets_vision import RGBDFaceletDecoder
from cube_kinematics import KinematicCube
from scripts.compare_g2_grasp_contact import OPEN_ANGLE_RAD, RIGHT_ARM, SERVO_CLOSE_RAD
from scripts.run_g2_contact_turn import HINGE_NAME, _observe_post_turn, measure_facelets
from scripts.run_g2_handoff import MIN_CONTACT_N, _arm_geoms, _solve_wrist
from scripts.run_g2_layer_support import acquire_support
from scripts.run_mujoco_scenario import _capture_wrist_views


RIGHT_GRASP_SEED_RAD = np.array([
    0.31886172, -1.13702614, 0.04877097, -1.16354329, -0.18023262, -0.80855003, 1.05877245,
])
RIGHT_TRANSIT_RAD = np.array([
    -0.20970821664857645, -0.7306823189264191, 0.8652492280474325, -1.150833802372214,
    -0.013809019759644159, -0.8381796785883006, 0.8842243906757163,
])
TARGET_ANGLE_RAD = -math.pi / 2
# Compensate for the small undertravel observed after right-finger release.
COMMANDED_ARC_RAD = -1.587


def _plan_turn(model, data, right_arm, center, rotation):
    proxy = copy(data)
    wrist = model.body("gripper_r_base_link").id
    axis, closing = rotation[:, 2], -rotation[:, 1]
    tilt = math.radians(25)
    approach = -axis * math.cos(tilt) + np.cross(closing, -axis) * math.sin(tilt)
    orientation = np.column_stack((np.cross(closing, approach), closing, approach))
    pivot = center + 0.023 * axis
    standoff = 0.145
    path = []
    seed = RIGHT_GRASP_SEED_RAD
    for angle in np.linspace(0, COMMANDED_ARC_RAD, 11):
        turn = Rotation.from_rotvec(axis * angle).as_matrix()
        position = pivot - standoff * (turn @ approach)
        seed = _solve_wrist(model, proxy, right_arm, wrist, position, turn @ orientation, seed)
        path.append(seed)
    pregrasp = _solve_wrist(
        model, proxy, right_arm, wrist, pivot - (standoff + 0.045) * approach, orientation, path[0]
    )
    return pregrasp, path


def _aim_right_camera(model, data, arm, target):
    wrist = model.body("gripper_r_base_link").id
    camera = model.camera("wrist_right_rgbd").id
    wrist_rotation = data.xmat[wrist].reshape(3, 3)
    camera_in_wrist = wrist_rotation.T @ data.cam_xmat[camera].reshape(3, 3)
    forward = target - data.cam_xpos[camera]
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    camera_rotation = np.column_stack((right, np.cross(right, forward), -forward))
    return _solve_wrist(
        model, copy(data), arm, wrist, data.xpos[wrist],
        camera_rotation @ camera_in_wrist.T, data.qpos[model.jnt_qposadr[arm]],
    )


def _run_turn(model, data, command, right_arm, pregrasp, path, *, close_angle, observation_target):
    right_qpos = model.jnt_qposadr[right_arm]
    jaw = model.joint("idx71_gripper_r_inner_joint1").qposadr[0]
    wrist = model.body("gripper_l_base_link").id
    cube = model.body("rubiks_cube").id
    hinge = model.joint(HINGE_NAME)
    actuated = model.actuator_trnid[:, 0]
    actuator_qpos = model.jnt_qposadr[actuated]
    actuator_dofs = model.jnt_dofadr[actuated]
    left, right = _arm_geoms(model, "l"), _arm_geoms(model, "r")
    core = model.geom("cube_core_geom").id
    layer = model.geom("layer_contact").id
    support = {model.geom(name).id for name in ("table", "pickup_pedestal")}
    left_tips, right_tips = (
        {model.geom(f"gripper_{side}_{finger}_link4_collision").id for finger in ("inner", "outer")}
        for side in ("l", "r")
    )
    torso = {model.geom(name).id for name in (
        "body_link2_collision", "body_link3_collision", "body_link5_collision", "head_link3_collision"
    )}
    shoulder_mounts = {
        (model.geom(f"arm_{side}_link1_collision").id, model.geom("body_link5_collision").id)
        for side in ("l", "r")
    }
    torso_pairs = [(arm, body) for arm in left | right for body in torso if (arm, body) not in shoulder_mounts]

    home = command[right_qpos].copy()
    phases = [
        ("transit", RIGHT_TRANSIT_RAD, OPEN_ANGLE_RAD, 1.3),
        ("pregrasp", pregrasp, OPEN_ANGLE_RAD, 1.3),
        ("approach", path[0], OPEN_ANGLE_RAD, 0.75),
        ("close", path[0], close_angle, 0.75),
        *((f"turn_{index}", angles, close_angle, 0.28) for index, angles in enumerate(path[1:], 1)),
        ("settle", path[-1], close_angle, 0.3),
        ("release", path[-1], OPEN_ANGLE_RAD, 0.6),
        *((f"retreat_{index}", angles, OPEN_ANGLE_RAD, 0.23) for index, angles in enumerate(path[-2::-1], 1)),
        ("clear", pregrasp, OPEN_ANGLE_RAD, 0.75),
        ("return_transit", RIGHT_TRANSIT_RAD, OPEN_ANGLE_RAD, 1.3),
        ("return", home, OPEN_ANGLE_RAD, 1.3),
        ("return_settle", home, OPEN_ANGLE_RAD, 0.3),
    ]
    reports = []
    wrench = np.zeros(6)
    for label, angles, jaw_target, duration in phases:
        goal = command.copy()
        goal[right_qpos], goal[jaw] = angles, jaw_target
        samples = round(duration / model.opt.timestep)
        forbidden = set()
        left_bilateral = right_bilateral = right_contact = grounded = 0
        max_slip = 0.0
        for step in range(1, samples + 1):
            progress = step / samples
            blend = progress * progress * (3.0 - 2.0 * progress)
            data.ctrl[:] = (command + blend * (goal - command))[actuator_qpos]
            data.qfrc_applied[actuator_dofs] = data.qfrc_bias[actuator_dofs]
            mujoco.mj_forward(model, data)
            tip_load = dict.fromkeys(left_tips | right_tips, 0.0)
            cube_grounded = False
            for index in range(data.ncon):
                pair = set(map(int, data.contact[index].geom))
                cube_part = pair & {core, layer}
                if cube_part and pair & support:
                    cube_grounded = True
                if cube_part:
                    allowed_tips = left_tips if core in cube_part else right_tips
                    if pair & allowed_tips:
                        mujoco.mj_contactForce(model, data, index, wrench)
                        tip_load[next(iter(pair & allowed_tips))] += wrench[0]
                        continue
                if (pair & left and pair & right) or (pair & (left | right) and (cube_part or pair & support)):
                    forbidden.add(tuple(sorted(model.geom(i).name for i in pair)))
            for arm, body in torso_pairs:
                if mujoco.mj_geomDistance(model, data, arm, body, 0.01, None) < -0.0001:
                    forbidden.add((model.geom(arm).name, model.geom(body).name))
            held = all(tip_load[tip] > MIN_CONTACT_N for tip in left_tips)
            left_bilateral += held
            right_bilateral += all(tip_load[tip] > MIN_CONTACT_N for tip in right_tips)
            right_contact += any(tip_load[tip] > MIN_CONTACT_N for tip in right_tips)
            grounded += cube_grounded
            relative = data.xmat[wrist].reshape(3, 3).T @ (data.xpos[cube] - data.xpos[wrist])
            if not reports and step == 1:
                initial_relative = relative
            max_slip = max(max_slip, float(np.linalg.norm(relative - initial_relative)))
            if not held or cube_grounded or forbidden:
                break
            mujoco.mj_step(model, data)
            if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                raise RuntimeError(f"invalid simulation acceleration during {label}")
        mujoco.mj_forward(model, data)
        reports.append({
            "phase": label, "samples": step, "left_bilateral_samples": left_bilateral,
            "right_bilateral_samples": right_bilateral, "right_contact_samples": right_contact,
            "table_or_pedestal_samples": grounded, "forbidden_contacts": sorted(forbidden),
            "angle_rad": float(data.qpos[hinge.qposadr[0]]), "speed_rad_s": float(data.qvel[hinge.dofadr[0]]),
            "max_cube_displacement_in_left_wrist_m": max_slip,
        })
        if not held or grounded or forbidden:
            break
        command = goal
        if label == "return_settle":
            observation_pose = _aim_right_camera(model, data, right_arm, observation_target)
            phases.extend((
                ("aim_camera", observation_pose, OPEN_ANGLE_RAD, 1.0),
                ("observe", observation_pose, OPEN_ANGLE_RAD, 0.3),
            ))
    return reports


def run_trial(scene: Path) -> dict:
    model, data, command, support = acquire_support(scene, for_turn=True)
    if not support["success"]:
        return {"success": False, "support": support}

    with mujoco.Renderer(model, width=640, height=480) as renderer:
        views, _ = _capture_wrist_views(model, data, renderer, None, data.time)
    observed = RGBDFaceletDecoder().decode_multiview(views)
    if observed.cube_center_world is None or observed.cube_rotation_world is None:
        return {"success": False, "support": support, "reason": observed.reason}

    center = np.asarray(observed.cube_center_world)
    rotation = np.asarray(observed.cube_rotation_world)
    before = measure_facelets(model, data)
    expected = KinematicCube.from_facelets(before).apply_move("U").facelets
    arm = [model.joint(name).id for name in RIGHT_ARM]
    pregrasp, path = _plan_turn(model, data, arm, center, rotation)
    open_hand = copy(data)
    closed = _run_turn(
        model, data, command, arm, pregrasp, path, close_angle=SERVO_CLOSE_RAD, observation_target=center,
    )
    control = _run_turn(
        model, open_hand, command, arm, pregrasp, path, close_angle=OPEN_ANGLE_RAD, observation_target=center,
    )
    final = closed[-1]
    vision = _observe_post_turn(model, data, before, "U", cube_center_hint_world=observed.cube_center_world)
    try:
        measured = measure_facelets(model, data)
    except ValueError:
        measured = None
    open_control_passed = control[-1]["phase"] == "observe" and all(
        not row["right_contact_samples"] and abs(row["angle_rad"]) < 0.01
        and not row["forbidden_contacts"] and not row["table_or_pedestal_samples"]
        and row["left_bilateral_samples"] == row["samples"] for row in control
    )
    return {
        "success": (
            final["phase"] == "observe" and final["right_contact_samples"] == 0
            and abs(final["angle_rad"] - TARGET_ANGLE_RAD) < 0.035
            and abs(final["speed_rad_s"]) < 0.04
            and all(row["left_bilateral_samples"] == row["samples"] for row in closed)
            and all(not row["table_or_pedestal_samples"] and not row["forbidden_contacts"] for row in closed)
            and all(row["right_bilateral_samples"] > 0 for row in closed if row["phase"].startswith("turn_"))
            and max(row["max_cube_displacement_in_left_wrist_m"] for row in closed) < 0.005
            and measured == expected and vision["verified"] and open_control_passed
        ),
        "move": "U", "initial_facelets": before, "expected_facelets": expected,
        "measured_facelets": measured, "measured_angle_rad": final["angle_rad"],
        "pre_turn_vision": {
            "center_world_m": observed.cube_center_world,
            "rotation_world": observed.cube_rotation_world,
            "partial_facelets": observed.partial_facelets,
        },
        "post_turn_vision": vision, "support": support,
        "open_gripper_control_passed": open_control_passed, "closed_gripper": closed, "open_gripper": control,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_trial(args.scene)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("supported U", report["success"], report.get("measured_angle_rad"))
    if not report["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
