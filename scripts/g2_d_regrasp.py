"""Continue the verified D-up tabletop setup through a second two-arm handoff."""

from copy import copy
from itertools import product
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cube_facelets_vision import RGBDFaceletDecoder
from scripts.compare_g2_grasp_contact import OPEN_ANGLE_RAD, SERVO_CLOSE_RAD
from scripts.run_g2_handoff import _solve_wrist
from scripts.run_mujoco_scenario import _capture_wrist_views


# The tabletop D workcell needs a lower, tilted grip that leaves the D layer free.
_D_LEFT_WRIST_IN_CUBE_M = np.array([0.0064739568976221115, -0.13879778292895673, -0.07695806406039399])
_D_LEFT_WRIST_IN_CUBE_ROTATION = np.array([
    [-0.0032347966909711946, -0.999395515329334, -0.0346141593857406],
    [0.36538738585076613, -0.03340217683259585, 0.9302560684263156],
    [-0.9308499311658726, -0.009638387959476304, 0.3652745640282542],
])


def _read_pose(model, data, verified_facelets, renderer, *, center_hint=None):
    mujoco.mj_forward(model, data)
    views, _ = _capture_wrist_views(model, data, renderer, None, data.time)
    visual = RGBDFaceletDecoder(max_face_plane_error_m=0.0025).decode_multiview(
        views, cube_center_hint_world=center_hint,
    )
    partial = visual.partial_facelets
    if (
        visual.cube_center_world is None or visual.cube_rotation_world is None
        or partial is None or all(cell == "?" for cell in partial)
        or any(cell not in ("?", expected) for cell, expected in zip(partial, verified_facelets, strict=True))
    ):
        return None
    return {
        "source": "wrist_rgbd", "time_s": float(data.time), "partial_facelets": partial,
        "center_world_m": visual.cube_center_world, "rotation_world": visual.cube_rotation_world,
    }


def _with_arm(command, addresses, target):
    goal = command.copy()
    goal[addresses] = target
    return goal


def _with_right_jaw(controller, command, angle):
    goal = command.copy()
    left_jaw = goal[controller.left_jaw]
    controller.pickup._set_fingers(goal, angle)
    goal[controller.left_jaw] = left_jaw
    return goal


def _plan_right_pickup(controller, data, command, pose, seeds):
    model, pickup = controller.model, controller.pickup
    center = np.asarray(pose["center_world_m"])
    canonical = np.asarray(pose["rotation_world"])
    cube_rotation = controller.cube_layers.body_rotation(canonical)
    if cube_rotation[2, 2] < 0.98:
        raise ValueError("regrasp_visual_pose_is_not_d_up")
    closing = min(
        (cube_rotation[:, 0], -cube_rotation[:, 0], cube_rotation[:, 1], -cube_rotation[:, 1]),
        key=lambda axis: axis[1],
    ).copy()
    closing[2] = 0.0
    closing /= np.linalg.norm(closing)
    down = np.array([0.0, 0.0, -1.0])
    approach = np.cos(0.25) * down + np.sin(0.25) * np.cross(closing, down)
    orientation = np.column_stack((np.cross(closing, approach), closing, approach))
    position = center + [0.0, 0.0, -0.004] - 0.155 * approach

    for seed in seeds:
        proxy = copy(data)
        proxy.qpos[pickup.cube_qpos : pickup.cube_qpos + 7] = [
            *center, *np.roll(Rotation.from_matrix(cube_rotation).as_quat(), 1),
        ]
        proxy.qpos[:] = _with_right_jaw(controller, proxy.qpos, OPEN_ANGLE_RAD)

        def solve(target, start):
            return _solve_wrist(model, proxy, pickup.arm_ids, pickup.base, target, orientation, start)

        try:
            grasp = solve(position, seed)
            pregrasp = solve(position + [0.0, 0.0, 0.06], grasp)
            lift = solve(position + [0.0, 0.0, 0.052], grasp)
            controller._check_right_observation_path(proxy, command, pregrasp, clearance=0.001)
            pregrasp_command = _with_arm(command, pickup.arm_qpos, pregrasp)
            controller._check_right_observation_path(proxy, pregrasp_command, grasp, clearance=0.001)
        except ValueError:
            continue
        yield pregrasp, grasp, lift


def _right_pickup(controller, data, command, move, pose, seeds, phases):
    pickup = controller.pickup
    servo = controller._position_servos()
    grip_settings = ((0.7, -0.29), (1.0, SERVO_CLOSE_RAD)) if sys.platform == "win32" else (
        (1.0, SERVO_CLOSE_RAD), (0.7, -0.29),
    )
    candidate_reason = "regrasp_right_path_unavailable"
    for pregrasp, grasp, lift in _plan_right_pickup(controller, data, command, pose, seeds):
        pregrasp_goal = _with_right_jaw(
            controller, _with_arm(command, pickup.arm_qpos, pregrasp), OPEN_ANGLE_RAD,
        )
        approach_goal = _with_arm(pregrasp_goal, pickup.arm_qpos, grasp)
        for torque, jaw in grip_settings:
            close_goal = _with_right_jaw(controller, approach_goal, jaw)
            lift_goal = _with_arm(close_goal, pickup.arm_qpos, lift)
            actions = (
                ("d_regrasp_pregrasp", 1.6, pregrasp_goal, False, True),
                ("d_regrasp_approach", 1.0, approach_goal, False, True),
                ("d_regrasp_close", 1.0, close_goal, False, True),
                ("d_regrasp_grip", 0.5, close_goal, True, True),
                ("d_regrasp_lift", 1.1, lift_goal, True, True),
                ("d_regrasp_hold", 0.6, lift_goal, True, False),
            )
            proxy = copy(data)
            start = command.copy()
            for label, duration, goal, require_right, table_allowed in actions:
                start, evidence, reason = controller._advance_phase(
                    proxy, start, label, duration, goal, servo, require_right=require_right,
                    allow_table_support=table_allowed, right_torque_limit=torque,
                )
                if reason:
                    candidate_reason = reason
                    break
                if label in ("d_regrasp_pregrasp", "d_regrasp_approach") and evidence["table_samples"] != evidence["samples"]:
                    candidate_reason = f"{label}_table_support_unverified"
                    break
            else:
                lift_height = evidence["final_cube_position_world_m"][2] - pose["center_world_m"][2]
                if lift_height < 0.035:
                    candidate_reason = "regrasp_lift_below_required_height"
                    continue
                for label, duration, goal, require_right, table_allowed in actions:
                    phases[label] = move(
                        label, duration, goal, require_right=require_right,
                        allow_table_support=table_allowed, right_torque_limit=torque,
                    )
                return torque, phases["d_regrasp_hold"]["final_cube_position_world_m"][2] - pose["center_world_m"][2]
    raise ValueError(candidate_reason)


def _left_view(controller, data, command, move, renderer, pose, facelets, torque, seed, phases):
    model = controller.model
    wrist = controller.left_base
    camera = model.camera("wrist_left_rgbd").id
    wrist_rotation = data.xmat[wrist].reshape(3, 3)
    camera_offset = wrist_rotation.T @ (data.cam_xpos[camera] - data.xpos[wrist])
    camera_in_wrist = wrist_rotation.T @ data.cam_xmat[camera].reshape(3, 3)
    current = _read_pose(model, data, facelets, renderer)
    center = np.asarray(current["center_world_m"] if current else pose["center_world_m"])
    if current is None:
        center = center + [0.0, 0.0, 0.052]

    positions = controller.left_qpos
    for yaw, elevation, distance in product((120, 105, 135), (53, 45, 30, 60), (0.20, 0.23, 0.25)):
        y, e = np.deg2rad((yaw, elevation))
        radial = np.array([np.cos(y) * np.cos(e), np.sin(y) * np.cos(e), np.sin(e)])
        look = -radial
        across = np.cross(look, (0.0, 0.0, 1.0))
        across /= np.linalg.norm(across)
        camera_rotation = np.column_stack((across, np.cross(across, look), -look))
        target_rotation = camera_rotation @ camera_in_wrist.T
        target_position = center + distance * radial - target_rotation @ camera_offset
        proxy = copy(data)
        try:
            angles = _solve_wrist(model, proxy, controller.left_arm, wrist, target_position, target_rotation, seed)
        except ValueError:
            continue
        if not controller._left_path_clear(proxy, command[positions], angles):
            continue
        proxy.qpos[positions] = angles
        if _read_pose(model, proxy, facelets, renderer) is None:
            continue
        goal = _with_arm(command, positions, angles)
        for label, duration in (("d_left_view", 1.6), ("d_left_view_hold", 0.4)):
            phases[label] = move(label, duration, goal, require_right=True, right_torque_limit=torque)
        verified = _read_pose(model, data, facelets, renderer)
        if verified:
            return {**verified, "camera_orbit": (yaw, elevation, distance)}
    raise ValueError("regrasp_left_wrist_view_unavailable")


def _plan_left_grasps(controller, data, command, pose, seeds):
    model, pickup = controller.model, controller.pickup
    center = np.asarray(pose["center_world_m"])
    cube_rotation = controller.cube_layers.body_rotation(np.asarray(pose["rotation_world"]))
    closing = -cube_rotation[:, 0]
    heading = np.deg2rad(-30.0)
    forward = np.array([np.cos(heading), np.sin(heading), -0.25])
    approach = forward - closing * np.dot(closing, forward)
    approach /= np.linalg.norm(approach)
    orientation = np.column_stack((np.cross(closing, approach), closing, approach))
    positions = controller.left_qpos
    offsets = ((0.173, 0.018), (0.155, 0.025)) if sys.platform == "win32" else (
        (0.155, 0.025), (0.173, 0.018),
    )
    proxy = copy(data)
    proxy.qpos[pickup.cube_qpos : pickup.cube_qpos + 7] = [
        *center, *np.roll(Rotation.from_matrix(cube_rotation).as_quat(), 1),
    ]
    candidates = [
        (center - drop * cube_rotation[:, 2] - depth * approach, orientation, (depth, drop))
        for depth, drop in offsets
    ]
    if sys.platform != "win32":
        candidates.insert(0, (
            center + cube_rotation @ _D_LEFT_WRIST_IN_CUBE_M,
            cube_rotation @ _D_LEFT_WRIST_IN_CUBE_ROTATION,
            (0.142, 0.025),
        ))
    for target, target_rotation, geometry in candidates:
        for seed in seeds:
            try:
                angles = _solve_wrist(
                    model, proxy, controller.left_arm, controller.left_base, target, target_rotation, seed,
                )
            except ValueError:
                continue
            if controller._left_path_clear(proxy, command[positions], angles):
                yield angles, geometry


def _handoff(controller, data, command, move, pose, torque, seeds, phases):
    model, pickup = controller.model, controller.pickup
    servo = controller._position_servos()
    candidate_reason = "regrasp_left_approach_unavailable"
    for angles, geometry in _plan_left_grasps(controller, data, command, pose, seeds):
        proxy = copy(data)
        start = command.copy()
        actions = []

        def predict(label, duration, goal, *, require_left=False, require_right=False):
            nonlocal start
            start, _, reason = controller._advance_phase(
                proxy, start, label, duration, goal, servo,
                require_left=require_left, require_right=require_right, right_torque_limit=torque,
            )
            if reason:
                raise ValueError(reason)
            actions.append((label, duration, goal, require_left, require_right))

        approach = _with_arm(command, controller.left_qpos, angles)
        grasp = approach.copy()
        grasp[controller.left_jaw] = SERVO_CLOSE_RAD
        opened = grasp.copy()
        opened[pickup.master_qpos] = OPEN_ANGLE_RAD
        try:
            predict("d_left_approach", 0.8, approach, require_right=True)
            predict("d_left_close", 1.0, grasp, require_right=True)
            predict("d_left_overlap", 0.4, grasp, require_left=True, require_right=True)
            mujoco.mj_kinematics(model, proxy)
            position = proxy.xpos[pickup.base].copy()
            rotation = proxy.xmat[pickup.base].reshape(3, 3).copy()
            for distance in (0.065, 0.045):
                try:
                    retreat = _solve_wrist(
                        model, copy(proxy), pickup.arm_ids, pickup.base,
                        position - distance * rotation[:, 2], rotation, grasp[pickup.arm_qpos],
                    )
                except ValueError:
                    continue
                break
            else:
                raise ValueError("regrasp_right_retreat_ik")
            retreat_goal = _with_arm(opened, pickup.arm_qpos, retreat)
            predict("d_left_release", 0.6, opened, require_left=True)
            predict("d_left_retreat", 0.9, retreat_goal, require_left=True)
            predict("d_left_hold", 0.8, retreat_goal, require_left=True)
        except ValueError as error:
            candidate_reason = str(error)
            continue
        for label, duration, goal, left, right in actions:
            phases[label] = move(
                label, duration, goal, require_left=left, require_right=right, right_torque_limit=torque,
            )
        return geometry
    raise ValueError(candidate_reason)


def prepare_d_turn(
    controller, data, command, move, placement, verified_facelets, *,
    right_seeds, left_view_seed, left_grasp_seeds,
):
    """Lift the placed cube, transfer it continuously, and read its held pose."""
    model, pickup = controller.model, controller.pickup
    phases = {}
    left_home = _with_arm(command, controller.left_qpos, pickup.home.qpos[controller.left_qpos])
    if not controller._left_path_clear(copy(data), command[controller.left_qpos], left_home[controller.left_qpos]):
        raise ValueError("regrasp_left_clear_path_blocked")
    phases["d_regrasp_left_clear"] = move("d_regrasp_left_clear", 2.0, left_home, allow_table_support=True)
    right_home = _with_arm(command, pickup.arm_qpos, pickup.home.qpos[pickup.arm_qpos])
    controller._check_right_observation_path(data, command, right_home[pickup.arm_qpos])
    phases["d_regrasp_right_home"] = move("d_regrasp_right_home", 1.5, right_home, allow_table_support=True)

    with mujoco.Renderer(model, width=640, height=480) as renderer:
        pose = _read_pose(model, data, verified_facelets, renderer, center_hint=tuple(placement["center_world_m"]))
        if pose is None:
            raise ValueError("regrasp_tabletop_visual_pose_unavailable")
        current_right = data.qpos[pickup.arm_qpos].copy()
        seeds = (*right_seeds, current_right) if sys.platform == "win32" else (current_right, *right_seeds)
        torque, height = _right_pickup(controller, data, command, move, pose, seeds, phases)
        side_view = _left_view(
            controller, data, command, move, renderer, pose, verified_facelets, torque, left_view_seed, phases,
        )
        left_seeds = (command[controller.left_qpos].copy(), *left_grasp_seeds)
        geometry = _handoff(controller, data, command, move, side_view, torque, left_seeds, phases)
        final = _read_pose(model, data, verified_facelets, renderer)
        if final is None:
            raise ValueError("post_handoff_visual_pose_unavailable")
    if controller.cube_layers.facelets() != verified_facelets:
        raise ValueError("regrasp_changed_facelets")
    return {
        "success": True, "initial_visual": pose, "post_pickup_visual": side_view, "final_visual": final,
        "measured_lift_height_m": height, "right_jaw_torque_limit_nm": torque,
        "left_grasp_standoff_m": geometry[0], "left_grasp_layer_offset_m": geometry[1],
        "phases": phases,
    }
