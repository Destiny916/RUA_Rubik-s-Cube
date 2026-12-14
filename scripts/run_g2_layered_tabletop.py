"""Track, pick up, and hand off the same layered cube in one MuJoCo run."""

from __future__ import annotations

import argparse
import math
import sys
from copy import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cube_facelets_vision import RGBDFaceletDecoder
from cube_kinematics import KinematicCube
from rubik_partial import PartialInferenceStatus, infer_from_five_complete_faces
from rubik_solver_adapter import solve_facelets
from rubik_state import FACES, validate_facelets
from scripts.compare_g2_grasp_contact import (
    GraspTrial, OPEN_ANGLE_RAD, SERVO_CLOSE_RAD, SERVO_TORQUE_LIMIT_NM, _target_pose, configure_gripper_dynamics,
)
from scripts.g2_d_regrasp import prepare_d_turn
from scripts.run_g2_contact_turn import HINGE_NAME, _fixture_tree, _observe_post_turn, measure_facelets
from scripts.run_g2_handoff import HandoffTrial, LEFT_APPROACHES, LEFT_GRASP_SEED_RAD, MIN_CONTACT_N, _solve_wrist
from scripts.run_g2_supported_turn import RIGHT_TRANSIT_RAD
from scripts.run_mujoco_scenario import _capture_wrist_views, observe_tabletop
from scripts.switchable_cube_layer import LAYER_LOCK, SwitchableCubeLayer


TABLETOP_APPROACHES = {
    "lower_front": (LEFT_APPROACHES["lower"][0], 0.0, 0.164),
    "lower_shallow": (LEFT_APPROACHES["lower"][0], 0.2, 0.164),
    "higher_wide": (LEFT_APPROACHES["higher"][0], 0.42, 0.174),
    **LEFT_APPROACHES,
}


# This pose exposes the side and top stickers during the seed-41 transfer.
LOWER_LAYER_VIEW_RAD = np.array([
    0.565198990449132, -1.7142520149547718, -0.5035235388115201, -1.1612744982663656,
    1.2975803670335215, 0.9839917146413758, -0.31722024829105067,
])
LOWER_LAYER_SEED_RAD = np.array([
    0.35181184515873143, -1.7244159466286748, -0.2730660919095113, -0.9179824887760419,
    0.684847993096514, 1.008496939830567, 0.05640952855096069,
])

# The moving seed-123 scenario leaves the cube rotated relative to the
# stationary pickup. These are IK seeds and view waypoints for that workcell.
MOTION_LOWER_LAYER_SEED_RAD = np.array([
    -0.1588046364625488, -1.8772002597921165, 0.6446270042022834, -0.988680447970452,
    -1.7157766730137285, 1.0121357855727293, 1.305730072506618,
])
MOTION_VIEW_WAYPOINTS_M = ((0.0, 0.04, 0.0), (-0.03, 0.0, 0.0), (-0.06, 0.04, 0.05))


class LowerLayerHandoff(HandoffTrial):
    """Transfer the cube by its body and verify support with the layer unlocked."""

    def __init__(self, pickup, *, motion=False):
        approaches = {
            "motion_lower_layer": ((-0.03, 0.04, 0.05), np.deg2rad(55.0), 0.167),
        } if motion else {
            "nominal": LEFT_APPROACHES["nominal"],
            "lower_layer": (None, np.deg2rad(-30.0), 0.142),
        }
        super().__init__(pickup, next(iter(approaches)), approaches=approaches)
        self.motion = motion
        if motion:
            self.observation_waypoints = MOTION_VIEW_WAYPOINTS_M
        self.layer = self.model.geom("layer_contact").id
        self.support_hand = "left"
        self.arm_geoms = {"left": self.left_geoms, "right": self.right_geoms}
        torso = {
            self.model.geom(name).id for name in (
                "body_link2_collision", "body_link3_collision", "body_link5_collision", "head_link3_collision"
            )
        }
        mount = self.model.geom("body_link5_collision").id
        shoulder_mounts = {(self.model.geom(f"arm_{side}_link1_collision").id, mount) for side in ("l", "r")}
        self.torso_pairs = tuple(
            (arm, body) for arm in self.left_geoms | self.right_geoms for body in torso
            if (arm, body) not in shoulder_mounts
        )

    def _plan_left_observation(self, proxy, offset):
        if offset is not None:
            return super()._plan_left_observation(proxy, offset)
        if not self._left_path_clear(proxy, proxy.qpos[self.left_qpos], LOWER_LAYER_VIEW_RAD):
            raise ValueError("lower_layer_observation_path_blocked")
        return LOWER_LAYER_VIEW_RAD

    def _plan_left_grasp(self, data, vision, heading, standoff):
        if vision.cube_center_world is None or vision.cube_rotation_world is None:
            raise ValueError("lower_layer_pose_unavailable")
        if heading == 0.0:
            raise ValueError("lower_layer_view_required")
        center = np.asarray(vision.cube_center_world)
        rotation = np.asarray(vision.cube_rotation_world)
        closing = rotation[:, 0]
        if self.motion:
            closing = -closing
            tilt, layer_offset, seed = -0.29, 0.022, MOTION_LOWER_LAYER_SEED_RAD
        else:
            tilt, layer_offset, seed = -0.25, 0.025, LOWER_LAYER_SEED_RAD
        forward = np.array([np.cos(heading), np.sin(heading), tilt])
        approach = forward - closing * np.dot(closing, forward)
        approach /= np.linalg.norm(approach)
        orientation = np.column_stack((np.cross(closing, approach), closing, approach))
        position = center - layer_offset * rotation[:, 2] - standoff * approach
        proxy = copy(data)
        cube_qpos = self.pickup.cube_qpos
        proxy.qpos[cube_qpos : cube_qpos + 7] = [
            *center, *np.roll(Rotation.from_matrix(rotation).as_quat(), 1),
        ]
        grasp = _solve_wrist(
            self.model, proxy, self.left_arm, self.left_base, position, orientation, seed
        )
        if not self._left_path_clear(proxy, data.qpos[self.left_qpos], grasp):
            raise ValueError("lower_layer_grasp_path_blocked")
        self.observed_center = center
        return grasp

    def _contacts(self, data, collisions):
        force, table = super()._contacts(data, collisions)
        support_geoms = self.arm_geoms[self.support_hand]
        for index in range(data.ncon):
            pair = set(map(int, data.contact[index].geom))
            if self.layer in pair and pair & support_geoms:
                collisions.add(f"{self.support_hand}_arm_touches_rotating_layer")
        for arm, body in self.torso_pairs:
            if mujoco.mj_geomDistance(self.model, data, arm, body, 0.01, None) < -0.0001:
                collisions.add("/".join((self.model.geom(arm).name, self.model.geom(body).name)))
        return force, table

    def run(self, data, command, *, on_left_hold=None):
        # Model the left pads' resistance to twisting, as in the isolated turn trial.
        for tip, index in self.tip_index.items():
            if index < 2:
                self.model.geom_condim[tip] = 4
                self.model.geom_friction[tip, 1] = 0.015
        continuation = self._unlock_layer if on_left_hold is None else on_left_hold
        return super().run(data, command, on_left_hold=continuation)

    def _plan_right_observation(self, data, command, center, angles, distance):
        model = self.model
        pickup = self.pickup
        wrist = pickup.base
        camera = model.camera("wrist_right_rgbd").id
        mujoco.mj_forward(model, data)
        current_rotation = data.xmat[wrist].reshape(3, 3)
        camera_offset = current_rotation.T @ (data.cam_xpos[camera] - data.xpos[wrist])
        camera_in_wrist = current_rotation.T @ data.cam_xmat[camera].reshape(3, 3)
        yaw, elevation = np.deg2rad(angles)
        from_cube = np.array([np.cos(yaw) * np.cos(elevation), np.sin(yaw) * np.cos(elevation), np.sin(elevation)])
        look = -from_cube
        across = np.cross(look, (0.0, 0.0, 1.0))
        across /= np.linalg.norm(across)
        camera_rotation = np.column_stack((across, np.cross(across, look), -look))
        wrist_rotation = camera_rotation @ camera_in_wrist.T
        wrist_position = np.asarray(center) + distance * from_cube - wrist_rotation @ camera_offset

        proxy = copy(data)
        pose = _solve_wrist(
            model, proxy, pickup.arm_ids, wrist, wrist_position, wrist_rotation,
            data.qpos[pickup.arm_qpos],
        )
        self._check_right_observation_path(data, command, pose)
        return pose

    def _check_right_observation_path(self, data, command, pose, *, clearance=0.002):
        model, pickup = self.model, self.pickup
        proxy = copy(data)
        obstacles = pickup.cube_contact_geoms | self.left_geoms | {pickup.table_geom}
        # Apply the approach margin to the moving arm. The support arm's
        # fixed torso clearance is checked at runtime by _contacts.
        right_torso = tuple(pair for pair in self.torso_pairs if pair[0] in self.right_geoms)
        pairs = right_torso + tuple((arm, obstacle) for arm in self.right_geoms for obstacle in obstacles)
        for angles in np.linspace(command[pickup.arm_qpos], pose, 22):
            proxy.qpos[pickup.arm_qpos] = angles
            mujoco.mj_kinematics(model, proxy)
            if any(mujoco.mj_geomDistance(model, proxy, a, b, 0.06, None) < clearance for a, b in pairs):
                raise ValueError("right_observation_path_blocked")

    def _read_unlocked_cube(self, data, command, advance) -> dict:
        model, pickup = self.model, self.pickup
        # Look down at the supported cube from the robot's right.
        if self.motion:
            angles, distance = (-105.0, 40.0), 0.24
        else:
            angles, distance = (-120.0, 60.0), 0.25
        pose = self._plan_right_observation(data, command, self.observed_center, angles, distance)
        goal = command.copy()
        goal[pickup.arm_qpos] = pose
        travel, settle = (1.6, 0.4) if self.motion else (1.4, 0.3)
        for phase, duration in (("right_observation", travel), ("right_observation_hold", settle)):
            evidence = advance(phase, duration, goal)
            if evidence["left_only_samples"] != evidence["samples"]:
                raise ValueError("left_support_lost_during_observation")
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, width=640, height=480) as renderer:
            views, _ = _capture_wrist_views(model, data, renderer, None, data.time)
        observation = RGBDFaceletDecoder().decode_multiview(views)
        if observation.cube_rotation_world is None or observation.partial_facelets is None:
            raise ValueError(observation.reason or "unlocked_cube_pose_unavailable")
        return {
            "time_s": float(data.time), "center_world_m": observation.cube_center_world,
            "rotation_world": observation.cube_rotation_world, "partial_facelets": observation.partial_facelets,
            "visible_faces": [face.face_id for face in observation.visible_faces],
        }

    def _unlock_layer(self, data, command, advance):
        model = self.model
        hinge = model.joint(HINGE_NAME)
        angle_address = hinge.qposadr[0]
        lock = model.equality(LAYER_LOCK).id
        angle_before = float(data.qpos[angle_address])
        data.eq_active[lock] = False
        evidence = advance("unlocked_left_hold", 1.0, command)
        if evidence["left_only_samples"] != evidence["samples"]:
            raise ValueError("unlocked_layer_lost_left_support")
        angle_after = float(data.qpos[angle_address])
        if abs(angle_after - angle_before) >= 0.02:
            raise ValueError("unlocked_layer_drift")
        return {
            "layer_unlocked": not bool(data.eq_active[lock]),
            "layer_angle_before_unlock_rad": angle_before,
            "layer_angle_after_hold_rad": angle_after,
            "unlocked_wrist_observation": self._read_unlocked_cube(data, command, advance),
        }

    def _check_carry_path(self, data, command, target, observation, *, allow_cube_table=False):
        model, pickup = self.model, self.pickup
        proxy = copy(data)
        left_rotation = data.xmat[self.left_base].reshape(3, 3)
        cube_center = np.asarray(observation["center_world_m"])
        cube_rotation = np.asarray(observation["rotation_world"])
        cube_offset = left_rotation.T @ (cube_center - data.xpos[self.left_base])
        relative_rotation = left_rotation.T @ cube_rotation
        obstacle_pairs = [
            (geom, obstacle) for geom in self.left_geoms | pickup.cube_contact_geoms
            for obstacle in self.right_geoms | {pickup.table_geom}
            if not (allow_cube_table and geom in pickup.cube_contact_geoms and obstacle == pickup.table_geom)
        ]
        obstacle_pairs.extend((geom, self.layer) for geom in self.left_geoms)
        cube_address = pickup.cube_qpos
        for angles in np.linspace(command[self.left_qpos], target[self.left_qpos], 35):
            proxy.qpos[self.left_qpos] = angles
            mujoco.mj_kinematics(model, proxy)
            rotation = proxy.xmat[self.left_base].reshape(3, 3)
            proxy.qpos[cube_address : cube_address + 7] = [
                *(proxy.xpos[self.left_base] + rotation @ cube_offset),
                *np.roll(Rotation.from_matrix(rotation @ relative_rotation).as_quat(), 1),
            ]
            mujoco.mj_kinematics(model, proxy)
            if any(mujoco.mj_geomDistance(model, proxy, a, b, 0.03, None) < 0.001 for a, b in obstacle_pairs):
                raise ValueError("carry_path_blocked")
            if any(mujoco.mj_geomDistance(model, proxy, a, b, 0.03, None) < -0.0001 for a, b in self.torso_pairs):
                raise ValueError("carry_path_intersects_torso")

class HeldCubeInspection(LowerLayerHandoff):
    """Expose additional stickers and verify the return to the original pose."""

    def __init__(self, pickup, *, motion, tabletop_facelets=None, motion_facelets=None):
        super().__init__(pickup, motion=motion)
        self.tabletop_facelets = tabletop_facelets
        self.motion_facelets = motion_facelets

    def _read_unlocked_cube(self, data, start, advance, *, defer_extra_view=False):
        command = start.copy()

        def move(label, duration, goal):
            evidence = advance(label, duration, goal, require_left=True)
            command[:] = goal
            return evidence

        initial_view = super()._read_unlocked_cube(data, start, move)
        roll, shift = (-65.0, (-0.02, -0.02, 0.04)) if self.motion else (-25.0, (0.0, -0.02, 0.04))
        first, restored, displacement, angle = self._inspect_view(
            data, command, move, initial_view, initial_view, roll, shift,
            phase="inspection", travel=2.0, sample_early=not self.motion,
        )
        combined = self._merge_view(initial_view["partial_facelets"], first)
        if self.tabletop_facelets is not None:
            combined = self._merge_view(combined, self.tabletop_facelets)
        if self.motion_facelets is not None:
            combined = self._merge_view(combined, self.motion_facelets)
        additional = None
        if not defer_extra_view and not self.motion:
            second, restored, displacement, angle = self._inspect_view(
                data, command, move, restored, initial_view, -75.0, (0.0, 0.03, 0.03),
                phase="inspection_bottom", travel=3.0, right_camera_angles=(-120.0, 32.0),
            )
            combined = self._merge_view(combined, second)
        elif not defer_extra_view and self.motion_facelets is not None and len(self._complete_faces(combined)) < 5:
            additional, displacement, angle = self._inspect_motion_additional_view(
                data, command, move, initial_view, combined,
            )
            combined = additional["combined_facelets"]
            restored = additional["restored_pose"]
        complete_faces = [face for index, face in enumerate(FACES) if "?" not in combined[index * 9 : index * 9 + 9]]
        cube_state = None
        inference_status = "need_more_faces"
        if len(complete_faces) == 6:
            if validate_facelets(combined):
                cube_state = combined
                inference_status = "complete_state_observed"
            else:
                inference_status = "invalid_cube_state"
        elif len(complete_faces) == 5:
            inference = infer_from_five_complete_faces(combined)
            inference_status = f"five_face_{inference.status.value}"
            if inference.status is PartialInferenceStatus.UNIQUE:
                cube_state = inference.facelets
        solution = solve_facelets(cube_state) if cube_state is not None else None
        return {
            **initial_view,
            "restored_pose": restored,
            "inspection": {
                "tabletop_facelets": self.tabletop_facelets,
                "complete_faces": complete_faces,
                "facelet_status": inference_status,
                "resolved_facelets": cube_state,
                "solver_moves": solution.moves if solution else None,
                "partial_facelets": combined,
                "known_facelets": 54 - combined.count("?"),
                "restored_center_error_m": displacement,
                "restored_rotation_error_rad": angle,
                **({"additional_motion_view": additional["report"]} if additional is not None else {}),
            },
        }

    @staticmethod
    def _complete_faces(facelets):
        return [face for index, face in enumerate(FACES) if "?" not in facelets[index * 9 : index * 9 + 9]]

    def _inspect_motion_additional_view(self, data, command, move, initial_view, combined):
        model, pickup = self.model, self.pickup
        for geom, index in self.tip_index.items():
            if index < 2:
                model.geom_friction[geom, :2] = (2.0, 0.12)
        pose_decoder = RGBDFaceletDecoder()
        sticker_decoder = RGBDFaceletDecoder(max_face_plane_error_m=0.0025)
        with mujoco.Renderer(model, width=640, height=480) as renderer:
            def read(target):
                mujoco.mj_forward(model, target)
                views, _ = _capture_wrist_views(model, target, renderer, None, data.time)
                return pose_decoder.decode_multiview(views)

            observation = read(data)
            carry = self._carry_observation(observation)
            center = np.asarray(carry["center_world_m"])
            rotation = np.asarray(carry["rotation_world"])
            original = command.copy()
            wrist_position = data.xpos[self.left_base].copy()
            wrist_rotation = data.xmat[self.left_base].reshape(3, 3).copy()

            left_target = original.copy()
            shift = np.array((-0.07, -0.04, 0.12))
            left_target[self.left_qpos] = self._retarget_wrist(
                data, center, center + shift, Rotation.from_euler("x", -70.0, degrees=True).as_matrix(),
            )
            self._check_carry_path(data, command, left_target, carry)

            proxy = copy(data)
            proxy.qpos[self.left_qpos] = left_target[self.left_qpos]
            mujoco.mj_kinematics(model, proxy)
            current_wrist_rotation = proxy.xmat[self.left_base].reshape(3, 3)
            wrist_delta = current_wrist_rotation @ wrist_rotation.T
            predicted_center = proxy.xpos[self.left_base] + wrist_delta @ (center - wrist_position)
            predicted_rotation = wrist_delta @ rotation
            proxy.qpos[pickup.cube_qpos : pickup.cube_qpos + 7] = [
                *predicted_center, *np.roll(Rotation.from_matrix(predicted_rotation).as_quat(), 1),
            ]

            camera = model.camera("wrist_right_rgbd").id
            right_wrist_rotation = data.xmat[pickup.base].reshape(3, 3).copy()
            camera_rotation_in_wrist = right_wrist_rotation.T @ data.cam_xmat[camera].reshape(3, 3)
            camera_position_in_wrist = right_wrist_rotation.T @ (data.cam_xpos[camera] - data.xpos[pickup.base])
            yaw, elevation = np.deg2rad((-120.0, 5.0))
            direction = np.array((np.cos(yaw) * np.cos(elevation), np.sin(yaw) * np.cos(elevation), np.sin(elevation)))
            across = np.cross(-direction, (0.0, 0.0, 1.0))
            across /= np.linalg.norm(across)
            camera_orientation = np.column_stack((across, np.cross(across, -direction), direction))
            right_orientation = camera_orientation @ camera_rotation_in_wrist.T
            right_position = predicted_center + 0.25 * direction - right_orientation @ camera_position_in_wrist
            right_target = _solve_wrist(
                model, proxy, pickup.arm_ids, pickup.base, right_position, right_orientation,
                data.qpos[pickup.arm_qpos],
            )

            right_pairs = tuple(pair for pair in self.torso_pairs if pair[0] in self.right_geoms)
            obstacles = self.left_geoms | pickup.cube_contact_geoms | {pickup.table_geom}
            right_pairs += tuple((arm, obstacle) for arm in self.right_geoms for obstacle in obstacles)
            for joints in np.linspace(original[pickup.arm_qpos], right_target, 22):
                proxy.qpos[pickup.arm_qpos] = joints
                mujoco.mj_kinematics(model, proxy)
                if any(
                    mujoco.mj_geomDistance(model, proxy, first, second, 0.04, None) < 0.002
                    for first, second in right_pairs
                ):
                    raise ValueError("additional_motion_view_right_path_blocked")

            move("additional_view_left", 4.0, left_target)
            move("additional_view_left_hold", 0.6, left_target)
            right_goal = left_target.copy()
            right_goal[pickup.arm_qpos] = right_target
            move("additional_view_right", 1.4, right_goal)
            move("additional_view_right_hold", 0.5, right_goal)
            mujoco.mj_forward(model, data)
            views, _ = _capture_wrist_views(model, data, renderer, None, data.time)
            fresh = sticker_decoder.decode_multiview(views)
            fresh_time = float(data.time)
            move("additional_view_right_return", 1.4, left_target)

            restored_read = read(data)
            if restored_read.cube_center_world is None:
                restored_read = fresh
            return_target = original.copy()
            wrist_bias = np.array((-0.005, 0.0, 0.0042))
            correction = Rotation.from_euler("xyz", (0.0, -0.3, 0.0), degrees=True).as_matrix()
            proxy.qpos[self.left_qpos] = original[self.left_qpos]
            mujoco.mj_kinematics(model, proxy)
            nominal_wrist_position = proxy.xpos[self.left_base].copy()
            nominal_wrist_rotation = proxy.xmat[self.left_base].reshape(3, 3).copy()
            return_target[self.left_qpos] = _solve_wrist(
                model, copy(data), self.left_arm, self.left_base,
                nominal_wrist_position + wrist_bias, correction @ nominal_wrist_rotation,
                original[self.left_qpos],
            )
            self._check_carry_path(data, command, return_target, self._carry_observation(restored_read))
            move("additional_view_left_return", 5.0, return_target)
            hold = move("additional_view_restore_hold", 0.6, return_target)
            mujoco.mj_forward(model, data)
            final_views, _ = _capture_wrist_views(model, data, renderer, None, data.time)
            final = pose_decoder.decode_multiview(
                final_views, cube_center_hint_world=initial_view["center_world_m"],
            )
            final_view_label = "left_wrist_rgbd"
            if final.cube_center_world is None or final.cube_rotation_world is None:
                right_view = self._plan_right_observation(
                    data, command, initial_view["center_world_m"], (-120.0, 40.0), 0.20,
                )
                observe_goal = command.copy()
                observe_goal[pickup.arm_qpos] = right_view
                move("additional_view_final_right_camera", 1.4, observe_goal)
                move("additional_view_final_right_camera_hold", 0.5, observe_goal)
                mujoco.mj_forward(model, data)
                final_views, _ = _capture_wrist_views(model, data, renderer, None, data.time)
                final = pose_decoder.decode_multiview(
                    final_views, cube_center_hint_world=initial_view["center_world_m"],
                )
                if final.cube_center_world is None or final.cube_rotation_world is None:
                    raise ValueError(final.reason or "final_rgbd_pose_unavailable")
                final_view_label = "right_wrist_rgbd"

        final_carry = self._carry_observation(final)
        reference_center = np.asarray(initial_view["center_world_m"])
        reference_rotation = np.asarray(initial_view["rotation_world"])
        displacement = float(np.linalg.norm(np.asarray(final_carry["center_world_m"]) - reference_center))
        delta = reference_rotation @ np.asarray(final_carry["rotation_world"]).T
        angle = float(Rotation.from_matrix(delta).magnitude())
        if hold["left_only_samples"] != hold["samples"] or displacement > 0.004 or angle > math.radians(5.0):
            raise ValueError("additional_motion_view_restore_unverified")
        if fresh.partial_facelets is None:
            raise ValueError(fresh.reason or "additional_motion_view_unavailable")
        partial = fresh.partial_facelets
        if final_view_label == "right_wrist_rgbd" and final.partial_facelets is not None:
            partial = self._merge_view(partial, final.partial_facelets)
        combined = self._merge_view(combined, partial)
        return {
            "combined_facelets": combined,
            "partial_facelets": partial,
            "restored_pose": final_carry,
            "report": {
                "partial_facelets": fresh.partial_facelets,
                "capture_time_s": fresh_time,
                "known_facelets": 54 - combined.count("?"),
                "restored_center_error_m": displacement,
                "restored_rotation_error_rad": angle,
                "left_only_samples": hold["left_only_samples"],
                "samples": hold["samples"],
                "return_pose_observation": final_view_label,
            },
        }, displacement, angle

    def _inspect_view(
        self, data, command, move, initial_view, reference, roll, shift, *,
        phase, travel, right_camera_angles=None, sample_early=False,
    ):
        model, pickup = self.model, self.pickup
        original = command.copy()
        center = np.asarray(initial_view["center_world_m"])
        rotation = np.asarray(initial_view["rotation_world"])
        reference_center = np.asarray(reference["center_world_m"])
        reference_rotation = np.asarray(reference["rotation_world"])
        rotation_delta = Rotation.from_euler("x", roll, degrees=True).as_matrix()
        wrist_before = data.xpos[self.left_base].copy()
        wrist_rotation_before = data.xmat[self.left_base].reshape(3, 3).copy()
        tilted = command.copy()
        view_center = center + shift
        tilted[self.left_qpos] = self._retarget_wrist(data, center, view_center, rotation_delta)
        self._check_carry_path(data, command, tilted, initial_view)
        camera_goal = None
        if right_camera_angles is not None:
            # Plan from the observed grasp transform before the cube is turned
            # away from the cameras.
            proxy = copy(data)
            proxy.qpos[self.left_qpos] = tilted[self.left_qpos]
            mujoco.mj_kinematics(model, proxy)
            wrist_delta = proxy.xmat[self.left_base].reshape(3, 3) @ wrist_rotation_before.T
            view_center = proxy.xpos[self.left_base] + wrist_delta @ (center - wrist_before)
            cube = pickup.cube_qpos
            proxy.qpos[cube : cube + 7] = [
                *view_center, *np.roll(Rotation.from_matrix(wrist_delta @ rotation).as_quat(), 1),
            ]
            camera_goal = tilted.copy()
            camera_goal[pickup.arm_qpos] = self._plan_right_observation(
                proxy, tilted, view_center, right_camera_angles, 0.25,
            )
        move(f"{phase}_reorient", travel, tilted)
        # Capture a second frame at the same commanded pose while contact
        # settles. Its pixels may expose a sticker that the final frame loses.
        early_facelets = None
        sticker_decoder = RGBDFaceletDecoder(max_face_plane_error_m=0.0025)
        if sample_early:
            move(f"{phase}_early_hold", 0.05, tilted)
            with mujoco.Renderer(model, width=640, height=480) as renderer:
                mujoco.mj_forward(model, data)
                frames, _ = _capture_wrist_views(model, data, renderer, None, data.time)
                early_facelets = sticker_decoder.decode_multiview(frames).partial_facelets
        move(f"{phase}_reorient_hold", 0.55 if sample_early else 0.6, tilted)

        decoder = RGBDFaceletDecoder()
        with mujoco.Renderer(model, width=640, height=480) as renderer:
            def capture(camera_decoder=decoder):
                mujoco.mj_forward(model, data)
                frames, _ = _capture_wrist_views(model, data, renderer, None, data.time)
                return camera_decoder.decode_multiview(frames)

            if camera_goal is not None:
                self._check_right_observation_path(data, command, camera_goal[pickup.arm_qpos])
                move(f"{phase}_right_view", 1.4, camera_goal)
                move(f"{phase}_right_view_hold", 0.5, camera_goal)
            extra = capture(sticker_decoder)
            if camera_goal is not None:
                self._check_right_observation_path(data, command, tilted[pickup.arm_qpos])
                move(f"{phase}_right_restore", 1.4, tilted)
            return_read = capture()
            if return_read.cube_center_world is None:
                return_read = extra
            if return_read.cube_center_world is not None:
                return_view = self._carry_observation(return_read)
            else:
                # Propagate the last observed grasp transform to check return clearance.
                wrist_delta = data.xmat[self.left_base].reshape(3, 3) @ wrist_rotation_before.T
                return_view = {
                    "center_world_m": data.xpos[self.left_base] + wrist_delta @ (center - wrist_before),
                    "rotation_world": wrist_delta @ rotation,
                }
            self._check_carry_path(data, command, original, return_view)
            move(f"{phase}_restore", travel, original)
            move(f"{phase}_restore_hold", 0.6, original)

            for correction in range(3):
                restored = capture()
                carry_view = self._carry_observation(restored)
                observed_center = np.asarray(carry_view["center_world_m"])
                observed_rotation = np.asarray(carry_view["rotation_world"])
                displacement = float(np.linalg.norm(observed_center - reference_center))
                delta = reference_rotation @ observed_rotation.T
                angle = float(Rotation.from_matrix(delta).magnitude())
                if displacement <= 0.004 and angle <= math.radians(5.0):
                    break
                if correction == 2:
                    raise ValueError("inspection_restore_tolerance_exceeded")
                goal = command.copy()
                goal[self.left_qpos] = self._retarget_wrist(data, observed_center, reference_center, delta)
                self._check_carry_path(data, command, goal, carry_view)
                move(f"{phase}_correction_{correction + 1}", 1.2, goal)
                move(f"{phase}_correction_hold_{correction + 1}", 0.6, goal)

        if extra.partial_facelets is None:
            raise ValueError(extra.reason or "inspection_extra_view_unavailable")
        partial = extra.partial_facelets
        if early_facelets is not None:
            partial = self._merge_view(partial, early_facelets)
        return partial, carry_view, displacement, angle

    @staticmethod
    def _merge_view(first, extra):
        pairs = tuple(zip(first, extra, strict=True))
        if any(a != b and "?" not in (a, b) for a, b in pairs):
            raise ValueError("inspection_facelet_conflict")
        combined = "".join(a if a != "?" else b for a, b in pairs)
        return combined

    def _retarget_wrist(self, data, observed_center, desired_center, rotation_delta):
        wrist = data.xpos[self.left_base]
        orientation = data.xmat[self.left_base].reshape(3, 3)
        return _solve_wrist(
            self.model, copy(data), self.left_arm, self.left_base,
            desired_center + rotation_delta @ (wrist - observed_center), rotation_delta @ orientation,
            data.qpos[self.left_qpos],
        )

    @staticmethod
    def _carry_observation(result):
        if result.cube_center_world is None or result.cube_rotation_world is None:
            raise ValueError(result.reason or "inspection_carry_pose_unavailable")
        return {"center_world_m": result.cube_center_world, "rotation_world": result.cube_rotation_world}

# Workcell pose and IK seeds verified on Windows and WSL for the seed-41 trial.
TURN_CENTER_M = (0.7, -0.08, 0.842)
TURN_LEFT_HOLD_RAD = np.array([
    0.6977154831236788, -1.8768878651510377, -0.5588170938694198, -0.9084962846143751,
    1.0724386295442887, 1.0081867614422149, 0.4874569040457943,
])
# Left wrist target after returning from the seed-41 held inspection.
INSPECTED_TURN_LEFT_HOLD_RAD = np.array([
    0.6894027093924494, -1.8729048056571889, -0.5538152488400903, -0.8938909135081461,
    1.0562244843322035, 0.9957486428933632, 0.6553312856350807,
])
TURN_RIGHT_SEED_RAD = np.array([
    0.4924020964554695, -1.3899890278610378, -0.2537278425895926, -0.8122560905246461,
    0.2414469015221123, -0.9664792159148534, 1.257519685904403,
])
TURN_PREGRASP_SEED_RAD = np.array([
    0.571854350381637, -1.3854869486483516, -0.27455189557166726, -0.7768644089932019,
    0.3958815950930754, -1.0087484329261365, 1.3736332546164476,
])


MOTION_TURN_CENTER_M = (0.73, -0.06, 0.85)
MOTION_TURN_RIGHT_SEED_RAD = np.array([
    0.4442215053867957, -1.434655002156088, -0.17487977819162762, -0.6184419644549763,
    0.35723539603495197, -0.9142793002591697, 1.2795485122931958,
])
MOTION_TURN_PREGRASP_SEED_RAD = np.array([
    0.5463977647588669, -1.4282054752318991, -0.3156857611123352, -0.5793789812318436,
    0.5739479423194974, -0.9741249573335514, 1.349938328695657,
])


# The EGL and Windows reference runs reach slightly different held poses.
# Seed the matching redundant wrist branch for those reference environments.
MOTION_TURN_WSL_RIGHT_SEED_RAD = np.array([
    0.4162085055167485, -1.432972235076594, -0.07344355205400623, -0.6142597156194286,
    0.3069827737684304, -0.9068908122749183, 1.3363194822715723,
])
MOTION_TURN_WSL_PREGRASP_SEED_RAD = np.array([
    0.5340488829011258, -1.4232661686357597, -0.2643812105204849, -0.5819088762736849,
    0.5439716892479283, -0.9644708133932152, 1.3726100340920837,
])


class TabletopTurn(LowerLayerHandoff):
    """Follow the visual handoff with contact-driven U quarter turns."""

    def __init__(self, pickup, *, motion=False, place=False, initial_facelets=None, half_turn=False):
        super().__init__(pickup, motion=motion)
        self.place = place
        self.initial_facelets = initial_facelets
        self.half_turn = half_turn
        self.right_tips = {geom for geom, index in self.tip_index.items() if index >= 2}
        self.left_tips = self.tip_index.keys() - self.right_tips
        self.turn_in_progress = False

    def _contacts(self, data, collisions):
        force, table = super()._contacts(data, collisions)
        if self.turn_in_progress:
            turn_hand = "right" if self.support_hand == "left" else "left"
            turn_geoms = self.arm_geoms[turn_hand]
            turn_tips = self.right_tips if turn_hand == "right" else self.left_tips
            for index in range(data.ncon):
                pair = set(map(int, data.contact[index].geom))
                if pair & turn_geoms and (
                    self.pickup.cube_geom in pair
                    or (self.layer in pair and not pair & turn_tips)
                ):
                    collisions.add("/".join(sorted(self.model.geom(geom).name for geom in pair)))
        return force, table

    def _read_unlocked_cube(self, data, start, advance):
        command = start.copy()

        def move(label, duration, goal, **kwargs):
            report = advance(label, duration, goal, **kwargs)
            command[:] = goal
            return report

        observation = super()._read_unlocked_cube(data, start, move)
        model = self.model
        pickup = self.pickup
        before = self.initial_facelets
        if before is None:
            before = measure_facelets(model, data)
        target = command.copy()
        workcell_center = MOTION_TURN_CENTER_M if self.motion else TURN_CENTER_M
        target[self.left_qpos] = self._plan_turn_support(data, observation) if self.motion else TURN_LEFT_HOLD_RAD
        self._check_carry_path(data, command, target, observation)
        move("align_for_turn", 2.0, target, require_left=True)
        move("aligned_hold", 0.6, target, require_left=True)
        source = "supplied" if self.initial_facelets is not None else "simulation_geometry"
        first = self._execute_quarter_turn(
            data, command, move, before, center_hint=workcell_center, state_source=source,
        )
        if self.half_turn:
            result = {"move": "U2", "success": False, "quarters": [first]}
            if first["success"]:
                try:
                    second = self._execute_quarter_turn(
                        data, command, move, first["expected_facelets"],
                        center_hint=first["pre_turn_center_world_m"],
                        state_source="verified_previous_turn", second_quarter=True,
                    )
                except ValueError as error:
                    result["reason"] = str(error)
                else:
                    result["quarters"].append(second)
                    result["angle_rad"] = first["angle_rad"] + second["angle_rad"]
                    result["success"] = second["success"]
        else:
            result = first
        if self.place and result["success"]:
            center_hint = None if self.motion or self.half_turn else first["pre_turn_center_world_m"]
            try:
                result["placement"] = self._place_cube(data, command, move, center_hint)
            except ValueError as error:
                result["placement"] = {"success": False, "reason": str(error)}
        return {**observation, "turn": result}

    def _execute_quarter_turn(self, data, command, move, before, *, center_hint, state_source, second_quarter=False):
        model, pickup = self.model, self.pickup
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, width=640, height=480) as renderer:
            frames, _ = _capture_wrist_views(model, data, renderer, None, data.time)
        visual_pose = RGBDFaceletDecoder().decode_multiview(frames, cube_center_hint_world=center_hint)
        if visual_pose.cube_center_world is None or visual_pose.cube_rotation_world is None:
            raise ValueError(visual_pose.reason or "pre_turn_pose_unavailable")
        if state_source != "simulation_geometry":
            _check_supplied_facelets(before, visual_pose.partial_facelets)
        center = np.asarray(visual_pose.cube_center_world)
        rotation = np.asarray(visual_pose.cube_rotation_world)
        from_inspection = state_source == "wrist_rgbd"
        angled_approach = second_quarter or from_inspection
        pregrasp, path = self._plan_turn(
            data, center, rotation, angled_approach=angled_approach, jaw_offset_m=0.0015 if from_inspection else 0.0,
        )
        view = command[pickup.arm_qpos].copy()
        spin_time = 0.42 if self.motion else 0.28
        use_transit = self.motion or angled_approach
        steps = [
            *((("turn_transit", 1.4, RIGHT_TRANSIT_RAD, OPEN_ANGLE_RAD),) if use_transit else ()),
            ("turn_pregrasp", 1.4, pregrasp, OPEN_ANGLE_RAD),
            ("turn_approach", 0.85, path[0], OPEN_ANGLE_RAD),
            ("turn_close", 0.9, path[0], SERVO_CLOSE_RAD),
            *((f"turn_spin_{index}", spin_time, angles, SERVO_CLOSE_RAD) for index, angles in enumerate(path[1:], 1)),
            ("turn_settle", 0.3, path[-1], SERVO_CLOSE_RAD),
            ("turn_release", 0.6, path[-1], OPEN_ANGLE_RAD),
            *((f"turn_retreat_{index}", 0.28, angles, OPEN_ANGLE_RAD)
              for index, angles in enumerate(path[-2::-1], 1)),
            ("turn_clear", 0.85, pregrasp, OPEN_ANGLE_RAD),
            *((("turn_return_transit", 1.4, RIGHT_TRANSIT_RAD, OPEN_ANGLE_RAD),) if use_transit else ()),
            ("turn_return_view", 1.4, view, OPEN_ANGLE_RAD),
            ("turn_observe", 0.4, view, OPEN_ANGLE_RAD),
        ]
        hinge = model.joint(HINGE_NAME)
        angle_before = float(data.qpos[hinge.qposadr[0]])
        turn_torque = 0.7 if self.motion else SERVO_TORQUE_LIMIT_NM
        if angled_approach:
            turn_torque = 0.5
        if use_transit:
            # Simulation pad coefficient calibrated for the supporting grip.
            for tip in self.tip_index.keys() - self.right_tips:
                model.geom_friction[tip, 0] = 1.8 if angled_approach else 1.3
        self.turn_in_progress = True
        try:
            for label, duration, angles, jaw in steps:
                target = command.copy()
                target[pickup.arm_qpos], target[pickup.master_qpos] = angles, jaw
                phase = f"second_{label}" if second_quarter else label
                evidence = move(phase, duration, target, require_left=True, right_torque_limit=turn_torque)
                if label.startswith("turn_spin_") and evidence["right_bilateral_samples"] == 0:
                    raise ValueError("right_bilateral_turn_contact_missing")
        finally:
            self.turn_in_progress = False
        mujoco.mj_forward(model, data)
        measured = float(data.qpos[hinge.qposadr[0]]) - angle_before
        finger_loads, _ = self._contacts(data, set())
        # The cube can shift within the supporting fingers during contact.
        post_center_hint = None if use_transit else visual_pose.cube_center_world
        decoder = RGBDFaceletDecoder(max_face_plane_error_m=0.0025) if angled_approach else None
        vision = _observe_post_turn(model, data, before, "U", cube_center_hint_world=post_center_hint, decoder=decoder)
        expected = KinematicCube.from_facelets(before).apply_move("U").facelets
        try:
            geometry_matches = measure_facelets(model, data) == expected
        except ValueError:
            geometry_matches = False
        return {
            "move": "U", "angle_rad": measured, "pre_turn_center_world_m": visual_pose.cube_center_world,
            "pre_turn_observed_facelets": visual_pose.partial_facelets,
            "pre_turn_state_source": state_source,
            "expected_facelets": expected, "post_turn_vision": vision,
            "success": (
                abs(measured + math.pi / 2) < 0.035 and abs(float(data.qvel[hinge.dofadr[0]])) < 0.04
                and not np.any(finger_loads[2:] > MIN_CONTACT_N) and geometry_matches
                and vision["verified"]
            ),
        }

    def _place_cube(self, data, command, move, center_hint, *, d_face_up=False):
        model, pickup = self.model, self.pickup
        with mujoco.Renderer(model, width=640, height=480) as renderer:
            views, _ = _capture_wrist_views(model, data, renderer, None, data.time)
        obs = RGBDFaceletDecoder().decode_multiview(views, cube_center_hint_world=center_hint)
        if obs.cube_center_world is None or obs.cube_rotation_world is None:
            raise ValueError(obs.reason or "placement_pose_unavailable")

        center = np.asarray(obs.cube_center_world)
        rotation = np.asarray(obs.cube_rotation_world)
        wrist_in_cube = rotation.T @ data.xmat[self.left_base].reshape(3, 3)
        wrist_offset = rotation.T @ (data.xpos[self.left_base] - center)
        table = pickup.table_geom
        surface = data.geom_xpos[table, 2] + model.geom_size[table, 2]
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        if d_face_up:
            roll, yaw_offset, lateral_offset = 180.0, math.radians(150.0), 0.025
        else:
            # Place on a side face so the support wrist and forearm clear the table.
            roll, yaw_offset = (-90.0, 0.0) if self.motion else (90.0, -0.8)
            lateral_offset = 0.0
        target = np.array([center[0] + 0.02, center[1] + lateral_offset, surface + 0.0275])
        orientation = (
            Rotation.from_euler("z", heading + yaw_offset).as_matrix()
            @ Rotation.from_euler("x", roll, degrees=True).as_matrix()
        )
        proxy = copy(data)
        approach = _solve_wrist(
            model, proxy, self.left_arm, self.left_base,
            target + orientation @ wrist_offset + [0.0, 0.0, 0.055],
            orientation @ wrist_in_cube, data.qpos[self.left_qpos],
        )
        lowered = _solve_wrist(
            model, proxy, self.left_arm, self.left_base,
            target + orientation @ wrist_offset - [0.0, 0.0, 0.0045],
            orientation @ wrist_in_cube, approach,
        )

        above = command.copy()
        above[self.left_qpos] = approach
        down = above.copy()
        down[self.left_qpos] = lowered
        pose = {"center_world_m": obs.cube_center_world, "rotation_world": obs.cube_rotation_world}
        self._check_carry_path(data, command, above, pose)
        self._check_carry_path(data, above, down, pose, allow_cube_table=True)
        move("placement_approach", 3.0, above, require_left=True)
        move("placement_lower", 1.8, down, allow_table_support=True)
        seated = move("placement_hold", 0.7, down, allow_table_support=True)
        if seated["table_samples"] != seated["samples"]:
            raise ValueError("placement_table_support_unconfirmed")

        open_target = down.copy()
        open_target[self.left_jaw] = OPEN_ANGLE_RAD
        opened = move("placement_open", 0.7, open_target, allow_table_support=True)
        retreat_target = above.copy()
        retreat_target[self.left_jaw] = OPEN_ANGLE_RAD
        retreated = move("placement_retreat", 0.9, retreat_target, allow_table_support=True)
        mujoco.mj_forward(model, data)
        loads, on_table = self._contacts(data, set())
        twist = data.qvel[pickup.cube_dof : pickup.cube_dof + 6]
        speed, spin = float(np.linalg.norm(twist[:3])), float(np.linalg.norm(twist[3:]))
        if (
            not on_table or np.any(loads > MIN_CONTACT_N)
            or opened["table_samples"] != opened["samples"]
            or retreated["table_samples"] != retreated["samples"]
            or speed > 0.01 or spin > 0.08
        ):
            raise ValueError("placement_release_unconfirmed")
        return {
            "success": True, "table_supported": on_table, "open_table_samples": opened["table_samples"],
            "linear_speed_m_s": speed, "angular_speed_rad_s": spin,
            "center_world_m": data.xpos[self.cube_body].tolist(),
        }

    def _plan_turn_support(self, data, observation):
        center = np.asarray(observation["center_world_m"])
        rotation = np.asarray(observation["rotation_world"])
        wrist_in_cube = rotation.T @ data.xmat[self.left_base].reshape(3, 3)
        wrist_offset = rotation.T @ (data.xpos[self.left_base] - center)
        # Express the target as a yaw about the cube axis, then a world tilt.
        workcell_rotation = (
            Rotation.from_euler("y", 15.0, degrees=True).as_matrix()
            @ Rotation.from_euler("z", -100.0, degrees=True).as_matrix()
        )
        return _solve_wrist(
            self.model, copy(data), self.left_arm, self.left_base,
            MOTION_TURN_CENTER_M + workcell_rotation @ wrist_offset,
            workcell_rotation @ wrist_in_cube, data.qpos[self.left_qpos],
        )

    def _plan_turn(self, data, center, rotation, *, angled_approach=False, jaw_offset_m=0.0):
        model, pickup = self.model, self.pickup
        proxy = copy(data)
        axis = rotation[:, 2]
        if angled_approach:
            closing = Rotation.from_rotvec(axis * math.radians(-7.5)).apply(-rotation[:, 1])
            tilt = math.radians(30.0)
            pivot_height, depth, end_angle = 0.026, 0.143, -1.50
            seed, pregrasp_seed = TURN_RIGHT_SEED_RAD, TURN_RIGHT_SEED_RAD
        elif self.motion:
            closing, tilt = rotation[:, 1], math.radians(25.0)
            pivot_height, depth, end_angle = 0.021, 0.139, -1.582
            if sys.platform == "win32":
                seed, pregrasp_seed = MOTION_TURN_RIGHT_SEED_RAD, MOTION_TURN_PREGRASP_SEED_RAD
            else:
                seed, pregrasp_seed = MOTION_TURN_WSL_RIGHT_SEED_RAD, MOTION_TURN_WSL_PREGRASP_SEED_RAD
        else:
            closing, tilt = -rotation[:, 1], math.radians(15.0)
            pivot_height, depth, end_angle = 0.023, 0.152, -1.587
            seed, pregrasp_seed = TURN_RIGHT_SEED_RAD, TURN_PREGRASP_SEED_RAD
        approach = -axis * math.cos(tilt) + np.cross(closing, -axis) * math.sin(tilt)
        orientation = np.column_stack((np.cross(closing, approach), closing, approach))
        pivot = center + pivot_height * axis
        grasp_pivot = pivot + jaw_offset_m * closing
        wrist_offset = jaw_offset_m * closing - depth * approach
        grasp = _solve_wrist(
            model, proxy, pickup.arm_ids, pickup.base, grasp_pivot - depth * approach, orientation, seed,
        )
        path = [grasp]
        seed = grasp
        for angle in np.linspace(0, end_angle, 11)[1:]:
            turn = Rotation.from_rotvec(axis * angle).as_matrix()
            position = (
                pivot + turn @ wrist_offset if jaw_offset_m else pivot - depth * (turn @ approach)
            )
            seed = _solve_wrist(
                model, proxy, pickup.arm_ids, pickup.base, position, turn @ orientation, seed,
            )
            path.append(seed)
        pregrasp = _solve_wrist(
            model, proxy, pickup.arm_ids, pickup.base, grasp_pivot - (depth + 0.045) * approach, orientation,
            grasp if angled_approach else pregrasp_seed,
        )
        return pregrasp, path


class VisualTabletopTurn(TabletopTurn, HeldCubeInspection):
    """Execute the first supported solver move from the held visual reading."""

    def __init__(
        self, pickup, *, motion, place, tabletop_facelets, cube_layers=None,
        motion_facelets=None, regrasp_next_face=False,
    ):
        super().__init__(pickup, motion=motion, place=place)
        self.tabletop_facelets = tabletop_facelets
        self.motion_facelets = motion_facelets
        self.cube_layers = cube_layers
        self.regrasp_next_face = regrasp_next_face

    def _read_unlocked_cube(self, data, start, advance):
        command = start.copy()

        def move(label, duration, goal, **kwargs):
            report = advance(label, duration, goal, **kwargs)
            command[:] = goal
            return report

        observation = HeldCubeInspection._read_unlocked_cube(self, data, command, move)
        inspection = observation["inspection"]
        moves = inspection["solver_moves"]
        planned = moves[0] if moves else None
        result = {"move": planned, "success": False}
        if planned != "U":
            result["reason"] = (
                "visual_state_unresolved" if moves is None else
                "visual_first_move_unsupported" if planned else "cube_already_solved"
            )
            return {**observation, "turn": result}

        try:
            with mujoco.Renderer(self.model, width=640, height=480) as renderer:
                frames, _ = _capture_wrist_views(self.model, data, renderer, None, data.time)
            restored = self._carry_observation(RGBDFaceletDecoder().decode_multiview(frames))
            target = command.copy()
            target[self.left_qpos] = INSPECTED_TURN_LEFT_HOLD_RAD
            self._check_carry_path(data, command, target, restored)
            move("align_for_turn", 2.0, target, require_left=True)
            move("aligned_hold", 0.6, target, require_left=True)
            result = self._execute_quarter_turn(
                data, command, move, inspection["resolved_facelets"], center_hint=None, state_source="wrist_rgbd",
            )
        except ValueError as error:
            result["reason"] = str(error)
        if result["success"] and self.cube_layers is not None:
            change = {"success": False, "next_move": moves[1] if len(moves) > 1 else None}
            try:
                if change["next_move"] is None or not change["next_move"].startswith("D"):
                    raise ValueError("next_face_setup_is_calibrated_for_D")
                change["placement"] = self._place_cube(data, command, move, None, d_face_up=True)
                self.cube_layers.select("D", verified_facelets=result["expected_facelets"])
                # Sample the free cube's selected axis for the simulation report.
                axis = data.xaxis[self.model.joint(HINGE_NAME).id]
                change.update(active_face=self.cube_layers.active_face, axis_world=axis.tolist())
                if axis[2] < 0.98:
                    raise ValueError("next_face_not_facing_up")
                if self.regrasp_next_face:
                    change["continuous_d_regrasp"] = prepare_d_turn(
                        self, data, command, move, change["placement"], result["expected_facelets"],
                        right_seeds=(TURN_RIGHT_SEED_RAD, TURN_PREGRASP_SEED_RAD),
                        left_view_seed=LOWER_LAYER_VIEW_RAD,
                        left_grasp_seeds=(LOWER_LAYER_SEED_RAD, LEFT_GRASP_SEED_RAD, INSPECTED_TURN_LEFT_HOLD_RAD),
                    )
                change["success"] = True
            except ValueError as error:
                change["reason"] = str(error)
            result["next_face_setup"] = change
        elif self.place and result["success"]:
            try:
                result["placement"] = self._place_cube(data, command, move, None)
            except ValueError as error:
                result["placement"] = {"success": False, "reason": str(error)}
        return {**observation, "turn": result}


def build_layered_tabletop(scene_path: Path, *, active_face: str = "U") -> mujoco.MjModel:
    scene = _fixture_tree(scene_path, keep_free_joint=True, active_face=active_face)
    # The detent keeps the layer aligned during transport. A turn controller
    # can release this constraint while the cube is supported by the hands.
    root = scene.getroot()
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    ET.SubElement(
        equality, "joint", name=LAYER_LOCK, joint1=f"passive_{active_face}",
        polycoef="0 0 0 0 0", solref="0.003 1",
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    configure_gripper_dynamics(model)
    return model


def _check_supplied_facelets(supplied: str, observed: str | None) -> None:
    if observed is None or all(sticker == "?" for sticker in observed):
        raise ValueError("pre_turn_facelets_unavailable")
    if any(actual not in ("?", target) for actual, target in zip(observed, supplied, strict=True)):
        raise ValueError("pre_turn_vision_disagrees_with_supplied_state")


def run_trial(
    scene: Path, *, preferred_observation: str | None = None, lower_layer: bool = False,
    turn_u: bool = False, turn_u2: bool = False, place_after_turn: bool = False, inspect_held: bool = False,
    initial_facelets: str | None = None, turn_from_vision: bool = False, prepare_next_face: bool = False,
    regrasp_next_face: bool = False,
) -> dict:
    if sum((turn_u, turn_u2, turn_from_vision)) > 1:
        raise ValueError("choose one turn trial")
    requested_move = "U2" if turn_u2 else "U" if turn_u else None
    turning = requested_move is not None or turn_from_vision
    if inspect_held and (turning or lower_layer):
        raise ValueError("inspection requires its own trial")
    if place_after_turn and not turning:
        raise ValueError("placement requires the contact-turn trial")
    if prepare_next_face and (not turn_from_vision or place_after_turn):
        raise ValueError("next-face setup requires --turn-from-vision without final placement")
    if regrasp_next_face and not prepare_next_face:
        raise ValueError("--regrasp-next-face requires --prepare-next-face")
    if initial_facelets is not None and requested_move is None:
        raise ValueError("initial facelets require the contact-turn trial")
    solution = solve_facelets(initial_facelets) if initial_facelets is not None else None
    if solution is not None and solution.moves[:1] != (requested_move,):
        raise ValueError(f"the supplied cube's next solver move must be {requested_move} for this trial")
    manifest = json.loads(scene.with_suffix(".json").read_text(encoding="utf-8"))
    if not validate_facelets(manifest["facelets_urfdlb"]):
        raise ValueError("the scene manifest must describe a legal cube")
    model = build_layered_tabletop(scene)
    pickup = GraspTrial(model)
    data = mujoco.MjData(model)
    cube_layers = SwitchableCubeLayer(model, data) if prepare_next_face else None
    data.qpos[:] = pickup.home.qpos
    data.eq_active[pickup.loops] = False
    mujoco.mj_forward(model, data)
    if measure_facelets(model, data) != manifest["facelets_urfdlb"]:
        raise ValueError("cube sticker geometry does not match the manifest")

    scenario = observe_tabletop(model, data, manifest)
    stopped_time = float(data.time)
    report = {
        "mode": manifest["mode"], "seed": manifest["seed"],
        "settled_time_s": stopped_time, "tracking": scenario["observations"],
    }
    if solution is not None:
        report["solver_moves"] = solution.moves
    try:
        center, rotation, reference = _target_pose(scenario)
        motion = manifest["mode"] == "motion_then_stop"
        plan = pickup.plan(center, rotation, dynamic_arm=True, dynamic_tilt_rad=0.30 if motion else 0.25)
    except ValueError as error:
        report.update(success=False, reason=str(error))
        return report

    if preferred_observation is None:
        preferred_observation = "higher_wide" if motion else "nominal"
    if requested_move is not None:
        handoff = TabletopTurn(
            pickup, motion=motion, place=place_after_turn, initial_facelets=initial_facelets, half_turn=turn_u2,
        )
    elif inspect_held or turn_from_vision:
        # Capture the stopped cube before grasp occludes its side stickers.
        with mujoco.Renderer(model, width=640, height=480) as renderer:
            mujoco.mj_forward(model, data)
            frames, _ = _capture_wrist_views(model, data, renderer, None, data.time)
        tabletop_view = RGBDFaceletDecoder(max_face_plane_error_m=0.0025).decode_multiview(frames)
        if turn_from_vision:
            handoff = VisualTabletopTurn(
                pickup, motion=motion, place=place_after_turn, tabletop_facelets=tabletop_view.partial_facelets,
                cube_layers=cube_layers, regrasp_next_face=regrasp_next_face,
            )
        else:
            handoff = HeldCubeInspection(pickup, motion=motion, tabletop_facelets=tabletop_view.partial_facelets)
    elif lower_layer:
        handoff = LowerLayerHandoff(pickup, motion=motion)
    else:
        handoff = HandoffTrial(pickup, preferred_observation, approaches=TABLETOP_APPROACHES)
    handoff_report = pickup.run(plan, servo=True, dynamic_arm=True, data=data, on_hold=handoff.run)
    try:
        final_facelets = cube_layers.facelets() if cube_layers is not None else measure_facelets(model, data)
    except ValueError:
        final_facelets = None
    expected = manifest["facelets_urfdlb"]
    turn_succeeded = not turning
    placement_succeeded = not place_after_turn
    vision_matches = True
    observation = handoff_report.get("unlocked_wrist_observation", {})
    inspection = observation.get("inspection")
    if inspection is not None:
        observed = inspection["partial_facelets"]
        resolved = inspection["resolved_facelets"]
        vision_matches = (
            all(actual in ("?", target) for actual, target in zip(observed, expected, strict=True))
            and resolved in (None, expected)
        )
        inspection["matches_scene_for_validation"] = vision_matches
        if not vision_matches:
            report["reason"] = "inspection_disagrees_with_scene"
        if turn_from_vision:
            report["solver_moves"] = inspection["solver_moves"]
            requested_move = observation["turn"]["move"]
    if requested_move is not None:
        report["requested_move"] = requested_move
    if turning:
        turn = observation.get("turn", {})
        turn_succeeded = turn.get("success", False)
        if requested_move is not None:
            expected = KinematicCube.from_facelets(expected).apply_move(requested_move).facelets
        if "reason" in turn:
            report["reason"] = turn["reason"]
        if place_after_turn:
            placement = turn.get("placement", {})
            placement_succeeded = placement.get("success", False)
            if "reason" in placement:
                report["reason"] = placement["reason"]
        if prepare_next_face:
            setup = turn.get("next_face_setup", {})
            placement_succeeded = setup.get("success", False)
            if "reason" in setup:
                report["reason"] = setup["reason"]
    report.update(
        success=handoff_report["handoff_succeeded"] and turn_succeeded and placement_succeeded and vision_matches
        and final_facelets == expected,
        handoff=handoff_report, grasp_observation_ref=reference,
        final_time_s=float(data.time), final_geometry_facelets=final_facelets,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--preferred-observation", choices=TABLETOP_APPROACHES)
    parser.add_argument(
        "--lower-layer", action="store_true",
        help="Transfer support to the lower two layers and check that the passive hinge can be unlocked.",
    )
    turns = parser.add_mutually_exclusive_group()
    turns.add_argument("--turn-u", action="store_true", help="Continue the lower-layer handoff with one U turn.")
    turns.add_argument("--turn-u2", action="store_true", help="Execute U2 and verify each quarter turn.")
    turns.add_argument("--turn-from-vision", action="store_true", help="Inspect the held cube and execute the solver's first supported move.")
    parser.add_argument("--inspect-held", action="store_true", help="Read another view and verify pose restoration.")
    parser.add_argument("--place-after-turn", action="store_true", help="Put the verified cube down after turning.")
    parser.add_argument(
        "--prepare-next-face", action="store_true",
        help="After the visual U, place the cube for a D-layer regrasp and select the passive D hinge.",
    )
    parser.add_argument(
        "--regrasp-next-face", action="store_true",
        help="Continue the D-up setup with a vision-verified right pickup and left handoff.",
    )
    parser.add_argument(
        "--initial-facelets",
        help="Use a legal URFDLB state if its first solver move matches the selected turn and wrist images agree.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    turning = args.turn_u or args.turn_u2 or args.turn_from_vision
    if args.inspect_held and (turning or args.lower_layer):
        parser.error("--inspect-held runs a separate trial")
    if (args.lower_layer or turning or args.inspect_held) and args.preferred_observation:
        parser.error("the lower-layer and turn trials use their own observation poses")
    if args.place_after_turn and not turning:
        parser.error("--place-after-turn requires a turn trial")
    if args.initial_facelets is not None and not (args.turn_u or args.turn_u2):
        parser.error("--initial-facelets requires --turn-u or --turn-u2")
    try:
        report = run_trial(
            args.scene, preferred_observation=args.preferred_observation, lower_layer=args.lower_layer,
            turn_u=args.turn_u, turn_u2=args.turn_u2, place_after_turn=args.place_after_turn,
            inspect_held=args.inspect_held,
            initial_facelets=args.initial_facelets, turn_from_vision=args.turn_from_vision,
            prepare_next_face=args.prepare_next_face, regrasp_next_face=args.regrasp_next_face,
        )
    except ValueError as error:
        parser.error(str(error))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["mode"], report["success"], report.get("reason") or report.get("handoff", {}).get("reason", ""))
    if not report["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
