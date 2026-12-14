"""Execute R2 from the live post-D2 hold in the G2 tabletop workcell."""

from copy import copy
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cube_kinematics import verify_turn_facelets
from cube_pose import FACE_NORMALS
from scripts.g2_d_face_turn import (
    OPEN_ANGLE_RAD, SERVO_CLOSE_RAD, _ANGLE_TOLERANCE_RAD, _D2Turn, _Pinch,
    _RIGHT_TRANSIT_RAD, _SETTLED_SPEED_RAD_S,
)
from scripts.run_g2_handoff import MIN_CONTACT_N, _solve_wrist
from scripts.run_g2_layered_tabletop import RIGHT_TRANSIT_RAD, TURN_RIGHT_SEED_RAD
from scripts.switchable_cube_layer import LAYER_LOCK


_OBSERVATION_ORBITS = (
    (-90, 45, 0.18), (-105, 45, 0.22), (-120, 55, 0.25),
    (-75, 40, 0.20), (-135, 40, 0.23), (-105, 55, 0.25),
)


class R2Turn(_D2Turn):
    """Reuse the passive-hinge pinch mechanics with R-specific preparation."""

    first_workcell = (0.74, -0.06, 0.87)
    entry_hold_s = 0.67
    first_workcell_yaw = 0
    first_pinch_tilt = 30
    first_pinch_depth = 0.148
    left_pad_torsion = 0.04
    first_release_rebound_rad = 0.024
    regrasp_drop_m = 0.005
    regrasp_pitch_deg = -15.0
    regrasp_yaw_deg = 10.0
    handoff_height_m = 0.018
    handoff_torque_nm = 0.65
    second_workcell = (0.73, -0.08, 0.89)
    second_workcell_yaw = 10.0
    second_pinch_yaw = 180.0
    second_pinch_tilt = 15
    second_pinch_depth = 0.143
    second_sweep_preview_rad = -1.48

    def execute(self, before, hint):
        if self.layers.active_face != "D" or self.layers.facelets() != before:
            raise ValueError("R2 requires the verified post-D2 held state")
        try:
            self.report.update(move="R2", stage="orient_R")
            self._arm_phase("R_entry_settle", self.entry_hold_s, self.command[self.pickup.arm_qpos])
            center, body = self._checked_pose(self._capture_pose(hint), before)
            canonical = body @ self.layers.body_rotation(np.eye(3)).T
            delta = (Rotation.from_euler("z", self.first_workcell_yaw, degrees=True)
                     * Rotation.align_vectors([[0, 0, 1]], [canonical @ FACE_NORMALS["R"]])[0])
            self._clear_to_home("R_entry_right_clear", 2.0)
            target = np.array(self.first_workcell)
            steps = [(center + [0, 0, 0.035], 0.0)]
            steps.extend((center * (1 - f) + target * f + [0, 0, 0.035], f)
                         for f in (0.25, 0.5, 0.75, 1.0))
            steps.append((target, 1.0))
            self._carry("R_raised", center, body, delta, steps)
            self._phase("R_raised_hold", 0.8, self.command.copy())
            before_r = self._observe_workcell("R_raised_view", target, before, 0.97, duration=1.8)
            self.layers.select("R", verified_facelets=before)
            start_angle, _ = self._hinge_state()
            for tip, index in self.controller.tip_index.items():
                self.model.geom_friction[tip, 0] = 2.5
                if index < 2:
                    self.model.geom_friction[tip, 1] = self.left_pad_torsion

            self.report["stage"] = "first_R"
            middle, first_view = self._quarter(before, before_r.cube_center_world, 1)
            self.report["stage"] = "regrasp"
            regrasp_view = self._regrasp(middle, first_view.cube_center_world)
            self.report["stage"] = "realign_R"
            realigned = self._realign(middle, regrasp_view, before_r)
            self.report["stage"] = "second_R"
            after, final_view = self._quarter(middle, realigned.cube_center_world, 2)
            final_angle, final_speed = self._hinge_state()
            if (
                abs(final_angle - start_angle + math.pi) >= _ANGLE_TOLERANCE_RAD
                or abs(final_speed) >= _SETTLED_SPEED_RAD_S
                or verify_turn_facelets(before, "R2", final_view.partial_facelets) != after
            ):
                raise ValueError("R2 cumulative detent or visual verification failed")
            self.report.update(success=True, stage="complete", angle_rad=final_angle - start_angle)
            return final_view
        finally:
            self.controller.turn_in_progress = False

    def _realign(self, expected, regrasp_view, workcell_view):
        center, body = self._checked_pose(self._capture(regrasp_view.cube_center_world), expected)
        desired = self.layers.body_rotation(np.asarray(workcell_view.cube_rotation_world))
        desired = Rotation.from_euler("z", self.second_workcell_yaw, degrees=True).as_matrix() @ desired
        delta = Rotation.from_matrix(desired @ body.T)
        target = np.asarray(self.second_workcell)
        self._clear_to_home("R_regrasp_right_home", 1.5)
        steps = [(center * (1 - f) + target * f + [0, 0, lift], f)
                 for f, lift in ((0.0, 0.022), (0.5, 0.018), (1.0, 0.018), (1.0, 0.0))]
        self._carry("R_realign", center, body, delta, steps)
        return self._observe_workcell("R_realign_view", target, expected, 0.95, hold=0.4)

    def _capture_pose(self, hint):
        view = self._capture(hint)
        return self._capture(None) if view.cube_rotation_world is None and hint is not None else view

    def _clear_to_home(self, label, duration):
        home = self.pickup.home.qpos[self.pickup.arm_qpos]
        self.controller._check_right_observation_path(self.data, self.command, home)
        self._arm_phase(label, duration, home)

    def _observe_workcell(self, label, center, expected, axis_limit, *, duration=1.4, hold=0.0):
        preferred = (-105, 45, 0.22 if hold else 0.23)
        orbits = (preferred, (-105, 45, 0.24), *_OBSERVATION_ORBITS, (-120, 45, 0.23))
        attempts = self.report.setdefault("workcell_views", {}).setdefault(label, [])
        for index, (yaw, pitch, distance) in enumerate(orbits):
            try:
                goal = self.controller._plan_right_observation(self.data, self.command, center, (yaw, pitch), distance)
            except ValueError as error:
                attempts.append({"orbit": (yaw, pitch, distance), "reason": str(error)})
                continue
            self._arm_phase(f"{label}_{index}", duration, goal)
            if hold:
                self._arm_phase(f"{label}_{index}_hold", hold, goal)
            view = self._capture(None)
            try:
                self._checked_pose(view, expected)
            except ValueError as error:
                attempts.append({"orbit": (yaw, pitch, distance), "reason": str(error)})
                continue
            axis = float((np.asarray(view.cube_rotation_world) @ FACE_NORMALS["R"])[2])
            attempts.append({"orbit": (yaw, pitch, distance), "r_up": axis})
            if axis >= axis_limit:
                return view
        raise ValueError(f"{label} could not verify the upright R face")

    def _carry(self, label, center, body, delta, steps):
        mujoco.mj_forward(self.model, self.data)
        wrist = self.controller.left_base
        offset = self.data.xpos[wrist] - center
        wrist_orientation = self.data.xmat[wrist].reshape(3, 3).copy()
        pose = {"center_world_m": center, "rotation_world": body}
        path = [self.command.copy()]
        proxy = copy(self.data)
        for position, fraction in steps:
            rotate = Rotation.from_rotvec(fraction * delta.as_rotvec()).as_matrix()
            target = path[-1].copy()
            indices = self.controller.left_qpos
            target[indices] = _solve_wrist(
                self.model, proxy, self.controller.left_arm, wrist,
                position + rotate @ offset, rotate @ wrist_orientation, path[-1][indices],
            )
            self.controller._check_carry_path(self.data, path[-1], target, pose)
            path.append(target)
        for index, target in enumerate(path[1:], 1):
            phase = f"{label}_{index}"
            self._phase(phase, 1.4, target)
            if self.report["phases"][phase]["max_cube_displacement_in_left_wrist_m"] > 0.005:
                raise ValueError(f"{phase}_slip_exceeds_5mm")

    def _right_pinch(self, center, body, *, tilt, depth, height, check_sweep=False,
                     yaw=180.0, sweep=-1.6):
        axis = body[:, 2]
        jaws = -body[:, 1] if yaw == 180.0 else Rotation.from_rotvec(axis * math.radians(yaw)).apply(body[:, 1])
        tilt = math.radians(tilt)
        approach = -axis * math.cos(tilt) + np.cross(jaws, -axis) * math.sin(tilt)
        orientation = np.column_stack((np.cross(jaws, approach), jaws, approach))
        pivot = center + height * axis
        offset = 0.0015 * jaws - depth * approach
        position = pivot + offset
        proxy = copy(self.data)
        for seed in (self.command[self.pickup.arm_qpos], TURN_RIGHT_SEED_RAD):
            try:
                grasp = _solve_wrist(self.model, proxy, self.pickup.arm_ids, self.pickup.base,
                                     position, orientation, seed)
                ready = _solve_wrist(self.model, proxy, self.pickup.arm_ids, self.pickup.base,
                                     position - (0.045 if check_sweep else 0.044) * approach, orientation, grasp)
                if check_sweep:
                    end = grasp
                    for radians in np.linspace(0.0, sweep, 11)[1:]:
                        rotation = Rotation.from_rotvec(radians * axis).as_matrix()
                        end = _solve_wrist(self.model, proxy, self.pickup.arm_ids, self.pickup.base,
                                           pivot + rotation @ offset, rotation @ orientation, end)
                return _Pinch(ready, (grasp,), yaw)
            except ValueError:
                continue
        raise ValueError("R pinch has no usable wrist IK")

    def _approach_pinch(self, prefix, pinch):
        try:
            self.controller._check_right_observation_path(self.data, self.command, pinch.pregrasp)
        except ValueError:
            self.controller._check_right_observation_path(self.data, self.command, RIGHT_TRANSIT_RAD)
            span = self.command.copy()
            span[self.pickup.arm_qpos] = RIGHT_TRANSIT_RAD
            self.controller._check_right_observation_path(self.data, span, pinch.pregrasp)
            self._arm_phase(f"{prefix}_transit", 1.4, RIGHT_TRANSIT_RAD)
        self._arm_phase(f"{prefix}_pregrasp", 1.4, pinch.pregrasp)

    def _quarter(self, before, hint, number):
        center, body = self._checked_pose(self._capture(hint), before)
        angle, speed = self._hinge_state()
        if abs(math.remainder(angle, math.pi / 2)) >= _ANGLE_TOLERANCE_RAD or abs(speed) >= _SETTLED_SPEED_RAD_S:
            raise ValueError("R layer has not settled at a detent")
        prefix = f"R_{number}"
        view_angles = self.command[self.pickup.arm_qpos].copy()
        left = self.controller.left_base
        wrist_rotation = self.data.xmat[left].reshape(3, 3)
        center_in_wrist = wrist_rotation.T @ (center - self.data.xpos[left])
        axis_in_wrist = wrist_rotation.T @ body[:, 2]
        pinch = self._right_pinch(
            center, body, tilt=self.first_pinch_tilt if number == 1 else self.second_pinch_tilt,
            depth=self.first_pinch_depth if number == 1 else self.second_pinch_depth,
            height=0.026, check_sweep=True, yaw=180.0 if number == 1 else self.second_pinch_yaw,
            sweep=-1.6 if number == 1 else self.second_sweep_preview_rad,
        )
        self.data.eq_active[self.model.equality(LAYER_LOCK).id] = False
        self._approach_pinch(prefix, pinch)
        self._close_pinch(prefix, pinch)
        compensation_start = angle
        if number == 1:
            compensation_start += 0.035 - self.first_release_rebound_rad
        pinch, center = self._compensate_second_pinch(pinch, center_in_wrist, axis_in_wrist, compensation_start)
        self._sweep(prefix, pinch)
        self._arm_phase(f"{prefix}_settle", 0.45, pinch.path[-1], jaw=SERVO_CLOSE_RAD, both=True)
        self._arm_phase(f"{prefix}_release", 0.6, pinch.path[-1])
        for index, angles in enumerate(reversed(pinch.path[:-1]), 1):
            self._arm_phase(f"{prefix}_retreat_{index}", 0.28, angles)
        self._arm_phase(f"{prefix}_clear", 0.85, pinch.pregrasp)
        after, view = self._observe_quarter(prefix, before, center, view_angles)
        final, speed = self._hinge_state()
        if (
            abs(final - angle + math.pi / 2) >= _ANGLE_TOLERANCE_RAD
            or abs(speed) >= _SETTLED_SPEED_RAD_S or self.layers.facelets() != after
        ):
            raise ValueError("R detent or sticker geometry failed after release")
        self.controller.turn_in_progress = False
        self.report["quarters"].append({
            "move": "R", "verified": True, "angle_rad": final - angle,
            "angular_speed_rad_s": speed, "observed_facelets": view.partial_facelets,
        })
        return after, view

    def _observe_quarter(self, prefix, before, center, initial):
        camera_options = [("clear", None, None), ("initial", initial, None)]
        camera_options.extend((f"orbit_{i}", (yaw, pitch), distance)
                              for i, (yaw, pitch, distance) in enumerate(_OBSERVATION_ORBITS))
        camera_options.extend((f"transit_{i}", angles, None)
                              for i, angles in enumerate((*reversed(_RIGHT_TRANSIT_RAD), RIGHT_TRANSIT_RAD)))
        for label, goal, distance in camera_options:
            try:
                if distance is not None:
                    goal = self.controller._plan_right_observation(self.data, self.command, center, goal, distance)
                elif goal is not None:
                    self.controller._check_right_observation_path(self.data, self.command, goal)
            except ValueError:
                continue
            if goal is not None:
                self._arm_phase(f"{prefix}_view_{label}", 1.4, goal)
                self._arm_phase(f"{prefix}_hold_{label}", 0.4, goal)
            view = self._capture(None)
            if view.partial_facelets is not None:
                try:
                    return verify_turn_facelets(before, "R", view.partial_facelets), view
                except ValueError:
                    continue
        raise ValueError("fresh wrist views could not verify the R turn")

    def _regrasp(self, before, hint):
        from scripts.g2_d_regrasp import _with_arm

        center, body = self._checked_pose(self._capture_pose(hint), before)
        left = self.controller.left_base
        offset = body.T @ (self.data.xpos[left] - center)
        orientation = body.T @ self.data.xmat[left].reshape(3, 3)
        pinch = self._right_pinch(center, body, tilt=20, depth=0.145, height=self.handoff_height_m)
        self.controller._check_right_observation_path(self.data, self.command, pinch.pregrasp)
        self._arm_phase("R_handoff_right_pregrasp", 1.2, pinch.pregrasp)
        self._arm_phase("R_handoff_right_approach", 1.2, pinch.path[0])
        right_closed = self.command.copy()
        right_closed[self.pickup.master_qpos] = SERVO_CLOSE_RAD
        self._transfer_phase("R_handoff_right_close", 1.5, right_closed, left=True)
        self._transfer_phase("R_handoff_right_overlap", 0.45, right_closed, left=True, right=True)
        self._withdraw("R_handoff_left", arm=self.controller.left_arm, wrist=left,
                       addresses=self.controller.left_qpos, jaw=self.controller.left_jaw, distance=0.035,
                       left_support=False, retreat_duration=1.1)
        center, body = self._checked_pose(self._capture(None), before)
        tilt = Rotation.from_euler("yz", (self.regrasp_pitch_deg, self.regrasp_yaw_deg), degrees=True).as_matrix()
        angles = _solve_wrist(
            self.model, copy(self.data), self.controller.left_arm, left,
            center + body @ (tilt @ offset - [0, 0, self.regrasp_drop_m]),
            body @ tilt @ orientation, self.command[self.controller.left_qpos],
        )
        target = _with_arm(self.command, self.controller.left_qpos, angles)
        self._transfer_phase("R_handoff_left_approach", 1.1, target, right=True)
        target[self.controller.left_jaw] = SERVO_CLOSE_RAD
        self._transfer_phase("R_handoff_left_close", 1.0, target, right=True)
        self._transfer_phase("R_handoff_left_overlap", 0.45, target, left=True, right=True)
        self._withdraw("R_handoff_right", arm=self.pickup.arm_ids, wrist=self.pickup.base,
                       addresses=self.pickup.arm_qpos, jaw=self.pickup.master_qpos, distance=0.045,
                       left_support=True, retreat_duration=1.0)
        self._transfer_phase("R_handoff_left_hold", 0.6, self.command.copy(), left=True)
        self.controller._check_right_observation_path(self.data, self.command, RIGHT_TRANSIT_RAD)
        self._transfer_phase("R_handoff_camera", 1.4, _with_arm(self.command, self.pickup.arm_qpos, RIGHT_TRANSIT_RAD), left=True)
        self._transfer_phase("R_handoff_camera_hold", 0.4, self.command.copy(), left=True)
        view = self._capture(None)
        self._checked_pose(view, before)
        loads, table = self.controller._contacts(self.data, set())
        if table or np.any(loads[:2] <= MIN_CONTACT_N) or np.any(loads[2:] > MIN_CONTACT_N):
            raise ValueError("left-only support after R regrasp is unverified")
        if self.layers.facelets() != before:
            raise ValueError("R regrasp changed the verified facelets")
        return view

    def _withdraw(self, prefix, *, arm, wrist, addresses, jaw, distance, left_support, retreat_duration):
        mujoco.mj_forward(self.model, self.data)
        orientation = self.data.xmat[wrist].reshape(3, 3)
        angles = _solve_wrist(
            self.model, copy(self.data), arm, wrist,
            self.data.xpos[wrist] - distance * orientation[:, 2],
            orientation, self.command[addresses],
        )
        goal = self.command.copy()
        goal[jaw] = OPEN_ANGLE_RAD
        self._transfer_phase(f"{prefix}_open", 0.65, goal, left=left_support, right=not left_support)
        goal[addresses] = angles
        self._transfer_phase(f"{prefix}_clear", retreat_duration, goal, left=left_support, right=not left_support)

    def _transfer_phase(self, label, duration, target, *, left=False, right=False):
        evidence = self.advance(label, duration, target, require_left=left, require_right=right,
                                right_torque_limit=self.handoff_torque_nm)
        self.report["phases"][label] = evidence
        self.report.setdefault("handoff_hinge", {})[label] = self._hinge_state()
        self.command[:] = target
