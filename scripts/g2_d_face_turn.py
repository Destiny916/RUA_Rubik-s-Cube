"""Contact-driven D2 on the held G2 cube at the calibrated tabletop workcell."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cube_facelets_vision import RGBDFaceletDecoder
from cube_kinematics import verify_turn_facelets
from rubik_state import validate_facelets
from scripts.compare_g2_grasp_contact import OPEN_ANGLE_RAD, SERVO_CLOSE_RAD, SERVO_TORQUE_LIMIT_NM
from scripts.run_g2_contact_turn import HINGE_NAME
from scripts.run_g2_handoff import _solve_wrist
from scripts.run_mujoco_scenario import _capture_wrist_views
from scripts.switchable_cube_layer import LAYER_LOCK


_RIGHT_TRANSIT_RAD = (
    np.array([0.9625413439037527, -0.6370909278836818, -0.6238789355177334,
              -1.9355781786368695, 0.14198764348937737, -0.12238104380126152, 0.42625665711701655]),
    np.array([0.6759114649968571, -0.8471731219752295, -0.22660219613296673,
              -1.3966614564949709, 0.4413214549726492, -0.47038439669748744, 0.8415269021766092]),
)
_CAMERA_ORBIT = (((-120.0, 40.0), 0.20), ((-120.0, 25.0), 0.25), ((-105.0, 40.0), 0.24),
                 ((-135.0, 40.0), 0.24), ((-120.0, 55.0), 0.25), ((-145.0, 30.0), 0.24))
_TORQUE_NM = 0.5
_ANGLE_TOLERANCE_RAD = 0.035
_SETTLED_SPEED_RAD_S = 0.04
# The right fingertips unload the passive layer as the jaws open.
_RELEASE_REBOUND_RAD = 0.035


@dataclass(frozen=True)
class _Pinch:
    pregrasp: np.ndarray
    path: tuple[np.ndarray, ...]
    yaw_degrees: float


def run_d2(
    controller, data, command, advance, cube_layers, before, *,
    center_hint=None, first_yaw_degrees=10.0, verify_after_release=False,
) -> dict:
    """Execute D2 while preserving the live state and verifying each D independently.

    Arrive with the D layer selected, the left hand holding the lower layers at
    the calibrated workcell, and the right hand in an open observation pose.
    The caller's advance callback must enforce both requested support gates
    before each step and return the phase's contact counters.
    Use first_yaw_degrees=0 when the workcell alignment already includes the yaw.
    With verify_after_release, compensate for closure and rebound and capture
    the final view after clearing the right hand for the next skill.
    The calibrated contact coefficients stay in effect for the live grip.
    """
    trial = _D2Turn(controller, data, command, advance, cube_layers)
    try:
        trial.run(before, center_hint, first_yaw_degrees, verify_after_release)
    except (ValueError, RuntimeError) as error:
        trial.report["reason"] = str(error)
    finally:
        controller.turn_in_progress = False
    return trial.report


class _D2Turn:
    def __init__(self, controller, data, command, advance, layers):
        self.controller = controller
        self.model = controller.model
        self.pickup = controller.pickup
        self.data = data
        self.command = command
        self.advance = advance
        self.layers = layers
        self.hinge = self.model.joint(HINGE_NAME)
        self.decoder = RGBDFaceletDecoder(max_face_plane_error_m=0.0025)
        self.report = {
            "move": "D2", "success": False, "reason": None, "stage": "validate_start", "quarters": [],
            "phases": {}, "observation_attempts": [],
        }

    def run(self, before, center_hint, first_yaw_degrees, verify_after_release):
        if self.layers.active_face != "D" or self.layers.data is not self.data:
            raise ValueError("D2 requires the active D layer on the live cube")
        if self.layers.model is not self.model or not validate_facelets(before):
            raise ValueError("D2 requires the verified canonical start state")
        mujoco.mj_forward(self.model, self.data)
        if self.layers.facelets() != before:
            raise ValueError("D2 start geometry disagrees with the verified state")

        initial = self._capture(center_hint)
        center, orientation = self._checked_pose(initial, before)
        initial_axis = orientation[:, 2]
        initial_angle, initial_speed = self._hinge_state()
        if (
            initial_axis[2] <= 0.8
            or abs(math.remainder(initial_angle, math.pi / 2)) >= _ANGLE_TOLERANCE_RAD
            or abs(initial_speed) >= _SETTLED_SPEED_RAD_S
        ):
            raise ValueError("D2 requires a settled D layer facing up")

        self.data.eq_active[self.model.equality(LAYER_LOCK).id] = False
        for tip, index in self.controller.tip_index.items():
            self.model.geom_friction[tip, 0] = 2.0
            if index < 2:
                self.model.geom_friction[tip, 1] = 0.12
        self.report["stage"] = "first_turn_yaw"
        if first_yaw_degrees:
            self._yaw_for_first_turn(center, orientation, first_yaw_degrees)
        for tip, index in self.controller.tip_index.items():
            if index < 2:
                self.model.geom_friction[tip, 1] = 0.015

        self.report["stage"] = "first_turn_pregrasp_plan"
        first_pose = self._capture(center_hint if center_hint is not None else initial.cube_center_world)
        center, orientation = self._checked_pose(first_pose, before)
        axis = orientation[:, 2]
        if initial_axis @ axis < math.cos(math.radians(2.0)):
            raise ValueError("D axis shifted while reorienting the held cube")

        # In the D-rebased body, +Y equals the negative canonical Y axis.
        first_closing = orientation[:, 1]
        first_plan = self._plan_pinch(center, axis, first_closing, sweep=-1.50)
        self.report["pinch_yaw_degrees"] = [first_plan.yaw_degrees]
        first_view = self.command[self.pickup.arm_qpos].copy()
        self.report["stage"] = "first_turn_transit_and_spin"
        self._move_to_pregrasp("first_D", first_plan)
        self._spin("first_D", first_plan)
        self.controller.turn_in_progress = False
        after_first, first_read = self._verify_quarter(
            before, initial_angle, center, require_settled=False,
        )
        self.controller.turn_in_progress = True
        self.report["stage"] = "first_turn_settle"
        self._arm_phase("first_D_settle", 0.3, first_plan.path[-1], jaw=SERVO_CLOSE_RAD, both=True)
        self.controller.turn_in_progress = False
        self.report["stage"] = "verify_first_quarter"
        self._verify_quarter(before, initial_angle, center, quarter=self.report["quarters"][-1])
        self.report["stage"] = "clear_first_turn_hand"
        self._clear_right_hand(first_plan, first_view)

        self.report["stage"] = "observe_second_turn_pose"
        second_pose = self._observe_second_pose(first_read.cube_center_world)
        second_center, second_orientation = self._checked_pose(second_pose, after_first)
        second_axis = second_orientation[:, 2]
        closing = first_closing - second_axis * (first_closing @ second_axis)
        closing /= np.linalg.norm(closing)
        second_plan = self._plan_pinch(
            second_center, second_axis, closing, sweep=-1.427, previous_seed=first_plan.path[0],
        )
        second_start_angle = initial_angle + self.report["quarters"][0]["angle_rad"]
        if verify_after_release:
            second_start_angle, second_start_speed = self._hinge_state()
            if (
                abs(second_start_angle - initial_angle + math.pi / 2) >= _ANGLE_TOLERANCE_RAD
                or abs(second_start_speed) >= _SETTLED_SPEED_RAD_S
            ):
                raise ValueError("D layer did not settle after the first release")
            second_view = self.command[self.pickup.arm_qpos].copy()
            # Synchronize the visual pose and the holding wrist before transit.
            second_center, second_orientation = self._checked_pose(self._capture(second_center), after_first)
            left_position = self.data.xpos[self.controller.left_base]
            left_rotation = self.data.xmat[self.controller.left_base].reshape(3, 3)
            center_in_wrist = left_rotation.T @ (second_center - left_position)
            axis_in_wrist = left_rotation.T @ second_orientation[:, 2]
        self.report["pinch_yaw_degrees"].append(second_plan.yaw_degrees)
        self.report["stage"] = "second_turn_transit_and_spin"
        self._move_to_pregrasp("second_D", second_plan)
        for tip in self.controller.tip_index:
            self.model.geom_friction[tip, 0] = 2.5
        self.controller.turn_in_progress = True
        if verify_after_release:
            self._close_pinch("second_D", second_plan)
            second_plan, second_center = self._compensate_second_pinch(
                second_plan, center_in_wrist, axis_in_wrist, second_start_angle,
            )
            self._sweep("second_D", second_plan)
        else:
            self._spin("second_D", second_plan)
        self.report["stage"] = "second_turn_settle"
        self._arm_phase("second_D_settle", 0.3, second_plan.path[-1], jaw=SERVO_CLOSE_RAD, both=True)
        if verify_after_release:
            self.report["stage"] = "second_turn_clear_for_rgbd"
            self._clear_right_hand(second_plan, second_view, prefix="second_D")
            target = self.controller._plan_right_observation(
                self.data, self.command, second_center, (-90.0, 45.0), 0.18,
            )
            self._arm_phase("second_D_postturn_camera", 1.4, target)
            self._arm_phase("second_D_postturn_camera_hold", 0.4, target)
            second_center = None
        self.report["stage"] = "verify_second_quarter"
        expected, final_read = self._verify_quarter(after_first, second_start_angle, second_center)
        final_angle, final_speed = self._hinge_state()

        # Also check the compound action from the original visual reading.
        if (
            verify_turn_facelets(before, "D2", final_read.partial_facelets) != expected
            or abs(final_angle - initial_angle + math.pi) >= _ANGLE_TOLERANCE_RAD
            or abs(final_speed) >= _SETTLED_SPEED_RAD_S
        ):
            raise ValueError("D2 final detent or visual verification failed")
        self.report.update(success=True, expected_facelets=expected, angle_rad=final_angle - initial_angle)
        self.report["stage"] = "complete"

    def _yaw_for_first_turn(self, center, orientation, yaw_degrees):
        model, data = self.model, self.data
        rotation = Rotation.from_rotvec(orientation[:, 2] * math.radians(yaw_degrees)).as_matrix()
        wrist_position = data.xpos[self.controller.left_base]
        wrist_orientation = data.xmat[self.controller.left_base].reshape(3, 3)
        target = self.command.copy()
        target[self.controller.left_qpos] = _solve_wrist(
            model, copy(data), self.controller.left_arm, self.controller.left_base,
            center + rotation @ (wrist_position - center), rotation @ wrist_orientation,
            data.qpos[self.controller.left_qpos],
        )
        self.controller._check_carry_path(
            data, self.command, target, {"center_world_m": center, "rotation_world": orientation},
        )
        self._phase("D_workcell_yaw", 2.0, target)

    def _plan_pinch(self, center, axis, closing, *, sweep, previous_seed=None):
        from scripts.run_g2_layered_tabletop import (
            MOTION_TURN_WSL_RIGHT_SEED_RAD,
            RIGHT_TRANSIT_RAD,
            TURN_RIGHT_SEED_RAD,
        )

        right_current = self.data.qpos[self.pickup.arm_qpos]
        seeds = (TURN_RIGHT_SEED_RAD, right_current, MOTION_TURN_WSL_RIGHT_SEED_RAD, RIGHT_TRANSIT_RAD)
        angles = (0.0,)
        if previous_seed is not None:
            seeds = (previous_seed, self.command[self.pickup.arm_qpos], TURN_RIGHT_SEED_RAD, MOTION_TURN_WSL_RIGHT_SEED_RAD)
            angles = (0.0, -5.0, 5.0, -10.0, 10.0, -15.0, 15.0, 90.0, -90.0, 180.0)
        pivot = center + 0.026 * axis
        tilt = math.radians(30.0)
        proxy = copy(self.data)

        def solve(position, orientation, seed):
            return _solve_wrist(
                self.model, proxy, self.pickup.arm_ids, self.pickup.base, position, orientation, seed,
            )

        for yaw in angles:
            jaws = Rotation.from_rotvec(axis * math.radians(yaw)).apply(closing)
            approach = -axis * math.cos(tilt) + np.cross(jaws, -axis) * math.sin(tilt)
            orientation = np.column_stack((np.cross(jaws, approach), jaws, approach))
            wrist_offset = 0.0015 * jaws - 0.143 * approach
            for seed in seeds:
                try:
                    contact = solve(pivot + wrist_offset, orientation, seed)
                    path = [contact]
                    for angle in np.linspace(0.0, sweep, 11)[1:]:
                        turn = Rotation.from_rotvec(axis * angle).as_matrix()
                        path.append(solve(pivot + turn @ wrist_offset, turn @ orientation, path[-1]))
                    ready = solve(pivot + 0.0015 * jaws - 0.188 * approach, orientation, contact)
                except ValueError:
                    continue
                return _Pinch(ready, tuple(path), yaw)
        raise ValueError("D pinch does not have a complete wrist IK path")

    def _move_to_pregrasp(self, prefix, pinch):
        # The calibrated upper waypoint is held twice through the approach.
        route = (*_RIGHT_TRANSIT_RAD, _RIGHT_TRANSIT_RAD[-1], pinch.pregrasp)
        for index, angles in enumerate(route, 1):
            self.controller._check_right_observation_path(self.data, self.command, angles)
            self._arm_phase(f"{prefix}_transit_{index}", 1.2 if index < 4 else 0.85, angles)

    def _spin(self, prefix, pinch):
        self._close_pinch(prefix, pinch)
        self._sweep(prefix, pinch)

    def _close_pinch(self, prefix, pinch):
        self._arm_phase(f"{prefix}_approach", 0.85, pinch.path[0])
        self.controller.turn_in_progress = True
        self._arm_phase(f"{prefix}_close", 1.8, pinch.path[0], jaw=SERVO_CLOSE_RAD)
        self._arm_phase(f"{prefix}_hold", 0.4, pinch.path[0], jaw=SERVO_CLOSE_RAD, both=True)

    def _sweep(self, prefix, pinch):
        for index, angles in enumerate(pinch.path[1:], 1):
            self._arm_phase(f"{prefix}_spin_{index}", 0.28, angles, jaw=SERVO_CLOSE_RAD, both=True)

    def _compensate_second_pinch(self, pinch, center_in_wrist, axis_in_wrist, start_angle):
        mujoco.mj_forward(self.model, self.data)
        wrist = self.controller.left_base
        left_rotation = self.data.xmat[wrist].reshape(3, 3)
        center = self.data.xpos[wrist] + left_rotation @ center_in_wrist
        axis = left_rotation @ axis_in_wrist
        closed_angle, _ = self._hinge_state()
        target_angle = start_angle - math.pi / 2 - _RELEASE_REBOUND_RAD
        remaining = target_angle - closed_angle
        if not -math.pi < remaining < 0.0:
            raise ValueError("D layer moved outside the expected range during closure")
        self.report["second_close_compensation"] = {
            "initial_detent_rad": start_angle,
            "close_angle_rad": closed_angle,
            "remaining_sweep_rad": remaining,
            "target_detent_rad": target_angle,
            "center_from_left_wrist_m": center.tolist(),
        }

        right_position = self.data.xpos[self.pickup.base].copy()
        right_rotation = self.data.xmat[self.pickup.base].reshape(3, 3).copy()
        path = [self.data.qpos[self.pickup.arm_qpos].copy()]
        proxy = copy(self.data)
        for angle in np.linspace(0.0, remaining, 11)[1:]:
            rotation = Rotation.from_rotvec(axis * angle).as_matrix()
            path.append(_solve_wrist(
                self.model, proxy, self.pickup.arm_ids, self.pickup.base,
                center + rotation @ (right_position - center), rotation @ right_rotation, path[-1],
            ))
        return _Pinch(pinch.pregrasp, tuple(path), pinch.yaw_degrees), center

    def _clear_right_hand(self, pinch, view, *, prefix="first_D"):
        self._arm_phase(f"{prefix}_release", 0.6, pinch.path[-1])
        for index, angles in enumerate(reversed(pinch.path[:-1]), 1):
            self._arm_phase(f"{prefix}_retreat_{index}", 0.28, angles)
        self._arm_phase(f"{prefix}_clear", 0.85, pinch.pregrasp)
        route = (_RIGHT_TRANSIT_RAD[-1], *_RIGHT_TRANSIT_RAD[::-1])
        for index, angles in enumerate(route, 1):
            self.controller._check_right_observation_path(self.data, self.command, angles)
            self._arm_phase(f"{prefix}_return_clearance_{index}", 1.0, angles)
        self._arm_phase(f"{prefix}_camera_return", 1.4, view)
        self._arm_phase(f"{prefix}_camera_hold", 0.4, view)

    def _observe_second_pose(self, hint):
        observation = self._capture(hint)
        self.report["observation_attempts"].append({"source": "initial_view", "reason": observation.reason})
        if observation.cube_rotation_world is not None:
            return observation
        for index, (angles, distance) in enumerate(_CAMERA_ORBIT, 1):
            attempt = {"angles_degrees": angles, "distance_m": distance}
            self.report["observation_attempts"].append(attempt)
            try:
                target = self.controller._plan_right_observation(self.data, self.command, hint, angles, distance)
            except ValueError as error:
                attempt["reason"] = str(error)
                continue
            self._arm_phase(f"second_D_camera_orbit_{index}", 1.4, target)
            self._arm_phase(f"second_D_camera_hold_{index}", 0.4, target)
            observation = self._capture(hint)
            attempt.update(reason=observation.reason, time_s=float(self.data.time))
            if observation.cube_rotation_world is not None:
                return observation
        raise ValueError(observation.reason or "D pose is unavailable after the camera orbit")

    def _verify_quarter(self, before, initial_angle, center_hint, *, quarter=None, require_settled=True):
        angle, speed = self._hinge_state()
        reported_angle = angle - initial_angle
        if quarter is None:
            quarter = {
                "move": "D", "angle_rad": reported_angle,
                "angular_speed_rad_s": speed, "verified": False,
            }
            self.report["quarters"].append(quarter)
        else:
            quarter.update(angle_rad=reported_angle, angular_speed_rad_s=speed)
        observation = self._capture(center_hint)
        vision = {
            "status": observation.status, "verified": False, "reason": observation.reason,
            "partial_facelets": observation.partial_facelets, "known_facelets": 0,
            "center_world_m": observation.cube_center_world, "rotation_world": observation.cube_rotation_world,
            "time_s": float(self.data.time),
        }
        quarter["post_turn_vision"] = vision
        self.report["post_turn_vision"] = vision
        if observation.partial_facelets is None:
            raise ValueError(observation.reason or "D post-turn wrist vision is unavailable")
        try:
            expected = verify_turn_facelets(before, "D", observation.partial_facelets)
        except ValueError as error:
            vision["reason"] = str(error)
            raise
        vision.update(verified=True, known_facelets=54 - observation.partial_facelets.count("?"))
        if (
            abs(reported_angle + math.pi / 2) >= _ANGLE_TOLERANCE_RAD
            or self.layers.facelets() != expected
            or (require_settled and abs(speed) >= _SETTLED_SPEED_RAD_S)
        ):
            raise ValueError("D quarter detent or sticker geometry disagrees with wrist vision")
        if require_settled:
            quarter.update(verified=True, expected_facelets=expected)
        else:
            quarter["pre_settle_vision"] = vision
        return expected, observation

    def _checked_pose(self, observation, expected):
        if observation.cube_rotation_world is None or observation.cube_center_world is None:
            raise ValueError(observation.reason or "D wrist pose is unavailable")
        partial = observation.partial_facelets
        if partial is None or not any(cell != "?" for cell in partial) or any(
            observed not in ("?", actual) for observed, actual in zip(partial, expected, strict=True)
        ):
            raise ValueError("D wrist vision disagrees with the prior verified state")
        return np.asarray(observation.cube_center_world), self.layers.body_rotation(np.asarray(observation.cube_rotation_world))

    def _capture(self, hint):
        mujoco.mj_forward(self.model, self.data)
        with mujoco.Renderer(self.model, width=640, height=480) as renderer:
            views, _ = _capture_wrist_views(self.model, self.data, renderer, None, self.data.time)
        return self.decoder.decode_multiview(views, cube_center_hint_world=hint)

    def _hinge_state(self):
        return float(self.data.qpos[self.hinge.qposadr[0]]), float(self.data.qvel[self.hinge.dofadr[0]])

    def _arm_phase(self, name, duration, angles, *, jaw=OPEN_ANGLE_RAD, both=False):
        target = self.command.copy()
        target[self.pickup.arm_qpos], target[self.pickup.master_qpos] = angles, jaw
        torque = _TORQUE_NM if jaw == SERVO_CLOSE_RAD else SERVO_TORQUE_LIMIT_NM
        self._phase(name, duration, target, both=both, torque=torque)

    def _phase(self, name, duration, target, *, both=False, torque=SERVO_TORQUE_LIMIT_NM):
        evidence = self.advance(name, duration, target, require_left=True, require_right=both, right_torque_limit=torque)
        self.report["phases"][name] = evidence
        samples = round(duration / self.model.opt.timestep)
        if (
            evidence["samples"] != samples or evidence["left_bilateral_samples"] != samples
            or (both and evidence["right_bilateral_samples"] != samples)
            or evidence["table_samples"] or evidence["collision_pairs"]
        ):
            raise ValueError(f"{name}_support_or_clearance_unverified")
        self.command[:] = target
