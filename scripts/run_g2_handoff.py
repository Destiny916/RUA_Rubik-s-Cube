"""Run a contact-verified right-to-left cube handoff on the MuJoCo G2."""

from __future__ import annotations

import argparse
from copy import copy
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from cube_facelets_vision import RGBDFaceletDecoder
from scripts.compare_g2_grasp_contact import (
    GraspTrial,
    OPEN_ANGLE_RAD,
    SERVO_CLOSE_RAD,
    SERVO_TORQUE_LIMIT_NM,
    _load_motion_checkpoint,
    _target_pose,
    configure_gripper_dynamics,
)
from scripts.run_mujoco_scenario import _capture_wrist_views


LEFT_PREGRASP_RAD = np.array([0.528648, -1.690654, -0.402450, -1.422019, -0.745418, 0.349823, 1.291395])
LEFT_GRASP_SEED_RAD = np.array([0.350495, -1.715382, -0.343869, -1.099942, -0.881283, 0.168568, 1.140911])
# Each approach pairs a viewing position with a tested left-wrist orientation.
LEFT_APPROACHES = {
    "nominal": ((0.0, 0.0, 0.0), 0.0, 0.164),
    "lower": ((-0.030, 0.040, 0.035), math.radians(20.0), 0.164),
    "higher": ((-0.030, 0.040, 0.050), math.radians(24.0), 0.167),
}
MIN_CONTACT_N = 0.1


def _arm_geoms(model: mujoco.MjModel, side: str) -> set[int]:
    return {
        geom.id for geom in (model.geom(i) for i in range(model.ngeom))
        if geom.name.startswith((f"arm_{side}_", f"gripper_{side}_")) and geom.name.endswith("_collision")
    }


def _solve_wrist(model, proxy, joints, wrist, position, orientation, seed):
    addresses = model.jnt_qposadr[joints]
    lower, upper = model.jnt_range[joints].T

    def error(angles):
        proxy.qpos[addresses] = angles
        mujoco.mj_kinematics(model, proxy)
        actual = proxy.xmat[wrist].reshape(3, 3)
        return np.r_[
            proxy.xpos[wrist] - position,
            0.15 * Rotation.from_matrix(orientation @ actual.T).as_rotvec(),
        ]

    fit = least_squares(error, np.clip(seed, lower, upper), bounds=(lower, upper), max_nfev=100)
    if np.linalg.norm(fit.fun) > 0.002:
        raise ValueError("handoff wrist pose is outside the tested workspace")
    return fit.x


class HandoffTrial:
    """Continue a verified pickup in the same simulation without resetting the cube."""

    def __init__(
        self, pickup: GraspTrial, preferred_observation: str = "nominal", *, approaches=None,
    ):
        self.pickup = pickup
        self.model = pickup.model
        self.approaches = LEFT_APPROACHES if approaches is None else approaches
        self.observation_order = (
            preferred_observation, *(name for name in self.approaches if name != preferred_observation)
        )
        self.observation_waypoints = ()
        model = self.model
        self.left_arm = [model.joint(f"idx{21 + i}_arm_l_joint{i + 1}").id for i in range(7)]
        self.left_qpos = model.jnt_qposadr[self.left_arm]
        self.left_base = model.body("gripper_l_base_link").id
        self.left_jaw = int(model.jnt_qposadr[model.joint("idx31_gripper_l_inner_joint1").id])
        self.left_geoms = _arm_geoms(model, "l")
        self.right_geoms = _arm_geoms(model, "r")
        self.tip_index = {
            model.geom(f"gripper_{side}_{finger}_link4_collision").id: i
            for i, (side, finger) in enumerate(
                (("l", "inner"), ("l", "outer"), ("r", "inner"), ("r", "outer"))
            )
        }
        self.cube_body = model.geom_bodyid[pickup.cube_geom]
        self.gripper_bases = {model.geom(f"gripper_{side}_base_link_collision").id for side in ("l", "r")}

    def _left_path_clear(self, proxy, start, goal):
        model = self.model
        obstacles = self.right_geoms | self.pickup.cube_contact_geoms | {self.pickup.table_geom}
        for fraction in np.linspace(0, 1, 17):
            proxy.qpos[self.left_qpos] = start + fraction * (goal - start)
            mujoco.mj_kinematics(model, proxy)
            if any(
                mujoco.mj_geomDistance(model, proxy, left, other, 0.15, None) < 0.001
                for left in self.left_geoms for other in obstacles
            ):
                return False
        return True

    def _plan_left_observation(self, proxy, offset):
        start = proxy.qpos[self.left_qpos].copy()
        pregrasp = LEFT_PREGRASP_RAD
        if any(offset):
            proxy.qpos[self.left_qpos] = LEFT_PREGRASP_RAD
            mujoco.mj_kinematics(self.model, proxy)
            position = proxy.xpos[self.left_base] + offset
            orientation = proxy.xmat[self.left_base].reshape(3, 3).copy()
            pregrasp = _solve_wrist(
                self.model, proxy, self.left_arm, self.left_base, position, orientation, LEFT_PREGRASP_RAD
            )
        if not self._left_path_clear(proxy, start, pregrasp):
            raise ValueError("left_observation_path_blocked")
        return pregrasp

    def _plan_left_grasp(self, data, vision, heading, standoff):
        if vision.cube_center_world is None or vision.cube_rotation_world is None:
            raise ValueError("left_pregrasp_cube_pose_unavailable")
        closing = -np.asarray(vision.cube_rotation_world)[:, 2]
        forward = np.array([math.cos(heading), math.sin(heading), 0.0])
        approach = forward - closing * np.dot(closing, forward)
        norm = np.linalg.norm(approach)
        if norm < 0.3:
            raise ValueError("held_cube_orientation_outside_handoff_workspace")
        approach /= norm
        orientation = np.column_stack((np.cross(closing, approach), closing, approach))
        position = np.asarray(vision.cube_center_world) - standoff * approach
        proxy = copy(data)
        cube_qpos = self.pickup.cube_qpos
        proxy.qpos[cube_qpos : cube_qpos + 7] = [
            *vision.cube_center_world,
            *np.roll(Rotation.from_matrix(vision.cube_rotation_world).as_quat(), 1),
        ]
        grasp = _solve_wrist(
            self.model, proxy, self.left_arm, self.left_base, position, orientation, LEFT_GRASP_SEED_RAD
        )
        if not self._left_path_clear(proxy, data.qpos[self.left_qpos], grasp):
            raise ValueError("left_grasp_path_blocked")
        return grasp

    def _position_servos(self):
        actuators = self.pickup._configure_position_actuators()
        joints = self.model.actuator_trnid[actuators, 0]
        return actuators, self.model.jnt_qposadr[joints], self.model.jnt_dofadr[joints]

    def _advance_phase(
        self, data, command, label, duration, goal, servo, *, require_left=False, require_right=False,
        right_torque_limit=SERVO_TORQUE_LIMIT_NM, allow_table_support=False,
    ):
        model, pickup = self.model, self.pickup
        actuators, actuator_qpos, actuator_dofs = servo
        samples = round(duration / model.opt.timestep)
        if samples < 1:
            raise ValueError("contact phase must span at least one integration step")
        both_hands = left_only = left_samples = right_samples = table_samples = unsupported_samples = 0
        peak_force = 0.0
        collisions = set()
        min_height = float("inf")
        # Measure against each wrist so either hand can provide core support.
        wrists = [self.left_base, pickup.base]
        max_slip = np.zeros(2)

        def support(force, table):
            left = bool(np.all(force[:2] > MIN_CONTACT_N))
            right = bool(np.all(force[2:] > MIN_CONTACT_N))
            if require_left or require_right:
                return left, right, (left or not require_left) and (right or not require_right)
            return left, right, left or right or (allow_table_support and table)

        for step in range(1, samples + 1):
            progress = step / samples
            target = command + (goal - command) * (progress * progress * (3.0 - 2.0 * progress))
            data.ctrl[actuators] = target[actuator_qpos]
            data.qfrc_applied[actuator_dofs] = data.qfrc_bias[actuator_dofs]
            error = target[pickup.master_qpos] - data.qpos[pickup.master_qpos]
            right_effort = 22.0 * error - 0.18 * data.qvel[pickup.master_dof]
            data.qfrc_applied[pickup.master_dof] = np.clip(
                right_effort, -right_torque_limit, right_torque_limit
            )
            mujoco.mj_forward(model, data)
            force, table = self._contacts(data, collisions)
            left, right, supported = support(force, table)
            left_samples += left
            right_samples += right
            both_hands += left and right
            left_only += bool(left and np.all(force[2:] <= MIN_CONTACT_N))
            table_samples += table
            unsupported_samples += bool(not supported)
            peak_force = max(peak_force, float(force.max()))
            min_height = min(min_height, float(data.xpos[self.cube_body, 2]))
            relative = np.einsum(
                "wji,wj->wi", data.xmat[wrists].reshape(2, 3, 3),
                data.xpos[self.cube_body] - data.xpos[wrists],
            )
            if step == 1:
                first_relative = relative
            max_slip = np.maximum(max_slip, np.linalg.norm(relative - first_relative, axis=1))
            if collisions or (table and not allow_table_support) or not supported:
                break
            mujoco.mj_step(model, data)
            if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                raise RuntimeError(f"invalid simulation acceleration in {label}")
        else:
            # Evaluate the endpoint without changing the next phase's servo state.
            endpoint = copy(data)
            mujoco.mj_forward(model, endpoint)
            force, table = self._contacts(endpoint, collisions)
            left, right, supported = support(force, table)
        next_command = goal if step == samples else target
        evidence = {
            "samples": step,
            "four_tip_samples": both_hands,
            "left_bilateral_samples": left_samples,
            "right_bilateral_samples": right_samples,
            "left_only_samples": left_only,
            "table_samples": table_samples,
            "no_bilateral_hand_samples": unsupported_samples,
            "min_cube_height_world_m": min_height,
            "final_cube_position_world_m": data.qpos[pickup.cube_qpos : pickup.cube_qpos + 3].tolist(),
            "peak_fingertip_normal_force_n": peak_force,
            "max_cube_displacement_in_left_wrist_m": float(max_slip[0]),
            "max_cube_displacement_in_right_wrist_m": float(max_slip[1]),
            "collision_pairs": sorted(collisions),
            "end_tip_loads_n": force.tolist(),
            "end_table_contact": bool(table),
            "end_left_bilateral": left,
            "end_right_bilateral": right,
            "end_support_verified": bool(supported),
        }
        reason = None
        if collisions or (table and not allow_table_support):
            reason = f"{label}_collision_or_table_contact"
        elif not supported:
            if require_right and not right:
                reason = f"{label}_lost_right_bilateral_support"
            else:
                reason = f"{label}_lost_bilateral_support"
        return next_command, evidence, reason

    def run(self, data: mujoco.MjData, command: np.ndarray, *, on_left_hold=None) -> dict:
        model, pickup = self.model, self.pickup
        right_qpos = pickup.arm_qpos
        # Vendor collision geoms accept object contacts, but have no arm-arm
        # pairs. Add one dedicated mask bit for opposite-arm contacts.
        model.geom_contype[list(self.left_geoms)] |= 2
        model.geom_conaffinity[list(self.right_geoms)] |= 2
        mujoco.mj_setConst(model, mujoco.MjData(model))
        servo = self._position_servos()
        phases = {}
        observations = {}
        rejected_approaches = []
        continuation = {}
        initial_height = float(data.qpos[pickup.cube_qpos + 2])

        def advance(
            label, duration, goal, *, require_left=False, require_right=False,
            right_torque_limit=SERVO_TORQUE_LIMIT_NM, allow_table_support=False,
        ):
            nonlocal command
            command, phases[label], reason = self._advance_phase(
                data, command, label, duration, goal, servo,
                require_left=require_left, require_right=require_right, right_torque_limit=right_torque_limit,
                allow_table_support=allow_table_support,
            )
            if reason:
                raise ValueError(reason)
            return phases[label]

        def observe(renderer, label):
            mujoco.mj_forward(model, data)
            views, _ = _capture_wrist_views(model, data, renderer, None, data.time)
            result = RGBDFaceletDecoder().decode_multiview(views)
            observations[label] = {
                "time_s": data.time,
                "status": result.status,
                "reason": result.reason,
                "center_world_m": result.cube_center_world,
                "partial_facelets": result.partial_facelets,
            }
            return result

        try:
            with mujoco.Renderer(model, height=480, width=640) as renderer:
                for index, offset in enumerate(self.observation_waypoints, 1):
                    goal = command.copy()
                    goal[self.left_qpos] = self._plan_left_observation(copy(data), offset)
                    label = f"left_view_waypoint_{index}"
                    advance(label, 1.4, goal)
                    observe(renderer, label)
                for index, candidate in enumerate(self.observation_order):
                    offset, heading, standoff = self.approaches[candidate]
                    label = "left_pregrasp" if index == 0 else f"left_pregrasp_{index + 1}"
                    try:
                        pregrasp = self._plan_left_observation(copy(data), offset)
                    except ValueError as error:
                        rejected_approaches.append({"candidate": candidate, "reason": str(error)})
                        continue
                    goal = command.copy()
                    goal[self.left_qpos] = pregrasp
                    advance(label, 1.4, goal)
                    vision = observe(renderer, label)
                    try:
                        grasp = self._plan_left_grasp(data, vision, heading, standoff)
                    except ValueError as error:
                        rejected_approaches.append({"candidate": candidate, "reason": str(error)})
                        continue
                    break
                else:
                    raise ValueError("no_clear_left_approach_with_cube_pose")

                goal = command.copy()
                goal[self.left_qpos] = grasp
                advance("left_approach", 0.8, goal)
                goal = command.copy()
                goal[self.left_jaw] = SERVO_CLOSE_RAD
                advance("left_close", 1.0, goal)
                advance("shared_hold", 0.4, goal)
                overlap = phases["shared_hold"]
                if overlap["four_tip_samples"] != overlap["samples"]:
                    raise ValueError("left_hand_contact_not_confirmed")

                proxy = copy(data)
                mujoco.mj_kinematics(model, proxy)
                right_rotation = proxy.xmat[pickup.base].reshape(3, 3).copy()
                wrist_position = proxy.xpos[pickup.base].copy()
                for distance in (0.065, 0.045):
                    retreat = wrist_position - distance * right_rotation[:, 2]
                    try:
                        right_target = _solve_wrist(
                            model, proxy, pickup.arm_ids, pickup.base, retreat, right_rotation, command[right_qpos]
                        )
                    except ValueError:
                        continue
                    break
                else:
                    raise ValueError("right_retreat_outside_workspace")
                goal = command.copy()
                goal[pickup.master_qpos] = OPEN_ANGLE_RAD
                advance("right_release", 0.6, goal)
                goal = command.copy()
                goal[right_qpos] = right_target
                advance("right_retreat", 0.7, goal)
                advance("left_hold", 0.8, goal)
                observe(renderer, "left_hold")
                for phase in ("right_retreat", "left_hold"):
                    evidence = phases[phase]
                    if evidence["left_only_samples"] != evidence["samples"]:
                        raise ValueError("left_hand_hold_not_confirmed")
                if on_left_hold is not None:
                    continuation = on_left_hold(data, command, advance)
        except ValueError as error:
            return {
                "handoff_succeeded": False, "reason": str(error), "phases": phases,
                "observations": observations, "rejected_approaches": rejected_approaches,
            }

        return {
            "handoff_succeeded": True,
            **continuation,
            "pre_handoff_cube_height_world_m": initial_height,
            "left_observation_joint_target_rad": pregrasp.tolist(),
            "left_approach_heading_rad": heading,
            "left_grasp_standoff_m": standoff,
            "right_retreat_distance_m": distance,
            "left_observation_approach": candidate,
            "rejected_approaches": rejected_approaches,
            "phases": phases,
            "observations": observations,
        }

    def _contacts(self, data, collisions):
        model, pickup = self.model, self.pickup
        force = np.zeros(4)
        wrench = np.zeros(6)
        table = False
        arm_geoms = self.left_geoms | self.right_geoms
        for index in range(data.ncon):
            first, second = map(int, data.contact[index].geom)
            pair = {first, second}
            if (
                (pair & self.left_geoms and pair & self.right_geoms)
                or (pickup.table_geom in pair and pair & arm_geoms)
                or (pair & pickup.cube_contact_geoms and pair & self.gripper_bases)
            ):
                collisions.add("/".join(sorted(model.geom(i).name for i in pair)))
            if first in pickup.cube_contact_geoms and second not in pickup.cube_contact_geoms:
                other = second
            elif second in pickup.cube_contact_geoms and first not in pickup.cube_contact_geoms:
                other = first
            else:
                continue
            if other == pickup.table_geom:
                table = True
            if other in self.tip_index:
                mujoco.mj_contactForce(model, data, index, wrench)
                force[self.tip_index[other]] += wrench[0]
        return force, table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("scenario_report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--preferred-observation", choices=LEFT_APPROACHES, default="nominal",
        help="Check this left-wrist observation pose first. All candidates still require clearance and RGB-D pose.",
    )
    args = parser.parse_args()
    manifest = json.loads(args.scene.with_suffix(".json").read_text(encoding="utf-8"))
    scenario = json.loads(args.scenario_report.read_text(encoding="utf-8"))
    if any(scenario[key] != manifest[key] for key in ("mode", "seed", "facelets_urfdlb")):
        parser.error("the wrist report does not match the scenario manifest")
    center, rotation, reference = _target_pose(scenario)
    checkpoint = None
    if scenario["mode"] == "motion_then_stop":
        checkpoint = _load_motion_checkpoint(args.scene, scenario, reference)
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    pickup = GraspTrial(model)
    configure_gripper_dynamics(model)
    plan = pickup.plan(center, rotation, dynamic_arm=True)
    handoff = HandoffTrial(pickup, args.preferred_observation)
    result = pickup.run(
        plan, servo=True, dynamic_arm=True, cube_checkpoint=checkpoint, on_hold=handoff.run
    )
    result.update({
        "scene_seed": scenario["seed"],
        "scene_mode": scenario["mode"],
        "pickup_observation_ref": reference,
    })
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["handoff_succeeded"], result.get("reason", "left hand held the cube after the right hand retreated"))
    if not result["handoff_succeeded"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
