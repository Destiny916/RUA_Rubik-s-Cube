"""Compare prescribed trajectories and dynamic servos on a vision-guided G2 grasp."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from hashlib import sha256
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scripts.convert_g2_to_mjcf import _set_initial_joint_positions


OPEN_ANGLE_RAD = -0.65
PRESCRIBED_CLOSE_RAD = -0.325
SERVO_CLOSE_RAD = -0.25
SERVO_TORQUE_LIMIT_NM = 1.0
RIGHT_ARM = tuple(f"idx{61 + n}_arm_r_joint{n + 1}" for n in range(7))
# Nominal branch found from the G2 home pose for the documented seed-41 scene.
GRASP_IK_SEED_RAD = np.array([0.0165, -1.5742, 0.3591, -0.792, -0.4901, 0.7311, 0.9957])
DYNAMIC_GRASP_IK_SEED_RAD = np.array([0.19012, -1.67176, 0.18335, -0.49946, -0.21868, 0.58902, 1.13220])
# Alternate right-arm elbow and wrist configuration from the workspace sweep.
ALTERNATE_GRASP_IK_SEED_RAD = np.array([0.17172, -1.73980, 0.30099, -0.42603, -0.41250, 0.23089, 1.17838])


def _target_pose(report: dict) -> tuple[np.ndarray, np.ndarray, str]:
    latest = report["observations"][-1]
    if latest["phase"] != "stopped":
        raise ValueError("the final observation must be from the settled phase")
    observation = latest["target_report"]
    duration = observation["stable_duration_s"]
    if not observation["tracked"] or not math.isfinite(duration) or duration < 0.8:
        raise ValueError("the last wrist RGB-D observation must show at least 0.8 s of stillness")
    pose = observation["target_pose_world"]
    center = np.array(pose["position"], dtype=float)
    quaternion = np.array(pose["orientation_xyzw"], dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("invalid target position")
    if quaternion.shape != (4,) or not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-3):
        raise ValueError("invalid target orientation")
    return center, Rotation.from_quat(quaternion).as_matrix(), observation["observation_ref"]


def _load_motion_checkpoint(
    scene: Path, scenario: dict, observation_ref: str
) -> tuple[np.ndarray, np.ndarray]:
    checkpoint = scenario.get("cube_checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError("rerun the motion scenario to capture a cube checkpoint")
    if checkpoint.get("scene_sha256") != sha256(scene.read_bytes()).hexdigest():
        raise ValueError("the cube checkpoint does not match the scene XML")
    if checkpoint.get("observation_ref") != observation_ref:
        raise ValueError("the cube checkpoint does not match the final RGB-D observation")
    qpos = np.asarray(checkpoint.get("qpos"), dtype=float)
    qvel = np.asarray(checkpoint.get("qvel"), dtype=float)
    if qpos.shape != (7,) or qvel.shape != (6,) or not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise ValueError("invalid cube checkpoint coordinates")
    if not np.isclose(np.linalg.norm(qpos[3:]), 1.0, atol=1e-6):
        raise ValueError("invalid cube checkpoint orientation")
    return qpos, qvel


def configure_gripper_dynamics(model: mujoco.MjModel) -> None:
    """Set the integration and reflected joint properties for the servo trials."""
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.timestep = 0.001
    finger_dofs = [model.jnt_dofadr[i] for i in range(model.njnt) if "_gripper_" in model.joint(i).name]
    model.dof_armature[finger_dofs] = 0.001
    model.dof_damping[finger_dofs] = 0.03
    mujoco.mj_setConst(model, mujoco.MjData(model))


class GraspTrial:
    """Right-arm contact experiment for the pinned G2 scene.

    The free cube is integrated with gravity, the table, and the vendor convex
    finger contacts for both prescribed and servo-driven joint trajectories.
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.home = mujoco.MjData(model)
        _set_initial_joint_positions(model, self.home)
        self.arm_ids = [model.joint(name).id for name in RIGHT_ARM]
        self.arm_qpos = model.jnt_qposadr[self.arm_ids]
        self.base = model.body("gripper_r_base_link").id
        self.cube_geom = model.geom("cube_core_geom").id
        layer_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "layer_contact")
        self.cube_contact_geoms = {self.cube_geom}
        if layer_geom >= 0:
            self.cube_contact_geoms.add(layer_geom)
        self.table_geom = model.geom("table").id
        self.tip_geoms = {
            model.geom(f"gripper_r_{finger}_link4_collision").id: finger
            for finger in ("inner", "outer")
        }
        self.hand_geoms = [
            geom.id for geom in (model.geom(i) for i in range(model.ngeom))
            if geom.name.startswith("gripper_r_") and geom.name.endswith("_collision")
        ]
        cube_joint = model.joint("rubiks_cube_free").id
        self.cube_qpos = int(model.jnt_qposadr[cube_joint])
        self.cube_dof = int(model.jnt_dofadr[cube_joint])
        self.master = model.joint("idx71_gripper_r_inner_joint1").id
        self.master_qpos = int(model.jnt_qposadr[self.master])
        self.master_dof = int(model.jnt_dofadr[self.master])
        self.mimics = [
            (int(model.eq_obj1id[i]), int(model.eq_obj2id[i]), model.eq_data[i, :5].copy())
            for i in range(model.neq)
            if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT
            and model.eq_obj2id[i] >= 0
            and model.joint(model.eq_obj2id[i]).name in {
                "idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1"
            }
        ]
        self.loops = [
            i for i in range(model.neq)
            if model.eq_type[i] == mujoco.mjtEq.mjEQ_CONNECT
            and "_gripper_" in model.equality(i).name
        ]
        if len(self.mimics) != 14 or len(self.loops) != 4:
            raise ValueError("expected the converted Ominipicker mimic and loop constraints")
        self._set_fingers(self.home.qpos, OPEN_ANGLE_RAD)

    def _set_fingers(self, qpos: np.ndarray, right_angle: float) -> None:
        qpos[self.master_qpos] = right_angle
        left = self.model.joint("idx31_gripper_l_inner_joint1").id
        qpos[self.model.jnt_qposadr[left]] = OPEN_ANGLE_RAD
        for joint, source, coefficients in self.mimics:
            joint_address, source_address = self.model.jnt_qposadr[[joint, source]]
            source_offset = qpos[source_address] - self.model.qpos0[source_address]
            qpos[joint_address] = self.model.qpos0[joint_address] + np.polynomial.polynomial.polyval(
                source_offset, coefficients
            )

    def plan(
        self, center: np.ndarray, rotation: np.ndarray, *,
        dynamic_arm: bool = False, dynamic_tilt_rad: float = 0.25,
    ) -> dict[str, np.ndarray]:
        # The proxy cube lives in separate data. Its pose comes only from RGB-D.
        model, proxy = self.model, mujoco.MjData(self.model)
        proxy.qpos[:] = self.home.qpos
        proxy.qpos[self.cube_qpos : self.cube_qpos + 7] = [
            *center, *np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
        ]
        if rotation[2, 2] < 0.98:
            raise ValueError("the grasp trial requires an upright cube")
        closing = -rotation[:, 0]
        if dynamic_arm:
            # A square footprint admits four equivalent grasps. Align the
            # signed closing axis with the right arm's nominal IK branch.
            closing = min(
                (rotation[:, 0], -rotation[:, 0], rotation[:, 1], -rotation[:, 1]),
                key=lambda axis: axis[1],
            )
        down = np.array([0., 0., -1.])
        tilt, clearance = (dynamic_tilt_rad, 0.164) if dynamic_arm else (0.45, 0.142)
        approach = math.cos(tilt) * down + math.sin(tilt) * np.cross(closing, down)
        orientation = np.column_stack((np.cross(closing, approach), closing, approach))
        grasp_position = center - clearance * approach
        lower, upper = model.jnt_range[self.arm_ids].T

        def solve(position: np.ndarray, seed: np.ndarray) -> np.ndarray:
            def error(q: np.ndarray) -> np.ndarray:
                proxy.qpos[self.arm_qpos] = q
                mujoco.mj_kinematics(model, proxy)
                tool = proxy.xmat[self.base].reshape(3, 3)
                rotation_error = Rotation.from_matrix(orientation @ tool.T).as_rotvec()
                return np.concatenate((proxy.xpos[self.base] - position, 0.15 * rotation_error))

            fit = least_squares(error, seed, bounds=(lower, upper), max_nfev=100, gtol=1e-7, ftol=1e-7)
            if np.linalg.norm(fit.fun) > 0.002:
                raise ValueError("the target is outside the right-arm trial workspace")
            return fit.x

        seeds = (
            (DYNAMIC_GRASP_IK_SEED_RAD, ALTERNATE_GRASP_IK_SEED_RAD)
            if dynamic_arm
            else (GRASP_IK_SEED_RAD,)
        )
        for seed in seeds:
            try:
                grasp = solve(grasp_position, seed)
                pregrasp = solve(grasp_position - 0.075 * approach, grasp)
                lift = solve(grasp_position + np.array([0., 0., 0.05]), grasp)
            except ValueError:
                continue
            if self._clear_approach(proxy, pregrasp, grasp):
                return {"pregrasp": pregrasp, "grasp": grasp, "lift": lift}
        raise ValueError("no right-arm grasp with sufficient approach clearance")

    def _clear_approach(self, proxy: mujoco.MjData, pregrasp: np.ndarray, grasp: np.ndarray) -> bool:
        for fraction in np.linspace(0., 1., 17):
            proxy.qpos[self.arm_qpos] = pregrasp + fraction * (grasp - pregrasp)
            mujoco.mj_kinematics(self.model, proxy)
            for geom in self.hand_geoms:
                for obstacle in self.cube_contact_geoms | {self.table_geom}:
                    if mujoco.mj_geomDistance(self.model, proxy, geom, obstacle, 1.0, None) < 0.001:
                        return False
        return True

    def run(
        self,
        plan: dict[str, np.ndarray],
        *,
        servo: bool,
        dynamic_arm: bool = False,
        cube_checkpoint: tuple[np.ndarray, np.ndarray] | None = None,
        data: mujoco.MjData | None = None,
        on_hold: Callable[[mujoco.MjData, np.ndarray], dict] | None = None,
    ) -> dict:
        if on_hold is not None and not dynamic_arm:
            raise ValueError("a held-cube continuation requires dynamic arm control")
        model = self.model
        if data is None:
            data = mujoco.MjData(model)
            data.qpos[:] = self.home.qpos
        elif cube_checkpoint is not None:
            raise ValueError("live physics and a restored cube checkpoint are mutually exclusive")
        elif not dynamic_arm:
            raise ValueError("live physics requires dynamic arm control")
        if cube_checkpoint is not None:
            data.qpos[self.cube_qpos : self.cube_qpos + 7] = cube_checkpoint[0]
            data.qvel[self.cube_dof : self.cube_dof + 6] = cube_checkpoint[1]
        initial_cube_position = data.qpos[self.cube_qpos : self.cube_qpos + 3].tolist()
        data.eq_active[self.loops] = False
        if dynamic_arm:
            if not servo:
                raise ValueError("dynamic arm trial requires torque-limited fingers")
            arm_actuators = self._configure_position_actuators()
            actuator_joints = model.actuator_trnid[arm_actuators, 0]
            actuator_qpos = model.jnt_qposadr[actuator_joints]
            actuator_dofs = model.jnt_dofadr[actuator_joints]
        controlled_joint_ids = [self.master] + [
            joint for joint, source, _ in self.mimics if source == self.master
        ]
        fixed_qpos = np.ones(model.nq, dtype=bool)
        fixed_qvel = np.ones(model.nv, dtype=bool)
        fixed_qpos[self.cube_qpos : self.cube_qpos + 7] = False
        fixed_qvel[self.cube_dof : self.cube_dof + 6] = False
        if servo:
            fixed_qpos[model.jnt_qposadr[controlled_joint_ids]] = False
            fixed_qvel[model.jnt_dofadr[controlled_joint_ids]] = False

        last_qpos = self.home.qpos.copy()
        start_arm = last_qpos[self.arm_qpos].copy()
        start_angle = OPEN_ANGLE_RAD
        closed = SERVO_CLOSE_RAD if servo else PRESCRIBED_CLOSE_RAD
        velocity = np.zeros(model.nv)
        timestep = model.opt.timestep
        phases = {}
        cube_body = model.geom_bodyid[self.cube_geom]
        for label, goal, angle, duration in (
            ("pregrasp", plan["pregrasp"], OPEN_ANGLE_RAD, 1.0),
            ("approach", plan["grasp"], OPEN_ANGLE_RAD, 0.65),
            ("close", plan["grasp"], closed, 1.0),
            ("lift", plan["lift"], closed, 0.9),
            ("hold", plan["lift"], closed, 0.7),
            ("lower", plan["grasp"], closed, 0.9),
            ("release", plan["grasp"], OPEN_ANGLE_RAD, 0.6),
            ("retreat", plan["pregrasp"], OPEN_ANGLE_RAD, 0.65),
        ):
            steps = round(duration / timestep)
            bilateral_samples = 0
            table_samples = 0
            arm_table_contacts: set[str] = set()
            cube_contact_geoms: set[str] = set()
            peak_tip_force = 0.0
            max_arm_error = 0.0
            max_wrist_displacement = 0.0
            for step in range(1, steps + 1):
                fraction = step / steps
                smooth = fraction * fraction * (3 - 2 * fraction)
                command = self.home.qpos.copy()
                command[self.arm_qpos] = start_arm + smooth * (goal - start_arm)
                self._set_fingers(command, start_angle + smooth * (angle - start_angle))
                if dynamic_arm:
                    data.ctrl[arm_actuators] = command[actuator_qpos]
                    data.qfrc_applied[actuator_dofs] = data.qfrc_bias[actuator_dofs]
                else:
                    mujoco.mj_differentiatePos(model, velocity, timestep, last_qpos, command)
                    data.qpos[fixed_qpos] = command[fixed_qpos]
                    data.qvel[fixed_qvel] = velocity[fixed_qvel]
                if servo:
                    force = 22.0 * (command[self.master_qpos] - data.qpos[self.master_qpos])
                    force -= 0.18 * data.qvel[self.master_dof]
                    data.qfrc_applied[self.master_dof] = np.clip(
                        force, -SERVO_TORQUE_LIMIT_NM, SERVO_TORQUE_LIMIT_NM
                    )
                mujoco.mj_forward(model, data)
                forces = self._contact_forces(data, arm_table_contacts, cube_contact_geoms)
                bilateral_samples += min(forces.get(finger, 0.0) for finger in ("inner", "outer")) > 0.1
                table_samples += forces.get("table", 0.0) > 0.1
                peak_tip_force = max(peak_tip_force, forces.get("inner", 0.0), forces.get("outer", 0.0))
                max_arm_error = max(
                    max_arm_error, float(np.max(np.abs(command[self.arm_qpos] - data.qpos[self.arm_qpos])))
                )
                wrist_position = data.xmat[self.base].reshape(3, 3).T @ (
                    data.xpos[cube_body] - data.xpos[self.base]
                )
                if step == 1:
                    initial_wrist_position = wrist_position
                max_wrist_displacement = max(
                    max_wrist_displacement, float(np.linalg.norm(wrist_position - initial_wrist_position))
                )
                position = data.qpos[self.cube_qpos : self.cube_qpos + 3].tolist()
                mujoco.mj_step(model, data)
                if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                    raise RuntimeError(f"invalid simulation acceleration in {label}")
                last_qpos = command
            phases[label] = {
                "position_world_m": position,
                "duration_s": steps * timestep,
                "samples": steps,
                "bilateral_samples": int(bilateral_samples),
                "table_support_samples": int(table_samples),
                "last_contact_normal_forces_n": forces,
                "peak_tip_normal_force_n": peak_tip_force,
                "max_right_arm_tracking_error_rad": max_arm_error,
                "max_cube_displacement_in_wrist_m": max_wrist_displacement,
                "cube_contact_geoms": sorted(cube_contact_geoms),
                "arm_table_contact_geoms": sorted(arm_table_contacts),
            }
            start_arm, start_angle = goal, angle
            if label == "hold" and on_hold is not None:
                height_gain = position[2] - phases["approach"]["position_world_m"][2]
                if (
                    height_gain < 0.035
                    or bilateral_samples != steps
                    or table_samples
                    or arm_table_contacts
                    or "gripper_r_base_link_collision" in cube_contact_geoms
                ):
                    return {"handoff_succeeded": False, "reason": "right_arm_pickup_not_stable"}
                return on_hold(data, command)

        height_gain = phases["hold"]["position_world_m"][2] - phases["approach"]["position_world_m"][2]
        hold, retreat = phases["hold"], phases["retreat"]
        base_contact = any(
            "gripper_r_base_link_collision" in phase["cube_contact_geoms"] for phase in phases.values()
        )
        joint_mode = "torque_limited_fingers" if servo else "prescribed_positions"
        if dynamic_arm:
            joint_mode = "position_servos_and_torque_limited_fingers"
        return {
            "joint_mode": joint_mode,
            "gripper_angle_rad": {"open": OPEN_ANGLE_RAD, "close_target": closed},
            "gripper_torque_limit_nm": SERVO_TORQUE_LIMIT_NM if servo else None,
            "commanded_lift_m": 0.05,
            "initial_simulated_cube_position_world_m": initial_cube_position,
            "held_height_above_start_m": height_gain,
            "gripper_base_contact": base_contact,
            "bilateral_lift_and_release": (
                height_gain >= 0.035
                and hold["bilateral_samples"] == hold["samples"]
                and hold["table_support_samples"] == 0
                and set(retreat["last_contact_normal_forces_n"]) == {"table"}
                and not base_contact
                and not any(phase["arm_table_contact_geoms"] for phase in phases.values())
            ),
            "phases": phases,
        }

    def _configure_position_actuators(self) -> np.ndarray:
        """Configure existing joint motors as bounded MuJoCo position servos."""
        model = self.model
        actuators = []
        for actuator_id in range(model.nu):
            joint_id = model.actuator_trnid[actuator_id, 0]
            if joint_id == self.master:
                continue
            if model.actuator_trntype[actuator_id] != mujoco.mjtTrn.mjTRN_JOINT:
                raise ValueError("expected joint actuators on the G2 model")
            joint_name = model.joint(joint_id).name
            if "_body_" in joint_name:
                kp, kv, limit = 1000.0, 44.0, 150.0
            elif "_gripper_" in joint_name:
                kp, kv, limit = 18.0, 0.18, 1.0
            else:
                kp, kv, limit = 800.0, 35.0, 90.0
            model.actuator_gaintype[actuator_id] = mujoco.mjtGain.mjGAIN_FIXED
            model.actuator_biastype[actuator_id] = mujoco.mjtBias.mjBIAS_AFFINE
            model.actuator_gainprm[actuator_id, 0] = kp
            model.actuator_biasprm[actuator_id, :3] = [0.0, -kp, -kv]
            model.actuator_forcelimited[actuator_id] = True
            model.actuator_forcerange[actuator_id] = [-limit, limit]
            actuators.append(actuator_id)
        return np.array(actuators, dtype=int)

    def _contact_forces(
        self, data: mujoco.MjData, arm_table_contacts: set[str], cube_contact_geoms: set[str]
    ) -> dict[str, float]:
        forces: dict[str, float] = {}
        wrench = np.zeros(6)
        for i in range(data.ncon):
            first, second = data.contact[i].geom
            if self.table_geom in (first, second):
                other = second if first == self.table_geom else first
                name = self.model.geom(other).name
                if name.startswith(("arm_", "gripper_")):
                    arm_table_contacts.add(name)
            if first in self.cube_contact_geoms and second not in self.cube_contact_geoms:
                other = second
            elif second in self.cube_contact_geoms and first not in self.cube_contact_geoms:
                other = first
            else:
                continue
            name = self.model.geom(other).name
            cube_contact_geoms.add(name)
            label = self.tip_geoms.get(other, name)
            mujoco.mj_contactForce(self.model, data, i, wrench)
            forces[label] = forces.get(label, 0.0) + float(wrench[0])
        return forces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("scenario_report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.scene.with_suffix(".json").read_text(encoding="utf-8"))
    scenario = json.loads(args.scenario_report.read_text(encoding="utf-8"))
    if any(scenario[key] != manifest[key] for key in ("mode", "seed", "facelets_urfdlb")):
        parser.error("the scenario report does not match the scene manifest")
    motion = scenario["mode"] == "motion_then_stop"
    try:
        center, rotation, reference = _target_pose(scenario)
        checkpoint = _load_motion_checkpoint(args.scene, scenario, reference) if motion else None
    except ValueError as exc:
        parser.error(str(exc))
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    trial = GraspTrial(model)
    result = {
        "scene_mode": scenario["mode"],
        "scene_seed": scenario["seed"],
        "source_observation_ref": reference,
        "vision_position_world_m": center.tolist(),
        "suspended_gripper_ball_joint_constraints": [model.equality(i).name for i in trial.loops],
    }
    if not motion:
        plan = trial.plan(center, rotation)
        result["planned_arm_waypoints_rad"] = {name: values.tolist() for name, values in plan.items()}
        result["position_trial"] = trial.run(plan, servo=False)

    # Keep the original contact meshes and mimic equalities. Add explicit
    # reflected inertia and damping to stabilize the torque-limited comparison.
    configure_gripper_dynamics(model)
    if not motion:
        result["torque_trial"] = trial.run(plan, servo=True)
    dynamic_plan = trial.plan(center, rotation, dynamic_arm=True)
    result["dynamic_arm_waypoints_rad"] = {name: values.tolist() for name, values in dynamic_plan.items()}
    result["dynamic_waypoints_prescribed_arm_trial"] = trial.run(
        dynamic_plan, servo=True, cube_checkpoint=checkpoint
    )
    result["dynamic_arm_trial"] = trial.run(
        dynamic_plan, servo=True, dynamic_arm=True, cube_checkpoint=checkpoint
    )
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for name in ("position_trial", "torque_trial", "dynamic_waypoints_prescribed_arm_trial", "dynamic_arm_trial"):
        if name not in result:
            continue
        report = result[name]
        print(report["joint_mode"], report["bilateral_lift_and_release"], report["held_height_above_start_m"])


if __name__ == "__main__":
    main()
