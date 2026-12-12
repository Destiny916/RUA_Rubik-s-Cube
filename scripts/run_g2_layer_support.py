"""Check free-cube support by the left G2 gripper with a passive top layer."""

from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from scripts.compare_g2_grasp_contact import (
    OPEN_ANGLE_RAD,
    SERVO_CLOSE_RAD,
    configure_gripper_dynamics,
)
from scripts.convert_g2_to_mjcf import INITIAL_JOINT_POSITIONS
from scripts.run_g2_contact_turn import HINGE_NAME, _fixture_tree, _servo_home, measure_facelets
from scripts.run_g2_handoff import MIN_CONTACT_N, _arm_geoms, _solve_wrist

CUBE_CENTER_M = np.array([0.70, -0.10, 0.811])
LEFT_GRASP_SEED_RAD = np.array([
    0.73962569, -1.92517827, -0.65346098, -0.89657928, 1.24737668, 0.92297435, 0.30820296,
])


def build_support_scene(scene_path: Path, *, for_turn: bool = False) -> mujoco.MjModel:
    scene = _fixture_tree(scene_path)
    cube = scene.find(".//body[@name='rubiks_cube']")
    cube.set("pos", " ".join(map(str, CUBE_CENTER_M)))
    cube.insert(0, ET.Element("freejoint", name="rubiks_cube_free"))
    ET.SubElement(
        scene.find("worldbody"), "geom", name="pickup_pedestal", type="box",
        size="0.012 0.012 0.02925", pos="0.70 -0.10 0.75425",
        rgba="0.5 0.5 0.5 1", friction="0.9 0.005 0.0001",
    )
    equality = scene.find("equality")
    for name, position in INITIAL_JOINT_POSITIONS.items():
        if "_body_" in name:
            ET.SubElement(
                equality, "joint", name=f"hold_{name}", joint1=name,
                polycoef=f"{position} 0 0 0 0", solref="0.004 1",
            )
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))
    model.geom_contype[list(_arm_geoms(model, "l"))] |= 2
    model.geom_conaffinity[list(_arm_geoms(model, "r"))] |= 2
    if for_turn:
        # A soft-finger contact can transmit a moment around the contact normal.
        # This coefficient is a simulation parameter, not a hardware calibration.
        for finger in ("inner", "outer"):
            tip = model.geom(f"gripper_l_{finger}_link4_collision").id
            model.geom_condim[tip] = 4
            model.geom_friction[tip, 1] = 0.015
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    configure_gripper_dynamics(model)
    return model


def acquire_support(scene_path: Path, *, for_turn: bool = False):
    model = build_support_scene(scene_path, for_turn=for_turn)
    data = _servo_home(model)
    proxy = copy(data)
    arm = [model.joint(f"idx{21 + index}_arm_l_joint{index + 1}").id for index in range(7)]
    arm_qpos = model.jnt_qposadr[arm]
    jaw = model.joint("idx31_gripper_l_inner_joint1").qposadr[0]
    wrist = model.body("gripper_l_base_link").id
    cube = model.body("rubiks_cube").id
    hinge = model.joint(HINGE_NAME)
    left, right = _arm_geoms(model, "l"), _arm_geoms(model, "r")
    core = model.geom("cube_core_geom").id
    layer = model.geom("layer_contact").id
    supports = {model.geom(name).id for name in ("table", "pickup_pedestal")}
    tips = {model.geom(f"gripper_l_{finger}_link4_collision").id for finger in ("inner", "outer")}
    actuated = model.actuator_trnid[:, 0]
    actuator_qpos = model.jnt_qposadr[actuated]
    actuator_dofs = model.jnt_dofadr[actuated]
    if hinge.id in actuated or model.joint("rubiks_cube_free").id in actuated:
        raise ValueError("the cube and its top layer must be passive")

    approach = np.array([1.0, 0.0, 0.0])
    closing = np.array([0.0, 1.0, 0.0])
    orientation = np.column_stack((np.cross(closing, approach), closing, approach))
    pinch_offset = [0.142, 0.0, 0.026] if for_turn else [0.145, 0.0, 0.018]
    target = CUBE_CENTER_M - pinch_offset
    grasp = _solve_wrist(model, proxy, arm, wrist, target, orientation, LEFT_GRASP_SEED_RAD)
    pregrasp = _solve_wrist(model, proxy, arm, wrist, target - 0.05 * approach, orientation, grasp)
    lift = _solve_wrist(model, proxy, arm, wrist, target + [0.0, 0.0, 0.020], orientation, grasp)
    torso = {
        model.geom(index).id for index in range(model.ngeom)
        if model.geom(index).name.startswith(("body_", "head_"))
        and model.geom(index).name.endswith("_collision")
    }
    # The shoulder's own mounting surface has sub-millimetre clearance.
    mount_pair = (model.geom("arm_l_link1_collision").id, model.geom("body_link5_collision").id)
    for angles in np.linspace(pregrasp, grasp, 25):
        proxy.qpos[arm_qpos] = angles
        mujoco.mj_kinematics(model, proxy)
        if any(
            mujoco.mj_geomDistance(model, proxy, a, b, 0.15, None) < 0.001
            for a in left for b in right | supports | torso | {core, layer}
            if (a, b) != mount_pair
        ):
            raise ValueError("left approach has less than 1 mm clearance")

    # Isolate the pickup by starting in the open pregrasp configuration.
    data.qpos[arm_qpos] = pregrasp
    mujoco.mj_forward(model, data)
    phases = [
        ("approach", grasp, OPEN_ANGLE_RAD, 0.8),
        ("close", grasp, SERVO_CLOSE_RAD, 0.8),
        ("lift", lift, SERVO_CLOSE_RAD, 0.6),
        ("hold", lift, SERVO_CLOSE_RAD, 0.3),
    ]
    if for_turn:
        phases.append(("stabilize", lift, SERVO_CLOSE_RAD, 5.0))
    initial_facelets = measure_facelets(model, data)
    command = data.qpos.copy()
    phase_reports = []
    force = np.zeros(6)
    for label, angles, jaw_target, duration in phases:
        goal = command.copy()
        goal[arm_qpos], goal[jaw] = angles, jaw_target
        samples = round(duration / model.opt.timestep)
        bilateral = support_samples = 0
        peak_force = max_slip = 0.0
        forbidden = set()
        is_hold = label in {"hold", "stabilize"}
        for step in range(1, samples + 1):
            progress = step / samples
            blend = progress * progress * (3.0 - 2.0 * progress)
            data.ctrl[:] = (command + blend * (goal - command))[actuator_qpos]
            data.qfrc_applied[actuator_dofs] = data.qfrc_bias[actuator_dofs]
            mujoco.mj_forward(model, data)
            tip_forces = dict.fromkeys(tips, 0.0)
            supported = False
            for index in range(data.ncon):
                pair = set(map(int, data.contact[index].geom))
                if pair & supports and pair & {core, layer}:
                    supported = True
                if core in pair and pair & tips and label in {"close", "lift", "hold", "stabilize"}:
                    mujoco.mj_contactForce(model, data, index, force)
                    tip_forces[next(iter(pair & tips))] += force[0]
                elif (pair & left and pair & right) or (
                    pair & (left | right) and pair & (supports | {core, layer})
                ):
                    forbidden.add(tuple(sorted(model.geom(geom).name for geom in pair)))

            for a in left:
                for b in torso:
                    if (a, b) == mount_pair:
                        continue
                    if mujoco.mj_geomDistance(model, data, a, b, 0.01, None) < -0.0001:
                        forbidden.add((model.geom(a).name, model.geom(b).name))

            support_samples += supported
            in_grasp = all(value > MIN_CONTACT_N for value in tip_forces.values())
            bilateral += in_grasp
            peak_force = max(peak_force, *tip_forces.values())
            relative = data.xmat[wrist].reshape(3, 3).T @ (data.xpos[cube] - data.xpos[wrist])
            if step == 1:
                first_relative = relative
            max_slip = max(max_slip, float(np.linalg.norm(relative - first_relative)))
            if forbidden or (label == "lift" and not in_grasp) or (
                is_hold and (supported or not in_grasp)
            ):
                break
            mujoco.mj_step(model, data)
            if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                raise RuntimeError(f"invalid simulation acceleration during {label}")

        if for_turn:
            mujoco.mj_forward(model, data)
        phase_reports.append({
            "phase": label, "samples": step, "bilateral_left_tip_samples": bilateral,
            "table_or_pedestal_samples": support_samples, "peak_tip_force_n": peak_force,
            "max_cube_displacement_in_left_wrist_m": max_slip,
            "forbidden_contacts": sorted(forbidden),
        })
        if forbidden or (label == "lift" and bilateral != samples) or (
            is_hold and (support_samples or bilateral != samples)
        ):
            break
        command = goal
    if not for_turn:
        mujoco.mj_forward(model, data)
    try:
        final_facelets = measure_facelets(model, data)
    except ValueError:
        final_facelets = None
    height_change = float(data.xpos[cube, 2] - CUBE_CENTER_M[2])
    angle = float(data.qpos[hinge.qposadr[0]])
    hold = phase_reports[-1]
    hold_duration = phases[-1][-1]
    result = {
        "success": (
            hold["phase"] == phases[-1][0] and not hold["forbidden_contacts"]
            and not hold["table_or_pedestal_samples"]
            and hold["bilateral_left_tip_samples"] == round(hold_duration / model.opt.timestep)
            and hold["max_cube_displacement_in_left_wrist_m"] < 0.002
            and height_change > 0.01 and abs(angle) < 0.01 and final_facelets == initial_facelets
        ),
        "cube_lift_m": height_change, "passive_layer_angle_rad": angle,
        "initial_configuration": "open_left_pregrasp",
        "initial_facelets": initial_facelets, "final_facelets": final_facelets,
        "phases": phase_reports,
    }
    return model, data, command, result


def run_trial(scene_path: Path) -> dict:
    _, _, _, report = acquire_support(scene_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run_trial(args.scene)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("left hand support", result["success"], result["cube_lift_m"])
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
