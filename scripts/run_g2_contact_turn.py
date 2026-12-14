"""Exercise one contact-driven U or U' turn with a fixed lower cube fixture."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cube_facelets_vision import RGBDFaceletDecoder
from cube_kinematics import KinematicCube, verify_turn_facelets
from cube_pose import FACE_NORMALS
from rubik_state import FACES
from scripts.compare_g2_grasp_contact import (
    OPEN_ANGLE_RAD,
    RIGHT_ARM,
    SERVO_CLOSE_RAD,
    SERVO_TORQUE_LIMIT_NM,
    configure_gripper_dynamics,
)
from scripts.convert_g2_to_mjcf import _set_initial_joint_positions
from scripts.layered_cube_mjcf import _face_grid_cell
from scripts.run_g2_handoff import _arm_geoms, _solve_wrist
from scripts.run_mujoco_scenario import _capture_wrist_views


FIXTURE_CENTER_M = np.array([0.70, -0.10, 0.762])
PITCH_M = 0.0185
HINGE_NAME = "passive_U"
FACE_FROM_NORMAL = {normal: face for face, normal in FACE_NORMALS.items()}
IK_SEEDS = {
    "U": np.array([
        0.5038612241296245, -1.6296291888041854, -0.6047306751042882,
        -0.8682685872789635, -3.0715522624338965, 0.6653643611702061, -1.2609232789915605,
    ]),
    "U'": np.array([
        0.4603677685595904, -1.2868025414074749, -0.369961853008741,
        -1.3974509976746592, 0.6787077539108884, 0.9849696449950079, 0.5979899103239847,
    ]),
}


def _fixture_tree(scene_path: Path, *, keep_free_joint: bool = False, active_face: str = "U") -> ET.ElementTree:
    """Split the stickered G2 cube into its core and one passive turning layer."""
    if active_face not in FACE_NORMALS:
        raise ValueError(f"unsupported passive layer: {active_face}")
    normal = FACE_NORMALS[active_face]
    axis_index = next(index for index, component in enumerate(normal) if component != 0)
    direction = normal[axis_index]

    scene = ET.parse(scene_path)
    cube = scene.find(".//body[@name='rubiks_cube']")
    if cube is None:
        raise ValueError("expected a G2 scene with a free stickered rubiks_cube")
    freejoint = cube.find("freejoint")
    base = cube.find("geom[@name='cube_core_geom']")
    if freejoint is None or base is None:
        raise ValueError("the G2 cube is missing its free joint or core geometry")
    if not keep_free_joint:
        cube.remove(freejoint)
        cube.set("pos", " ".join(map(str, FIXTURE_CENTER_M)))
    core_position = [0.0, 0.0, 0.0]
    core_position[axis_index] = -direction * 0.009166667
    core_size = [0.0275, 0.0275, 0.0275]
    core_size[axis_index] = 0.018333333
    base.set("pos", " ".join(map(str, core_position)))
    base.set("size", " ".join(map(str, core_size)))
    layer = ET.SubElement(cube, "body", {"name": "passive_layer"})
    ET.SubElement(
        layer, "joint",
        {
            "name": f"passive_{active_face}", "type": "hinge", "axis": " ".join(map(str, normal)),
            "damping": ".002", "frictionloss": ".0015",
        },
    )
    layer_position = [0.0, 0.0, 0.0]
    layer_position[axis_index] = direction * 0.01875
    layer_size = [0.0275, 0.0275, 0.0275]
    layer_size[axis_index] = 0.00875
    ET.SubElement(
        layer, "geom",
        {
            "name": "layer_contact", "type": "box",
            "pos": " ".join(map(str, layer_position)), "size": " ".join(map(str, layer_size)),
            "mass": ".022", "friction": "1 .01 .01", "rgba": ".04 .04 .04 1",
        },
    )
    for sticker in list(cube.findall("geom")):
        if not sticker.get("name", "").startswith("sticker_"):
            continue
        layer_coordinate = direction * float(sticker.get("pos").split()[axis_index])
        if layer_coordinate > PITCH_M / 2:
            cube.remove(sticker)
            layer.append(sticker)

    return scene


def build_fixture(scene_path: Path) -> mujoco.MjModel:
    scene = _fixture_tree(scene_path)
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))
    configure_gripper_dynamics(model)
    return model


def _sticker_cell(position, normal) -> int:
    rounded_normal = tuple(np.rint(normal).astype(int))
    if rounded_normal not in FACE_FROM_NORMAL or np.linalg.norm(normal - rounded_normal) > 0.04:
        raise ValueError("a sticker normal is between canonical faces")
    face = FACE_FROM_NORMAL[rounded_normal]
    grid = tuple(np.rint(position / PITCH_M).clip(-1, 1).astype(int))
    row, col = _face_grid_cell(face, grid)
    return FACES.index(face) * 9 + 3 * row + col


def measure_facelets(
    model: mujoco.MjModel, data: mujoco.MjData, *, canonical_from_body: np.ndarray | None = None,
) -> str:
    """Recover the canonical 54 stickers from their simulated poses."""
    cube = model.body("rubiks_cube").id
    canonical_from_world = data.xmat[cube].reshape(3, 3).T
    if canonical_from_body is not None:
        canonical_from_world = canonical_from_body @ canonical_from_world
    center = data.xpos[cube]
    result = ["?"] * 54
    for geom_id in range(model.ngeom):
        geom = model.geom(geom_id)
        if not geom.name.startswith("sticker_"):
            continue
        local_normal = canonical_from_world @ data.geom_xmat[geom_id].reshape(3, 3)[:, 2]
        local_position = canonical_from_world @ (data.geom_xpos[geom_id] - center)
        index = _sticker_cell(local_position, local_normal)
        if result[index] != "?":
            raise ValueError("multiple stickers occupy a canonical facelet")
        result[index] = model.material(model.geom_matid[geom_id]).name.removeprefix("sticker_")
    if "?" in result:
        raise ValueError("the fixture did not produce all 54 facelets")
    return "".join(result)


def _servo_home(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    _set_initial_joint_positions(model, data)
    for actuator_id in range(model.nu):
        joint_id = model.actuator_trnid[actuator_id, 0]
        joint_name = model.joint(joint_id).name
        kp, kv, limit = (1000.0, 44.0, 150.0) if "_body_" in joint_name else (800.0, 35.0, 90.0)
        if "_gripper_" in joint_name:
            kp, kv, limit = 22.0, 0.18, SERVO_TORQUE_LIMIT_NM
            data.qpos[model.jnt_qposadr[joint_id]] = OPEN_ANGLE_RAD
        model.actuator_biastype[actuator_id] = mujoco.mjtBias.mjBIAS_AFFINE
        model.actuator_gainprm[actuator_id, 0] = kp
        model.actuator_biasprm[actuator_id, :3] = [0.0, -kp, -kv]
        model.actuator_forcelimited[actuator_id] = True
        model.actuator_forcerange[actuator_id] = [-limit, limit]
    for i in range(model.neq):
        if "_gripper_" not in model.equality(i).name:
            continue
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_CONNECT:
            data.eq_active[i] = False
        elif model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT:
            follower, master = model.eq_obj1id[i], model.eq_obj2id[i]
            follower_address, master_address = model.jnt_qposadr[[follower, master]]
            offset = data.qpos[master_address] - model.qpos0[master_address]
            data.qpos[follower_address] = model.qpos0[follower_address] + np.polynomial.polynomial.polyval(
                offset, model.eq_data[i, :5]
            )
    mujoco.mj_forward(model, data)
    return data


def _plan(model, proxy, arm, move):
    wrist = model.body("gripper_r_base_link").id
    target_angle = -math.pi / 2 if move == "U" else math.pi / 2
    heading = math.radians(270.0 if move == "U" else 0.0)
    closing = np.array([math.sin(heading), -math.cos(heading), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    approach = math.cos(0.25) * down + math.sin(0.25) * np.cross(closing, down)
    orientation = np.column_stack((np.cross(closing, approach), closing, approach))
    pivot = FIXTURE_CENTER_M + [0.0, 0.0, 0.018]
    path = []
    seed = IK_SEEDS[move]
    for angle in np.linspace(0.0, target_angle, 11):
        turn = Rotation.from_rotvec([0.0, 0.0, angle]).as_matrix()
        seed = _solve_wrist(model, proxy, arm, wrist, pivot + turn @ (-0.164 * approach), turn @ orientation, seed)
        path.append(seed)
    pregrasp = _solve_wrist(model, proxy, arm, wrist, pivot - 0.224 * approach, orientation, path[0])
    return pregrasp, path, target_angle


def _execute(model, data, arm, pregrasp, path, *, close_angle):
    arm_qpos = model.jnt_qposadr[arm]
    gripper_qpos = model.jnt_qposadr[model.joint("idx71_gripper_r_inner_joint1").id]
    actuator_joints = model.actuator_trnid[:, 0]
    actuator_qpos = model.jnt_qposadr[actuator_joints]
    actuator_dofs = model.jnt_dofadr[actuator_joints]
    right_geoms = _arm_geoms(model, "r")
    left_geoms = _arm_geoms(model, "l")
    obstacles = left_geoms | {model.geom(name).id for name in ("cube_core_geom", "table")}
    layer = model.geom("layer_contact").id
    tips = {
        model.geom(f"gripper_r_{finger}_link4_collision").id for finger in ("inner", "outer")
    }
    hinge = model.joint(HINGE_NAME).id
    qpos, dof = model.jnt_qposadr[hinge], model.jnt_dofadr[hinge]
    phases = [
        ("pregrasp", pregrasp, OPEN_ANGLE_RAD, 1.0),
        ("approach", path[0], OPEN_ANGLE_RAD, 0.65),
        ("close", path[0], close_angle, 1.0),
        *[(f"turn_{i}", pose, close_angle, 0.18) for i, pose in enumerate(path[1:], 1)],
        ("settle", path[-1], close_angle, 0.3),
        ("release", path[-1], OPEN_ANGLE_RAD, 0.6),
        ("released_hold", path[-1], OPEN_ANGLE_RAD, 0.3),
        *[(f"retreat_{i}", pose, OPEN_ANGLE_RAD, 0.18) for i, pose in enumerate(reversed(path[:-1]), 1)],
        ("retreat_clear", pregrasp, OPEN_ANGLE_RAD, 0.65),
        ("observe", data.qpos[arm_qpos].copy(), OPEN_ANGLE_RAD, 1.0),
        ("observe_settle", data.qpos[arm_qpos].copy(), OPEN_ANGLE_RAD, 0.3),
    ]
    start = data.qpos.copy()
    wrench = np.zeros(6)
    report = []
    for label, angles, jaw, duration in phases:
        goal = start.copy()
        goal[arm_qpos], goal[gripper_qpos] = angles, jaw
        steps = round(duration / model.opt.timestep)
        collisions = set()
        bilateral = 0
        contact = 0
        peak = 0.0
        for step in range(1, steps + 1):
            u = step / steps
            target = start + (goal - start) * (u * u * (3.0 - 2.0 * u))
            data.ctrl[:] = target[actuator_qpos]
            data.qfrc_applied[actuator_dofs] = data.qfrc_bias[actuator_dofs]
            mujoco.mj_step(model, data)
            if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                raise RuntimeError(f"invalid simulation acceleration during {label}")
            touches = set()
            for i in range(data.ncon):
                first, second = map(int, data.contact[i].geom)
                if second in right_geoms:
                    first, second = second, first
                if first not in right_geoms:
                    continue
                if second in obstacles or (second == layer and first not in tips):
                    collisions.add((model.geom(first).name, model.geom(second).name))
                if second == layer and first in tips:
                    mujoco.mj_contactForce(model, data, i, wrench)
                    peak = max(peak, float(wrench[0]))
                    if wrench[0] > 0.1:
                        touches.add(first)
            bilateral += len(touches) == len(tips)
            contact += bool(touches)
        report.append({
            "phase": label, "steps": steps, "angle_rad": float(data.qpos[qpos]),
            "speed_rad_s": float(data.qvel[dof]), "bilateral_tip_samples": bilateral,
            "fingertip_contact_samples": contact, "peak_tip_normal_force_n": peak,
            "unintended_contacts": sorted(collisions),
        })
        start = goal
    mujoco.mj_forward(model, data)
    return report


def _observe_post_turn(model, data, before, move, *, cube_center_hint_world=None, decoder=None) -> dict:
    with mujoco.Renderer(model, width=640, height=480) as renderer:
        views, _ = _capture_wrist_views(model, data, renderer, None, data.time)
    if decoder is None:
        decoder = RGBDFaceletDecoder()
    observation = decoder.decode_multiview(views, cube_center_hint_world=cube_center_hint_world)
    observed = observation.partial_facelets
    error = observation.reason
    if observed is not None:
        try:
            verify_turn_facelets(before, move, observed)
        except ValueError as exc:
            error = str(exc)
    else:
        error = error or "post-turn visual observation is ambiguous"
    return {
        "status": observation.status,
        "verified": error is None,
        "reason": error,
        "partial_facelets": observed,
        "known_facelets": sum(value != "?" for value in observed) if observed is not None else 0,
    }


def run_trial(scene: Path, move: str) -> dict:
    model = build_fixture(scene)
    arm = [model.joint(name).id for name in RIGHT_ARM]
    left, right = _arm_geoms(model, "l"), _arm_geoms(model, "r")
    model.geom_contype[list(left)] |= 2
    model.geom_conaffinity[list(right)] |= 2
    mujoco.mj_setConst(model, mujoco.MjData(model))
    hinge_id = model.joint(HINGE_NAME).id
    if hinge_id in model.actuator_trnid[:, 0]:
        raise RuntimeError("expected an unactuated cube hinge")
    pregrasp, path, target = _plan(model, _servo_home(model), arm, move)

    data = _servo_home(model)
    before = measure_facelets(model, data)
    expected = KinematicCube.from_facelets(before).apply_move(move).facelets
    closed = _execute(model, data, arm, pregrasp, path, close_angle=SERVO_CLOSE_RAD)
    vision = _observe_post_turn(model, data, before, move)
    try:
        measured = measure_facelets(model, data)
    except ValueError:
        measured = None

    control = _execute(model, _servo_home(model), arm, pregrasp, path, close_angle=OPEN_ANGLE_RAD)
    no_contact_control = all(
        abs(row["angle_rad"]) < 0.01 and row["fingertip_contact_samples"] == 0 and not row["unintended_contacts"]
        for row in control
    )
    final = closed[-1]
    settled = next(row for row in closed if row["phase"] == "settle")
    return {
        "move": move, "target_angle_rad": target, "measured_angle_rad": final["angle_rad"],
        "initial_facelets": before, "expected_facelets": expected, "measured_facelets": measured,
        "post_turn_vision": vision,
        "open_gripper_control_passed": no_contact_control,
        "success": (
            abs(final["angle_rad"] - target) < 0.035
            and abs(final["speed_rad_s"]) < 0.04
            and settled["bilateral_tip_samples"] >= 250
            and final["fingertip_contact_samples"] == 0
            and all(row["bilateral_tip_samples"] > 0 for row in closed if row["phase"].startswith("turn_"))
            and all(not row["unintended_contacts"] for row in closed)
            and measured == expected
            and no_contact_control
            and vision["verified"]
        ),
        "closed_gripper": closed, "open_gripper": control,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--move", choices=IK_SEEDS, default="U")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_trial(args.scene, args.move)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.move, result["success"], result["measured_angle_rad"], result["open_gripper_control_passed"])
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
