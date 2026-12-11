"""Convert the pinned AgiBot G2 URDF into a checked MuJoCo MJCF.

The upstream URDF contains ROS-specific ``package://`` mesh references,
``<mimic>`` joints, and custom ``<loop_joint>`` elements.  The generic
``urdf2mjcf`` converter does not preserve the last two, so this adapter adds
MuJoCo equality constraints after conversion and fails if a referenced joint
or link is missing.  The generated file is a build artifact and is not
committed with the vendor meshes.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from urdf2mjcf.model import ConversionMetadata
from urdf2mjcf import run as convert_urdf_to_mjcf


def _diagonalize_urdf_inertials(robot_or_link: ET.Element) -> None:
    """Rewrite URDF inertias in principal axes without moving their COMs.

    URDF inertia components are expressed in the frame defined by the
    inertial origin. Eigenvectors of the symmetric inertia matrix define a
    principal frame. Composing that rotation with the existing inertial-origin
    rotation preserves the full tensor in link coordinates while allowing
    urdf2mjcf to emit valid diagonal MJCF inertias.
    """
    links = [robot_or_link] if robot_or_link.tag == "link" else robot_or_link.findall(".//link")
    for link in links:
        inertial = link.find("inertial")
        if inertial is None:
            continue
        link_name = link.attrib.get("name", "<unnamed>")
        mass_element = inertial.find("mass")
        inertia_element = inertial.find("inertia")
        if mass_element is None or inertia_element is None:
            raise ValueError(f"link '{link_name}' has incomplete mass or inertia data")

        try:
            mass = float(mass_element.attrib["value"])
            tensor_attributes = inertia_element.attrib
            inertia = np.array(
                [
                    [float(tensor_attributes[key]) for key in ("ixx", "ixy", "ixz")],
                    [float(tensor_attributes[key]) for key in ("ixy", "iyy", "iyz")],
                    [float(tensor_attributes[key]) for key in ("ixz", "iyz", "izz")],
                ],
                dtype=np.float64,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"link '{link_name}' has invalid inertia components") from exc
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError(f"link '{link_name}' has nonphysical inertia mass")
        if not np.all(np.isfinite(inertia)):
            raise ValueError(f"link '{link_name}' has nonfinite inertia components")

        eigenvalues, eigenvectors = np.linalg.eigh(inertia)
        if eigenvalues[0] <= 0:
            raise ValueError(f"link '{link_name}' inertia must be positive definite")
        triangle_tolerance = 1e-10 * float(eigenvalues[-1])
        if eigenvalues[0] + eigenvalues[1] + triangle_tolerance < eigenvalues[2]:
            raise ValueError(f"link '{link_name}' inertia violates the physical moment triangle inequality")

        origin = inertial.find("origin")
        if origin is None:
            origin = ET.Element("origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
            inertial.insert(0, origin)
        xyz = origin.attrib.get("xyz", "0 0 0")
        rpy_values = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ", dtype=np.float64)
        xyz_values = np.fromstring(xyz, sep=" ", dtype=np.float64)
        if rpy_values.shape != (3,) or xyz_values.shape != (3,) or not np.all(np.isfinite(rpy_values)) or not np.all(
            np.isfinite(xyz_values)
        ):
            raise ValueError(f"link '{link_name}' has an invalid inertial origin")

        if np.all(inertia == np.diag(np.diag(inertia))):
            continue

        # Eigenvector signs do not affect the inertia tensor. Choose stable
        # signs, then correct the handedness so the frame remains a rotation.
        for column in range(3):
            pivot = int(np.argmax(np.abs(eigenvectors[:, column])))
            if eigenvectors[pivot, column] < 0:
                eigenvectors[:, column] *= -1
        if np.linalg.det(eigenvectors) < 0:
            eigenvectors[:, -1] *= -1

        old_rotation = Rotation.from_euler("xyz", rpy_values).as_matrix()
        principal_rotation = old_rotation @ eigenvectors
        principal_rpy = Rotation.from_matrix(principal_rotation).as_euler("xyz")
        origin.attrib["rpy"] = " ".join(f"{value:.17g}" for value in principal_rpy)
        for attribute, value in zip(("ixx", "iyy", "izz"), eigenvalues, strict=True):
            inertia_element.attrib[attribute] = f"{value:.17g}"
        for attribute in ("ixy", "ixz", "iyz"):
            inertia_element.attrib[attribute] = "0"


def _rpy_quaternion(rpy: str) -> str:
    roll, pitch, yaw = (float(value) for value in rpy.split())
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return f"{w} {x} {y} {z}"


def _normalize_urdf(source: Path, destination: Path) -> tuple[list[dict], list[dict]]:
    tree = ET.parse(source)
    root = tree.getroot()
    mesh_root = source.parent.parent / "meshes"
    if not mesh_root.is_dir():
        raise ValueError(f"expected G2 mesh directory beside URDF: {mesh_root}")

    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib.get("filename", "")
        if filename.startswith("package://g2_description/meshes/"):
            relative = filename.removeprefix("package://g2_description/meshes/")
            resolved = (mesh_root / relative).resolve()
            if not resolved.is_file() or not resolved.is_relative_to(mesh_root.resolve()):
                raise ValueError(f"mesh path is missing or escapes the G2 asset: {filename}")
            mesh.attrib["filename"] = str(resolved)
        elif filename.startswith("package://"):
            raise ValueError(f"unsupported package URI: {filename}")

    for material in root.findall(".//material"):
        if material.attrib.get("name") == "":
            material.attrib["name"] = "unnamed_material"

    _diagonalize_urdf_inertials(root)

    mimic_constraints = []
    for joint in root.findall("joint"):
        mimic = joint.find("mimic")
        if mimic is not None:
            mimic_constraints.append(
                {
                    "joint": joint.attrib["name"],
                    "source": mimic.attrib["joint"],
                    "multiplier": float(mimic.attrib.get("multiplier", "1")),
                    "offset": float(mimic.attrib.get("offset", "0")),
                }
            )

    loop_constraints = []
    for loop in root.findall("loop_joint"):
        if loop.attrib.get("type") != "spherical":
            raise ValueError(f"unsupported loop joint type: {loop.attrib.get('type')}")
        link1 = loop.find("link1")
        link2 = loop.find("link2")
        if link1 is None or link2 is None:
            raise ValueError(f"loop joint is missing link endpoints: {loop.attrib.get('name')}")
        loop_constraints.append(
            {
                "name": loop.attrib["name"],
                "link1": link1.attrib["link"],
                "link2": link2.attrib["link"],
                "xyz1": link1.attrib.get("xyz", "0 0 0"),
                "rpy1": link1.attrib.get("rpy", "0 0 0"),
                "xyz2": link2.attrib.get("xyz", "0 0 0"),
                "rpy2": link2.attrib.get("rpy", "0 0 0"),
            }
        )

    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return mimic_constraints, loop_constraints


def _body_index(root: ET.Element) -> dict[str, ET.Element]:
    return {body.attrib["name"]: body for body in root.findall(".//body[@name]")}


def _joint_index(root: ET.Element) -> set[str]:
    return {joint.attrib["name"] for joint in root.findall(".//joint[@name]")}


def _add_gripper_collision_geoms(root: ET.Element, mesh_root: Path) -> int:
    """Install separate vendor convex geoms on the G2 gripper links.

    The upstream Ominipicker URDF provides a swept-volume collision hull on
    each gripper base and no collisions on the articulated finger links. A
    swept volume includes the space traversed while opening/closing and blocks
    objects between the fingers. Replace it with the base convex mesh and add
    the pinned vendor convex mesh for each moving finger segment.
    """
    assets = root.find("asset")
    if assets is None:
        raise ValueError("converted G2 MJCF has no asset section")
    bodies = _body_index(root)
    expected_bodies = []
    for side in ("l", "r"):
        expected_bodies.append(f"gripper_{side}_base_link")
        expected_bodies.extend(
            f"gripper_{side}_{finger}_link{segment}"
            for finger in ("inner", "outer")
            for segment in range(1, 5)
        )
    missing_bodies = [name for name in expected_bodies if name not in bodies]
    if missing_bodies:
        raise ValueError(f"converted G2 gripper bodies are missing: {missing_bodies}")

    mesh_directory = (mesh_root / "effector" / "ominipicker" / "convex").resolve()
    collision_geometries = []
    for side in ("l", "r"):
        base_body_name = f"gripper_{side}_base_link"
        collision_geometries.append(
            (base_body_name, "base_link", f"{base_body_name}_collision")
        )
        for finger in ("inner", "outer"):
            for segment in range(1, 5):
                body_name = f"gripper_{side}_{finger}_link{segment}"
                collision_geometries.append((body_name, f"{finger}_link{segment}", f"{body_name}_collision"))

    for body_name, asset_stem, geom_name in collision_geometries:
        body = bodies[body_name]
        for geom in list(body.findall("geom")):
            if geom.attrib.get("name") == geom_name:
                body.remove(geom)
        mesh_path = (mesh_directory / f"{asset_stem}.STL").resolve()
        if not mesh_path.is_relative_to(mesh_directory) or not mesh_path.is_file():
            raise ValueError(f"missing or invalid Ominipicker convex mesh: {mesh_path}")

        mesh_name = f"{body_name}_collision_mesh"
        existing_asset = assets.find(f"mesh[@name='{mesh_name}']")
        if existing_asset is None:
            ET.SubElement(assets, "mesh", {"name": mesh_name, "file": str(mesh_path)})
        elif Path(existing_asset.attrib.get("file", "")).resolve() != mesh_path:
            raise ValueError(f"mesh asset name collision for {mesh_name}")
        ET.SubElement(
            body,
            "geom",
            {
                "name": geom_name,
                "pos": "0 0 0",
                "quat": "1 0 0 0",
                "type": "mesh",
                "mesh": mesh_name,
                "class": "collision",
            },
        )

    geom_meshes = {
        geom.attrib.get("mesh")
        for geom in root.findall(".//geom[@mesh]")
    }
    for asset in list(assets.findall("mesh")):
        if "swept_hull" in asset.attrib.get("file", "") and asset.attrib.get("name") not in geom_meshes:
            assets.remove(asset)
    return len(collision_geometries)


def _add_constraints(
    mjcf_path: Path,
    mimic_constraints: list[dict],
    loop_constraints: list[dict],
    mesh_root: Path,
    camera_offset: tuple[float, float, float],
) -> dict:
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    bodies = _body_index(root)
    joints = _joint_index(root)
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")

    gripper_collision_geometries = _add_gripper_collision_geoms(root, mesh_root)

    for constraint in mimic_constraints:
        if constraint["joint"] not in joints or constraint["source"] not in joints:
            raise ValueError(f"mimic joint was not emitted by converter: {constraint}")
        ET.SubElement(
            equality,
            "joint",
            {
                "name": f"mimic_{constraint['joint']}",
                "joint1": constraint["joint"],
                "joint2": constraint["source"],
                "polycoef": f"{constraint['offset']} {constraint['multiplier']} 0 0 0",
            },
        )

    actuator = root.find("actuator")
    if actuator is not None:
        mimic_joint_names = {constraint["joint"] for constraint in mimic_constraints}
        for motor in list(actuator):
            if motor.attrib.get("joint") in mimic_joint_names:
                actuator.remove(motor)

    for constraint in loop_constraints:
        if constraint["link1"] not in bodies or constraint["link2"] not in bodies:
            raise ValueError(f"loop link was not emitted by converter: {constraint}")
        site1 = f"{constraint['name']}_site1"
        site2 = f"{constraint['name']}_site2"
        ET.SubElement(
            bodies[constraint["link1"]],
            "site",
            {"name": site1, "pos": constraint["xyz1"], "quat": _rpy_quaternion(constraint["rpy1"])},
        )
        ET.SubElement(
            bodies[constraint["link2"]],
            "site",
            {"name": site2, "pos": constraint["xyz2"], "quat": _rpy_quaternion(constraint["rpy2"])},
        )
        ET.SubElement(equality, "connect", {"name": constraint["name"], "site1": site1, "site2": site2})

    camera_names = []
    for side in ("l", "r"):
        body_name = f"gripper_{side}_camera_link"
        if body_name not in bodies:
            raise ValueError(f"G2 wrist camera link is missing from MJCF: {body_name}")
        camera_name = f"wrist_{'left' if side == 'l' else 'right'}_rgbd"
        ET.SubElement(
            bodies[body_name],
            "camera",
            {
                "name": camera_name,
                "mode": "fixed",
                "pos": " ".join(str(value) for value in camera_offset),
                "quat": "1 0 0 0",
                "fovy": "70",
            },
        )
        camera_names.append(camera_name)

    tree.write(mjcf_path, encoding="utf-8", xml_declaration=True)
    return {
        "mimic_constraints": len(mimic_constraints),
        "loop_constraints": len(loop_constraints),
        "gripper_collision_geometries": gripper_collision_geometries,
        "wrist_cameras": camera_names,
    }


GRIPPER_OPEN_POSITION = -0.7853981633974483
GRIPPER_CLOSED_POSITION = 0.0


INITIAL_JOINT_POSITIONS = {
    "idx21_arm_l_joint1": 0.739033,
    "idx22_arm_l_joint2": -0.717023,
    "idx23_arm_l_joint3": -1.524419,
    "idx24_arm_l_joint4": -1.537612,
    "idx25_arm_l_joint5": 0.27811,
    "idx26_arm_l_joint6": -0.925845,
    "idx27_arm_l_joint7": -0.839257,
    "idx61_arm_r_joint1": -0.739033,
    "idx62_arm_r_joint2": -0.717023,
    "idx63_arm_r_joint3": 1.524419,
    "idx64_arm_r_joint4": -1.537612,
    "idx65_arm_r_joint5": -0.27811,
    "idx66_arm_r_joint6": -0.925845,
    "idx67_arm_r_joint7": 0.839257,
    "idx11_head_joint1": 0.0,
    "idx12_head_joint2": 0.0,
    "idx13_head_joint3": 0.11464,
    "idx01_body_joint1": -0.83423,
    "idx02_body_joint2": 1.2172,
    "idx03_body_joint3": 0.10025,
    "idx04_body_joint4": 0.0,
    "idx05_body_joint5": 0.0,
    "idx31_gripper_l_inner_joint1": GRIPPER_OPEN_POSITION,
    "idx71_gripper_r_inner_joint1": GRIPPER_OPEN_POSITION,
}


def _set_initial_joint_positions(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    for joint_name, position in INITIAL_JOINT_POSITIONS.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"expected G2 joint is missing from converted model: {joint_name}")
        data.qpos[model.jnt_qposadr[joint_id]] = position


def _aim_cameras_at_target(mjcf_path: Path, target: tuple[float, float, float]) -> None:
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    _set_initial_joint_positions(model, data)
    mujoco.mj_forward(model, data)

    for camera_name in ("wrist_left_rgbd", "wrist_right_rgbd"):
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if camera_id < 0:
            raise ValueError(f"wrist camera was not emitted by the converter: {camera_name}")
        body_id = model.cam_bodyid[camera_id]
        camera_position = data.cam_xpos[camera_id]
        forward = np.asarray(target, dtype=np.float64) - camera_position
        forward /= np.linalg.norm(forward)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        backward = -forward
        camera_up = np.cross(backward, right)
        desired_world_rotation = np.column_stack((right, camera_up, backward))
        body_rotation = data.xmat[body_id].reshape(3, 3)
        local_rotation = body_rotation.T @ desired_world_rotation
        quat_xyzw = Rotation.from_matrix(local_rotation).as_quat()
        quat_wxyz = [quat_xyzw[3], *quat_xyzw[:3]]
        camera = root.find(f".//camera[@name='{camera_name}']")
        camera.attrib["quat"] = " ".join(f"{value:.10f}" for value in quat_wxyz)

    tree.write(mjcf_path, encoding="utf-8", xml_declaration=True)


def _smoke_load_and_render(mjcf_path: Path, camera_names: list[str]) -> dict:
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    _set_initial_joint_positions(model, data)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=180, width=240)
    result = {"nbody": model.nbody, "njnt": model.njnt, "nu": model.nu, "ngeom": model.ngeom}
    for camera_name in camera_names:
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        renderer.update_scene(data, camera=camera_name)
        rgb = renderer.render()
        image_path = mjcf_path.with_name(f"{camera_name}.png")
        Image.fromarray(rgb).save(image_path)
        renderer.enable_depth_rendering()
        depth = renderer.render()
        renderer.disable_depth_rendering()
        result[camera_name] = {
            "position_world": data.cam_xpos[camera_id].tolist(),
            "forward_world": (-data.cam_xmat[camera_id].reshape(3, 3)[:, 2]).tolist(),
            "rgb_shape": list(rgb.shape),
            "depth_shape": list(depth.shape),
            "depth_min": float(depth.min()),
            "depth_max": float(depth.max()),
            "image": str(image_path),
        }
    renderer.close()
    return result


def convert(
    source: Path,
    output: Path,
    smoke_render: bool,
    camera_target: tuple[float, float, float],
    camera_offset: tuple[float, float, float],
) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rua_g2_urdf_") as temp_dir:
        normalized = Path(temp_dir) / "g2_normalized.urdf"
        mimic, loops = _normalize_urdf(source, normalized)
        metadata = ConversionMetadata(freejoint=False, floating_base=False, cameras=[])
        convert_urdf_to_mjcf(normalized, output, metadata=metadata)
    report = _add_constraints(output, mimic, loops, source.parent.parent / "meshes", camera_offset)
    if report["mimic_constraints"] != 14 or report["loop_constraints"] != 4:
        raise ValueError(
            "unexpected G2 Ominipicker constraint inventory. "
            f"Found {report['mimic_constraints']} mimic and {report['loop_constraints']} loop joints"
        )
    _aim_cameras_at_target(output, camera_target)
    report["camera_calibration"] = {
        "method": "aim wrist RGB-D cameras at cube workspace center from G2 initial pose",
        "target_world_m": list(camera_target),
        "camera_offset_link_m": list(camera_offset),
    }
    if smoke_render:
        report["smoke"] = _smoke_load_and_render(output, report["wrist_cameras"])
    else:
        model = mujoco.MjModel.from_xml_path(str(output))
        report["smoke"] = {"nbody": model.nbody, "njnt": model.njnt, "nu": model.nu, "ngeom": model.ngeom}
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("urdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke-render", action="store_true")
    parser.add_argument("--camera-target", nargs=3, type=float, default=(0.85, 0.0, 0.78))
    parser.add_argument("--camera-offset", nargs=3, type=float, default=(-0.12, 0.0, 0.04))
    args = parser.parse_args()
    print(
        json.dumps(
            convert(
                args.urdf,
                args.output,
                args.smoke_render,
                tuple(args.camera_target),
                tuple(args.camera_offset),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
