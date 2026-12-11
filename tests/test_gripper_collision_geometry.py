import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from scripts.convert_g2_to_mjcf import _add_gripper_collision_geoms


def _mjcf_with_grippers(tmp_path):
    root = ET.fromstring("<mujoco><asset /><worldbody /></mujoco>")
    assets = root.find("asset")
    worldbody = root.find("worldbody")
    for side in ("l", "r"):
        ET.SubElement(
            assets,
            "mesh",
            {"name": f"swept_{side}_hull", "file": f"swept_hull/{side}_gripper.STL"},
        )
        base = ET.SubElement(worldbody, "body", {"name": f"gripper_{side}_base_link"})
        ET.SubElement(
            base,
            "geom",
            {
                "name": f"gripper_{side}_base_link_collision",
                "mesh": f"swept_{side}_hull",
                "class": "collision",
            },
        )
        for finger_type in ("inner", "outer"):
            for segment in range(1, 5):
                ET.SubElement(
                    worldbody,
                    "body",
                    {"name": f"gripper_{side}_{finger_type}_link{segment}"},
                )

    mesh_root = tmp_path / "meshes"
    convex_root = mesh_root / "effector" / "ominipicker" / "convex"
    convex_root.mkdir(parents=True)
    for mesh_name in (
        "base_link.STL",
        *(f"{finger}_link{segment}.STL" for finger in ("inner", "outer") for segment in range(1, 5)),
    ):
        (convex_root / mesh_name).write_bytes(b"test mesh placeholder")
    return root, mesh_root


def test_adds_vendor_base_and_moving_finger_collisions(tmp_path):
    root, mesh_root = _mjcf_with_grippers(tmp_path)

    count = _add_gripper_collision_geoms(root, mesh_root)

    assert count == 18
    assets = {asset.attrib["name"]: asset.attrib["file"] for asset in root.findall("asset/mesh")}
    bodies = {body.attrib["name"]: body for body in root.findall(".//body[@name]")}
    for side in ("l", "r"):
        base_name = f"gripper_{side}_base_link"
        base_geoms = bodies[base_name].findall("geom")
        assert len(base_geoms) == 1
        assert base_geoms[0].attrib["mesh"] == f"{base_name}_collision_mesh"
        assert base_geoms[0].attrib["class"] == "collision"
        assert "swept" not in assets[base_geoms[0].attrib["mesh"]]
        for finger_type in ("inner", "outer"):
            for segment in range(1, 5):
                body_name = f"gripper_{side}_{finger_type}_link{segment}"
                geoms = bodies[body_name].findall("geom")
                assert len(geoms) == 1
                assert geoms[0].attrib["class"] == "collision"
                mesh_name = geoms[0].attrib["mesh"]
                mesh_path = Path(assets[mesh_name])
                assert mesh_path.name == f"{finger_type}_link{segment}.STL"
                assert mesh_path.parent.name == "convex"

    assert not any("swept_hull" in filename for filename in assets.values())


def test_requires_all_base_and_finger_bodies(tmp_path):
    root = ET.fromstring("<mujoco><asset /><worldbody /></mujoco>")
    with pytest.raises(ValueError, match="gripper_l_base_link"):
        _add_gripper_collision_geoms(root, tmp_path)
