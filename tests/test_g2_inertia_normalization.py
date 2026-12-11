import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.convert_g2_to_mjcf import _diagonalize_urdf_inertials, _normalize_urdf


def _link_with_inertia(inertia_attributes, *, rpy="0.2 -0.4 0.3", xyz="0.3 -0.2 0.7"):
    link = ET.fromstring(
        f'''<link name="test_link">
  <inertial>
    <origin xyz="{xyz}" rpy="{rpy}" />
    <mass value="2.5" />
    <inertia {inertia_attributes} />
  </inertial>
</link>'''
    )
    return link


def _tensor_from_attributes(inertia):
    values = inertia.attrib
    return np.array(
        [
            [float(values["ixx"]), float(values["ixy"]), float(values["ixz"])],
            [float(values["ixy"]), float(values["iyy"]), float(values["iyz"])],
            [float(values["ixz"]), float(values["iyz"]), float(values["izz"])],
        ]
    )


def test_urdf_normalization_preserves_link_frame_inertia_and_com(tmp_path):
    link = _link_with_inertia(
        'ixx="2.0" ixy="0.2" ixz="0.1" iyy="3.0" iyz="0.25" izz="4.0"'
    )
    inertial = link.find("inertial")
    origin = inertial.find("origin")
    inertia = inertial.find("inertia")
    original_xyz = tuple(float(value) for value in origin.attrib["xyz"].split())
    original_rotation = Rotation.from_euler("xyz", [0.2, -0.4, 0.3]).as_matrix()
    original_tensor_link = original_rotation @ _tensor_from_attributes(inertia) @ original_rotation.T

    urdf_dir = tmp_path / "urdf"
    urdf_dir.mkdir()
    (tmp_path / "meshes").mkdir()
    source = urdf_dir / "robot.urdf"
    output = tmp_path / "normalized.urdf"
    robot = ET.Element("robot", {"name": "inertia_test"})
    robot.append(link)
    ET.ElementTree(robot).write(source, encoding="utf-8")

    _normalize_urdf(source, output)

    inertial = ET.parse(output).getroot().find("link/inertial")
    new_origin = inertial.find("origin")
    normalized_inertia = inertial.find("inertia")
    assert tuple(float(value) for value in new_origin.attrib["xyz"].split()) == original_xyz
    assert float(normalized_inertia.attrib["ixy"]) == 0
    assert float(normalized_inertia.attrib["ixz"]) == 0
    assert float(normalized_inertia.attrib["iyz"]) == 0

    normalized_rotation = Rotation.from_euler(
        "xyz", [float(value) for value in new_origin.attrib["rpy"].split()]
    ).as_matrix()
    normalized_tensor_link = (
        normalized_rotation
        @ _tensor_from_attributes(normalized_inertia)
        @ normalized_rotation.T
    )
    np.testing.assert_allclose(normalized_tensor_link, original_tensor_link, rtol=1e-12, atol=1e-12)
    assert np.linalg.det(normalized_rotation) == pytest.approx(1.0, abs=1e-12)


def test_principal_axis_normalization_creates_missing_inertial_origin():
    link = _link_with_inertia(
        'ixx="2.0" ixy="0.2" ixz="0.1" iyy="3.0" iyz="0.25" izz="4.0"'
    )
    inertial = link.find("inertial")
    inertial.remove(inertial.find("origin"))

    _diagonalize_urdf_inertials(link)

    origin = inertial.find("origin")
    assert origin is not None
    assert origin.attrib["xyz"] == "0 0 0"
    tensor = _tensor_from_attributes(inertial.find("inertia"))
    assert np.allclose(tensor, np.diag(np.diag(tensor)))


@pytest.mark.parametrize(
    "attributes",
    (
        'ixx="-1" ixy="0" ixz="0" iyy="2" iyz="0" izz="3"',
        'ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="3"',
        'ixx="nan" ixy="0" ixz="0" iyy="2" iyz="0" izz="3"',
    ),
)
def test_rejects_nonphysical_or_nonfinite_inertia_tensor(attributes):
    link = _link_with_inertia(attributes)

    with pytest.raises(ValueError, match="test_link.*inertia"):
        _diagonalize_urdf_inertials(link)
