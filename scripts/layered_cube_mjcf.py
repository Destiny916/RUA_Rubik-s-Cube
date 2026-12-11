"""MuJoCo fixture for testing servo-driven Rubik layer turns.

The unselected cubies are anchored to the world as if the cube core were held
in a fixture. The selected layer is attached to a hinged carrier with runtime
weld constraints and rotated by a position actuator. This isolates layer
kinematics and MuJoCo constraint behavior. It does not model a hand, grasp,
contact-driven turn, or the G2 robot.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np

from cube_kinematics import KinematicCube
from cube_pose import FACE_NORMALS, KinematicCubieCube, Vector3
from rubik_state import SOLVED_FACELETS


CUBIE_PITCH_M = 0.0183
CUBIE_HALF_SIZE_M = 0.00845
STICKER_HALF_SIZE_M = 0.00745
STICKER_HALF_THICKNESS_M = 0.0002
_MOVE_PATTERN = re.compile(r"^([URFDLB])(?:2|')?$")
_FACE_FOR_NORMAL = {normal: face for face, normal in FACE_NORMALS.items()}
_FACE_COLORS = {
    "U": (0.96, 0.96, 0.92, 1.0),
    "R": (0.80, 0.04, 0.03, 1.0),
    "F": (0.05, 0.62, 0.12, 1.0),
    "D": (0.96, 0.78, 0.02, 1.0),
    "L": (1.0, 0.34, 0.02, 1.0),
    "B": (0.02, 0.18, 0.85, 1.0),
}
_QUATERNION_FOR_STICKER_NORMAL = {
    (0, 0, 1): (1.0, 0.0, 0.0, 0.0),
    (0, 0, -1): (0.0, 1.0, 0.0, 0.0),
    (1, 0, 0): (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0),
    (-1, 0, 0): (math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0),
    (0, 1, 0): (math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0),
    (0, -1, 0): (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0),
}


@dataclass(frozen=True)
class LayerTurnReport:
    move: str
    success: bool
    max_angle_error_rad: float
    simulation_steps: int
    anchored_cubies: int
    rolled_back: bool = False
    requires_reset: bool = False
    error: str | None = None


@dataclass(frozen=True)
class RGBDObservation:
    """Rendered camera data/calibration, independent of state oracles."""

    rgb: np.ndarray
    depth_m: np.ndarray
    fovy_rad: float
    camera_position_world: tuple[float, float, float]
    camera_rotation_world: np.ndarray


def _cubie_name(identity: Vector3) -> str:
    return "cubie_" + "_".join(f"{'p' if value >= 0 else 'n'}{abs(value)}" for value in identity)


def _identity_coordinates() -> tuple[Vector3, ...]:
    return tuple(
        (x, y, z)
        for x in (-1, 0, 1)
        for y in (-1, 0, 1)
        for z in (-1, 0, 1)
        if (x, y, z) != (0, 0, 0)
    )


def _camera_quaternion(
    position: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    position_array = np.asarray(position, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - position_array
    forward /= np.linalg.norm(forward)
    up_reference = np.asarray((0.0, 1.0, 0.0) if abs(forward[2]) > 0.95 else (0.0, 0.0, 1.0))
    right = np.cross(forward, up_reference)
    right /= np.linalg.norm(right)
    backward = -forward
    up = np.cross(backward, right)
    rotation = np.column_stack((right, up, backward))
    quaternion = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))
    return tuple(float(value) for value in quaternion)


def build_layered_cube_mjcf() -> str:
    """Build an isolated, constrained 26-cubie turn fixture as MJCF XML."""
    root = ET.Element("mujoco", {"model": "layered_rubiks_cube_fixture"})
    ET.SubElement(
        root,
        "compiler",
        {"angle": "radian", "autolimits": "true", "inertiafromgeom": "true"},
    )
    ET.SubElement(
        root,
        "option",
        {
            "timestep": "0.002",
            "gravity": "0 0 0",
            "integrator": "implicitfast",
            "solver": "Newton",
            "iterations": "80",
            "tolerance": "1e-10",
        },
    )
    ET.SubElement(root, "size", {"njmax": "2000", "nconmax": "200"})

    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "joint", {"damping": "0.001", "armature": "0.00001"})
    ET.SubElement(
        defaults,
        "geom",
        {"contype": "0", "conaffinity": "0", "condim": "3", "friction": "0.8 0.01 0.001"},
    )

    assets = ET.SubElement(root, "asset")
    for face, color in _FACE_COLORS.items():
        ET.SubElement(
            assets,
            "material",
            {"name": f"sticker_material_{face}", "rgba": " ".join(map(str, color))},
        )
    ET.SubElement(assets, "material", {"name": "cubie_core", "rgba": "0.04 0.04 0.045 1"})

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {
            "name": "cube_observation_light",
            "pos": "-0.2 -0.25 0.35",
            "dir": "0.35 0.45 -1",
            "directional": "true",
            "diffuse": "0.9 0.9 0.9",
        },
    )
    camera_specs = {
        "cube_camera_oblique": (-0.16, -0.16, 0.22),
        "cube_camera_overhead": (0.0, 0.0, 0.18),
    }
    for camera_name, position in camera_specs.items():
        quaternion = _camera_quaternion(position, (0.0, 0.0, 0.0))
        ET.SubElement(
            worldbody,
            "camera",
            {
                "name": camera_name,
                "pos": " ".join(f"{value:.8f}" for value in position),
                "quat": " ".join(f"{value:.9f}" for value in quaternion),
                "fovy": "70",
            },
        )
    anchor = ET.SubElement(worldbody, "body", {"name": "cube_fixture_anchor", "pos": "0 0 0"})
    ET.SubElement(
        anchor,
        "geom",
        {
            "name": "anchor_invisible",
            "type": "sphere",
            "size": "0.0005",
            "mass": "0.01",
            "rgba": "0 0 0 0",
        },
    )

    cubies = KinematicCubieCube.solved().cubies
    for identity in sorted(cubies):
        name = _cubie_name(identity)
        position = tuple(value * CUBIE_PITCH_M for value in identity)
        body = ET.SubElement(
            worldbody,
            "body",
            {"name": name, "pos": " ".join(f"{value:.9f}" for value in position)},
        )
        ET.SubElement(body, "freejoint", {"name": f"free_{name}"})
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"core_geom_{name}",
                "type": "box",
                "size": f"{CUBIE_HALF_SIZE_M:.8f} {CUBIE_HALF_SIZE_M:.8f} {CUBIE_HALF_SIZE_M:.8f}",
                "mass": "0.0025",
                "material": "cubie_core",
            },
        )
        for normal in sorted(cubies[identity].sticker_normals):
            face = _FACE_FOR_NORMAL[normal]
            local_position = tuple(
                value * (CUBIE_HALF_SIZE_M + STICKER_HALF_THICKNESS_M)
                for value in normal
            )
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"sticker_{face}_{name}",
                    "type": "box",
                    "pos": " ".join(f"{value:.8f}" for value in local_position),
                    "quat": " ".join(
                        f"{value:.9f}" for value in _QUATERNION_FOR_STICKER_NORMAL[normal]
                    ),
                    "size": (
                        f"{STICKER_HALF_SIZE_M:.8f} {STICKER_HALF_SIZE_M:.8f} "
                        f"{STICKER_HALF_THICKNESS_M:.8f}"
                    ),
                    "material": f"sticker_material_{face}",
                    "group": "2",
                },
            )

    for face, normal in FACE_NORMALS.items():
        carrier = ET.SubElement(worldbody, "body", {"name": f"carrier_{face}", "pos": "0 0 0"})
        ET.SubElement(
            carrier,
            "joint",
            {
                "name": f"hinge_{face}",
                "type": "hinge",
                "pos": "0 0 0",
                "axis": " ".join(map(str, normal)),
                "range": "-3.2 3.2",
                "limited": "true",
                "damping": "0.002",
                "armature": "0.00001",
            },
        )
        ET.SubElement(
            carrier,
            "inertial",
            {"pos": "0 0 0", "mass": "0.05", "diaginertia": "0.0001 0.0001 0.0001"},
        )

    equality = ET.SubElement(root, "equality")
    # One world-anchor weld per cubie models the restrained, nonmoving cube
    # core. Each turn releases only the selected layer from this fixture.
    for identity in sorted(cubies):
        ET.SubElement(
            equality,
            "weld",
            {
                "name": _anchor_weld_name(identity),
                "body1": "cube_fixture_anchor",
                "body2": _cubie_name(identity),
                "active": "false",
            },
        )
    # Predeclare every possible cubie-to-carrier weld because a cubie can be
    # selected by a different face after earlier turns.
    for face in FACE_NORMALS:
        for identity in sorted(cubies):
            ET.SubElement(
                equality,
                "weld",
                {
                    "name": _carrier_weld_name(face, identity),
                    "body1": f"carrier_{face}",
                    "body2": _cubie_name(identity),
                    "active": "false",
                },
            )

    actuators = ET.SubElement(root, "actuator")
    for face in FACE_NORMALS:
        ET.SubElement(
            actuators,
            "position",
            {
                "name": f"servo_{face}",
                "joint": f"hinge_{face}",
                "kp": "0.02",
                "forcerange": "-0.02 0.02",
                "ctrlrange": "-3.2 3.2",
            },
        )

    return ET.tostring(root, encoding="unicode")


def _anchor_weld_name(identity: Vector3) -> str:
    return f"anchor_{_cubie_name(identity)}"


def _carrier_weld_name(face: str, identity: Vector3) -> str:
    return f"grip_{face}_{_cubie_name(identity)}"


def _parse_move(move: str) -> tuple[str, float]:
    match = _MOVE_PATTERN.fullmatch(move) if isinstance(move, str) else None
    if match is None:
        raise ValueError(f"move must use standard URFDLB notation: {move!r}")
    face = match.group(1)
    suffix = move[1:]
    clockwise_turns = 2 if suffix == "2" else -1 if suffix == "'" else 1
    target_angle = -clockwise_turns * math.pi / 2
    return face, target_angle


class LayeredCubeSimulator:
    """A constrained MuJoCo layer-turn fixture with servo-driven carriers."""

    def __init__(self, *, max_steps_per_turn: int = 1200):
        if type(max_steps_per_turn) is not int or max_steps_per_turn <= 0:
            raise ValueError("max_steps_per_turn must be a positive integer")
        self.model = mujoco.MjModel.from_xml_string(build_layered_cube_mjcf())
        self.data = mujoco.MjData(self.model)
        self.max_steps_per_turn = max_steps_per_turn
        self._requires_reset = False
        self._pose = KinematicCubieCube.solved()
        self._logical_facelets = SOLVED_FACELETS
        self._body_ids = {
            identity: mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                _cubie_name(identity),
            )
            for identity in self._pose.cubies
        }
        self._anchor_eq_ids = {
            identity: self._equality_id(_anchor_weld_name(identity))
            for identity in self._pose.cubies
        }
        self._carrier_eq_ids = {
            (face, identity): self._equality_id(_carrier_weld_name(face, identity))
            for face in FACE_NORMALS
            for identity in self._pose.cubies
        }
        self._hinge_joint_ids = {
            face: mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                f"hinge_{face}",
            )
            for face in FACE_NORMALS
        }
        self._actuator_ids = {
            face: mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                f"servo_{face}",
            )
            for face in FACE_NORMALS
        }
        self._initialize_world_anchors()

    @property
    def requires_reset(self) -> bool:
        """Whether a failed rollback invalidated the model/pose correspondence."""
        return self._requires_reset

    @property
    def cubie_count(self) -> int:
        return len(self._body_ids)

    @property
    def face_carrier_count(self) -> int:
        return len(self._hinge_joint_ids)

    @property
    def anchored_cubies(self) -> int:
        """Number of cubies currently constrained to the fixture anchor."""
        return self._active_anchor_count()

    @property
    def expected_pose(self) -> KinematicCubieCube:
        self._ensure_valid_pose()
        return self._pose

    def turn(self, move: str) -> LayerTurnReport:
        """Actuate one layer turn while the other cubies remain fixture-held."""
        if self._requires_reset:
            raise RuntimeError("layered-cube fixture requires reset after an incomplete rollback")
        face, target_angle = _parse_move(move)
        normal = FACE_NORMALS[face]
        selected = frozenset(
            identity
            for identity, cubie in self._pose.cubies.items()
            if cubie.position in KinematicCubieCube.selected_layer_coordinates(face)
        )
        if len(selected) != 9:
            raise RuntimeError(f"face {face} selected {len(selected)} cubies instead of nine")

        for identity in selected:
            self.data.eq_active[self._anchor_eq_ids[identity]] = False
            weld_id = self._carrier_eq_ids[(face, identity)]
            self._set_weld_relative_pose(weld_id, f"carrier_{face}", _cubie_name(identity))
            self.data.eq_active[weld_id] = True

        mujoco.mj_forward(self.model, self.data)
        actuator_id = self._actuator_ids[face]
        self.data.ctrl[actuator_id] = target_angle
        joint_id = self._hinge_joint_ids[face]
        qpos_address = int(self.model.jnt_qposadr[joint_id])
        qvel_address = int(self.model.jnt_dofadr[joint_id])
        settled_steps = 0
        simulation_steps = 0
        angle_error = float("inf")
        for simulation_steps in range(1, self.max_steps_per_turn + 1):
            mujoco.mj_step(self.model, self.data)
            angle_error = abs(float(self.data.qpos[qpos_address]) - target_angle)
            speed = abs(float(self.data.qvel[qvel_address]))
            if angle_error < 0.01 and speed < 0.04:
                settled_steps += 1
                if settled_steps >= 5:
                    break
            else:
                settled_steps = 0

        carrier_speed = abs(float(self.data.qvel[qvel_address]))
        success = (
            settled_steps >= 5
            and angle_error < 0.01
            and carrier_speed < 0.04
            and bool(np.all(np.isfinite(self.data.qpos)))
            and bool(np.all(np.isfinite(self.data.qvel)))
        )
        if not success:
            rolled_back = self._rollback_carrier(face)
            self._detach_carrier_and_reanchor(face, selected)
            if not rolled_back:
                self._requires_reset = True
            return LayerTurnReport(
                move=move,
                success=False,
                max_angle_error_rad=angle_error,
                simulation_steps=simulation_steps,
                anchored_cubies=self._active_anchor_count(),
                rolled_back=rolled_back,
                requires_reset=self._requires_reset,
                error="carrier did not reach the requested angle within the step limit",
            )

        self._detach_carrier_and_reanchor(face, selected)
        candidate_pose = KinematicCubieCube(self._pose.cubies).apply_move(move)
        candidate_facelets = KinematicCube.from_facelets(self._logical_facelets).apply_move(move).facelets
        self._pose = candidate_pose
        try:
            physical_facelets = self.facelets_from_simulator_state()
            expected_positions = {
                identity: cubie.position for identity, cubie in candidate_pose.cubies.items()
            }
            expected_normals = {
                identity: cubie.sticker_normals for identity, cubie in candidate_pose.cubies.items()
            }
            physical_positions = self.cubie_positions()
            physical_normals = self.cubie_sticker_normals()
            anchored_cubies = self.anchored_cubies
        except Exception as exc:
            self._requires_reset = True
            return LayerTurnReport(
                move=move,
                success=False,
                max_angle_error_rad=angle_error,
                simulation_steps=simulation_steps,
                anchored_cubies=self._active_anchor_count(),
                requires_reset=True,
                error=f"MuJoCo postcondition derivation failed: {exc}",
            )

        if (
            physical_positions != expected_positions
            or physical_normals != expected_normals
            or physical_facelets != candidate_facelets
            or anchored_cubies != 26
        ):
            self._requires_reset = True
            return LayerTurnReport(
                move=move,
                success=False,
                max_angle_error_rad=angle_error,
                simulation_steps=simulation_steps,
                anchored_cubies=self._active_anchor_count(),
                requires_reset=True,
                error="MuJoCo postcondition did not match the canonical layer-turn state",
            )
        self._logical_facelets = candidate_facelets
        return LayerTurnReport(
            move=move,
            success=True,
            max_angle_error_rad=angle_error,
            simulation_steps=simulation_steps,
            anchored_cubies=self._active_anchor_count(),
            rolled_back=False,
            requires_reset=False,
        )

    def reset(self) -> None:
        """Restore the solved fixture after a rollback failure."""
        self.data.eq_active[:] = False
        self.data.ctrl[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[:] = 0.0
        for identity, body_id in self._body_ids.items():
            joint_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                f"free_{_cubie_name(identity)}",
            )
            address = int(self.model.jnt_qposadr[joint_id])
            self.data.qpos[address : address + 3] = np.asarray(identity) * CUBIE_PITCH_M
            self.data.qpos[address + 3] = 1.0
        self._pose = KinematicCubieCube.solved()
        self._logical_facelets = SOLVED_FACELETS
        self._requires_reset = False
        mujoco.mj_forward(self.model, self.data)
        self._initialize_world_anchors()

    def body_poses(self) -> dict[Vector3, tuple[tuple[float, ...], tuple[float, ...]]]:
        """Return current world position and MuJoCo wxyz quaternion by identity."""
        mujoco.mj_forward(self.model, self.data)
        return {
            identity: (
                tuple(float(value) for value in self.data.xpos[body_id]),
                tuple(float(value) for value in self.data.xquat[body_id]),
            )
            for identity, body_id in self._body_ids.items()
        }

    def render_rgbd(
        self,
        *,
        camera_name: str = "cube_camera_oblique",
        width: int = 640,
        height: int = 480,
    ) -> RGBDObservation:
        """Render RGB and depth from a declared MuJoCo camera.

        Returned pixels can be passed to :class:`RGBDFaceletDecoder`. They are
        rendered observations, separate from `facelets_from_simulator_state`.
        """
        if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            raise ValueError("render width and height must be positive integers")
        camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if camera_id < 0:
            raise ValueError(f"unknown MuJoCo camera: {camera_name}")
        mujoco.mj_forward(self.model, self.data)
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        try:
            renderer.update_scene(self.data, camera=camera_name)
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            depth_m = renderer.render().copy()
            renderer.disable_depth_rendering()
        finally:
            renderer.close()
        return RGBDObservation(
            rgb=rgb,
            depth_m=depth_m,
            fovy_rad=float(np.deg2rad(self.model.cam_fovy[camera_id])),
            camera_position_world=tuple(float(value) for value in self.data.cam_xpos[camera_id]),
            camera_rotation_world=self.data.cam_xmat[camera_id].reshape(3, 3).copy(),
        )

    def cubie_positions(self) -> dict[Vector3, Vector3]:
        self._ensure_valid_pose()
        poses = self.body_poses()
        return {
            identity: tuple(
                int(round(position[axis] / CUBIE_PITCH_M)) for axis in range(3)
            )
            for identity, (position, _) in poses.items()
        }

    def cubie_sticker_normals(self) -> dict[Vector3, frozenset[Vector3]]:
        self._ensure_valid_pose()
        mujoco.mj_forward(self.model, self.data)
        normals_by_identity = {}
        for identity, cubie in self._pose.cubies.items():
            body_id = self._body_ids[identity]
            rotation = self.data.xmat[body_id].reshape(3, 3)
            normals = set()
            for local_normal in _identity_normals(identity):
                world_normal = rotation @ np.asarray(local_normal, dtype=np.float64)
                normals.add(tuple(int(round(component)) for component in world_normal))
            normals_by_identity[identity] = frozenset(normals)
        return normals_by_identity

    def facelets_from_simulator_state(self) -> str:
        """Return facelets derived from MuJoCo body state, not camera pixels."""
        self._ensure_valid_pose()
        mujoco.mj_forward(self.model, self.data)
        facelets = ["?"] * 54
        for identity, body_id in self._body_ids.items():
            position = tuple(
                int(round(float(value) / CUBIE_PITCH_M))
                for value in self.data.xpos[body_id]
            )
            rotation = self.data.xmat[body_id].reshape(3, 3)
            for local_normal in _identity_normals(identity):
                world_normal_array = rotation @ np.asarray(local_normal, dtype=np.float64)
                world_normal = tuple(int(round(component)) for component in world_normal_array)
                face = _FACE_FOR_NORMAL.get(world_normal)
                if face is None:
                    raise RuntimeError(f"cubie has a non-axis sticker normal {world_normal}")
                row, column = _face_grid_cell(face, position)
                facelets["URFDLB".index(face) * 9 + row * 3 + column] = _FACE_FOR_NORMAL[local_normal]
        result = "".join(facelets)
        if "?" in result:
            raise RuntimeError("MuJoCo cubies did not produce all 54 facelets")
        return result

    def _ensure_valid_pose(self) -> None:
        if self._requires_reset:
            raise RuntimeError("layered-cube fixture requires reset before canonical state queries")

    def _initialize_world_anchors(self) -> None:
        self.data.eq_active[:] = False
        mujoco.mj_forward(self.model, self.data)
        for identity in self._body_ids:
            weld_id = self._anchor_eq_ids[identity]
            self._set_weld_relative_pose(weld_id, "cube_fixture_anchor", _cubie_name(identity))
            self.data.eq_active[weld_id] = True
        mujoco.mj_forward(self.model, self.data)

    def _detach_carrier_and_reanchor(self, face: str, selected: frozenset[Vector3]) -> None:
        mujoco.mj_forward(self.model, self.data)
        for identity in selected:
            carrier_weld_id = self._carrier_eq_ids[(face, identity)]
            self.data.eq_active[carrier_weld_id] = False
            anchor_weld_id = self._anchor_eq_ids[identity]
            self._set_weld_relative_pose(
                anchor_weld_id,
                "cube_fixture_anchor",
                _cubie_name(identity),
            )
            self.data.eq_active[anchor_weld_id] = True

        joint_id = self._hinge_joint_ids[face]
        self.data.qpos[int(self.model.jnt_qposadr[joint_id])] = 0.0
        self.data.qvel[int(self.model.jnt_dofadr[joint_id])] = 0.0
        self.data.ctrl[self._actuator_ids[face]] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _rollback_carrier(self, face: str) -> bool:
        actuator_id = self._actuator_ids[face]
        joint_id = self._hinge_joint_ids[face]
        qpos_address = int(self.model.jnt_qposadr[joint_id])
        qvel_address = int(self.model.jnt_dofadr[joint_id])
        self.data.ctrl[actuator_id] = 0.0
        settled_steps = 0
        max_rollback_steps = max(1000, self.max_steps_per_turn * 4)
        for _ in range(max_rollback_steps):
            mujoco.mj_step(self.model, self.data)
            angle_error = abs(float(self.data.qpos[qpos_address]))
            speed = abs(float(self.data.qvel[qvel_address]))
            if angle_error < 0.0001 and speed < 0.001:
                settled_steps += 1
                if settled_steps >= 5:
                    return bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
            else:
                settled_steps = 0
        return False

    def _active_anchor_count(self) -> int:
        return sum(bool(self.data.eq_active[equality_id]) for equality_id in self._anchor_eq_ids.values())

    def _set_weld_relative_pose(self, equality_id: int, body1_name: str, body2_name: str) -> None:
        body1_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body1_name)
        body2_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body2_name)
        relative_rotation = np.empty(4, dtype=np.float64)
        inverse_body1_rotation = np.empty(4, dtype=np.float64)
        mujoco.mju_negQuat(inverse_body1_rotation, self.data.xquat[body1_id])
        mujoco.mju_mulQuat(relative_rotation, inverse_body1_rotation, self.data.xquat[body2_id])
        relative_position = np.empty(3, dtype=np.float64)
        mujoco.mju_rotVecQuat(
            relative_position,
            self.data.xpos[body2_id] - self.data.xpos[body1_id],
            inverse_body1_rotation,
        )
        self.model.eq_data[equality_id, 3:10] = np.concatenate((relative_position, relative_rotation))

    def _equality_id(self, name: str) -> int:
        equality_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, name)
        if equality_id < 0:
            raise ValueError(f"missing weld equality {name}")
        return equality_id


def _identity_normals(identity: Vector3) -> tuple[Vector3, ...]:
    return tuple(
        tuple(component if axis == index else 0 for index in range(3))
        for axis, component in enumerate(identity)
        if component
    )


def _face_grid_cell(face: str, position: Vector3) -> tuple[int, int]:
    x, y, z = position
    coordinates = {
        "U": (1 - x, 1 - y),
        "R": (1 - z, x + 1),
        "F": (1 - z, 1 - y),
        "D": (x + 1, 1 - y),
        "L": (1 - z, 1 - x),
        "B": (1 - z, y + 1),
    }
    row, column = coordinates[face]
    if row not in range(3) or column not in range(3):
        raise RuntimeError(f"position {position} is outside face {face}")
    return row, column


__all__ = [
    "LayerTurnReport",
    "LayeredCubeSimulator",
    "RGBDObservation",
    "build_layered_cube_mjcf",
]
