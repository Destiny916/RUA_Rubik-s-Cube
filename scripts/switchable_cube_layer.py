"""Change the active passive layer of a settled tabletop cube in place."""

from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from rubik_state import FACES, validate_facelets
from scripts.run_g2_contact_turn import HINGE_NAME, _sticker_cell, measure_facelets


LAYER_LOCK = "hold_layer_for_grasp"
_BODY_FRAMES = {
    face: np.rint(Rotation.from_euler(axis, angle, degrees=True).as_matrix())
    for face, axis, angle in (
        ("U", "x", 0), ("D", "x", 180), ("R", "x", 90), ("L", "x", -90), ("F", "y", -90), ("B", "y", 90),
    )
}


class SwitchableCubeLayer:
    """Keep one physical hinge and map its body frame to the selected face.

    At a settled detent, the lattice is interchangeable under cube
    symmetries. Re-index its existing sticker colors into the new frame and
    keep the world-space cube pose and robot state. The selected layer still
    requires physical contact to turn after its grasp lock is released.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data
        cube_joint = model.joint("rubiks_cube_free")
        hinge = model.joint(HINGE_NAME)
        self._quaternion = int(cube_joint.qposadr[0]) + 3
        self._twist = int(cube_joint.dofadr[0])
        self._angle = int(hinge.qposadr[0])
        self._speed = int(hinge.dofadr[0])
        self._lock = model.equality(LAYER_LOCK).id
        if model.eq_obj1id[self._lock] != hinge.id:
            raise ValueError("the grasp lock must control the passive cube hinge")
        self._stickers = np.array([
            index for index in range(model.ngeom) if model.geom(index).name.startswith("sticker_")
        ])
        if len(self._stickers) != 54:
            raise ValueError("the switchable cube needs the 54 tabletop stickers")
        self._materials = {face: model.material(f"sticker_{face}").id for face in FACES}
        self._canonical_cells = {
            face: tuple(
                _sticker_cell(
                    frame @ model.geom_pos[index],
                    frame @ Rotation.from_quat(np.roll(model.geom_quat[index], -1)).as_matrix()[:, 2],
                )
                for index in self._stickers
            )
            for face, frame in _BODY_FRAMES.items()
        }
        self._face = "U"

    @property
    def active_face(self) -> str:
        return self._face

    def body_rotation(self, canonical_rotation: np.ndarray) -> np.ndarray:
        """Convert a camera-estimated world rotation to the simulator body frame."""
        return canonical_rotation @ _BODY_FRAMES[self._face]

    def facelets(self) -> str:
        return measure_facelets(self.model, self.data, canonical_from_body=_BODY_FRAMES[self._face])

    def _verified_detent(self, verified_facelets: str) -> str:
        data = self.data
        velocity = data.qvel[self._twist : self._twist + 6]
        angle = float(data.qpos[self._angle])
        if (
            not np.all(np.isfinite(velocity)) or not math.isfinite(angle)
            or not np.isfinite(data.qvel[self._speed]) or abs(data.qvel[self._speed]) >= 0.04
            or abs(math.remainder(angle, math.pi / 2)) >= 0.035
            or np.linalg.norm(velocity[:3]) > 0.01 or np.linalg.norm(velocity[3:]) > 0.08
        ):
            raise ValueError("the cube must settle at a quarter-turn detent before locking a layer")

        mujoco.mj_kinematics(self.model, data)
        measured = self.facelets()
        if not validate_facelets(verified_facelets) or measured != verified_facelets:
            raise ValueError("cube geometry disagrees with the verified turn")
        return measured

    def lock_at_detent(self, *, verified_facelets: str) -> None:
        """Lock the verified layer at its measured angle to preserve the grip."""
        self._verified_detent(verified_facelets)
        data, model = self.data, self.model
        model.eq_data[self._lock, 0] = data.qpos[self._angle] - model.qpos0[self._angle]
        data.eq_active[self._lock] = True
        mujoco.mj_forward(model, data)

    def select(self, face: str, *, verified_facelets: str) -> None:
        """Lock the next face after a vision-verified, settled quarter-turn detent."""
        if face not in _BODY_FRAMES:
            raise ValueError(f"unsupported passive layer: {face}")
        measured = self._verified_detent(verified_facelets)
        data, model = self.data, self.model

        # Rebase the rigid cube orientation without changing its world pose.
        old_to_new = _BODY_FRAMES[self._face].T @ _BODY_FRAMES[face]
        quaternion = slice(self._quaternion, self._quaternion + 4)
        world_from_old = Rotation.from_quat(np.roll(data.qpos[quaternion], -1))
        world_from_new = world_from_old * Rotation.from_matrix(old_to_new)
        materials = [self._materials[measured[index]] for index in self._canonical_cells[face]]

        model.geom_matid[self._stickers] = materials
        data.qpos[quaternion] = np.roll(world_from_new.as_quat(), 1)
        data.qpos[self._angle] = 0.0
        # Free-joint angular velocity is in body coordinates.
        angular_velocity = data.qvel[self._twist + 3 : self._twist + 6]
        angular_velocity[:] = old_to_new.T @ angular_velocity
        data.qvel[self._speed] = 0.0
        data.qacc_warmstart[self._twist : self._twist + 6] = 0.0
        data.qacc_warmstart[self._speed] = 0.0
        model.eq_data[self._lock, 0] = -model.qpos0[self._angle]
        data.eq_active[self._lock] = True
        self._face = face
        mujoco.mj_forward(model, data)
