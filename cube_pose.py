"""Deterministic integer-lattice poses for the visible cubies of a 3x3 cube.

The model stores each of the 26 visible cubies by its solved coordinate.  A
cubie's current position and sticker normals are updated with exact integer
quarter-turn matrices for standard ``URFDLB`` face moves.  This is a pose
kinematics model only.  It does not convert facelets or model robot contact,
force, torque, joints, or MuJoCo bodies.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final


Vector3 = tuple[int, int, int]
FACES: Final[str] = "URFDLB"
_MOVE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^([URFDLB])(?:2|')?$")

# Outward normals use the same canonical frame as cube_kinematics and the
# logical state modules.
FACE_NORMALS: Final[dict[str, Vector3]] = {
    "U": (0, 0, 1),
    "R": (0, -1, 0),
    "F": (-1, 0, 0),
    "D": (0, 0, -1),
    "L": (0, 1, 0),
    "B": (1, 0, 0),
}

_VISIBLE_COORDINATES: Final[frozenset[Vector3]] = frozenset(
    (x, y, z)
    for x in (-1, 0, 1)
    for y in (-1, 0, 1)
    for z in (-1, 0, 1)
    if (x, y, z) != (0, 0, 0)
)
# Each matrix is an exact right-handed quarter-turn around x, y, or z.  The
# move parser applies the negative clockwise turn count around the outward
# face normal, including the sign of that normal in the global axis frame.
_POSITIVE_QUARTER_TURN: Final[dict[int, tuple[tuple[int, ...], ...]]] = {
    0: ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    1: ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    2: ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
}
_NEGATIVE_QUARTER_TURN: Final[dict[int, tuple[tuple[int, ...], ...]]] = {
    0: ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    1: ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    2: ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
}
_HALF_TURN: Final[dict[int, tuple[tuple[int, ...], ...]]] = {
    0: ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    1: ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    2: ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
}


def _identity_sticker_normals(identity: Vector3) -> frozenset[Vector3]:
    return frozenset(
        tuple(component if index == axis else 0 for index in range(3))
        for axis, component in enumerate(identity)
        if component
    )


def _is_visible_coordinate(value: object) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 3
        and all(type(component) is int and component in (-1, 0, 1) for component in value)
        and value != (0, 0, 0)
    )


def _is_normal(value: object) -> bool:
    return _is_visible_coordinate(value) and sum(abs(component) for component in value) == 1


@dataclass(frozen=True, slots=True)
class Cubie:
    """One visible cubie, keyed by its solved ``identity`` coordinate."""

    identity: Vector3
    position: Vector3
    sticker_normals: frozenset[Vector3]

    @property
    def coordinate(self) -> Vector3:
        """Alias for the cubie's current integer-lattice position."""
        return self.position

    @property
    def normals(self) -> frozenset[Vector3]:
        """Alias for the current outward normals of the cubie's stickers."""
        return self.sticker_normals


@dataclass(frozen=True, slots=True)
class _ParsedMove:
    axis: int
    layer_sign: int
    quarter_turns: int


def _parse_move(move: str) -> _ParsedMove:
    if not isinstance(move, str):
        raise ValueError(f"move must use standard URFDLB notation: {move!r}")
    match = _MOVE_PATTERN.fullmatch(move)
    if match is None:
        raise ValueError(f"move must use standard URFDLB notation: {move!r}")

    face = match.group(1)
    suffix = move[1:]
    clockwise_turns = 2 if suffix == "2" else 3 if suffix == "'" else 1
    normal = FACE_NORMALS[face]
    axis = next(index for index, component in enumerate(normal) if component)
    return _ParsedMove(axis, normal[axis], -clockwise_turns * normal[axis])


def _rotate_vector(vector: Vector3, axis: int, quarter_turns: int) -> Vector3:
    """Apply an exact integer rotation by a multiple of 90 degrees."""
    quarter_turns %= 4
    if quarter_turns == 0:
        return vector
    matrix = (
        _POSITIVE_QUARTER_TURN
        if quarter_turns == 1
        else _HALF_TURN
        if quarter_turns == 2
        else _NEGATIVE_QUARTER_TURN
    )[axis]
    return tuple(
        sum(matrix[row][column] * vector[column] for column in range(3))
        for row in range(3)
    )


class KinematicCubieCube:
    """Mutable pose of all 26 visible cubies on the integer cube lattice."""

    def __init__(self, cubies: Mapping[Vector3, Cubie] | None = None):
        self._cubies = dict(cubies) if cubies is not None else self._solved_cubies()
        self._validate_state()

    @classmethod
    def solved(cls) -> "KinematicCubieCube":
        """Create a solved pose with one cubie at each visible coordinate."""
        return cls()

    @staticmethod
    def _solved_cubies() -> dict[Vector3, Cubie]:
        return {
            identity: Cubie(
                identity=identity,
                position=identity,
                sticker_normals=_identity_sticker_normals(identity),
            )
            for identity in sorted(_VISIBLE_COORDINATES)
        }

    @property
    def cubies(self) -> Mapping[Vector3, Cubie]:
        """Read-only mapping from solved identity to current cubie pose."""
        return MappingProxyType(self._cubies)

    @property
    def is_solved(self) -> bool:
        """Whether every cubie has its solved position and sticker normals."""
        return all(
            cubie.position == identity
            and cubie.sticker_normals == _identity_sticker_normals(identity)
            for identity, cubie in self._cubies.items()
        )

    @staticmethod
    def selected_layer_coordinates(face: str) -> frozenset[Vector3]:
        """Return the nine lattice coordinates in the layer named by ``face``."""
        if not isinstance(face, str) or face not in FACE_NORMALS:
            raise ValueError(f"face must be one of {FACES}: {face!r}")
        normal = FACE_NORMALS[face]
        axis = next(index for index, component in enumerate(normal) if component)
        sign = normal[axis]
        return frozenset(
            coordinate
            for coordinate in _VISIBLE_COORDINATES
            if coordinate[axis] == sign
        )

    def snapshot(
        self,
    ) -> tuple[tuple[Vector3, Vector3, tuple[Vector3, ...]], ...]:
        """Return a deterministic immutable state representation for tests."""
        return tuple(
            (
                identity,
                cubie.position,
                tuple(sorted(cubie.sticker_normals)),
            )
            for identity, cubie in sorted(self._cubies.items())
        )

    def apply_move(self, move: str) -> "KinematicCubieCube":
        """Apply one standard face move and return this cube."""
        self._apply_parsed_move(_parse_move(move))
        return self

    def apply_moves(self, moves: Iterable[str] | str) -> "KinematicCubieCube":
        """Apply a sequence of standard moves atomically and return this cube."""
        if isinstance(moves, str):
            sequence = moves.split()
        else:
            try:
                sequence = list(moves)
            except TypeError as exc:
                raise ValueError("moves must be an iterable of move strings") from exc

        parsed = [_parse_move(move) for move in sequence]
        for move in parsed:
            self._apply_parsed_move(move)
        return self

    def _apply_parsed_move(self, move: _ParsedMove) -> None:
        updated: dict[Vector3, Cubie] = {}
        for identity, cubie in self._cubies.items():
            if cubie.position[move.axis] != move.layer_sign:
                updated[identity] = cubie
                continue
            updated[identity] = Cubie(
                identity=identity,
                position=_rotate_vector(cubie.position, move.axis, move.quarter_turns),
                sticker_normals=frozenset(
                    _rotate_vector(normal, move.axis, move.quarter_turns)
                    for normal in cubie.sticker_normals
                ),
            )
        self._cubies = updated
        self._validate_state()

    def _validate_state(self) -> None:
        if any(not _is_visible_coordinate(identity) for identity in self._cubies):
            raise ValueError("cubie identities must be visible integer coordinates")
        if set(self._cubies) != _VISIBLE_COORDINATES:
            raise ValueError("pose must contain all 26 visible cubie identities")
        if any(not isinstance(cubie, Cubie) for cubie in self._cubies.values()):
            raise ValueError("cubies must be Cubie values")
        positions = [cubie.position for cubie in self._cubies.values()]
        if any(not _is_visible_coordinate(position) for position in positions):
            raise ValueError("cubie positions must be visible integer coordinates")
        if len(set(positions)) != len(positions):
            raise ValueError("cubie positions must be unique")
        for identity, cubie in self._cubies.items():
            if cubie.identity != identity:
                raise ValueError("cubie identity key must match its identity")
            if not isinstance(cubie.sticker_normals, frozenset) or any(
                not _is_normal(normal) for normal in cubie.sticker_normals
            ):
                raise ValueError("sticker normals must be integer unit-axis normals")
            if cubie.sticker_normals != _identity_sticker_normals(cubie.position):
                raise ValueError("sticker normals must match the cubie's current position")


__all__ = ["Cubie", "FACE_NORMALS", "FACES", "KinematicCubieCube", "Vector3"]
