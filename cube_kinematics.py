"""Deterministic logical cube turns for the RUA task pipeline.

This module models facelet state transitions only. It does not represent
contact, torque, robot joints, or MuJoCo layer mechanics.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from rubik_solver import Cube, init_solver

from rubik_state import SOLVED_FACELETS, validate_facelets


_MOVE_PATTERN = re.compile(r"^[URFDLB](?:2|')?$")


class KinematicCube:
    """Mutable canonical URFDLB facelet state with one-step legal turns."""

    def __init__(self, facelets: str):
        if not validate_facelets(facelets):
            raise ValueError("facelets must encode a legal URFDLB state")
        self._facelets = facelets

    @classmethod
    def solved(cls) -> "KinematicCube":
        """Create a solved canonical cube."""
        return cls(SOLVED_FACELETS)

    @classmethod
    def from_facelets(cls, facelets: str) -> "KinematicCube":
        """Create a cube from a legal canonical URFDLB state."""
        return cls(facelets)

    @property
    def facelets(self) -> str:
        """Return the current canonical URFDLB facelet string."""
        return self._facelets

    @property
    def is_solved(self) -> bool:
        """Whether the current state is the canonical solved state."""
        return self._facelets == SOLVED_FACELETS

    def apply_move(self, move: str) -> "KinematicCube":
        """Apply exactly one standard face move and return this cube."""
        _validate_move(move)
        init_solver()
        self._facelets = Cube.from_string(self._facelets).move(move).as_string()
        return self

    def apply_moves(self, moves: Iterable[str] | str) -> "KinematicCube":
        """Apply a sequence of standard face moves and return this cube.

        A whitespace-delimited string is accepted for compatibility with the
        solver's textual move sequence. An empty sequence leaves the state
        unchanged.
        """
        if isinstance(moves, str):
            sequence = moves.split()
        else:
            try:
                sequence = list(moves)
            except TypeError as exc:
                raise ValueError("moves must be an iterable of move strings") from exc
        for move in sequence:
            _validate_move(move)
        for move in sequence:
            self.apply_move(move)
        return self


def _validate_move(move: str) -> None:
    if not isinstance(move, str) or _MOVE_PATTERN.fullmatch(move) is None:
        raise ValueError(f"move must use standard URFDLB notation: {move!r}")
