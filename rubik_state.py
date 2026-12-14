from dataclasses import dataclass
import random

from rubik_solver import Cube, init_solver

SOLVED_FACELETS = "".join(face * 9 for face in "URFDLB")
FACES = "URFDLB"


@dataclass(frozen=True)
class PreparedScramble:
    moves: str
    facelets: str


def validate_facelets(facelets: str) -> bool:
    """Return whether facelets encode a legal fixed-center URFDLB state."""
    if not isinstance(facelets, str) or len(facelets) != 54:
        return False
    if any(face not in FACES for face in facelets):
        return False
    if any(facelets.count(face) != 9 for face in FACES):
        return False
    if any(facelets[face_index * 9 + 4] != face for face_index, face in enumerate(FACES)):
        return False

    cube = Cube.from_string(facelets)
    if cube.verify() is not True:
        return False
    return cube.as_string() == facelets


def prepare_scramble(seed: int, move_count: int = 25) -> PreparedScramble:
    """Create and verify a legal face-turn scramble from the solved state."""
    if move_count < 1:
        raise ValueError("move_count must be positive")
    rng = random.Random(seed)
    moves = []
    previous_face = None
    for _ in range(move_count):
        face = rng.choice([face for face in FACES if face != previous_face])
        suffix = rng.choice(("", "2", "'"))
        moves.append(face + suffix)
        previous_face = face

    algorithm = " ".join(moves)
    init_solver()
    cube = Cube().move(algorithm)
    facelets = cube.as_string()
    if not validate_facelets(facelets):
        raise RuntimeError("generated scramble failed cube-state validation")
    return PreparedScramble(moves=algorithm, facelets=facelets)

