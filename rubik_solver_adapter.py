from dataclasses import dataclass

from rubik_solver import Cube, init_solver, solve

from rubik_state import SOLVED_FACELETS, validate_facelets


@dataclass(frozen=True)
class CubeSolution:
    input_facelets: str
    moves: tuple[str, ...]
    solved_facelets: str


def solve_facelets(facelets: str) -> CubeSolution:
    """Solve a legal URFDLB state and verify the returned moves by replay."""
    if not validate_facelets(facelets):
        raise ValueError("facelets must encode a legal fixed-center URFDLB state")
    if facelets == SOLVED_FACELETS:
        return CubeSolution(
            input_facelets=facelets,
            moves=(),
            solved_facelets=SOLVED_FACELETS,
        )

    init_solver()
    cube = Cube.from_string(facelets)
    solution_text = solve(cube)
    moves = tuple(solution_text.split())

    replayed_cube = Cube.from_string(facelets)
    if moves:
        replayed_cube.move(" ".join(moves))

    solved_facelets = replayed_cube.as_string()
    if solved_facelets != SOLVED_FACELETS:
        raise RuntimeError("solver output did not replay to the solved cube")

    return CubeSolution(
        input_facelets=facelets,
        moves=moves,
        solved_facelets=solved_facelets,
    )
