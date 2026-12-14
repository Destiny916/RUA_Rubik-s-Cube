import pytest
from rubik_solver import Cube, init_solver

from rubik_solver_adapter import solve_facelets
from rubik_state import FACES, SOLVED_FACELETS, prepare_scramble


def test_solved_cube_returns_no_moves():
    init_solver()
    solution = solve_facelets(Cube().as_string())

    assert solution.moves == ()
    assert solution.solved_facelets == SOLVED_FACELETS


@pytest.mark.parametrize("face", FACES)
@pytest.mark.parametrize(("scramble_suffix", "inverse_suffix"), [("", "'"), ("'", ""), ("2", "2")])
def test_one_move_cube_uses_its_inverse(face, scramble_suffix, inverse_suffix):
    init_solver()
    cube = Cube().move(face + scramble_suffix)

    solution = solve_facelets(cube.as_string())
    assert solution.moves == (face + inverse_suffix,)

    replayed_cube = Cube.from_string(solution.input_facelets)
    replayed_cube.move(" ".join(solution.moves))
    assert replayed_cube.as_string() == SOLVED_FACELETS


def test_seeded_scramble_is_solved_by_replay():
    prepared = prepare_scramble(seed=20261210, move_count=25)

    solution = solve_facelets(prepared.facelets)

    replayed_cube = Cube.from_string(prepared.facelets)
    replayed_cube.move(" ".join(solution.moves))
    assert replayed_cube.as_string() == SOLVED_FACELETS


def test_invalid_facelets_are_rejected_before_solving():
    with pytest.raises(ValueError, match="legal fixed-center"):
        solve_facelets("U" * 54)
