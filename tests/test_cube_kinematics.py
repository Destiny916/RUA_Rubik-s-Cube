import pytest

from cube_kinematics import KinematicCube
from rubik_solver_adapter import solve_facelets
from rubik_state import SOLVED_FACELETS, prepare_scramble


def test_solved_cube_has_canonical_facelets_and_is_solved():
    cube = KinematicCube.solved()

    assert cube.facelets == SOLVED_FACELETS
    assert cube.is_solved


@pytest.mark.parametrize("move", ("U", "R", "F", "D", "L", "B"))
def test_one_move_and_its_inverse_restore_the_original_state(move):
    cube = KinematicCube.solved()

    cube.apply_move(move).apply_move(move + "'")

    assert cube.facelets == SOLVED_FACELETS
    assert cube.is_solved


@pytest.mark.parametrize("move", ("U", "R", "F", "D", "L", "B"))
def test_half_turn_applied_twice_restores_the_original_state(move):
    cube = KinematicCube.solved()

    cube.apply_move(move + "2").apply_move(move + "2")

    assert cube.facelets == SOLVED_FACELETS


def test_seeded_scramble_can_be_replayed_and_solved_one_move_at_a_time():
    scramble = prepare_scramble(seed=20261211, move_count=25)
    cube = KinematicCube.from_facelets(scramble.facelets)
    solution = solve_facelets(scramble.facelets)

    cube.apply_moves(solution.moves)

    assert cube.is_solved
    assert cube.facelets == solution.solved_facelets


def test_empty_move_sequence_is_a_no_op_and_returns_self():
    cube = KinematicCube.solved()

    result = cube.apply_moves(())

    assert result is cube
    assert cube.facelets == SOLVED_FACELETS


def test_invalid_move_sequence_is_atomic_and_does_not_apply_a_prefix():
    cube = KinematicCube.solved()

    with pytest.raises(ValueError, match="move"):
        cube.apply_moves(("U", "NOPE"))

    assert cube.facelets == SOLVED_FACELETS


@pytest.mark.parametrize("facelets", ("", "?" * 54, "U" * 54))
def test_rejects_invalid_initial_facelets(facelets):
    with pytest.raises(ValueError, match="legal"):
        KinematicCube.from_facelets(facelets)


@pytest.mark.parametrize("move", ("", "X", "U3", "U-'", 1, None))
def test_rejects_invalid_move_notation(move):
    with pytest.raises(ValueError, match="move"):
        KinematicCube.solved().apply_move(move)


def test_from_facelets_copies_the_state_and_does_not_mutate_input():
    scramble = prepare_scramble(seed=41, move_count=3)
    source = scramble.facelets
    cube = KinematicCube.from_facelets(source)
    cube.apply_move("U")

    assert source == scramble.facelets
    assert cube.facelets != source
