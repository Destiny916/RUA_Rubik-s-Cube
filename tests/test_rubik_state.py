from rubik_solver import Cube, init_solver
from rubik_state import validate_facelets, prepare_scramble


def test_solved_state_is_valid():
    init_solver()
    assert validate_facelets(Cube().as_string())


def test_seeded_scramble_replays_from_solved():
    prepared = prepare_scramble(seed=41, move_count=25)
    replayed = Cube().move(prepared.moves)
    assert replayed.as_string() == prepared.facelets
    assert validate_facelets(prepared.facelets)


def test_rejects_wrong_sticker_counts():
    solved = Cube().as_string()
    assert not validate_facelets(solved[:-1] + "U")


def test_rejects_invalid_centers():
    stickers = list(Cube().as_string())
    stickers[4], stickers[13] = stickers[13], stickers[4]
    assert not validate_facelets("".join(stickers))


def test_rejects_duplicate_cubies():
    cube = Cube()
    cube.cp[0] = cube.cp[1]
    assert not validate_facelets(cube.as_string())


def test_rejects_corner_twist_edge_flip_and_permutation_parity():
    twisted = Cube()
    twisted.co[0] = 1
    assert not validate_facelets(twisted.as_string())

    flipped = Cube()
    flipped.eo[0] = 1
    assert not validate_facelets(flipped.as_string())

    odd_corner_permutation = Cube()
    odd_corner_permutation.cp[0], odd_corner_permutation.cp[1] = 1, 0
    assert not validate_facelets(odd_corner_permutation.as_string())

