import pytest

from cube_pose import Cubie, KinematicCubieCube


FACES = "URFDLB"
FACE_NORMALS = {
    "U": (0, 0, 1),
    "R": (0, -1, 0),
    "F": (-1, 0, 0),
    "D": (0, 0, -1),
    "L": (0, 1, 0),
    "B": (1, 0, 0),
}


def all_identities():
    return {
        (x, y, z)
        for x in (-1, 0, 1)
        for y in (-1, 0, 1)
        for z in (-1, 0, 1)
        if (x, y, z) != (0, 0, 0)
    }


def test_solved_pose_contains_all_visible_cubies_and_is_solved():
    cube = KinematicCubieCube.solved()

    assert cube.is_solved
    assert set(cube.cubies) == all_identities()
    assert {cubie.position for cubie in cube.cubies.values()} == all_identities()
    assert len(cube.cubies) == 26


def test_selected_layer_coordinates_have_nine_positions_for_each_face():
    cube = KinematicCubieCube.solved()

    for face, normal in FACE_NORMALS.items():
        axis = next(index for index, component in enumerate(normal) if component)
        expected = {
            position
            for position in all_identities()
            if position[axis] == normal[axis]
        }
        assert cube.selected_layer_coordinates(face) == expected


@pytest.mark.parametrize("face", FACES)
def test_quarter_turn_moves_exactly_selected_nine_identities(face):
    cube = KinematicCubieCube.solved()
    before = {identity: cubie.position for identity, cubie in cube.cubies.items()}
    selected = cube.selected_layer_coordinates(face)
    selected_identities = {
        identity for identity, position in before.items() if position in selected
    }

    cube.apply_move(face)

    assert len(selected_identities) == 9
    assert all(
        cube.cubies[identity].position == before[identity]
        for identity in all_identities() - selected_identities
    )


@pytest.mark.parametrize("face", FACES)
def test_quarter_turn_rotates_all_sticker_normals_with_selected_cubies(face):
    cube = KinematicCubieCube.solved()
    identity = next(
        identity
        for identity in all_identities()
        if identity in cube.selected_layer_coordinates(face)
        and sum(component != 0 for component in identity) == 3
    )
    original_normals = cube.cubies[identity].sticker_normals

    cube.apply_move(face)

    assert cube.cubies[identity].sticker_normals != original_normals
    assert len(cube.cubies[identity].sticker_normals) == 3


@pytest.mark.parametrize("face", FACES)
def test_sticker_normals_match_each_cubies_current_position_after_a_turn(face):
    cube = KinematicCubieCube.solved().apply_move(face)

    for cubie in cube.cubies.values():
        expected = frozenset(
            tuple(component if index == axis else 0 for index in range(3))
            for axis, component in enumerate(cubie.position)
            if component
        )
        assert cubie.sticker_normals == expected


@pytest.mark.parametrize(
    "face, source, destination",
    (
        ("U", (1, -1, 1), (-1, -1, 1)),
        ("R", (-1, -1, -1), (-1, -1, 1)),
        ("F", (-1, 1, 1), (-1, -1, 1)),
        ("D", (-1, 1, -1), (-1, -1, -1)),
        ("L", (1, 1, 1), (-1, 1, 1)),
        ("B", (1, -1, -1), (1, -1, 1)),
    ),
)
def test_plain_move_direction_matches_standard_urfdlb_turns(face, source, destination):
    cube = KinematicCubieCube.solved()

    cube.apply_move(face)

    assert cube.cubies[source].position == destination


@pytest.mark.parametrize(
    "move", tuple(face + suffix for face in FACES for suffix in ("", "'", "2"))
)
def test_every_standard_move_is_supported(move):
    cube = KinematicCubieCube.solved()

    result = cube.apply_move(move)

    assert result is cube


@pytest.mark.parametrize("face", FACES)
def test_four_quarter_turns_restore_complete_pose(face):
    cube = KinematicCubieCube.solved()
    original = cube.snapshot()

    cube.apply_moves((face, face, face, face))

    assert cube.snapshot() == original
    assert cube.is_solved


@pytest.mark.parametrize("face", FACES)
def test_inverse_and_double_turns_restore_complete_pose(face):
    original = KinematicCubieCube.solved().snapshot()

    inverse = KinematicCubieCube.solved().apply_moves((face, face + "'"))
    half = KinematicCubieCube.solved().apply_moves((face + "2", face + "2"))

    assert inverse.snapshot() == original
    assert half.snapshot() == original


def test_seeded_scramble_followed_by_inverse_restores_complete_pose():
    scramble = ("U", "R2", "F'", "D", "L2", "B", "U2", "R", "F2")
    inverse = tuple(
        move
        if move.endswith("2")
        else move + "'"
        if len(move) == 1
        else move[:-1]
        for move in reversed(scramble)
    )
    cube = KinematicCubieCube.solved().apply_moves(scramble)

    assert not cube.is_solved
    cube.apply_moves(inverse)

    assert cube.is_solved


def test_invalid_move_sequence_is_atomic():
    cube = KinematicCubieCube.solved()
    original = cube.snapshot()

    with pytest.raises(ValueError, match="move"):
        cube.apply_moves(("U", "NOPE"))

    assert cube.snapshot() == original


@pytest.mark.parametrize("position", ([1, 0, 0], (1.0, 0, 0), (True, 0, 0), (1, 0)))
def test_constructor_rejects_non_integer_lattice_positions(position):
    identity = (1, 0, 0)
    cubie = Cubie(identity, position, frozenset({(1, 0, 0)}))
    cubies = dict(KinematicCubieCube.solved().cubies)
    cubies[identity] = cubie

    with pytest.raises(ValueError, match="coordinate"):
        KinematicCubieCube(cubies)


def test_constructor_rejects_non_integer_sticker_normals():
    identity = (1, 0, 0)
    cubie = Cubie(identity, identity, frozenset({(1.0, 0, 0)}))
    cubies = dict(KinematicCubieCube.solved().cubies)
    cubies[identity] = cubie

    with pytest.raises(ValueError, match="normal"):
        KinematicCubieCube(cubies)


def test_constructor_rejects_non_cubie_mapping_values():
    cubies = dict(KinematicCubieCube.solved().cubies)
    cubies[(1, 0, 0)] = None

    with pytest.raises(ValueError, match="Cubie"):
        KinematicCubieCube(cubies)


@pytest.mark.parametrize("move", ("", "X", "U3", "U-", "u", None, 1))
def test_invalid_move_notation_is_rejected(move):
    with pytest.raises(ValueError, match="move"):
        KinematicCubieCube.solved().apply_move(move)
