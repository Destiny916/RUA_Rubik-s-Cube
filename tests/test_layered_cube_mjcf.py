import numpy as np
import pytest

from cube_kinematics import KinematicCube
from cube_pose import KinematicCubieCube
from cube_facelets_vision import RGBDFaceletDecoder
from scripts.layered_cube_mjcf import LayeredCubeSimulator
from rubik_solver_adapter import solve_facelets
from rubik_state import SOLVED_FACELETS, prepare_scramble


def _quat_distance(first, second):
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    return min(np.linalg.norm(first - second), np.linalg.norm(first + second))


@pytest.mark.parametrize(
    "move",
    tuple(face + suffix for face in "URFDLB" for suffix in ("", "'", "2")),
)
def test_mujoco_turn_matches_canonical_pose_and_facelet_state(move):
    simulator = LayeredCubeSimulator()
    expected_pose = KinematicCubieCube.solved().apply_move(move)
    expected_facelets = KinematicCube.solved().apply_move(move).facelets
    before = simulator.body_poses()

    report = simulator.turn(move)

    assert report.success
    assert report.max_angle_error_rad < 0.02
    assert report.anchored_cubies == 26
    expected_positions = {
        identity: cubie.position for identity, cubie in expected_pose.cubies.items()
    }
    expected_normals = {
        identity: cubie.sticker_normals for identity, cubie in expected_pose.cubies.items()
    }
    assert simulator.cubie_positions() == expected_positions
    assert simulator.cubie_sticker_normals() == expected_normals
    assert simulator.facelets_from_simulator_state() == expected_facelets

    after = simulator.body_poses()
    changed = {
        identity
        for identity in before
        if np.linalg.norm(np.asarray(before[identity][0]) - after[identity][0]) > 1e-3
        or _quat_distance(before[identity][1], after[identity][1]) > 1e-3
    }
    selected = {
        identity
        for identity, pose in expected_pose.cubies.items()
        if pose.position in KinematicCubieCube.selected_layer_coordinates(move[0])
    }
    assert changed == selected
    assert len(changed) == 9


@pytest.mark.parametrize("face", tuple("URFDLB"))
def test_mujoco_turn_followed_by_inverse_restores_pose_and_facelets(face):
    simulator = LayeredCubeSimulator()
    initial = simulator.body_poses()
    initial_facelets = simulator.facelets_from_simulator_state()

    simulator.turn(face)
    report = simulator.turn(face + "'")

    assert report.success
    assert simulator.facelets_from_simulator_state() == initial_facelets
    for identity, (position, quaternion) in initial.items():
        restored_position, restored_quaternion = simulator.body_poses()[identity]
        assert restored_position == pytest.approx(position, abs=1e-3)
        assert _quat_distance(restored_quaternion, quaternion) < 1e-3


def test_layer_turn_rejects_invalid_move_without_changing_physics_state():
    simulator = LayeredCubeSimulator()
    before = simulator.body_poses()

    with pytest.raises(ValueError, match="standard URFDLB"):
        simulator.turn("X")

    assert simulator.body_poses() == before


def test_incomplete_servo_turn_rolls_back_to_last_verified_state():
    simulator = LayeredCubeSimulator(max_steps_per_turn=1)
    before_poses = simulator.body_poses()
    before_facelets = simulator.facelets_from_simulator_state()

    report = simulator.turn("U")

    assert not report.success
    assert report.rolled_back
    assert not report.requires_reset
    assert simulator.facelets_from_simulator_state() == before_facelets
    restored_poses = simulator.body_poses()
    for identity, (position, quaternion) in before_poses.items():
        restored_position, restored_quaternion = restored_poses[identity]
        assert restored_position == pytest.approx(position, abs=1e-4)
        assert _quat_distance(restored_quaternion, quaternion) < 1e-4


def test_turn_does_not_succeed_at_target_angle_while_layer_is_still_moving():
    simulator = LayeredCubeSimulator(max_steps_per_turn=263)
    before_facelets = simulator.facelets_from_simulator_state()

    report = simulator.turn("U")

    assert not report.success
    assert report.rolled_back
    assert simulator.facelets_from_simulator_state() == before_facelets


def test_failed_rollback_blocks_state_queries_until_fixture_reset(monkeypatch):
    simulator = LayeredCubeSimulator(max_steps_per_turn=1)
    monkeypatch.setattr(simulator, "_rollback_carrier", lambda face: False)

    report = simulator.turn("U")

    assert not report.success
    assert not report.rolled_back
    assert report.requires_reset
    assert simulator.requires_reset
    with pytest.raises(RuntimeError, match="reset"):
        simulator.facelets_from_simulator_state()
    with pytest.raises(RuntimeError, match="reset"):
        simulator.expected_pose
    with pytest.raises(RuntimeError, match="reset"):
        simulator.cubie_positions()
    with pytest.raises(RuntimeError, match="reset"):
        simulator.cubie_sticker_normals()

    simulator.reset()

    assert not simulator.requires_reset
    assert simulator.anchored_cubies == 26
    assert simulator.cubie_positions() == {
        identity: identity for identity in simulator.expected_pose.cubies
    }
    assert simulator.facelets_from_simulator_state() == SOLVED_FACELETS


def test_turn_postcondition_mismatch_requires_reset_instead_of_reporting_success(monkeypatch):
    simulator = LayeredCubeSimulator()
    monkeypatch.setattr(simulator, "facelets_from_simulator_state", lambda: "?" * 54)

    report = simulator.turn("U")

    assert not report.success
    assert report.requires_reset
    assert "postcondition" in report.error
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="reset"):
        simulator.facelets_from_simulator_state()


def test_turn_postcondition_exception_requires_reset_instead_of_escaping(monkeypatch):
    simulator = LayeredCubeSimulator()

    def fail_facelet_read():
        raise RuntimeError("invalid sticker orientation")

    monkeypatch.setattr(simulator, "facelets_from_simulator_state", fail_facelet_read)

    report = simulator.turn("U")

    assert not report.success
    assert report.requires_reset
    assert "postcondition" in report.error


def test_mujoco_fixture_replays_seeded_scramble_and_solver_moves():
    scramble = prepare_scramble(seed=981, move_count=5)
    solution = solve_facelets(scramble.facelets)
    simulator = LayeredCubeSimulator()

    for move in scramble.moves.split():
        assert simulator.turn(move).success
    assert simulator.facelets_from_simulator_state() == scramble.facelets

    for move in solution.moves:
        assert simulator.turn(move).success

    assert simulator.facelets_from_simulator_state() == SOLVED_FACELETS


def test_post_turn_rgbd_frame_decodes_facelets_from_camera_image():
    simulator = LayeredCubeSimulator()
    expected_facelets = KinematicCube.solved().apply_move("R").facelets
    simulator.turn("R")
    observation = simulator.render_rgbd()

    result = RGBDFaceletDecoder().decode(
        observation.rgb,
        observation.depth_m,
        fovy_rad=observation.fovy_rad,
        camera_position_world=observation.camera_position_world,
        camera_rotation_world=observation.camera_rotation_world,
    )

    assert result.status == "partial_faces", result.reason
    assert result.partial_facelets is not None
    visible = [index for index, sticker in enumerate(result.partial_facelets) if sticker != "?"]
    assert visible
    assert all(result.partial_facelets[index] == expected_facelets[index] for index in visible)
    assert any(
        result.partial_facelets[index] != SOLVED_FACELETS[index]
        for index in visible
    )


def test_overhead_rgbd_view_fails_safe_when_only_one_face_is_visible():
    simulator = LayeredCubeSimulator()
    observation = simulator.render_rgbd(camera_name="cube_camera_overhead")

    result = RGBDFaceletDecoder().decode(
        observation.rgb,
        observation.depth_m,
        fovy_rad=observation.fovy_rad,
        camera_position_world=observation.camera_position_world,
        camera_rotation_world=observation.camera_rotation_world,
    )

    assert result.status == "needs_reorient"
    assert result.partial_facelets is None


def test_generated_scene_contains_six_hinged_face_carriers_and_26_cubies():
    simulator = LayeredCubeSimulator()

    assert simulator.cubie_count == 26
    assert simulator.face_carrier_count == 6
    assert set(simulator.facelets_from_simulator_state()) == set("URFDLB")
