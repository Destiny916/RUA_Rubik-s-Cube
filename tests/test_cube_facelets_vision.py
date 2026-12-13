import math
from dataclasses import replace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cube_facelets_vision import RGBDCubePoseTracker, RGBDFaceletDecoder, _PlaneGroup, _Sticker
from rua_planner import SkillCommand
from rua_runtime import CubeTaskRuntime, RuntimePhase, SkillExecutionResult
from scripts.create_mujoco_scene import create_scene


def _camera_quaternion(position, target):
    forward = np.asarray(target, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    backward = -forward
    up = np.cross(backward, right)
    xyzw = Rotation.from_matrix(np.column_stack((right, up, backward))).as_quat()
    return (xyzw[3], *xyzw[:3])


def _create_camera_rig(path):
    camera_specs = (
        ("left", (0.56, 0.38, 1.08)),
        ("right", (0.56, -0.38, 1.08)),
    )
    camera_bodies = []
    for side, position in camera_specs:
        quaternion = _camera_quaternion(position, (0.9, 0.0, 0.78))
        quaternion_text = " ".join(f"{value:.10f}" for value in quaternion)
        position_text = " ".join(f"{value:.6f}" for value in position)
        camera_bodies.append(
            f'<body name="wrist_{side}_body" pos="{position_text}">'
            f'<camera name="wrist_{side}_rgbd" mode="fixed" quat="{quaternion_text}" fovy="70" />'
            "</body>"
        )
    path.write_text(
        "<mujoco model=\"stereo_rig\">"
        "<compiler angle=\"radian\" /><asset /><worldbody>"
        "<light pos=\"0.8 0.4 2\" dir=\"0 0 -1\" directional=\"true\" />"
        f"<body name=\"camera_rig\">{''.join(camera_bodies)}</body>"
        "</worldbody></mujoco>",
        encoding="utf-8",
    )


def _render_stereo(model, data, renderer):
    observations = []
    for side in ("left", "right"):
        camera_name = f"wrist_{side}_rgbd"
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        renderer.update_scene(data, camera=camera_name)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        depth = renderer.render()
        renderer.disable_depth_rendering()
        observations.append(
            (
                rgb.copy(),
                depth.copy(),
                np.deg2rad(model.cam_fovy[camera_id]),
                tuple(float(value) for value in data.cam_xpos[camera_id]),
                data.cam_xmat[camera_id].reshape(3, 3).copy(),
            )
        )
    return observations


def _assert_visible_facelets_match_oracle(result, oracle_facelets):
    assert result.status == "partial_faces", result.reason
    assert result.partial_facelets is not None
    for index, predicted in enumerate(result.partial_facelets):
        if predicted != "?":
            assert predicted == oracle_facelets[index], (index, predicted, oracle_facelets[index])
    assert sum(value != "?" for value in result.partial_facelets) >= 9
    for face in result.visible_faces:
        assert face.cells[1][1] == face.face_id


@pytest.mark.parametrize("seed", (0, 1, 3, 8))
def test_multiview_decoder_normalizes_visible_faces_for_seeded_yaws(tmp_path, seed):
    robot = tmp_path / "camera_rig.xml"
    _create_camera_rig(robot)
    scene = tmp_path / "cube_scene.xml"
    oracle = create_scene(
        robot,
        scene,
        mode="stationary_random",
        seed=seed,
        table_center=(0.9, 0.0, 0.69),
        cube_region=(0.87, 0.87, 0.0, 0.0),
    )
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=480, width=640)
    observations = _render_stereo(model, data, renderer)

    # Decoder input contains only synchronized RGB-D and camera calibration.
    result = RGBDFaceletDecoder().decode_multiview(observations)
    _assert_visible_facelets_match_oracle(result, oracle["facelets_urfdlb"])
    renderer.close()


def test_multiview_decoder_handles_higher_resolution_rgbd_components(tmp_path):
    robot = tmp_path / "camera_rig.xml"
    _create_camera_rig(robot)
    scene = tmp_path / "cube_scene.xml"
    oracle = create_scene(
        robot,
        scene,
        mode="stationary_random",
        seed=3,
        table_center=(0.9, 0.0, 0.69),
        cube_region=(0.87, 0.87, 0.0, 0.0),
    )
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    model.vis.global_.offwidth = 1920
    model.vis.global_.offheight = 1440
    renderer = mujoco.Renderer(model, height=1440, width=1920)
    observations = _render_stereo(model, data, renderer)

    result = RGBDFaceletDecoder().decode_multiview(observations)

    _assert_visible_facelets_match_oracle(result, oracle["facelets_urfdlb"])
    renderer.close()


def test_motion_then_stop_render_decodes_only_the_stationary_final_observation(tmp_path):
    robot = tmp_path / "camera_rig.xml"
    _create_camera_rig(robot)
    scene = tmp_path / "cube_scene.xml"
    oracle = create_scene(
        robot,
        scene,
        mode="motion_then_stop",
        seed=8,
        table_center=(0.9, 0.0, 0.69),
        cube_region=(0.78, 0.96, -0.12, 0.12),
    )
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    cube_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rubiks_cube_free")
    qpos = int(model.jnt_qposadr[cube_joint])
    qvel = int(model.jnt_dofadr[cube_joint])
    table_top = oracle["table_top_z_m"]
    positions = ((0.79, -0.10), (0.92, 0.09), (0.84, -0.04))
    renderer = mujoco.Renderer(model, height=480, width=640)
    decoder = RGBDFaceletDecoder()
    last_result = None

    for timestamp, (x, y) in zip((0.0, 0.2, 0.4), positions, strict=True):
        data.qpos[qpos : qpos + 3] = (x, y, table_top + 0.028)
        yaw = timestamp * 1.2
        data.qpos[qpos + 3 : qpos + 7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        data.qvel[qvel : qvel + 6] = (0.3, 0.2, 0.0, 0.0, 0.0, 1.2)
        mujoco.mj_forward(model, data)
        moving = decoder.decode_multiview(_render_stereo(model, data, renderer))
        assert moving.status in {"partial_faces", "needs_reorient"}

    final_position = np.asarray(oracle["cube_initial_position_world_m"], dtype=np.float64)
    final_yaw = float(oracle["cube_initial_yaw_rad"])
    for _ in range(7):
        data.qpos[qpos : qpos + 3] = final_position
        data.qpos[qpos + 3 : qpos + 7] = (
            math.cos(final_yaw / 2),
            0.0,
            0.0,
            math.sin(final_yaw / 2),
        )
        data.qvel[qvel : qvel + 6] = 0
        mujoco.mj_forward(model, data)
        last_result = decoder.decode_multiview(_render_stereo(model, data, renderer))

    _assert_visible_facelets_match_oracle(last_result, oracle["facelets_urfdlb"])
    renderer.close()


def test_visual_pose_tracker_gates_grasp_after_motion_and_visibility_loss(tmp_path):
    robot = tmp_path / "camera_rig.xml"
    _create_camera_rig(robot)
    scene = tmp_path / "cube_scene.xml"
    oracle = create_scene(
        robot,
        scene,
        mode="motion_then_stop",
        seed=3,
        table_center=(0.9, 0.0, 0.69),
        cube_region=(0.87, 0.87, 0.0, 0.0),
    )
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rubiks_cube_free")
    qpos = model.jnt_qposadr[joint]
    center = np.array(oracle["cube_initial_position_world_m"])
    yaw = oracle["cube_initial_yaw_rad"]
    dx, dyaw = 0.02, 0.20
    tracker = RGBDCubePoseTracker()

    class TrackPlanner:
        def plan(self, context):
            return SkillCommand("visual-test", "track_cube_until_stable", {"scenario_mode": "motion_then_stop"})

    class TrackExecutor:
        report = None

        def execute(self, command):
            assert command.skill == "track_cube_until_stable"
            return SkillExecutionResult(True, "target_reported", target_report=self.report)

    executor = TrackExecutor()
    runtime = CubeTaskRuntime(
        planner=TrackPlanner(),
        executor=executor,
        task_id="visual-test",
        objective="solve_cube",
        scenario_mode="motion_then_stop",
    )

    with mujoco.Renderer(model, height=480, width=640) as renderer:
        def capture(timestamp, dx=0.0, dyaw=0.0, *, occluded=False):
            data.qpos[qpos : qpos + 3] = center + (dx, 0.0, 0.0)
            data.qpos[qpos + 3 : qpos + 7] = (
                math.cos((yaw + dyaw) / 2), 0.0, 0.0, math.sin((yaw + dyaw) / 2)
            )
            mujoco.mj_forward(model, data)
            observations = _render_stereo(model, data, renderer)
            if occluded:
                observations = [
                    (np.zeros_like(rgb), depth, fovy, position, orientation)
                    for rgb, depth, fovy, position, orientation in observations
                ]
            return tracker.observe(
                observations,
                timestamp_s=timestamp,
                observation_ref=f"visual-{timestamp}",
                target_id="cube-1",
            )

        for timestamp in (0.0, 0.25, 0.5):
            executor.report = capture(timestamp)
            assert executor.report["tracked"] is True
            assert runtime.step().phase_after is RuntimePhase.TRACK
        assert executor.report["stable_duration_s"] == 0.5

        moved = capture(0.75, dx, dyaw)
        assert moved["tracked"] is True, moved
        assert moved["linear_speed_m_s"] == pytest.approx(dx / 0.25, abs=0.03)
        assert moved["angular_speed_rad_s"] == pytest.approx(dyaw / 0.25, abs=0.08)
        assert moved["stable_duration_s"] == 0.0
        pose = moved["target_pose_world"]
        assert pose["position"] == pytest.approx(center + (dx, 0.0, 0.0), abs=0.006)
        expected = Rotation.from_euler("z", yaw + dyaw)
        observed = Rotation.from_quat(pose["orientation_xyzw"])
        assert (expected.inv() * observed).magnitude() < 0.06
        executor.report = moved
        assert runtime.step().phase_after is RuntimePhase.TRACK

        executor.report = capture(1.0, dx, dyaw)
        assert executor.report["stable_duration_s"] == 0.25
        assert runtime.step().phase_after is RuntimePhase.TRACK

        executor.report = capture(1.25, dx, dyaw, occluded=True)
        assert executor.report["tracked"] is False
        assert executor.report["target_pose_world"] is None
        assert runtime.step().phase_after is RuntimePhase.TRACK

        for timestamp in (1.5, 1.75, 2.0, 2.25, 2.5):
            executor.report = capture(timestamp, dx, dyaw)
            expected_phase = RuntimePhase.GRASP if timestamp == 2.5 else RuntimePhase.TRACK
            assert runtime.step().phase_after is expected_phase
            assert executor.report["stable_duration_s"] == timestamp - 1.5
        assert runtime.stable_target_id == "cube-1"


@pytest.mark.parametrize(
    "interruption",
    ("replay", "out_of_order", "frame_gap", "new_target", "no_frames", "low_coverage"),
)
def test_pose_tracker_starts_a_new_still_window_after_interruption(monkeypatch, interruption):
    center = (0.0, 0.0, 0.0)
    _, result = _decode_plane_groups(
        monkeypatch, [_plane_group("U", (0, 0, 1), center), _plane_group("L", (0, 1, 0), center)]
    )
    tracker = RGBDCubePoseTracker()
    decoded = result
    monkeypatch.setattr(tracker.decoder, "decode_multiview", lambda observations: decoded)

    def observe(timestamp, ref, target_id="cube-1", *, missing=False):
        return tracker.observe(
            [] if missing else [None],
            timestamp_s=timestamp,
            observation_ref=ref,
            target_id=target_id,
        )

    assert observe(0.0, "frame-0")["linear_speed_m_s"] is None
    assert observe(0.25, "frame-1")["stable_duration_s"] == 0.25
    target_id = "cube-1"
    match interruption:
        case "replay":
            interrupted = observe(0.5, "frame-0")
            assert interrupted["reason"] == "replayed_observation"
        case "out_of_order":
            interrupted = observe(0.1, "frame-2")
            assert interrupted["reason"] == "invalid_capture_timestamp"
        case "frame_gap":
            interrupted = observe(1.0, "frame-2")
        case "new_target":
            target_id = "cube-2"
            interrupted = observe(0.5, "frame-2", target_id)
        case "no_frames":
            interrupted = observe(0.5, "frame-2", missing=True)
            assert interrupted["reason"] == "no_rgbd_observation"
        case "low_coverage":
            decoded = replace(result, visible_faces=(replace(result.visible_faces[0], confidence=0.20),))
            interrupted = observe(0.5, "frame-2")
            assert interrupted["reason"] == "low_face_coverage"
            decoded = result
    assert interrupted["stable_duration_s"] == 0.0
    assert interrupted["angular_speed_rad_s"] is None
    next_timestamp = 1.25 if interruption == "frame_gap" else 0.75
    continued_duration = 0.25 if interruption in {"frame_gap", "new_target"} else 0.0
    assert observe(next_timestamp, "frame-3", target_id)["stable_duration_s"] == continued_duration
    assert observe(next_timestamp + 0.25, "frame-4", target_id)["stable_duration_s"] == continued_duration + 0.25


def test_single_face_view_requests_reorientation_without_guessing(tmp_path):
    robot = tmp_path / "camera_rig.xml"
    _create_camera_rig(robot)
    scene = tmp_path / "cube_scene.xml"
    create_scene(
        robot,
        scene,
        mode="stationary_random",
        seed=8,
        table_center=(0.9, 0.0, 0.69),
        cube_region=(0.87, 0.87, 0.0, 0.0),
    )
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=480, width=640)
    observation = _render_stereo(model, data, renderer)[0]
    result = RGBDFaceletDecoder().decode_multiview([observation])

    assert result.status == "needs_reorient"
    assert result.partial_facelets is None
    assert result.reason is not None
    renderer.close()


def _plane_group(face_id, normal_world, cube_center_world):
    normal = np.asarray(normal_world, dtype=np.float64)
    cube_center = np.asarray(cube_center_world, dtype=np.float64)
    face_center = cube_center + normal * (0.055 / 2 + 0.00035)
    color_name = {"U": "white", "L": "orange"}[face_id]
    sticker = _Sticker(color_name, face_center, normal, 40)
    basis = np.eye(3, dtype=np.float64)[:, :2]
    grid_centers = np.repeat(face_center[None, :], 9, axis=0)
    return _PlaneGroup(
        stickers=(sticker,),
        normal_world=normal,
        face_center_world=face_center,
        cube_center_world=cube_center,
        face_id=face_id,
        grid_basis_world=basis,
        grid_center_world=face_center,
        grid_centers_world=grid_centers,
        grid_center_sticker=sticker,
    )


def _decode_plane_groups(monkeypatch, face_groups):
    decoder = RGBDFaceletDecoder()
    plane_groups = [group.stickers for group in face_groups]
    group_by_sticker = {
        id(plane_group[0]): face_group
        for plane_group, face_group in zip(plane_groups, face_groups, strict=True)
    }
    monkeypatch.setattr(decoder, "_group_planes", lambda stickers: plane_groups)
    monkeypatch.setattr(
        decoder,
        "_fit_face_grid",
        lambda stickers: group_by_sticker[id(stickers[0])],
    )
    monkeypatch.setattr(
        decoder,
        "_sample_color_at_world_point",
        lambda world_point, group, views: group.face_id,
    )
    result = decoder._decode_stickers([], [], None)
    return decoder, result


def test_multiview_decoder_rejects_off_by_one_face_grid_by_center_consensus(monkeypatch):
    true_center = np.zeros(3, dtype=np.float64)
    true_u = _plane_group("U", (0, 0, 1), true_center)
    true_l = _plane_group("L", (0, -1, 0), true_center)
    false_l = _plane_group("L", (-1, 0, 0), (0, 0, 0.055 / 3))
    assert np.linalg.norm(false_l.cube_center_world - true_center) == pytest.approx(0.055 / 3)

    _, result = _decode_plane_groups(monkeypatch, [true_u, true_l, false_l])

    assert result.status == "partial_faces"
    assert [face.face_id for face in result.visible_faces] == ["U", "L"]
    assert result.cube_center_world == pytest.approx(true_center)


def test_multiview_decoder_requests_reorientation_without_center_consensus(monkeypatch):
    true_u = _plane_group("U", (0, 0, 1), (0, 0, 0))
    displaced_l = _plane_group("L", (0, -1, 0), (0, 0, 0.02))

    _, result = _decode_plane_groups(monkeypatch, [true_u, displaced_l])

    assert result.status == "needs_reorient"
    assert result.partial_facelets is None
    assert result.reason == "cube_orientation_ambiguous"


def test_multiview_decoder_does_not_choose_smaller_orientable_center_cluster(monkeypatch):
    center = (0, 0, 0)
    alternative_center = (0, 0, 0.02)
    groups = [
        _plane_group("U", (0, 0, 1), center),
        _plane_group("L", (0, -1, 0), center),
        _plane_group("L", (-1, 0, 0), center),
        _plane_group("U", (0, 0, 1), alternative_center),
        _plane_group("L", (0, -1, 0), alternative_center),
    ]

    _, result = _decode_plane_groups(monkeypatch, groups)

    assert result.status == "needs_reorient"
    assert result.partial_facelets is None
    assert result.reason == "cube_orientation_ambiguous"


def test_multiview_decoder_rejects_chained_center_neighborhoods(monkeypatch):
    groups = [
        _plane_group("U", (0, 0, 1), (0, 0, 0)),
        _plane_group("L", (0, -1, 0), (0, 0.008, 0)),
        _plane_group("U", (0, 0, 1), (0, 0.016, 0)),
    ]

    _, result = _decode_plane_groups(monkeypatch, groups)

    assert result.status == "needs_reorient"
    assert result.partial_facelets is None
    assert result.reason == "cube_orientation_ambiguous"


def test_multiview_decoder_requests_reorientation_for_duplicate_face_ids(monkeypatch):
    center = (0, 0, 0)
    groups = [
        _plane_group("U", (0, 0, 1), center),
        _plane_group("L", (0, -1, 0), center),
        _plane_group("L", (0, -1, 0), center),
    ]

    _, result = _decode_plane_groups(monkeypatch, groups)

    assert result.status == "needs_reorient"
    assert result.partial_facelets is None
    assert result.reason == "cube_orientation_ambiguous"


def test_fit_face_grid_keeps_five_valid_sticker_hits_usable():
    decoder = RGBDFaceletDecoder()
    normal = np.asarray((0, 0, 1), dtype=np.float64)
    pitch = decoder.cube_size_m / 3
    face_height = decoder.cube_size_m / 2 + decoder.sticker_thickness_m
    sticker_cells = (1, 3, 4, 5, 7)
    stickers = []
    for cell_index in sticker_cells:
        row, column = divmod(cell_index, 3)
        point = np.asarray(((row - 1) * pitch, (column - 1) * pitch, face_height))
        color_name = "white" if cell_index == 4 else "red"
        stickers.append(_Sticker(color_name, point, normal, 20))

    fitted_face = decoder._fit_face_grid(tuple(stickers))

    assert fitted_face is not None
    assert fitted_face.face_id == "U"
    assert fitted_face.grid_center_sticker.color_name == "white"
    assert fitted_face.cube_center_world == pytest.approx((0, 0, 0), abs=1e-6)
    assert len(fitted_face.stickers) == 5

    true_l = _plane_group("L", (0, -1, 0), (0, 0, 0))
    selected_groups = decoder._select_center_consistent_face_groups([fitted_face, true_l])
    assert selected_groups == [fitted_face, true_l]


def test_center_hint_registers_an_occluded_face_without_inventing_stickers():
    decoder = RGBDFaceletDecoder()
    pitch = decoder.cube_size_m / 3
    face_height = decoder.cube_size_m / 2 + decoder.sticker_thickness_m
    normal = np.array([0.0, 0.0, 1.0])
    stickers = tuple(
        _Sticker(
            "white" if (row, col) == (0, 0) else "red",
            np.array([row * pitch, col * pitch, face_height]),
            normal,
            20,
        )
        for row in (-1, 0, 1) for col in (0, 1)
    )
    result = decoder._fit_face_grid(stickers, np.array([0.001, 0.002, 0.0]))

    assert result is not None
    assert result.face_id == "U"
    assert result.cube_center_world == pytest.approx((0, 0, 0), abs=1e-6)
    assert decoder._fit_face_grid(stickers, np.array([0.1, 0.0, 0.0])) is None


@pytest.mark.parametrize("rotation", [np.eye(3), np.diag((1, -1, -1)), np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])])
def test_table_plane_constraint_is_invariant_to_plane_equation_scale(rotation):
    decoder = RGBDFaceletDecoder()
    groups = [_plane_group("U", (0, 0, 1), (0.2, 0.3, 0.7))]

    unit_center = decoder._constrain_center_with_table(
        groups, rotation, ((0, 0, 1), 0.63)
    )[0].cube_center_world
    scaled_centers = [
        decoder._constrain_center_with_table(
            groups, rotation, ((0, 0, 2 * scale), 1.26 * scale)
        )[0].cube_center_world
        for scale in (1, -1)
    ]

    for scaled_center in scaled_centers:
        assert unit_center == pytest.approx(scaled_center)
    assert unit_center[2] == pytest.approx(0.63 + decoder.cube_size_m / 2)


@pytest.mark.parametrize(
    "normal",
    ((0, 0, 0), (float("nan"), 0, 1), (float("inf"), 0, 1), (0, 0)),
)
def test_table_plane_constraint_rejects_invalid_normals(normal):
    decoder = RGBDFaceletDecoder()
    groups = [_plane_group("U", (0, 0, 1), (0, 0, 0))]

    with pytest.raises(ValueError, match="normal must be a finite, non-zero 3D vector"):
        decoder._constrain_center_with_table(
            groups, np.eye(3), (normal, 0.63)
        )


def test_multiview_decoder_reorients_when_orientation_candidate_bound_is_exceeded(monkeypatch):
    candidate_groups = []
    for candidate_index in range(2 * 6 + 1):
        if candidate_index % 2 == 0:
            candidate_groups.append(_plane_group("U", (0, 0, 1), (0, 0, 0)))
        else:
            candidate_groups.append(_plane_group("L", (0, -1, 0), (0, 0, 0)))

    decoder = RGBDFaceletDecoder()
    plane_groups = [group.stickers for group in candidate_groups]
    group_by_sticker = {
        id(plane_group[0]): face_group
        for plane_group, face_group in zip(plane_groups, candidate_groups, strict=True)
    }
    monkeypatch.setattr(decoder, "_group_planes", lambda stickers: plane_groups)
    monkeypatch.setattr(
        decoder,
        "_fit_face_grid",
        lambda stickers: group_by_sticker[id(stickers[0])],
    )
    monkeypatch.setattr(
        decoder,
        "_select_center_consistent_face_groups",
        lambda groups: pytest.fail("candidate bound must run before subset selection"),
    )

    result = decoder._decode_stickers([], [], None)

    assert result.status == "needs_reorient"
    assert result.partial_facelets is None
    assert result.reason == "cube_orientation_ambiguous"


def test_needs_reorient_confidence_clamps_multiview_detection_count(monkeypatch):
    group = _plane_group("U", (0, 0, 1), (0, 0, 0))
    sticker = group.grid_center_sticker
    detections = tuple(
        _Sticker("white", sticker.point_world.copy(), sticker.normal_world.copy(), 20)
        for _ in range(12)
    )
    group = replace(group, stickers=detections)

    _, result = _decode_plane_groups(monkeypatch, [group])

    assert result.status == "needs_reorient"
    assert len(result.visible_faces) == 1
    assert result.visible_faces[0].confidence == 1.0
    assert 0.0 <= result.visible_faces[0].confidence <= 1.0


@pytest.mark.parametrize("neighbor_depth, expected", [(0.25, "U"), (0.23, None)])
def test_depth_checked_sticker_neighborhood_can_read_around_center_occlusion(neighbor_depth, expected):
    group = _plane_group("U", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0))
    center = group.face_center_world
    rgb = np.zeros((240, 240, 3), dtype=np.uint8)
    depth = np.full((240, 240), 0.25)
    rgb[119:122, 119:122] = (255, 150, 0)
    depth[119:122, 119:122] = 0.23
    rgb[119:122, 122:124] = 240
    depth[119:122, 122:124] = neighbor_depth
    camera = center + np.array([0.0, 0.0, 0.25])
    views = [(rgb, depth, math.pi / 2, camera, np.eye(3))]
    decoder = RGBDFaceletDecoder(max_face_plane_error_m=0.0025)

    assert decoder._sample_color_at_world_point(center, group, views) == expected


@pytest.mark.parametrize("sampling_white_value_min, expected", [(None, "U"), (135, None), (100, "U")])
def test_sampling_white_threshold_does_not_change_sticker_detection(sampling_white_value_min, expected):
    group = _plane_group("U", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0))
    center = group.face_center_world
    rgb = np.full((240, 240, 3), 110, dtype=np.uint8)
    depth = np.full((240, 240), 0.25)
    camera = center + np.array([0.0, 0.0, 0.25])
    views = [(rgb, depth, math.pi / 2, camera, np.eye(3))]
    decoder = (
        RGBDFaceletDecoder()
        if sampling_white_value_min is None
        else RGBDFaceletDecoder(sampling_white_value_min=sampling_white_value_min)
    )

    assert decoder._sample_color_at_world_point(center, group, views) == expected
    assert not decoder._find_stickers(rgb, depth, math.pi / 2, camera, np.eye(3))


@pytest.mark.parametrize("value", [-1, 256, 100.0, True])
def test_sampling_white_threshold_must_be_an_integer_byte(value):
    with pytest.raises(ValueError, match="sampling_white_value_min"):
        RGBDFaceletDecoder(sampling_white_value_min=value)
