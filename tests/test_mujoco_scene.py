import json

import mujoco
import numpy as np
import pytest
from PIL import Image

from cube_kinematics import KinematicCube
from cube_pose import FACE_NORMALS
from cube_vision import RGBDCubeDetector, StableCubeTracker
from scripts.compare_g2_grasp_contact import _load_motion_checkpoint
from scripts.convert_g2_to_mjcf import INITIAL_JOINT_POSITIONS, _aim_cameras_at_target, _set_initial_joint_positions
from scripts.create_mujoco_scene import DEFAULT_CUBE_REGION, create_scene
from scripts.run_g2_contact_turn import HINGE_NAME, build_fixture, measure_facelets
from scripts.run_g2_layered_tabletop import LAYER_LOCK, _check_supplied_facelets, build_layered_tabletop, run_trial
from scripts.run_mujoco_scenario import run_scenario
from scripts.switchable_cube_layer import SwitchableCubeLayer


def _minimal_robot_model(path):
    joints = "".join(
        f'<body name="joint_body_{index}"><joint name="{name}" type="hinge" axis="0 0 1" />'
        '<geom type="sphere" size="0.002" /></body>'
        for index, name in enumerate(INITIAL_JOINT_POSITIONS)
    )
    path.write_text(
        f'''<mujoco model="toy_robot">
  <compiler angle="radian" />
  <asset />
  <worldbody>
    <light pos="0.9 0.5 2" dir="0 0 -1" directional="true" />
    <body name="base_link">
      <geom name="base" type="box" size="0.1 0.1 0.1" />
      {joints}
      <body name="gripper_l_camera_link" pos="0.5 0.4 1.0">
        <camera name="wrist_left_rgbd" mode="fixed" pos="0 0 0" quat="0.7 0.1 -0.7 0.1" fovy="70" />
      </body>
      <body name="gripper_r_camera_link" pos="0.5 -0.4 1.0">
        <camera name="wrist_right_rgbd" mode="fixed" pos="0 0 0" quat="0.7 -0.1 -0.7 -0.1" fovy="70" />
      </body>
    </body>
  </worldbody>
</mujoco>
''',
        encoding="utf-8",
    )


def test_passive_turn_fixture_maps_stickers_to_the_correct_layer(tmp_path):
    robot = tmp_path / "robot.xml"
    _minimal_robot_model(robot)
    scene = tmp_path / "scene.xml"
    manifest = create_scene(
        robot, scene, mode="stationary_random", seed=41,
        table_center=(0.9, 0.0, 0.69), cube_region=DEFAULT_CUBE_REGION,
    )
    model = build_fixture(scene)
    data = mujoco.MjData(model)
    hinge = model.joint(HINGE_NAME).id
    layer = model.body("passive_layer").id
    assert hinge not in model.actuator_trnid[:, 0]
    assert sum(
        model.geom(i).name.startswith("sticker_")
        for i in np.flatnonzero(model.geom_bodyid == layer)
    ) == 21
    mujoco.mj_forward(model, data)
    assert measure_facelets(model, data) == manifest["facelets_urfdlb"]
    for move, angle in (("U", -np.pi / 2), ("U'", np.pi / 2)):
        data.qpos[model.jnt_qposadr[hinge]] = angle
        mujoco.mj_forward(model, data)
        expected = KinematicCube.from_facelets(manifest["facelets_urfdlb"]).apply_move(move)
        assert measure_facelets(model, data) == expected.facelets


@pytest.mark.parametrize(("face", "normal"), FACE_NORMALS.items())
def test_free_tabletop_cube_can_split_off_each_face(tmp_path, face, normal):
    robot = tmp_path / "robot.xml"
    _minimal_robot_model(robot)
    scene = tmp_path / "scene.xml"
    manifest = create_scene(
        robot, scene, mode="stationary_random", seed=41,
        table_center=(0.9, 0.0, 0.69), cube_region=DEFAULT_CUBE_REGION,
    )
    model = build_layered_tabletop(scene, active_face=face)
    data = mujoco.MjData(model)
    hinge = model.joint(f"passive_{face}")
    lock = model.equality(LAYER_LOCK).id
    assert model.eq_obj1id[lock] == hinge.id
    assert data.eq_active[lock]
    assert hinge.id not in model.actuator_trnid[:, 0]
    assert model.joint("rubiks_cube_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
    np.testing.assert_allclose(hinge.axis, normal)
    assert sum(
        model.geom(i).name.startswith("sticker_")
        for i in np.flatnonzero(model.geom_bodyid == model.body("passive_layer").id)
    ) == 21
    mujoco.mj_forward(model, data)
    assert measure_facelets(model, data) == manifest["facelets_urfdlb"]

    data.eq_active[lock] = False
    for suffix, angle in (("", -np.pi / 2), ("'", np.pi / 2), ("2", -np.pi)):
        data.qpos[hinge.qposadr[0]] = angle
        mujoco.mj_forward(model, data)
        expected = KinematicCube.from_facelets(manifest["facelets_urfdlb"]).apply_move(face + suffix)
        assert measure_facelets(model, data) == expected.facelets


def test_layer_switch_preserves_robot_and_sticker_locations_between_turns(tmp_path):
    robot = tmp_path / "robot.xml"
    _minimal_robot_model(robot)
    scene = tmp_path / "scene.xml"
    manifest = create_scene(
        robot, scene, mode="stationary_random", seed=41,
        table_center=(0.9, 0.0, 0.69), cube_region=DEFAULT_CUBE_REGION,
    )
    model = build_layered_tabletop(scene)
    data = mujoco.MjData(model)
    hinge = model.joint(HINGE_NAME)
    lock = model.equality(LAYER_LOCK).id
    cube_address = model.joint("rubiks_cube_free").qposadr[0]
    cube_geom = model.geom("cube_core_geom").id
    stickers = [index for index in range(model.ngeom) if model.geom(index).name.startswith("sticker_")]
    layers = SwitchableCubeLayer(model, data)
    cube = KinematicCube.from_facelets(manifest["facelets_urfdlb"])
    data.qpos[0] = 0.14
    data.qvel[0] = -0.07
    data.time = 8.5
    mujoco.mj_forward(model, data)
    canonical_rotation = data.geom_xmat[cube_geom].reshape(3, 3).copy()

    def colored_positions():
        return sorted(
            (int(model.geom_matid[index]), *np.round(data.geom_xpos[index], 6))
            for index in stickers
        )

    for move in ("U", "D2", "R'", "B", "L2", "F", "U'"):
        before_positions = colored_positions()
        layers.select(move[0], verified_facelets=cube.facelets)
        assert colored_positions() == before_positions
        np.testing.assert_allclose(data.qpos[cube_address : cube_address + 3], manifest["cube_initial_position_world_m"], atol=1e-6)
        np.testing.assert_allclose(data.xaxis[hinge.id], canonical_rotation @ FACE_NORMALS[move[0]], atol=1e-12)
        assert data.qpos[0] == 0.14 and data.qvel[0] == -0.07 and data.time == 8.5
        assert data.eq_active[lock] and data.qpos[hinge.qposadr[0]] == 0.0
        assert model.eq_data[lock, 0] == -model.qpos0[hinge.qposadr[0]]
        assert layers.facelets() == cube.facelets

        data.eq_active[lock] = False
        data.qpos[hinge.qposadr[0]] = {"2": -np.pi, "'": np.pi / 2}.get(move[1:], -np.pi / 2)
        mujoco.mj_forward(model, data)
        previous = cube.facelets
        cube.apply_move(move)
        assert layers.facelets() == cube.facelets
        angle = data.qpos[hinge.qposadr[0]]
        before_lock = colored_positions()
        with pytest.raises(ValueError, match="geometry disagrees"):
            layers.lock_at_detent(verified_facelets=previous)
        assert not data.eq_active[lock]
        layers.lock_at_detent(verified_facelets=cube.facelets)
        assert data.eq_active[lock]
        assert model.eq_data[lock, 0] == angle - model.qpos0[hinge.qposadr[0]]
        assert data.qpos[hinge.qposadr[0]] == angle
        assert colored_positions() == before_lock
        data.eq_active[lock] = False

    angle = hinge.qposadr[0]
    with pytest.raises(ValueError, match="geometry disagrees"):
        layers.select("D", verified_facelets=manifest["facelets_urfdlb"])
    assert layers.active_face == "U"
    data.qpos[angle] = 0.2
    with pytest.raises(ValueError, match="settle at a quarter-turn"):
        layers.select("D", verified_facelets=cube.facelets)
    assert data.qpos[angle] == 0.2 and not data.eq_active[lock]


def test_scene_validates_supplied_facelets_before_creating_files(tmp_path):
    robot = tmp_path / "robot.xml"
    scene = tmp_path / "scene.xml"
    options = dict(
        mode="motion_then_stop", seed=123, table_center=(0.9, 0.0, 0.69), cube_region=DEFAULT_CUBE_REGION,
    )
    with pytest.raises(ValueError, match="legal fixed-center URFDLB"):
        create_scene(robot, scene, initial_facelets="U" * 54, **options)
    assert not scene.exists()
    assert not scene.with_suffix(".json").exists()

    _minimal_robot_model(robot)
    facelets = KinematicCube.solved().apply_move("U'").facelets
    report = create_scene(robot, scene, initial_facelets=facelets, **options)
    assert report["facelets_urfdlb"] == facelets
    assert report["scramble"] is None
    model = build_fixture(scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert measure_facelets(model, data) == facelets


def test_supplied_turn_requires_matching_wrist_evidence(tmp_path):
    facelets = KinematicCube.solved().apply_move("U'").facelets
    _check_supplied_facelets(facelets, facelets[:9] + "?" * 45)
    with pytest.raises(ValueError, match="pre_turn_vision_disagrees"):
        _check_supplied_facelets(facelets, "R" + "?" * 53)
    with pytest.raises(ValueError, match="pre_turn_facelets_unavailable"):
        _check_supplied_facelets(facelets, "?" * 54)
    scene = tmp_path / "missing.xml"
    other_move = KinematicCube.solved().apply_move("R'").facelets
    with pytest.raises(ValueError, match="next solver move must be U"):
        run_trial(scene, turn_u=True, initial_facelets=other_move)


def test_scene_generation_is_seeded_legal_and_loadable(tmp_path):
    robot = tmp_path / "robot.xml"
    _minimal_robot_model(robot)
    first_scene = tmp_path / "first.xml"
    second_scene = tmp_path / "second.xml"

    first = create_scene(
        robot,
        first_scene,
        mode="stationary_random",
        seed=1234,
        table_center=(0.9, 0.0, 0.69),
        cube_region=DEFAULT_CUBE_REGION,
    )
    second = create_scene(
        robot,
        second_scene,
        mode="stationary_random",
        seed=1234,
        table_center=(0.9, 0.0, 0.69),
        cube_region=DEFAULT_CUBE_REGION,
    )

    assert first["facelets_urfdlb"] == second["facelets_urfdlb"]
    assert first["cube_initial_position_world_m"] == second["cube_initial_position_world_m"]
    assert first["legal"]
    model = mujoco.MjModel.from_xml_path(str(first_scene))
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rubiks_cube") >= 0
    assert sum(
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").startswith("sticker_")
        for geom_id in range(model.ngeom)
    ) == 54
    data = mujoco.MjData(model)
    cube_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rubiks_cube_free")
    data.qpos[model.jnt_qposadr[cube_joint] + 3 : model.jnt_qposadr[cube_joint] + 7] = (1, 0, 0, 0)
    mujoco.mj_forward(model, data)
    cube_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rubiks_cube")
    expected_normals = {
        "U": (0, 0, 1),
        "R": (0, -1, 0),
        "F": (-1, 0, 0),
        "D": (0, 0, -1),
        "L": (0, 1, 0),
        "B": (1, 0, 0),
    }
    for face, expected_normal in expected_normals.items():
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"sticker_{face}_1_1")
        actual_normal = data.geom_xmat[geom_id].reshape(3, 3)[:, 2]
        np.testing.assert_allclose(actual_normal, expected_normal, atol=1e-6)
        np.testing.assert_allclose(model.geom_size[geom_id], (0.0082, 0.0082, 0.00035), atol=1e-6)
        displacement = data.geom_xpos[geom_id] - data.xpos[cube_body]
        np.testing.assert_allclose(displacement / np.linalg.norm(displacement), expected_normal, atol=1e-5)
    expected_corner_facelets = {
        "sticker_U_2_2": (-0.0185, -0.0185, 0.027675),
        "sticker_R_0_0": (-0.0185, -0.027675, 0.0185),
        "sticker_F_0_2": (-0.027675, -0.0185, 0.0185),
    }
    for name, expected_position in expected_corner_facelets.items():
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        np.testing.assert_allclose(
            data.geom_xpos[geom_id] - data.xpos[cube_body],
            expected_position,
            atol=1e-6,
        )
    assert json.loads(first_scene.with_suffix(".json").read_text(encoding="utf-8"))["mode"] == "stationary_random"


@pytest.mark.parametrize(
    ("mode", "move_duration"),
    (("stationary_random", 0.0), ("motion_then_stop", 0.6)),
)
def test_scenario_reaches_stability_with_rgbd_frames(tmp_path, mode, move_duration):
    robot = tmp_path / "robot.xml"
    _minimal_robot_model(robot)
    scene = tmp_path / "scene.xml"
    create_scene(
        robot,
        scene,
        mode=mode,
        seed=7,
        table_center=(0.9, 0.0, 0.69),
        cube_region=DEFAULT_CUBE_REGION,
    )

    output = tmp_path / "observations"
    report = run_scenario(
        scene,
        output_dir=output,
        move_duration=move_duration,
        settle_duration=1.2,
        observation_hz=5.0,
    )

    assert report["stable_at_end"]
    assert report["image_shapes"]["wrist_left_rgbd"]["rgb"] == [480, 640, 3]
    assert report["image_shapes"]["wrist_right_rgbd"]["depth"] == [480, 640]
    assert list(output.glob("wrist_left_rgbd_*.png"))
    assert list(output.glob("wrist_right_rgbd_*_depth.npy"))
    if mode == "motion_then_stop":
        reference = report["observations"][-1]["target_report"]["observation_ref"]
        qpos, qvel = _load_motion_checkpoint(scene, report, reference)
        np.testing.assert_allclose(qpos[:3], report["final_cube_position_world_m"])
        assert np.linalg.norm(qvel) < 0.01
        assert not np.allclose(
            qpos[:2], report["observations"][0]["cube_position_world_m"][:2]
        )
        with pytest.raises(ValueError, match="final RGB-D observation"):
            _load_motion_checkpoint(scene, report, "wrist-rgbd-000000")
        scene.write_bytes(scene.read_bytes() + b"\n")
        with pytest.raises(ValueError, match="scene XML"):
            _load_motion_checkpoint(scene, report, reference)


@pytest.mark.parametrize(
    ("mode", "move_duration"),
    (("stationary_random", 0.0), ("motion_then_stop", 0.6)),
)
def test_detector_finds_cube_in_rendered_mujoco_rgbd_stream(tmp_path, mode, move_duration):
    robot = tmp_path / "robot.xml"
    _minimal_robot_model(robot)
    _aim_cameras_at_target(robot, (0.9, 0.0, 0.78))
    scene = tmp_path / "scene.xml"
    create_scene(
        robot,
        scene,
        mode=mode,
        seed=41,
        table_center=(0.9, 0.0, 0.69),
        cube_region=DEFAULT_CUBE_REGION,
    )
    output = tmp_path / "rendered_observations"
    scenario_report = run_scenario(
        scene,
        output_dir=output,
        move_duration=move_duration,
        settle_duration=1.2,
        observation_hz=5.0,
    )

    visual_rows = scenario_report["observations"]
    final_target = visual_rows[-1]["target_report"]
    assert len({row["target_report"]["observation_ref"] for row in visual_rows}) == len(visual_rows)
    if mode == "stationary_random":
        assert final_target["tracked"]
        assert final_target["stable_duration_s"] >= 0.8
        assert final_target["target_pose_world"]["position"] == pytest.approx(
            visual_rows[-1]["cube_position_world_m"], abs=0.008
        )
    else:
        # This camera rig only sees one usable face after motion. The pose
        # gate must stay closed even when the simulator oracle sees stillness.
        assert scenario_report["stable_at_end"]
        assert final_target["reason"] == "fewer_than_two_oriented_faces"
        assert not final_target["tracked"]
        assert final_target["target_pose_world"] is None
        assert all(row["target_report"]["stable_duration_s"] < 0.8 for row in visual_rows)

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    _set_initial_joint_positions(model, data)
    mujoco.mj_forward(model, data)
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_left_rgbd")
    detector = RGBDCubeDetector()
    tracker = StableCubeTracker(stable_window_s=0.8, minimum_frames=5)

    reports = []
    detections = []
    frames = sorted(output.glob("wrist_left_rgbd_*.png"))
    for path in frames:
        timestamp = float(path.stem.rsplit("_", 1)[1])
        rgb = np.asarray(Image.open(path))
        depth = np.load(path.with_name(path.stem + "_depth.npy"))
        detection = detector.detect(
            rgb,
            depth,
            fovy_rad=np.deg2rad(model.cam_fovy[camera_id]),
            camera_position_world=tuple(data.cam_xpos[camera_id]),
            camera_rotation_world=data.cam_xmat[camera_id].reshape(3, 3),
        )
        assert detection is not None
        assert detection.confidence > 0.1
        detections.append((timestamp, detection.pixel_center, detection.depth_m, detection.confidence))
        reports.append(tracker.update(timestamp, detection))

    assert reports[-1].status == "stable", (
        [
            (report.status, report.linear_speed_m_s, report.appearance_change, report.stable_duration_s)
            for report in reports
        ],
        detections,
    )
    if mode == "motion_then_stop":
        assert not any(
            report.status == "stable" and detection[0] <= move_duration
            for report, detection in zip(reports, detections, strict=True)
        )
    assert reports[-1].track_point_world_m is not None
