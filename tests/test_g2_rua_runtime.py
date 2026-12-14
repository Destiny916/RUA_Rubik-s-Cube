import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cube_facelets_vision import FaceletVisionResult
from cube_kinematics import KinematicCube
from rua_planner import SkillPlanner
from rubik_state import SOLVED_FACELETS
from scripts import run_g2_rua_runtime as entry
from scripts.g2_tabletop_skills import WristFacelets


def test_live_move_keeps_the_previous_goal_when_the_caller_reuses_its_buffer():
    callbacks = entry.LiveG2Callbacks(None, None, {}, None)
    callbacks.command = np.zeros(2)
    retained_goal = callbacks.command
    starts = []

    def advance(label, duration, goal):
        nonlocal retained_goal
        starts.append(retained_goal.copy())
        retained_goal = goal
        return {}

    callbacks.advance = advance
    target = np.array([0.4, -0.65])
    callbacks.move("left_approach", 1.1, target)
    target[1] = -0.25
    callbacks.move("left_close", 1.0, target)
    np.testing.assert_array_equal(starts[1], [0.4, -0.65])


def test_live_credentials_are_checked_before_scene_or_motion(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    motions = []
    monkeypatch.setattr(entry, "build_layered_tabletop", lambda scene: motions.append(scene))
    with pytest.raises(EnvironmentError, match="LLM_BASE_URL, LLM_API_KEY"):
        entry.run_runtime(tmp_path / "absent-scene.xml")
    assert motions == []


def test_cli_writes_initialization_failure_report_without_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    output = tmp_path / "failure.json"
    monkeypatch.setattr(
        sys, "argv", ["run_g2_rua_runtime", str(tmp_path / "absent.xml"), "--output", str(output)],
    )
    with pytest.raises(SystemExit) as exit_code:
        entry.main()
    assert exit_code.value.code == 1
    report = json.loads(output.read_text())
    assert report["status"] == "failed"
    assert "LLM_BASE_URL, LLM_API_KEY" in report["reason"]
    assert report["steps"] == []


def test_invalid_runtime_options_do_not_initialize_motion(tmp_path):
    scene = tmp_path / "absent-scene.xml"
    with pytest.raises(ValueError, match="positive integer"):
        entry.run_runtime(scene, max_steps=0, scripted_planner=True)
    with pytest.raises(ValueError, match="either a planner or scripted_planner"):
        entry.run_runtime(scene, planner=object(), scripted_planner=True)


@pytest.mark.parametrize(
    ("facelets", "reason"),
    [
        ("U" * 54, "initial facelets must encode a legal fixed-center URFDLB state"),
        (KinematicCube.solved().apply_move("U").facelets, "initial facelets do not match the scene manifest"),
    ],
)
def test_cli_rejects_invalid_initial_state_before_building_scene(monkeypatch, tmp_path, facelets, reason):
    scene = tmp_path / "scene.xml"
    scene.with_suffix(".json").write_text(json.dumps({"facelets_urfdlb": SOLVED_FACELETS}), encoding="utf-8")
    output = tmp_path / "report.json"
    monkeypatch.setattr(entry, "build_layered_tabletop", lambda *_: pytest.fail("scene built for invalid input"))
    monkeypatch.setattr(
        sys, "argv",
        ["run_g2_rua_runtime", str(scene), "--scripted-planner", "--initial-facelets", facelets, "--output", str(output)],
    )

    with pytest.raises(SystemExit) as exit_code:
        entry.main()

    report = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code.value.code == 1
    assert report["status"] == "failed"
    assert report["reason"] == reason
    assert report["steps"] == []


def test_supplied_solved_state_requires_visual_confirmation_before_release(monkeypatch):
    callbacks = entry.LiveG2Callbacks(None, None, {}, None, initial_facelets=SOLVED_FACELETS)
    callbacks.runtime = SimpleNamespace(
        inferred_facelets=SOLVED_FACELETS, facelet_status="supplied_state_accepted",
    )
    callbacks.controller = SimpleNamespace(_place_cube=lambda *_: pytest.fail("cube placed without verified solution"))

    def unconfirmed_inspection():
        callbacks.evidence["inspection"] = {
            "unlocked_wrist_observation": {"inspection": {"resolved_facelets": None}},
        }

    monkeypatch.setattr(callbacks, "inspect", unconfirmed_inspection)
    with pytest.raises(ValueError, match="release_requires_verified_solved_cube"):
        callbacks.place()


def test_explicit_scripted_client_preserves_the_solver_move():
    context = {
        "available_skills": ["rotate_face", "stop_and_reobserve"],
        "expected_cube_move": "D2",
    }
    result = entry.ScriptedRuntimeClient().complete([{"content": json.dumps(context)}])
    assert json.loads(result) == {"skill": "rotate_face", "parameters": {"face": "D", "quarter_turns": 2}}


def test_cli_and_runtime_share_the_default_skill_budget(monkeypatch, tmp_path):
    received = {}

    def run(scene, **options):
        received.update(options)
        return {"success": False, "status": "incomplete", "phase": "REORIENT_CUBE", "reason": "test_limit"}

    assert entry.run_runtime.__kwdefaults__["max_steps"] == 40
    monkeypatch.setattr(entry, "run_runtime", run)
    monkeypatch.setattr(
        sys, "argv", ["run_g2_rua_runtime", str(tmp_path / "scene.xml"), "--output", str(tmp_path / "report.json")],
    )
    with pytest.raises(SystemExit) as exit_code:
        entry.main()
    assert exit_code.value.code == 2
    assert received["max_steps"] == 40


def test_failed_missing_face_restore_does_not_return_observation():
    callbacks = entry.LiveG2Callbacks(None, None, {}, None)
    callbacks.evidence["inspection"] = {
        "unlocked_wrist_observation": {"restored_pose": {}},
    }
    callbacks.runtime = SimpleNamespace(accumulated_facelets="?" * 54)
    callbacks.data = SimpleNamespace(joint=lambda _: SimpleNamespace(qpos=[0.0], qvel=[0.0]))

    def fail_restore(*args, **kwargs):
        raise ValueError("inspection_restore_unverified")

    callbacks.controller = SimpleNamespace(motion=False, _inspect_view=fail_restore)
    with pytest.raises(ValueError, match="inspection_restore_unverified"):
        callbacks.inspect_missing_faces()
    assert callbacks.evidence["missing_face_inspections"] == []


def test_missing_face_scan_rejects_layer_drift_after_restoring():
    callbacks = entry.LiveG2Callbacks(None, None, {}, None)
    pose = {"center_world_m": [0.8, 0.0, 0.8], "rotation_world": np.eye(3).tolist()}
    callbacks.evidence["inspection"] = {"unlocked_wrist_observation": {"restored_pose": pose}}
    callbacks.runtime = SimpleNamespace(accumulated_facelets="?" * 54)
    hinge = SimpleNamespace(qpos=[0.0], qvel=[0.0])
    callbacks.data = SimpleNamespace(joint=lambda _: hinge)

    def drifting_scan(*args, **kwargs):
        hinge.qpos[0] = 0.03
        return "?" * 54, pose, 0.0, 0.0

    callbacks.controller = SimpleNamespace(motion=False, _inspect_view=drifting_scan)
    with pytest.raises(ValueError, match="missing_face_inspection_layer_drift"):
        callbacks.inspect_missing_faces()
    assert callbacks.evidence["missing_face_inspections"] == []


@pytest.mark.parametrize(
    ("success", "regrasp_error", "loads", "on_table", "hold_state"),
    [
        (True, None, [1, 1, 0, 0], False, None),
        (False, None, [1, 1, 0, 0], False, "held"),
        (False, "regrasp_tabletop_visual_pose_unavailable", [0, 0, 0, 0], True, "on_table"),
        (False, "regrasp_lost_bilateral_support", [1, 0, 0, 0], False, "unverified"),
    ],
)
def test_d2_callback_uses_the_live_layer_and_propagates_controller_result(
    monkeypatch, success, regrasp_error, loads, on_table, hold_state,
):
    before = SOLVED_FACELETS
    expected = KinematicCube.from_facelets(before).apply_move("D2").facelets

    class CubeLayers:
        active_face = "U"
        data = SimpleNamespace(time=0.0)
        model = object()

        def facelets(self):
            return before

        def select(self, face, *, verified_facelets):
            assert face == "D"
            assert verified_facelets == before
            self.active_face = face

    controller = SimpleNamespace(
        _place_cube=lambda *_args, **_kwargs: {"success": True, "center_world_m": [0.7, -0.04, 0.75]},
        _contacts=lambda *_args: (np.array(loads), on_table),
    )
    callbacks = entry.LiveG2Callbacks.__new__(entry.LiveG2Callbacks)
    callbacks.controller = controller
    callbacks.cube_layers = CubeLayers()
    callbacks.turn_handlers = {"U": callbacks._turn_u, "D2": callbacks._turn_d2}
    callbacks.runtime = SimpleNamespace(inferred_facelets=before)
    callbacks.model = callbacks.cube_layers.model
    callbacks.data = callbacks.cube_layers.data
    callbacks.command = object()
    callbacks.move = lambda *_args, **_kwargs: None
    callbacks.pickup = object()
    callbacks.evidence = {}
    callbacks.turns = {}
    callbacks._align_d_workcell = lambda *_args: {
        "center_world_m": [0.7, -0.04, 0.86], "observation_ref": "fresh-workcell-view",
    }
    callbacks._capture = lambda *_args, **_kwargs: WristFacelets(
        FaceletVisionResult("partial_faces", expected, (), None, None, None), "fresh-d2-view",
    )

    def prepare(*_args, **_kwargs):
        if regrasp_error:
            raise ValueError(regrasp_error)
        return {"success": True, "final_visual": {"center_world_m": [0.7, -0.04, 0.8]}}

    monkeypatch.setattr(entry, "prepare_d_turn", prepare)
    monkeypatch.setattr(entry.mujoco, "mj_forward", lambda model, data: None)
    monkeypatch.setattr(
        entry, "run_d2",
        lambda *_args, **_kwargs: {
            "success": success,
            "reason": None if success else "first_D_spin_lost_right_bilateral_support",
            "expected_facelets": expected if success else None,
            "post_turn_vision": {
                "verified": success, "status": "partial_faces", "partial_facelets": expected,
            },
        },
    )

    evidence = callbacks.turn("D2")

    assert evidence.success is success
    assert callbacks.cube_layers.active_face == "D"
    assert callbacks.controller.cube_layers is callbacks.cube_layers
    setup = callbacks.evidence["D2_setup"]
    assert setup["success"] is success
    if success:
        assert setup["d2"]["success"]
        assert evidence.move == "D2"
        assert evidence.wrist.observation_ref.startswith("g2-post-D2-")
        assert callbacks.turns["D2"] is evidence
    else:
        assert evidence.wrist is None
        assert evidence.reason == (regrasp_error or "first_D_spin_lost_right_bilateral_support")
        assert evidence.held is (hold_state == "held")
        assert setup["hold_state"] == hold_state
        assert setup["reason"] == evidence.reason
        assert "D2" not in callbacks.turns


def test_motion_facelet_consensus_requires_repeated_unambiguous_votes():
    final = ["?"] * 54
    final[2] = "U"
    rows = []
    for reference, first_color, second_color in (
        ("frame-1", "U", "R"),
        ("frame-2", "U", "R"),
        ("frame-3", "F", "R"),
    ):
        facelets = ["?"] * 54
        facelets[0] = first_color
        facelets[1] = second_color
        facelets[2] = "U"
        rows.append({"observation_ref": reference, "partial_facelets": "".join(facelets)})
    inconsistent = ["?"] * 54
    inconsistent[2] = "R"
    rows.append({"observation_ref": "moving-inconsistent", "partial_facelets": "".join(inconsistent)})
    rows.append({"observation_ref": "stopped", "partial_facelets": "".join(final)})

    report = entry._motion_facelet_consensus(rows)

    assert report["partial_facelets"][0] == "?"
    assert report["partial_facelets"][1] == "R"
    assert report["partial_facelets"][2] == "U"
    assert report["known_facelets"] == 2
    assert report["consistent_observation_refs"] == ["frame-1", "frame-2", "frame-3", "stopped"]


@pytest.mark.parametrize("scene_name", ["scene.xml", "contact-motion.xml"])
def test_live_simulator_runtime_follows_visual_evidence(scene_name):
    """Opt in to the documented machine assets without a synthetic controller."""
    asset_dir = os.environ.get("RUA_G2_TEST_ASSETS")
    if not asset_dir:
        pytest.skip("set RUA_G2_TEST_ASSETS to run the machine-asset integration check")
    asset_name = scene_name
    if sys.platform != "win32":
        asset_name = {"scene.xml": "wsl-support-scene.xml", "contact-motion.xml": "wsl-continuous-motion.xml"}[scene_name]
    report = entry.run_runtime(Path(asset_dir) / asset_name, scripted_planner=True)
    skills = [step["command"]["skill"] for step in report["steps"]]
    assert skills[:4] == [
        "track_cube_until_stable", "grasp_and_stabilize_cube", "inspect_cube_state", "inspect_missing_faces",
    ]
    assert report["steps"][2]["phase_after"] == "REORIENT_CUBE"
    assert report["steps"][2]["facelet_status"] == "need_more_faces"
    assert report["steps"][3]["facelet_status"] == "unique_five_face_completion"
    additional = report["evidence"]["missing_face_inspections"][0]
    assert additional["observation_ref"] != report["steps"][2]["observation_ref"]
    assert additional["restored_center_error_m"] <= 0.004
    assert additional["restored_rotation_error_rad"] <= math.radians(5.0)
    assert not report["success"]
    if scene_name == "scene.xml":
        verifies_r2 = sys.platform != "win32" and report["seed"] == 41
        assert skills[4:] == ["rotate_face"] * (3 if verifies_r2 else 2)
        assert report["steps"][4]["command"]["parameters"] == {"face": "U", "quarter_turns": 1}
        assert report["steps"][4]["execution"]["completed_move"] == "U"
        assert report["evidence"]["turn"]["success"]
        post = report["evidence"]["post_turn_observation"]
        assert post["observation"]["partial_facelets"] is not None
        assert post["observation_ref"] != report["steps"][2]["observation_ref"]
        assert report["steps"][5]["command"]["parameters"] == {"face": "D", "quarter_turns": 2}
        d2 = report["evidence"]["D2_setup"]
        if verifies_r2:
            assert d2["success"], d2.get("reason")
            turn = d2["d2"]
            assert all(quarter["verified"] for quarter in turn["quarters"])
            assert len(turn["quarters"]) == 2
            assert abs(turn["angle_rad"] + math.pi) < 0.035
            phases = turn["phases"]
            assert "second_D_release" in phases
            assert "second_D_postturn_camera_hold" in phases
            for name, phase in phases.items():
                assert phase["left_bilateral_samples"] == phase["samples"]
                assert not phase["table_samples"]
                assert not phase["collision_pairs"]
                if "_spin_" in name:
                    assert phase["right_bilateral_samples"] == phase["samples"] == 280
        if d2["success"]:
            assert report["held"]
            assert report["facelet_status"] == "post_turn_observation_verified"
            assert report["remaining_moves"][0] == ("B" if verifies_r2 else "R2")
            assert d2["d2"]["post_turn_vision"]["verified"]
            if verifies_r2:
                assert report["steps"][6]["command"]["parameters"] == {"face": "R", "quarter_turns": 2}
                assert report["steps"][6]["execution"]["completed_move"] == "R2"
                r2 = report["evidence"]["R2"]
                assert r2["success"], r2.get("reason")
                assert abs(r2["angle_rad"] + math.pi) < 0.035
                assert [quarter["move"] for quarter in r2["quarters"]] == ["R", "R"]
                assert all(quarter["verified"] for quarter in r2["quarters"])
                phases = r2["phases"]
                assert all(not p["collision_pairs"] and not p["table_samples"] for p in phases.values())
                assert phases["R_handoff_right_overlap"]["four_tip_samples"] == 450
                assert phases["R_handoff_left_overlap"]["four_tip_samples"] == 450
                assert sum(p["four_tip_samples"] for name, p in phases.items() if "_spin_" in name) == 5600
        else:
            assert report["status"] == "failed"
            assert report["phase"] == "REOBSERVE_AFTER_ERROR"
            assert report["remaining_moves"][0] == "D2"
            assert report["held"] is (d2["hold_state"] == "held")
    else:
        assert report["held"]
        assert report["status"] == "incomplete"
        assert skills == skills[:4]
        assert report["phase"] == "ROTATE_FACE"
        assert report["facelet_status"] == "unique_five_face_completion"
        assert report["remaining_moves"][0] == "B2"
        assert report["inferred_facelets"] == report["evidence"]["tracking"]["facelets_urfdlb"]
        assert report["evidence"]["tracking_facelet_consensus"]["known_facelets"] >= 40
        inspection = report["evidence"]["inspection"]["unlocked_wrist_observation"]["inspection"]
        assert len(inspection["complete_faces"]) < 5
        assert inspection["known_facelets"] >= 40
        assert additional["known_facelets"] >= 50
        assert additional["return_pose_observation"] in {
            "left_wrist_rgbd", "right_wrist_rgbd",
        }
        assert inspection["restored_center_error_m"] <= 0.004
        assert inspection["restored_rotation_error_rad"] <= math.radians(5.0)
        assert "additional_view_left_return" in {
            phase["phase"] for phase in report["evidence"]["controller_phases"]
        }
        assert all(
            phase["left_only_samples"] == phase["samples"]
            for phase in report["evidence"]["controller_phases"]
        )
        assert all(
            not phase["collision_pairs"] and not phase["table_samples"]
            for phase in report["evidence"]["controller_phases"]
        )
        assert "turn" not in report["evidence"]


def test_cli_executes_supplied_state_u_then_attempts_the_next_supported_d2(monkeypatch, tmp_path):
    asset_dir = os.environ.get("RUA_G2_TEST_ASSETS")
    if not asset_dir:
        pytest.skip("set RUA_G2_TEST_ASSETS to run the machine-asset integration check")
    asset_name = "scene.xml" if sys.platform == "win32" else "wsl-support-scene.xml"
    scene = Path(asset_dir) / asset_name
    facelets = json.loads(scene.with_suffix(".json").read_text(encoding="utf-8"))["facelets_urfdlb"]
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv",
        ["run_g2_rua_runtime", str(scene), "--scripted-planner", "--initial-facelets", facelets, "--output", str(output)],
    )

    with pytest.raises(SystemExit) as exit_code:
        entry.main()

    report = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code.value.code == (2 if report["evidence"]["D2_setup"]["success"] else 1)
    assert [step["command"]["skill"] for step in report["steps"]] == [
        "track_cube_until_stable", "grasp_and_stabilize_cube", "rotate_face", "rotate_face",
    ]
    assert report["steps"][1]["facelet_status"] == "supplied_state_accepted"
    assert report["steps"][2]["facelet_status"] == "post_turn_observation_verified"
    turn = report["evidence"]["turn"]
    assert turn["success"]
    assert turn["pre_turn_state_source"] == "supplied"
    assert any(color != "?" for color in turn["pre_turn_observed_facelets"])
    assert turn["post_turn_vision"]["verified"]
    assert report["steps"][3]["command"]["parameters"] == {"face": "D", "quarter_turns": 2}
    if report["evidence"]["D2_setup"]["success"]:
        assert report["held"]
        assert report["remaining_moves"][0] == "R2"
        assert report["evidence"]["D2_setup"]["d2"]["post_turn_vision"]["verified"]
    else:
        assert report["remaining_moves"][0] == "D2"
        assert report["status"] == "failed"
        assert report["held"] is (report["evidence"]["D2_setup"]["hold_state"] == "held")
    assert "placement" not in report["evidence"]


def test_wrong_model_skill_cannot_start_a_turn(monkeypatch):
    """Reject a stage-incorrect model response before any callback is invoked."""
    asset_dir = os.environ.get("RUA_G2_TEST_ASSETS")
    if not asset_dir:
        pytest.skip("set RUA_G2_TEST_ASSETS to run the machine-asset integration check")

    class WrongStageClient:
        def complete(self, messages):
            return json.dumps({"skill": "rotate_face", "parameters": {"face": "U", "quarter_turns": 1}})

    callbacks = []
    monkeypatch.setattr(entry.LiveG2Callbacks, "track", lambda self: callbacks.append("track"))
    asset_name = "scene.xml" if sys.platform == "win32" else "wsl-support-scene.xml"
    report = entry.run_runtime(Path(asset_dir) / asset_name, planner=SkillPlanner(WrongStageClient()))
    assert report["status"] == "failed"
    assert "skill is not available" in report["reason"]
    assert callbacks == []
    assert report["final_time_s"] == 0.0
    assert not report["held"]
