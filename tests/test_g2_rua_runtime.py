import json
import math
import os
from pathlib import Path
import sys

import pytest

from rua_planner import SkillPlanner
from scripts import run_g2_rua_runtime as entry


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


def test_explicit_scripted_client_preserves_the_solver_move():
    context = {
        "available_skills": ["rotate_face", "stop_and_reobserve"],
        "expected_cube_move": "D2",
    }
    result = entry.ScriptedRuntimeClient().complete([{"content": json.dumps(context)}])
    assert json.loads(result) == {"skill": "rotate_face", "parameters": {"face": "D", "quarter_turns": 2}}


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
    assert skills[:3] == ["track_cube_until_stable", "grasp_and_stabilize_cube", "inspect_cube_state"]
    assert report["held"]
    assert report["status"] == "incomplete"
    assert not report["success"]
    if scene_name == "scene.xml":
        assert skills == [*skills[:3], "rotate_face"]
        assert report["facelet_status"] == "post_turn_observation_verified"
        assert len(report["remaining_moves"]) == 21
        assert report["remaining_moves"][0] == "D2"
        assert report["evidence"]["turn"]["success"]
        post = report["evidence"]["post_turn_observation"]
        assert post["observation"]["partial_facelets"] is not None
        assert post["observation_ref"] != report["steps"][2]["observation_ref"]
    else:
        assert skills == skills[:3]
        assert report["phase"] == "ROTATE_FACE"
        assert report["facelet_status"] == "unique_five_face_completion"
        assert report["remaining_moves"][0] == "B2"
        assert report["inferred_facelets"] == report["evidence"]["tracking"]["facelets_urfdlb"]
        assert report["evidence"]["tracking_facelet_consensus"]["known_facelets"] >= 40
        inspection = report["evidence"]["inspection"]["unlocked_wrist_observation"]["inspection"]
        assert len(inspection["complete_faces"]) == 5
        assert inspection["known_facelets"] >= 50
        assert inspection["additional_motion_view"]["return_pose_observation"] in {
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
