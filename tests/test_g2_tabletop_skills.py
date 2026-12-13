import json
from collections import deque

import pytest

from cube_facelets_vision import FaceletVisionResult
from cube_kinematics import KinematicCube
from rua_planner import SkillCommand, SkillPlanner
from rua_runtime import CubeTaskRuntime, RuntimePhase
from scripts.g2_tabletop_skills import G2TabletopSkills, TurnEvidence, WristFacelets


MANIFEST_FACELETS = "BDRRUUUFDLRUURURRULLFLFLBUFRBDDDBLFLDDBRLBBLUFBRFBFFDD"
TRACK = ("track_cube_until_stable", {"scenario_mode": "stationary_random"})
GRASP = ("grasp_and_stabilize_cube", {})
INSPECT = ("inspect_cube_state", {})
TURN_U = ("rotate_face", {"face": "U", "quarter_turns": 1})
PLACE = ("place_and_release_cube", {})


class ScriptedChatClient:
    def __init__(self, commands):
        self.commands = deque(commands)
        self.contexts = []

    def complete(self, messages):
        self.contexts.append(json.loads(messages[-1]["content"]))
        skill, parameters = self.commands.popleft()
        return json.dumps({"skill": skill, "parameters": parameters})


def _facelets(partial: str, ref: str) -> WristFacelets:
    return WristFacelets(FaceletVisionResult("partial_faces", partial, (), None, None, None), ref)


class ScriptedController:
    """Supply recorded-shaped evidence to exercise the protocol without a simulator."""

    def __init__(self, facelets=MANIFEST_FACELETS):
        self.calls = []
        self.target = {
            "tracked": True,
            "target_id": "tabletop-cube",
            "target_pose_world": {"position": [0.82, 0.0, 0.753], "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]},
            "linear_speed_m_s": 0.001,
            "angular_speed_rad_s": 0.01,
            "confidence": 0.98,
            "stable_duration_s": 1.0,
            "observation_ref": "tracking-frame-12",
        }
        self.handoff = {
            "handoff_succeeded": True,
            "phases": {
                "left_hold": {"samples": 800, "left_only_samples": 800, "table_samples": 0, "collision_pairs": []},
            },
        }
        partial = facelets[:9] + "?" * 9 + facelets[18:]
        self.during_inspection = _facelets(partial, "held-frame-3")
        self.after_turn = _facelets(KinematicCube.from_facelets(facelets).apply_move("U").facelets, "turn-frame-1")
        self.placement = {"success": True, "table_supported": True, "open_table_samples": 700}

    def track(self):
        self.calls.append("track")
        return self.target

    def grasp(self, report):
        self.calls.append(("grasp", report["observation_ref"]))
        return self.handoff

    def inspect(self):
        self.calls.append("inspect")
        return self.during_inspection

    def turn(self, move):
        self.calls.append(("turn", move))
        return TurnEvidence(move, True, self.after_turn)

    def place(self):
        self.calls.append("place")
        return self.placement


def _runtime(controller, *commands, supported_moves=("U",)):
    client = ScriptedChatClient(commands)
    skills = G2TabletopSkills(
        "stationary_random", track=controller.track, grasp=controller.grasp, inspect=controller.inspect,
        turn=controller.turn, place=controller.place, supported_moves=supported_moves,
    )
    runtime = CubeTaskRuntime(
        planner=SkillPlanner(client), executor=skills, task_id="tabletop-sim", objective="solve_cube",
        scenario_mode="stationary_random",
    )
    return runtime, client


def test_runtime_gates_each_callback_and_keeps_unexecuted_moves():
    controller = ScriptedController()
    runtime, client = _runtime(
        controller, TRACK, GRASP, INSPECT, TURN_U, ("rotate_face", {"face": "D", "quarter_turns": 2}),
    )
    track, grasp, inspect, turn = [runtime.step() for _ in range(4)]
    assert track.observation_ref == "tracking-frame-12"
    assert grasp.phase_after is RuntimePhase.OBSERVE
    assert inspect.facelet_status == "unique_five_face_completion"
    assert inspect.observation_ref == "held-frame-3"
    assert turn.observation_ref == "turn-frame-1"
    assert turn.execution.completed_move == "U"
    assert turn.phase_after is RuntimePhase.ROTATE
    assert len(runtime.remaining_moves) == 21
    assert runtime.remaining_moves[0] == "D2"
    assert client.contexts[-1]["expected_cube_move"] == "U"

    unsupported = runtime.step()
    assert unsupported.error == "tabletop_move_unavailable:D2"
    assert unsupported.phase_after is RuntimePhase.RECOVERY
    assert runtime.remaining_moves[0] == "D2"
    assert controller.calls == ["track", ("grasp", "tracking-frame-12"), "inspect", ("turn", "U")]


@pytest.mark.parametrize("parameters", ({}, {"roll_degrees": -75.0}))
def test_missing_face_callback_requires_hold_and_empty_parameters(parameters):
    controller = ScriptedController()
    calls = []

    def inspect_missing():
        calls.append("missing")
        return controller.during_inspection

    skills = G2TabletopSkills(
        "stationary_random", track=controller.track, grasp=controller.grasp, inspect=controller.inspect,
        turn=controller.turn, inspect_missing_faces=inspect_missing,
    )
    command = SkillCommand("tabletop-sim", "inspect_missing_faces", parameters)
    assert not skills.execute(command).success
    assert calls == []
    assert skills.execute(SkillCommand("tabletop-sim", *TRACK)).success
    assert skills.execute(SkillCommand("tabletop-sim", *GRASP)).success

    result = skills.execute(command)

    assert result.success is (not parameters)
    assert calls == ([] if parameters else ["missing"])
    if not parameters:
        assert result.postcondition == "cube_state_observed"
        assert result.held is True
        assert result.held_target_id == "tabletop-cube"
        assert result.observation_ref == "held-frame-3"


@pytest.mark.parametrize("held", [False, True, None])
def test_failed_turn_updates_verified_hold_without_consuming_move(held):
    class TurnFailure(ScriptedController):
        def turn(self, move):
            if move == "D2":
                return TurnEvidence(move, False, None, "regrasp_failed", held=held)
            return super().turn(move)

    controller = TurnFailure()
    turn_d2 = ("rotate_face", {"face": "D", "quarter_turns": 2})
    runtime, client = _runtime(
        controller, TRACK, GRASP, INSPECT, TURN_U, turn_d2, PLACE,
        supported_moves=("U", "D2"),
    )
    for _ in range(4):
        runtime.step()
    pending_moves = runtime.remaining_moves

    failed = runtime.step()

    assert failed.error == "regrasp_failed"
    assert failed.execution.held is held
    assert failed.phase_after is RuntimePhase.RECOVERY
    assert runtime.is_held is (held is not False)
    assert runtime.remaining_moves == pending_moves
    assert runtime.remaining_moves[0] == "D2"
    assert runtime.step().phase_after is RuntimePhase.RECOVERY
    context = client.contexts[-1]
    assert context["available_skills"] == ["stop_and_reobserve"]
    assert context["observation"]["cube_held"] is (held is not False)
    assert context["observation"]["cube_released"] is False
    assert "place" not in controller.calls
    finished = runtime.executor.execute(SkillCommand("tabletop-sim", "finish_task", {}))
    assert not finished.success
    if held is False:
        assert runtime.stable_target_id is None
        assert context["observation"]["held_target_id"] is None
        release = runtime.executor.execute(SkillCommand("tabletop-sim", *PLACE))
        assert not release.success


def test_planner_rejects_wrong_face_without_turning():
    controller = ScriptedController()
    wrong_move = ("rotate_face", {"face": "F", "quarter_turns": 1})
    runtime, _ = _runtime(controller, TRACK, GRASP, INSPECT, wrong_move)
    for _ in range(3):
        runtime.step()
    result = runtime.step()
    assert result.phase_after is RuntimePhase.RECOVERY
    assert result.execution is None
    assert "solver's next move U" in result.error
    assert controller.calls == ["track", ("grasp", "tracking-frame-12"), "inspect"]


def test_wrong_scenario_prevents_running_tracker():
    controller = ScriptedController()
    wrong_scenario = ("track_cube_until_stable", {"scenario_mode": "motion_then_stop"})
    runtime, _ = _runtime(controller, wrong_scenario)
    result = runtime.step()
    assert result.phase_after is RuntimePhase.TRACK
    assert result.execution.error == "scenario_mode_mismatch"
    assert controller.calls == []


def test_unstable_target_cannot_invoke_grasp():
    controller = ScriptedController()
    controller.target["stable_duration_s"] = 0.1
    runtime, _ = _runtime(controller, TRACK, GRASP)
    assert runtime.step().phase_after is RuntimePhase.TRACK
    assert runtime.step().phase_after is RuntimePhase.RECOVERY
    assert controller.calls == ["track"]


def test_handoff_without_bilateral_hold_never_allows_inspection():
    controller = ScriptedController()
    controller.handoff["phases"]["left_hold"]["left_only_samples"] = 799
    runtime, _ = _runtime(controller, TRACK, GRASP, INSPECT)
    runtime.step()
    result = runtime.step()
    assert result.phase_after is RuntimePhase.RECOVERY
    assert result.error == "left_hold_not_verified"
    assert not runtime.is_held
    runtime.step()
    assert controller.calls == ["track", ("grasp", "tracking-frame-12")]


@pytest.mark.parametrize("held_ref", ["", "held-frame-3"])
def test_turn_requires_a_new_wrist_observation(held_ref):
    controller = ScriptedController()
    controller.after_turn = WristFacelets(controller.after_turn.observation, held_ref)
    runtime, _ = _runtime(controller, TRACK, GRASP, INSPECT, TURN_U)
    for _ in range(3):
        runtime.step()
    result = runtime.step()
    assert result.phase_after is RuntimePhase.RECOVERY
    assert "observation" in result.error
    assert runtime.remaining_moves[0] == "U"


@pytest.mark.parametrize("table_supported", [True, False])
def test_release_requires_verified_table_support_after_solving(table_supported):
    state = KinematicCube.solved().apply_move("U'").facelets
    controller = ScriptedController(state)
    controller.placement["table_supported"] = table_supported
    runtime, _ = _runtime(controller, TRACK, GRASP, INSPECT, TURN_U, PLACE, ("finish_task", {}))
    for _ in range(4):
        runtime.step()
    assert runtime.phase is RuntimePhase.RELEASE

    release = runtime.step()
    expected = RuntimePhase.FINISH if table_supported else RuntimePhase.RECOVERY
    assert release.phase_after is expected
    assert runtime.is_held is not table_supported
    if table_supported:
        assert release.execution.held is False
        assert release.execution.held_target_id == "tabletop-cube"
        assert runtime.step().phase_after is RuntimePhase.COMPLETE
    else:
        assert release.error == "table_supported_release_not_verified"
