import json
from itertools import count

import pytest
from rubik_solver import Cube

from cube_facelets_vision import FaceletVisionResult
from cube_kinematics import KinematicCube
from rua_planner import PlannerContext, SkillCommand
from rua_runtime import (
    CubeTaskRuntime,
    RuntimePhase,
    SkillExecutionResult,
)
from rubik_solver_adapter import solve_facelets
from rubik_state import FACES, SOLVED_FACELETS, prepare_scramble, validate_facelets


_mock_observation_sequence = count(1)


class ResponseQueuePlanner:
    def __init__(self, outputs, *, task_id="solve-runtime-test"):
        self.outputs = list(outputs)
        self.contexts = []
        self.task_id = task_id

    def plan(self, context: PlannerContext) -> SkillCommand:
        self.contexts.append(context)
        if not self.outputs:
            raise AssertionError("planner response queue is empty")
        payload = json.loads(self.outputs.pop(0))
        return SkillCommand(self.task_id, payload["skill"], payload["parameters"])


class MockSkillExecutor:
    def __init__(self, results):
        self.results = list(results)
        self.commands = []

    def execute(self, command):
        self.commands.append(command)
        if not self.results:
            raise AssertionError("executor result queue is empty")
        result = self.results.pop(0)
        if result is None:
            return None
        if result.completed_move == "$command_move":
            face = command.parameters["face"]
            turns = command.parameters["quarter_turns"]
            suffix = "2" if turns == 2 else ("'" if turns == -1 else "")
            result = SkillExecutionResult(
                success=result.success,
                postcondition=result.postcondition,
                facelet_observation=result.facelet_observation,
                completed_move=face + suffix,
                error=result.error,
            )
        return result


def _response(skill, parameters=None):
    return json.dumps({"skill": skill, "parameters": parameters or {}})


def _vision(partial_facelets=None, status="partial_faces", reason=None):
    return FaceletVisionResult(
        status=status,
        partial_facelets=partial_facelets,
        visible_faces=(),
        cube_center_world=None,
        cube_rotation_world=None,
        reason=reason,
    )


def _hide_faces(facelets, hidden_faces):
    result = list(facelets)
    for face in hidden_faces:
        start = FACES.index(face) * 9
        result[start : start + 9] = ["?"] * 9
    return "".join(result)


def _ok(
    postcondition,
    *,
    facelet_observation=None,
    completed_move=None,
    target_report=None,
    held=None,
    held_target_id=None,
    observation_ref=None,
    elapsed_ms=0.0,
):
    if observation_ref is None:
        observation_ref = f"mock-frame-{next(_mock_observation_sequence)}"
    return SkillExecutionResult(
        success=True,
        postcondition=postcondition,
        facelet_observation=facelet_observation,
        completed_move=completed_move,
        target_report=target_report,
        held=held,
        held_target_id=held_target_id,
        observation_ref=observation_ref,
        elapsed_ms=elapsed_ms,
    )


def _apply_move(facelets, move):
    return Cube.from_string(facelets).move(move).as_string()


def _turns(move):
    return 2 if move.endswith("2") else (-1 if move.endswith("'") else 1)


def _advance_to_first_turn(runtime):
    assert runtime.step().command.skill == "track_cube_until_stable"
    assert runtime.step().command.skill == "grasp_and_stabilize_cube"
    assert runtime.step().command.skill == "inspect_cube_state"


def _runtime(
    planner_outputs,
    executor_results,
    *,
    planner_task_id="solve-runtime-test",
    auto_start=True,
    inspect_missing_faces=False,
):
    planner_outputs = list(planner_outputs)
    executor_results = list(executor_results)
    if auto_start:
        planner_outputs = [
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
            _response("grasp_and_stabilize_cube"),
            *planner_outputs,
        ]
        executor_results = [
            _ok("target_reported", target_report=_stable_target_report(observation_ref="bootstrap-1")),
            _ok("cube_held_stable", held=True, held_target_id="cube-1"),
            *executor_results,
        ]
    planner = ResponseQueuePlanner(planner_outputs, task_id=planner_task_id)
    executor = MockSkillExecutor(executor_results)
    runtime = CubeTaskRuntime(
        planner=planner,
        executor=executor,
        task_id="solve-runtime-test",
        objective="solve_cube",
        scenario_mode="stationary_random",
        inspect_missing_faces=inspect_missing_faces,
    )
    if auto_start:
        assert runtime.step().phase_after is RuntimePhase.GRASP
        assert runtime.step().phase_after is RuntimePhase.OBSERVE
    return runtime, planner, executor


def _stable_target_report(
    *,
    target_id="cube-1",
    stable_duration_s=1.0,
    linear_speed_m_s=0.001,
    angular_speed_rad_s=0.01,
    confidence=0.98,
    tracked=True,
    observation_ref="frame-1",
):
    return {
        "tracked": tracked,
        "target_id": target_id,
        "target_pose_world": {
            "position": [0.82, 0.0, 0.753],
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        "linear_speed_m_s": linear_speed_m_s,
        "angular_speed_rad_s": angular_speed_rad_s,
        "confidence": confidence,
        "stable_duration_s": stable_duration_s,
        "observation_ref": observation_ref,
    }


def test_runtime_tracks_until_stable_then_grasps_before_cube_observation():
    scramble = prepare_scramble(seed=7021, move_count=4)
    partial = _hide_faces(scramble.facelets, ("U",))
    runtime, planner, executor = _runtime(
        [
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
            _response("grasp_and_stabilize_cube"),
            _response("inspect_cube_state"),
        ],
        [
            _ok("target_reported", target_report=_stable_target_report(stable_duration_s=0.1)),
            _ok("target_reported", target_report=_stable_target_report(observation_ref="frame-2")),
            _ok(
                "cube_held_stable",
                facelet_observation=_vision(partial),
                held=True,
                held_target_id="cube-1",
            ),
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
        ],
        auto_start=False,
    )

    unstable = runtime.step()
    assert unstable.command.skill == "track_cube_until_stable"
    assert unstable.phase_after is RuntimePhase.TRACK
    assert not runtime.is_held

    stable = runtime.step()
    assert stable.command.skill == "track_cube_until_stable"
    assert stable.phase_after is RuntimePhase.GRASP
    assert runtime.stable_target_id == "cube-1"
    assert planner.contexts[-1].observation["target_report"]["observation_ref"] == "frame-1"
    assert stable.task_id == "solve-runtime-test"
    assert stable.sequence_id == 2
    assert stable.observation_ref == "frame-2"
    assert stable.elapsed_ms >= 0

    grasp = runtime.step()
    assert grasp.command.skill == "grasp_and_stabilize_cube"
    assert grasp.phase_after is RuntimePhase.OBSERVE
    assert runtime.is_held

    inspect = runtime.step()
    assert inspect.command.skill == "inspect_cube_state"
    assert runtime.inferred_facelets == scramble.facelets
    assert len(executor.commands) == 4


def test_runtime_rejects_unstable_or_invalid_target_reports_and_resets_stability():
    reports = (
        _stable_target_report(tracked=False),
        _stable_target_report(linear_speed_m_s=0.05),
        _stable_target_report(angular_speed_rad_s=0.5),
        _stable_target_report(confidence=0.1),
        _stable_target_report(stable_duration_s=0.1),
        {"tracked": True, "target_id": "cube-1"},
    )
    runtime, planner, executor = _runtime(
        [
            *[_response("track_cube_until_stable", {"scenario_mode": "stationary_random"}) for _ in reports],
        ],
        [_ok("target_reported", target_report=report) for report in reports],
        auto_start=False,
    )

    for _ in reports:
        result = runtime.step()
        assert result.phase_after is RuntimePhase.TRACK
        assert not runtime.stable_target_id
        assert not runtime.is_held

    assert all(context.available_skills == ("track_cube_until_stable", "stop_and_reobserve") for context in planner.contexts)
    assert all(command.skill == "track_cube_until_stable" for command in executor.commands)


def test_runtime_does_not_accept_replayed_target_observation_reference_as_stable():
    runtime, _, _ = _runtime(
        [
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
        ],
        [
            _ok("target_reported", target_report=_stable_target_report(stable_duration_s=0.1, observation_ref="same-frame")),
            _ok("target_reported", target_report=_stable_target_report(observation_ref="same-frame")),
        ],
        auto_start=False,
    )

    first = runtime.step()
    second = runtime.step()

    assert first.phase_after is RuntimePhase.TRACK
    assert second.phase_after is RuntimePhase.TRACK
    assert runtime.stable_target_id is None


def test_target_motion_between_tracking_and_grasp_returns_to_tracking():
    runtime, planner, executor = _runtime(
        [
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
        ],
        [
            _ok("target_reported", target_report=_stable_target_report(observation_ref="stable-frame")),
            _ok("target_reported", target_report=_stable_target_report(observation_ref="restabilized-frame")),
        ],
        auto_start=False,
    )

    tracked = runtime.step()
    assert tracked.phase_after is RuntimePhase.GRASP

    next_target_frame = _stable_target_report(
        observation_ref="moving-frame",
        linear_speed_m_s=0.1,
    )
    restabilize = runtime.step({"target_report": next_target_frame})

    assert restabilize.command.skill == "track_cube_until_stable"
    assert restabilize.phase_after is RuntimePhase.GRASP
    assert runtime.stable_target_id == "cube-1"
    assert all(command.skill != "grasp_and_stabilize_cube" for command in executor.commands)
    assert planner.contexts[-1].observation["target_stable"] is False


def test_target_identity_change_between_tracking_and_grasp_returns_to_tracking():
    runtime, _, executor = _runtime(
        [
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
        ],
        [
            _ok("target_reported", target_report=_stable_target_report(observation_ref="stable-frame")),
            _ok("target_reported", target_report=_stable_target_report(target_id="cube-2", observation_ref="changed-frame")),
            _ok("target_reported", target_report=_stable_target_report(target_id="cube-2", observation_ref="fresh-changed-frame")),
        ],
        auto_start=False,
    )

    tracked = runtime.step()
    assert tracked.phase_after is RuntimePhase.GRASP
    changed_target = _stable_target_report(target_id="cube-2", observation_ref="changed-frame")
    interrupted = runtime.step({"target_report": changed_target})

    assert interrupted.phase_before is RuntimePhase.GRASP
    assert interrupted.command.skill == "track_cube_until_stable"
    assert interrupted.phase_after is RuntimePhase.TRACK
    assert runtime.stable_target_id is None
    assert not runtime.is_held
    assert executor.commands[-1].skill == "track_cube_until_stable"

    stabilized = runtime.step()
    assert stabilized.phase_after is RuntimePhase.GRASP
    assert runtime.stable_target_id == "cube-2"
    assert runtime.history[-1].observation_ref == "fresh-changed-frame"


@pytest.mark.parametrize(
    "report_changes",
    [
        {"linear_speed_m_s": 0.1},
        {"angular_speed_rad_s": 0.5},
        {"confidence": 0.1},
        {"target_pose_world": None},
        {"target_pose_world": {"position": [0.8, 0.0, 0.75], "orientation_xyzw": [0.0, 0.0, 0.0, 2.0]}},
        {"observation_ref": "bootstrap-1"},
    ],
)
def test_unstable_or_replayed_held_target_report_stops_before_solver_advances(report_changes):
    scramble = prepare_scramble(seed=817, move_count=4)
    solution = solve_facelets(scramble.facelets)
    next_state = _apply_move(scramble.facelets, solution.moves[0])
    report = _stable_target_report(observation_ref="frame-2")
    report.update(report_changes)
    runtime, planner, executor = _runtime(
        [
            _response("inspect_cube_state"),
            _response(
                "rotate_face",
                {"face": solution.moves[0][0], "quarter_turns": _turns(solution.moves[0])},
            ),
            _response("stop_and_reobserve"),
        ],
        [
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
            _ok(
                "move_applied",
                completed_move=solution.moves[0],
                facelet_observation=_vision(next_state),
                target_report=report,
            ),
            _ok("reobserved", held=True, held_target_id="cube-1"),
        ],
    )
    assert runtime.step().command.skill == "inspect_cube_state"
    remaining = runtime.remaining_moves

    step = runtime.step()

    assert step.phase_before is RuntimePhase.ROTATE
    assert step.phase_after is RuntimePhase.RECOVERY
    assert runtime.remaining_moves == remaining
    recovery = runtime.step()
    assert recovery.command.skill == "stop_and_reobserve"
    assert planner.contexts[-1].available_skills == ("stop_and_reobserve",)
    assert executor.commands[-1].skill == "stop_and_reobserve"


def test_runtime_does_not_allow_grasp_until_stable_and_rejects_bad_grasp_feedback():
    runtime, planner, executor = _runtime(
        [
            _response("grasp_and_stabilize_cube"),
            _response("stop_and_reobserve"),
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
            _response("grasp_and_stabilize_cube"),
        ],
        [
            _ok("reobserved"),
            _ok("target_reported", target_report=_stable_target_report()),
            _ok("cube_held_stable", held=False, held_target_id="cube-1"),
        ],
        auto_start=False,
    )

    invalid = runtime.step()
    assert invalid.phase_after is RuntimePhase.RECOVERY
    assert executor.commands == []
    recovery = runtime.step()
    assert recovery.command.skill == "stop_and_reobserve"
    assert runtime.phase is RuntimePhase.TRACK
    assert not runtime.is_held

    runtime.step()
    runtime.step()
    assert runtime.phase is RuntimePhase.RECOVERY
    assert not runtime.is_held
    assert planner.contexts[-1].available_skills == ("grasp_and_stabilize_cube", "stop_and_reobserve")


def test_runtime_allows_regrasp_only_when_executor_requests_it_then_reobserves():
    scramble = prepare_scramble(seed=919, move_count=4)
    first_move = solve_facelets(scramble.facelets).moves[0]
    runtime, planner, _ = _runtime(
        [
            _response("inspect_cube_state"),
            _response("rotate_face", {"face": first_move[0], "quarter_turns": _turns(first_move)}),
            _response("regrasp"),
            _response("inspect_cube_state"),
        ],
        [
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
            SkillExecutionResult(success=False, postcondition="needs_regrasp", error="needs_regrasp"),
            _ok("cube_regrasped", held=True, held_target_id="cube-1"),
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
        ],
    )

    runtime.step()
    before_moves = runtime.remaining_moves
    failed_turn = runtime.step()
    assert failed_turn.phase_after is RuntimePhase.REGRASP
    assert runtime.remaining_moves == before_moves
    regrasp = runtime.step()
    assert regrasp.command.skill == "regrasp"
    assert planner.contexts[-1].available_skills == ("regrasp", "stop_and_reobserve")
    assert runtime.phase is RuntimePhase.OBSERVE
    assert runtime.remaining_moves == ()
    assert runtime.inferred_facelets is None
    reobserve = runtime.step()
    assert reobserve.command.skill == "inspect_cube_state"
    assert runtime.inferred_facelets == scramble.facelets


def test_runtime_rejects_replayed_facelet_frame_after_regrasp():
    scramble = prepare_scramble(seed=920, move_count=4)
    first_move = solve_facelets(scramble.facelets).moves[0]
    runtime, _, _ = _runtime(
        [
            _response("inspect_cube_state"),
            _response("rotate_face", {"face": first_move[0], "quarter_turns": _turns(first_move)}),
            _response("regrasp"),
            _response("inspect_cube_state"),
        ],
        [
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets), observation_ref="pre-regrasp-frame"),
            SkillExecutionResult(success=False, postcondition="needs_regrasp", error="needs_regrasp"),
            _ok("cube_regrasped", held=True, held_target_id="cube-1"),
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets), observation_ref="pre-regrasp-frame"),
        ],
    )
    runtime.step()
    runtime.step()
    runtime.step()

    repeated_frame = runtime.step()

    assert repeated_frame.phase_before is RuntimePhase.OBSERVE
    assert repeated_frame.phase_after is RuntimePhase.RECOVERY
    assert runtime.inferred_facelets is None
    assert runtime.remaining_moves == ()


@pytest.mark.parametrize(
    ("held", "held_target_id"),
    [(False, "cube-1"), (None, "other-cube")],
)
def test_runtime_does_not_advance_turn_when_executor_contradicts_held_state(held, held_target_id):
    scramble = prepare_scramble(seed=921, move_count=4)
    solution = solve_facelets(scramble.facelets)
    next_state = _apply_move(scramble.facelets, solution.moves[0])
    runtime, _, _ = _runtime(
        [
            _response("inspect_cube_state"),
            _response(
                "rotate_face",
                {"face": solution.moves[0][0], "quarter_turns": _turns(solution.moves[0])},
            ),
            _response("stop_and_reobserve"),
        ],
        [
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
            _ok(
                "move_applied",
                completed_move=solution.moves[0],
                facelet_observation=_vision(next_state),
                held=held,
                held_target_id=held_target_id,
            ),
            _ok("reobserved", held=True, held_target_id="cube-1"),
        ],
    )
    assert runtime.step().command.skill == "inspect_cube_state"
    remaining = runtime.remaining_moves

    step = runtime.step()

    assert step.phase_before is RuntimePhase.ROTATE
    assert step.phase_after is RuntimePhase.RECOVERY
    assert runtime.remaining_moves == remaining


def test_runtime_lost_target_during_turn_enters_recovery_without_advancing():
    scramble = prepare_scramble(seed=818, move_count=4)
    solution = solve_facelets(scramble.facelets)
    runtime, planner, executor = _runtime(
        [
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
            _response("grasp_and_stabilize_cube"),
            _response("inspect_cube_state"),
            _response(
                "rotate_face",
                {"face": solution.moves[0][0], "quarter_turns": _turns(solution.moves[0])},
            ),
                _response("stop_and_reobserve"),
        ],
        [
            _ok("target_reported", target_report=_stable_target_report()),
            _ok("cube_held_stable", held=True, held_target_id="cube-1"),
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
            _ok(
                "move_applied",
                completed_move=solution.moves[0],
                target_report={"tracked": False, "target_id": "cube-1"},
            ),
                _ok(
                    "reobserved",
                    target_report=_stable_target_report(observation_ref="frame-2"),
                    held=True,
                    held_target_id="cube-1",
                ),
        ],
        auto_start=False,
    )
    _advance_to_first_turn(runtime)
    remaining = runtime.remaining_moves

    step = runtime.step()

    assert step.phase_before is RuntimePhase.ROTATE
    assert step.phase_after is RuntimePhase.RECOVERY
    assert runtime.remaining_moves == remaining
    recovery = runtime.step()
    assert recovery.command.skill == "stop_and_reobserve"
    assert planner.contexts[-1].available_skills == ("stop_and_reobserve",)
    assert len(executor.commands) == 5


def test_runtime_requires_held_state_before_turning_and_release_before_finish():
    scramble = prepare_scramble(seed=903, move_count=3)
    solution = solve_facelets(scramble.facelets)
    turn_results = []
    state = scramble.facelets
    for move in solution.moves:
        state = _apply_move(state, move)
        turn_results.append(_ok("move_applied", completed_move=move, facelet_observation=_vision(state)))
    runtime, planner, _ = _runtime(
        [
            _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
            _response("grasp_and_stabilize_cube"),
            _response("inspect_cube_state"),
            *[
                _response("rotate_face", {"face": move[0], "quarter_turns": _turns(move)})
                for move in solution.moves
            ],
            _response("place_and_release_cube"),
            _response("finish_task"),
        ],
        [
            _ok("target_reported", target_report=_stable_target_report()),
            _ok("cube_held_stable", held=True, held_target_id="cube-1"),
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
            *turn_results,
            _ok("cube_released", held=False, held_target_id="cube-1"),
            _ok("task_finished", held=False),
        ],
        auto_start=False,
    )
    _advance_to_first_turn(runtime)
    while runtime.phase is RuntimePhase.ROTATE:
        runtime.step()
    assert runtime.inferred_facelets == SOLVED_FACELETS

    release = runtime.step()
    assert release.phase_after is RuntimePhase.FINISH
    assert not runtime.is_held
    finish = runtime.step()
    assert finish.phase_after is RuntimePhase.COMPLETE
    assert runtime.inferred_facelets == SOLVED_FACELETS
    assert planner.contexts[-1].observation["cube_held"] is False


def test_runtime_reorients_merges_five_faces_and_executes_solver_moves_one_at_a_time():
    scramble = prepare_scramble(seed=7331, move_count=5)
    first_view = _vision(_hide_faces(scramble.facelets, ("U", "L")))
    second_view = _vision(_hide_faces(scramble.facelets, ("U",)))
    solution = solve_facelets(scramble.facelets)
    moved_facelets = scramble.facelets
    verified_turns = []
    for move in solution.moves:
        moved_facelets = _apply_move(moved_facelets, move)
        verified_turns.append(
            _ok(
                "move_applied",
                facelet_observation=_vision(moved_facelets),
                completed_move=move,
            )
        )
    outputs = [
        _response("inspect_cube_state"),
        _response("reorient_cube", {"quarter_turns_xyz": [1, 0, 0]}),
        _response("inspect_cube_state"),
        *[
            _response(
                "rotate_face",
                {
                    "face": move[0],
                    "quarter_turns": 2 if move.endswith("2") else (-1 if move.endswith("'") else 1),
                },
            )
            for move in solution.moves
        ],
        _response("place_and_release_cube"),
        _response("finish_task"),
    ]
    executor_results = [
        _ok("cube_state_observed", facelet_observation=first_view),
        _ok("cube_reoriented"),
        _ok("cube_state_observed", facelet_observation=second_view),
        *verified_turns,
        _ok("cube_released", held=False, held_target_id="cube-1"),
        _ok("task_finished"),
    ]
    runtime, planner, executor = _runtime(outputs, executor_results)

    first = runtime.step()
    assert first.command.skill == "inspect_cube_state"
    assert first.phase_after is RuntimePhase.REORIENT
    assert first.facelet_status == "need_more_faces"
    assert planner.contexts[-1].available_skills == ("inspect_cube_state", "stop_and_reobserve")

    second = runtime.step()
    assert second.command.skill == "reorient_cube"
    assert second.phase_after is RuntimePhase.OBSERVE
    assert planner.contexts[-1].available_skills == ("reorient_cube", "stop_and_reobserve")

    third = runtime.step()
    assert third.command.skill == "inspect_cube_state"
    assert third.phase_after is RuntimePhase.ROTATE
    assert third.facelet_status == "unique_five_face_completion"
    assert runtime.inferred_facelets == scramble.facelets

    while runtime.phase is RuntimePhase.ROTATE:
        before_count = len(runtime.remaining_moves)
        current = runtime.step()
        assert current.command.skill == "rotate_face"
        assert current.expected_cube_move == solution.moves[len(solution.moves) - before_count]
        assert len(runtime.remaining_moves) == before_count - 1
        assert planner.contexts[-1].expected_cube_move == current.expected_cube_move

    release = runtime.step()
    assert release.command.skill == "place_and_release_cube"
    assert release.phase_after is RuntimePhase.FINISH
    finish = runtime.step()
    assert finish.command.skill == "finish_task"
    assert finish.phase_after is RuntimePhase.COMPLETE
    assert len(executor.commands) == len(outputs) + 2
    assert all(step.sequence_id == index for index, step in enumerate(runtime.history, start=1))


def test_runtime_inspects_missing_faces_before_generating_solver_moves():
    scramble = prepare_scramble(seed=7331, move_count=5)
    first = _hide_faces(scramble.facelets, ("U", "L"))
    fresh = "?" * 36 + scramble.facelets[36:45] + "?" * 9
    runtime, planner, executor = _runtime(
        [_response("inspect_cube_state"), _response("inspect_missing_faces")],
        [
            _ok("cube_state_observed", facelet_observation=_vision(first)),
            _ok("cube_state_observed", facelet_observation=_vision(fresh), held=True, held_target_id="cube-1"),
        ],
        inspect_missing_faces=True,
    )

    assert runtime.step().phase_after is RuntimePhase.REORIENT
    assert runtime.inferred_facelets is None
    assert runtime.remaining_moves == ()
    step = runtime.step()

    assert step.phase_after is RuntimePhase.ROTATE
    assert step.facelet_status == "unique_five_face_completion"
    assert runtime.inferred_facelets == scramble.facelets
    assert runtime.remaining_moves == solve_facelets(scramble.facelets).moves
    context = planner.contexts[-1]
    assert context.available_skills == ("inspect_missing_faces", "stop_and_reobserve")
    assert context.observation["incomplete_faces"] == ["U", "L"]
    assert context.observation["known_facelets"] == 36
    assert context.expected_cube_move is None
    assert [command.skill for command in executor.commands][-2:] == ["inspect_cube_state", "inspect_missing_faces"]


@pytest.mark.parametrize("failure", ("not_held", "wrong_target", "missing_hold", "missing_image", "missing_ref", "replayed_ref", "restore_failed", "conflict"))
def test_runtime_rejects_unverified_missing_face_inspection(failure):
    scramble = prepare_scramble(seed=7331, move_count=5)
    first = _hide_faces(scramble.facelets, ("U", "L"))
    fresh = "?" * 36 + scramble.facelets[36:45] + "?" * 9
    values = {
        "success": True, "postcondition": "cube_state_observed", "facelet_observation": _vision(fresh),
        "held": True, "held_target_id": "cube-1", "observation_ref": "fallback-frame",
    }
    if failure == "not_held":
        values["held"] = False
    elif failure == "wrong_target":
        values["held_target_id"] = "other-cube"
    elif failure == "missing_hold":
        values["held"] = None
    elif failure == "missing_image":
        values["facelet_observation"] = None
    elif failure == "missing_ref":
        values["observation_ref"] = None
    elif failure == "replayed_ref":
        values["observation_ref"] = "first-frame"
    elif failure == "restore_failed":
        values.update(success=False, error="inspection_restore_unverified")
    else:
        values["facelet_observation"] = _vision(fresh[:9] + "U" * 9 + fresh[18:])
    runtime, _, _ = _runtime(
        [_response("inspect_cube_state"), _response("inspect_missing_faces")],
        [
            _ok("cube_state_observed", facelet_observation=_vision(first), observation_ref="first-frame"),
            SkillExecutionResult(**values),
        ],
        inspect_missing_faces=True,
    )
    assert runtime.step().phase_after is RuntimePhase.REORIENT

    step = runtime.step()

    assert step.phase_after is RuntimePhase.RECOVERY
    assert runtime.inferred_facelets is None
    assert runtime.remaining_moves == ()
    assert runtime.accumulated_facelets == "?" * 54


def test_runtime_passes_current_structured_observation_to_planner():
    runtime, planner, executor = _runtime(
        [_response("inspect_cube_state")],
        [_ok("cube_state_observed")],
    )

    runtime.step({"target_stable": True, "observation_ref": "frame-17"})

    assert planner.contexts[-1].observation["target_stable"] is True
    assert planner.contexts[-1].observation["observation_ref"] == "frame-17"
    assert len(executor.commands) == 3


def test_runtime_rejects_planner_command_from_another_task():
    runtime, _, executor = _runtime(
        [_response("inspect_cube_state")],
        [_ok("cube_state_observed")],
        planner_task_id="different-task",
        auto_start=False,
    )

    step = runtime.step()

    assert step.phase_after is RuntimePhase.RECOVERY
    assert step.error == "planner command task_id does not match runtime task"
    assert executor.commands == []


def test_runtime_rejects_invalid_solver_turn_before_executor_call():
    scramble = prepare_scramble(seed=86, move_count=4)
    first_move = solve_facelets(scramble.facelets).moves[0]
    runtime, _, executor = _runtime(
        [
            _response("inspect_cube_state"),
            _response(
                "rotate_face",
                {"face": first_move[0], "quarter_turns": 0},
            ),
        ],
        [_ok("cube_state_observed", facelet_observation=_vision(scramble.facelets))],
    )

    runtime.step()
    invalid_turn = runtime.step()

    assert invalid_turn.phase_after is RuntimePhase.RECOVERY
    assert len(executor.commands) == 3


def test_runtime_revalidates_injected_planner_skill_parameters():
    runtime, _, executor = _runtime(
        [_response("reorient_cube")],
        [],
    )
    runtime.submit_facelet_observation(
        _vision(status="needs_reorient", reason="ambiguous"),
        observation_ref="direct-frame-reorient",
    )

    invalid_command = runtime.step()

    assert invalid_command.phase_after is RuntimePhase.RECOVERY
    assert invalid_command.error is not None
    assert len(executor.commands) == 2


def test_runtime_recovers_from_malformed_executor_result():
    runtime, _, _ = _runtime(
        [_response("inspect_cube_state")],
        [None],
    )

    step = runtime.step()

    assert step.phase_after is RuntimePhase.RECOVERY
    assert step.error == "executor returned an invalid SkillExecutionResult"


def test_runtime_recovers_from_malformed_nested_facelet_result():
    runtime, _, _ = _runtime(
        [_response("inspect_cube_state")],
        [
            SkillExecutionResult(
                success=True,
                postcondition="cube_state_observed",
                facelet_observation=object(),
            )
        ],
    )

    step = runtime.step()

    assert step.phase_after is RuntimePhase.RECOVERY
    assert step.error == "executor returned an invalid FaceletVisionResult"


def test_runtime_requires_post_turn_observation_to_distinguish_alternate_moves():
    scramble = prepare_scramble(seed=1, move_count=5)
    expected_move = solve_facelets(scramble.facelets).moves[0]
    assert expected_move == "D"
    predicted = _apply_move(scramble.facelets, expected_move)
    alternate = _apply_move(scramble.facelets, "R'")
    collision_index = next(
        index
        for index, (expected, alternative) in enumerate(zip(predicted, alternate, strict=True))
        if expected == alternative and expected != scramble.facelets[index]
    )
    sparse = ["?"] * 54
    sparse[collision_index] = predicted[collision_index]
    runtime, _, _ = _runtime(
        [
            _response("inspect_cube_state"),
            _response("rotate_face", {"face": "D", "quarter_turns": 1}),
        ],
        [
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
            _ok("move_applied", completed_move="D", facelet_observation=_vision("".join(sparse))),
        ],
    )

    runtime.step()
    turn = runtime.step()

    assert turn.phase_after is RuntimePhase.RECOVERY
    assert runtime.remaining_moves[0] == expected_move


@pytest.mark.parametrize("evidence", ("missing", "ambiguous", "empty", "mismatch"))
def test_runtime_requires_matching_post_turn_facelet_observation_before_advancing(evidence):
    scramble = prepare_scramble(seed=19, move_count=4)
    solution = solve_facelets(scramble.facelets)
    first_move = solution.moves[0]
    if evidence == "missing":
        observation = None
    elif evidence == "ambiguous":
        observation = _vision(status="needs_reorient", reason="ambiguous")
    elif evidence == "empty":
        observation = _vision("?" * 54)
    else:
        wrong_facelets = list(_apply_move(scramble.facelets, first_move))
        wrong_facelets[0] = next(face for face in FACES if face != wrong_facelets[0])
        observation = _vision("".join(wrong_facelets))

    runtime, _, _ = _runtime(
        [
            _response("inspect_cube_state"),
            _response(
                "rotate_face",
                {
                    "face": first_move[0],
                    "quarter_turns": 2 if first_move.endswith("2") else (-1 if first_move.endswith("'") else 1),
                },
            ),
        ],
        [
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
            _ok(
                "move_applied",
                completed_move=first_move,
                facelet_observation=observation,
            ),
        ],
    )

    runtime.step()
    before = runtime.remaining_moves
    turn = runtime.step()

    assert turn.phase_after is RuntimePhase.RECOVERY
    assert runtime.remaining_moves == before
    assert runtime.inferred_facelets == scramble.facelets


def test_runtime_accepts_sparse_post_turn_observation_when_every_known_cell_matches():
    scramble = prepare_scramble(seed=222, move_count=5)
    move = solve_facelets(scramble.facelets).moves[0]
    predicted = _apply_move(scramble.facelets, move)
    sparse = ["?"] * 54
    changed_indices = [
        index
        for index, (before, after) in enumerate(zip(scramble.facelets, predicted, strict=True))
        if before != after
    ]
    for index in changed_indices:
        sparse[index] = predicted[index]
        alternatives = [
            _apply_move(scramble.facelets, face + suffix)
            for face in FACES
            for suffix in ("", "'", "2")
            if face + suffix != move
        ]
        if all(
            any(candidate[index] != sparse[index] for index in range(54) if sparse[index] != "?")
            for candidate in alternatives
        ):
            break
    runtime, _, _ = _runtime(
        [
            _response("inspect_cube_state"),
            _response(
                "rotate_face",
                {
                    "face": move[0],
                    "quarter_turns": 2 if move.endswith("2") else (-1 if move.endswith("'") else 1),
                },
            ),
        ],
        [
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
            _ok(
                "move_applied",
                completed_move=move,
                facelet_observation=_vision("".join(sparse)),
            ),
        ],
    )

    runtime.step()
    remaining_before = len(runtime.remaining_moves)
    turn = runtime.step()

    assert turn.phase_after is RuntimePhase.ROTATE
    assert len(runtime.remaining_moves) == remaining_before - 1
    assert runtime.accumulated_facelets == "".join(sparse)
    assert runtime.inferred_facelets == predicted


def test_runtime_rejects_stale_matching_facelet_when_it_does_not_show_the_turn():
    scramble = prepare_scramble(seed=323, move_count=5)
    move = solve_facelets(scramble.facelets).moves[0]
    predicted = _apply_move(scramble.facelets, move)
    unchanged_index = next(
        index
        for index, (before, after) in enumerate(zip(scramble.facelets, predicted, strict=True))
        if before == after
    )
    stale = ["?"] * 54
    stale[unchanged_index] = scramble.facelets[unchanged_index]
    runtime, _, _ = _runtime(
        [
            _response("inspect_cube_state"),
            _response(
                "rotate_face",
                {
                    "face": move[0],
                    "quarter_turns": 2 if move.endswith("2") else (-1 if move.endswith("'") else 1),
                },
            ),
        ],
        [
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
            _ok(
                "move_applied",
                completed_move=move,
                facelet_observation=_vision("".join(stale)),
            ),
        ],
    )

    runtime.step()
    before = runtime.remaining_moves
    turn = runtime.step()

    assert turn.phase_after is RuntimePhase.RECOVERY
    assert runtime.remaining_moves == before


def test_runtime_clears_illegal_full_state_before_reorientation_observation():
    legal = prepare_scramble(seed=424, move_count=8).facelets
    illegal = list(legal)
    illegal[0], illegal[9] = illegal[9], illegal[0]
    illegal_facelets = "".join(illegal)
    assert not validate_facelets(illegal_facelets)
    runtime, _, _ = _runtime(
        [
            _response("reorient_cube", {"quarter_turns_xyz": [1, 0, 0]}),
        ],
        [_ok("cube_reoriented")],
    )

    runtime.submit_facelet_observation(_vision(illegal_facelets), observation_ref="direct-frame-illegal")
    assert runtime.accumulated_facelets == "?" * 54
    runtime.step()
    runtime.submit_facelet_observation(_vision(legal), observation_ref="direct-frame-legal")

    assert runtime.phase is RuntimePhase.ROTATE
    assert runtime.inferred_facelets == legal


def test_runtime_conflicting_facelets_clear_accumulator_and_allow_only_reobservation():
    legal = prepare_scramble(seed=89, move_count=5).facelets
    first_partial = _hide_faces(legal, ("U", "L"))
    conflicting = list(_hide_faces(legal, ("U",)))
    known_index = next(index for index, value in enumerate(first_partial) if value != "?")
    conflicting[known_index] = next(face for face in FACES if face != first_partial[known_index])
    outputs = [
        _response("inspect_cube_state"),
        _response("stop_and_reobserve"),
    ]
    runtime, planner, _ = _runtime(
        outputs,
        [
            _ok("cube_state_observed", facelet_observation=_vision(first_partial)),
            _ok("reobserved", held=True, held_target_id="cube-1"),
        ],
    )
    runtime.step()
    runtime.submit_facelet_observation(
        _vision("".join(conflicting)), observation_ref="direct-frame-conflict"
    )

    recovery = runtime.step()

    assert recovery.command.skill == "stop_and_reobserve"
    assert recovery.phase_after is RuntimePhase.OBSERVE
    assert runtime.accumulated_facelets == "?" * 54
    assert planner.contexts[-1].available_skills == ("stop_and_reobserve",)


@pytest.mark.parametrize(
    "result",
    (
        SkillExecutionResult(success=False, postcondition="move_applied", error="slip"),
        SkillExecutionResult(success=True, postcondition="move_applied", completed_move="U"),
    ),
)
def test_runtime_pauses_solver_queue_after_failed_or_mismatched_move(result):
    scramble = prepare_scramble(seed=19, move_count=4)
    changed_cube = prepare_scramble(seed=25, move_count=6)
    solution = solve_facelets(scramble.facelets)
    runtime, planner, _ = _runtime(
        [
            _response("inspect_cube_state"),
            _response(
                "rotate_face",
                {
                    "face": solution.moves[0][0],
                    "quarter_turns": 2 if solution.moves[0].endswith("2") else (-1 if solution.moves[0].endswith("'") else 1),
                },
            ),
            _response("stop_and_reobserve"),
        ],
        [
            _ok("cube_state_observed", facelet_observation=_vision(scramble.facelets)),
            result,
            _ok(
                "reobserved",
                facelet_observation=_vision(changed_cube.facelets),
                held=True,
                held_target_id="cube-1",
            ),
        ],
    )

    runtime.step()
    remaining_before = runtime.remaining_moves
    failed = runtime.step()

    assert failed.phase_after is RuntimePhase.RECOVERY
    assert runtime.remaining_moves == remaining_before
    recovery = runtime.step()
    assert recovery.command.skill == "stop_and_reobserve"
    assert planner.contexts[-1].available_skills == ("stop_and_reobserve",)
    assert runtime.phase is RuntimePhase.ROTATE
    assert runtime.inferred_facelets == changed_cube.facelets
    assert runtime.remaining_moves == solve_facelets(changed_cube.facelets).moves


def test_runtime_rejects_conflicts_from_same_result_without_overwrite():
    legal = prepare_scramble(seed=4, move_count=3).facelets
    conflicting = list(_hide_faces(legal, ("U", "L")))
    conflict_index = next(index for index, facelet in enumerate(conflicting) if facelet != "?")
    conflicting[conflict_index] = "U" if conflicting[conflict_index] != "U" else "R"
    runtime, _, _ = _runtime(
        [_response("inspect_cube_state"), _response("stop_and_reobserve")],
        [
            _ok("cube_state_observed", facelet_observation=_vision(_hide_faces(legal, ("U", "L")))),
            _ok("reobserved"),
        ],
    )

    runtime.step()
    runtime.submit_facelet_observation(
        _vision("".join(conflicting)), observation_ref="direct-frame-conflict-recovery"
    )
    assert runtime.phase is RuntimePhase.RECOVERY
    assert runtime.accumulated_facelets == "?" * 54



def test_supplied_legal_state_skips_inspection_after_grasp_and_verifies_turn():
    facelets = KinematicCube.solved().apply_move("U'").facelets
    solution = solve_facelets(facelets)
    commands = [
        _response("track_cube_until_stable", {"scenario_mode": "stationary_random"}),
        _response("grasp_and_stabilize_cube"),
    ]
    results = [
        _ok("target_reported", target_report=_stable_target_report()),
        _ok("cube_held_stable", held=True, held_target_id="cube-1"),
    ]
    expected = KinematicCube.from_facelets(facelets)
    for move in solution.moves:
        commands.append(_response("rotate_face", {"face": move[0], "quarter_turns": _turns(move)}))
        expected.apply_move(move)
        results.append(_ok("move_applied", completed_move=move, facelet_observation=_vision(expected.facelets)))
    planner = ResponseQueuePlanner(commands)
    executor = MockSkillExecutor(results)
    runtime = CubeTaskRuntime(
        planner=planner, executor=executor, task_id=planner.task_id, objective="solve_cube",
        scenario_mode="stationary_random", initial_facelets=facelets,
    )

    assert runtime.step().phase_after is RuntimePhase.GRASP
    assert runtime.inferred_facelets is None
    assert runtime.step().phase_after is RuntimePhase.ROTATE
    assert runtime.facelet_status == "supplied_state_accepted"
    assert runtime.accumulated_facelets == "?" * 54
    for move in solution.moves:
        step = runtime.step()
        assert step.expected_cube_move == move
        assert step.facelet_status == "post_turn_observation_verified"
    assert runtime.phase is RuntimePhase.RELEASE
    assert runtime.inferred_facelets == SOLVED_FACELETS
    assert [command.skill for command in executor.commands] == [
        "track_cube_until_stable", "grasp_and_stabilize_cube", *(["rotate_face"] * len(solution.moves)),
    ]


def test_runtime_rejects_illegal_supplied_state_before_planning():
    with pytest.raises(ValueError, match="legal fixed-center URFDLB"):
        CubeTaskRuntime(
            planner=ResponseQueuePlanner([]), executor=MockSkillExecutor([]),
            task_id="invalid-input", objective="solve_cube", scenario_mode="stationary_random",
            initial_facelets="U" * 54,
        )
