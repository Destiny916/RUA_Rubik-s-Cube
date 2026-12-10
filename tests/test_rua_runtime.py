import json

import pytest
from rubik_solver import Cube

from cube_facelets_vision import FaceletVisionResult
from rua_planner import PlannerContext, SkillCommand
from rua_runtime import (
    CubeTaskRuntime,
    RuntimePhase,
    SkillExecutionResult,
)
from rubik_solver_adapter import solve_facelets
from rubik_state import FACES, prepare_scramble, validate_facelets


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


def _ok(postcondition, *, facelet_observation=None, completed_move=None):
    return SkillExecutionResult(
        success=True,
        postcondition=postcondition,
        facelet_observation=facelet_observation,
        completed_move=completed_move,
    )


def _apply_move(facelets, move):
    return Cube.from_string(facelets).move(move).as_string()


def _runtime(planner_outputs, executor_results, *, planner_task_id="solve-runtime-test"):
    planner = ResponseQueuePlanner(planner_outputs, task_id=planner_task_id)
    executor = MockSkillExecutor(executor_results)
    runtime = CubeTaskRuntime(
        planner=planner,
        executor=executor,
        task_id="solve-runtime-test",
        objective="solve_cube",
        scenario_mode="stationary_random",
    )
    return runtime, planner, executor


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
        _ok("cube_released"),
        _ok("task_finished"),
    ]
    runtime, planner, executor = _runtime(outputs, executor_results)

    first = runtime.step()
    assert first.command.skill == "inspect_cube_state"
    assert first.phase_after is RuntimePhase.REORIENT
    assert first.facelet_status == "need_more_faces"

    second = runtime.step()
    assert second.command.skill == "reorient_cube"
    assert second.phase_after is RuntimePhase.OBSERVE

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
    assert len(executor.commands) == len(outputs)
    assert all(step.sequence_id == index for index, step in enumerate(runtime.history, start=1))


def test_runtime_passes_current_structured_observation_to_planner():
    runtime, planner, executor = _runtime(
        [_response("inspect_cube_state")],
        [_ok("cube_state_observed")],
    )

    runtime.step({"target_stable": True, "observation_ref": "frame-17"})

    assert planner.contexts[0].observation["target_stable"] is True
    assert planner.contexts[0].observation["observation_ref"] == "frame-17"
    assert len(executor.commands) == 1


def test_runtime_rejects_planner_command_from_another_task():
    runtime, _, executor = _runtime(
        [_response("inspect_cube_state")],
        [_ok("cube_state_observed")],
        planner_task_id="different-task",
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
    assert len(executor.commands) == 1


def test_runtime_revalidates_injected_planner_skill_parameters():
    runtime, _, executor = _runtime(
        [_response("reorient_cube")],
        [],
    )
    runtime.submit_facelet_observation(_vision(status="needs_reorient", reason="ambiguous"))

    invalid_command = runtime.step()

    assert invalid_command.phase_after is RuntimePhase.RECOVERY
    assert invalid_command.error is not None
    assert executor.commands == []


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

    runtime.submit_facelet_observation(_vision(illegal_facelets))
    assert runtime.accumulated_facelets == "?" * 54
    runtime.step()
    runtime.submit_facelet_observation(_vision(legal))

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
            _ok("reobserved"),
        ],
    )
    runtime.step()
    runtime.submit_facelet_observation(_vision("".join(conflicting)))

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
            _ok("reobserved", facelet_observation=_vision(changed_cube.facelets)),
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
    runtime.submit_facelet_observation(_vision("".join(conflicting)))
    assert runtime.phase is RuntimePhase.RECOVERY
    assert runtime.accumulated_facelets == "?" * 54

