"""One-skill-at-a-time coordination for the tabletop Rubik's cube task.

This module joins canonical RGB-D facelet observations, deterministic cube
validation/solving, and the existing constrained semantic-skill planner. The
executor is an injected boundary. No robot or simulator control is performed
by this module itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from cube_facelets_vision import FaceletVisionResult
from rubik_solver import Cube
from rua_planner import PlannerContext, SkillCommand, parse_skill_command
from rubik_partial import PartialInferenceStatus, infer_missing_face
from rubik_solver_adapter import solve_facelets
from rubik_state import FACES


class RuntimePhase(str, Enum):
    OBSERVE = "OBSERVE_CUBE"
    REORIENT = "REORIENT_CUBE"
    ROTATE = "ROTATE_FACE"
    RELEASE = "RELEASE_CUBE"
    FINISH = "FINISH_TASK"
    RECOVERY = "REOBSERVE_AFTER_ERROR"
    COMPLETE = "COMPLETE"


@dataclass(frozen=True)
class SkillExecutionResult:
    """One executor result, including the postcondition needed to advance."""

    success: bool
    postcondition: str
    facelet_observation: FaceletVisionResult | None = None
    completed_move: str | None = None
    error: str | None = None


class OneStepSkillExecutor(Protocol):
    def execute(self, command: SkillCommand) -> SkillExecutionResult:
        """Execute one semantic skill and report its verified postcondition."""


@dataclass(frozen=True)
class RuntimeStep:
    sequence_id: int
    phase_before: RuntimePhase
    phase_after: RuntimePhase
    command: SkillCommand | None
    execution: SkillExecutionResult | None
    expected_cube_move: str | None
    facelet_status: str
    error: str | None = None


_AVAILABLE_SKILLS = {
    RuntimePhase.OBSERVE: ("inspect_cube_state", "stop_and_reobserve"),
    RuntimePhase.REORIENT: ("reorient_cube", "stop_and_reobserve"),
    RuntimePhase.ROTATE: ("rotate_face", "stop_and_reobserve"),
    RuntimePhase.RELEASE: ("place_and_release_cube", "stop_and_reobserve"),
    RuntimePhase.FINISH: ("finish_task", "stop_and_reobserve"),
    RuntimePhase.RECOVERY: ("stop_and_reobserve",),
    RuntimePhase.COMPLETE: (),
}
_POSTCONDITIONS = {
    "inspect_cube_state": "cube_state_observed",
    "reorient_cube": "cube_reoriented",
    "rotate_face": "move_applied",
    "place_and_release_cube": "cube_released",
    "finish_task": "task_finished",
    "stop_and_reobserve": "reobserved",
}


class CubeTaskRuntime:
    """Coordinate observations and single-skill execution for one solve task.

    Facelet observations must already use the decoder's canonical URFDLB
    orientation. A caller is responsible for camera/world transforms and for
    obtaining fresh frames after a reorientation or recovery skill.
    """

    def __init__(
        self,
        *,
        planner,
        executor: OneStepSkillExecutor,
        task_id: str,
        objective: str,
        scenario_mode: str,
    ):
        if not task_id.strip():
            raise ValueError("task_id is required")
        self.planner = planner
        self.executor = executor
        self.task_id = task_id
        self.objective = objective
        self.scenario_mode = scenario_mode
        self.phase = RuntimePhase.OBSERVE
        self._facelets = ["?"] * 54
        self._remaining_moves: list[str] = []
        self._inferred_facelets: str | None = None
        self._facelet_status = "awaiting_observation"
        self._latest_observation: dict = {}
        self._recovery_reason: str | None = None
        self._sequence_id = 0
        self._history: list[RuntimeStep] = []

    @property
    def accumulated_facelets(self) -> str:
        return "".join(self._facelets)

    @property
    def inferred_facelets(self) -> str | None:
        return self._inferred_facelets

    @property
    def remaining_moves(self) -> tuple[str, ...]:
        return tuple(self._remaining_moves)

    @property
    def history(self) -> tuple[RuntimeStep, ...]:
        return tuple(self._history)

    @property
    def facelet_status(self) -> str:
        return self._facelet_status

    def submit_facelet_observation(self, result: FaceletVisionResult) -> str:
        """Merge one canonical decoder result and update the deterministic phase."""
        if not isinstance(result, FaceletVisionResult):
            self._enter_recovery("executor returned an invalid FaceletVisionResult")
            return self._facelet_status
        if self.phase in {RuntimePhase.RECOVERY, RuntimePhase.COMPLETE}:
            return self._facelet_status
        if result.status == "needs_reorient":
            self._facelet_status = "needs_reorient"
            self.phase = RuntimePhase.REORIENT
            return self._facelet_status
        if result.status != "partial_faces" or result.partial_facelets is None:
            self._facelet_status = "invalid_observation"
            self.phase = RuntimePhase.REORIENT
            return self._facelet_status

        observed = result.partial_facelets
        if len(observed) != 54 or any(sticker not in FACES and sticker != "?" for sticker in observed):
            self._enter_recovery("decoder returned malformed canonical facelets")
            return self._facelet_status

        for index, sticker in enumerate(observed):
            if sticker == "?":
                continue
            if self._facelets[index] not in {"?", sticker}:
                self._enter_recovery(f"conflicting facelet observation at index {index}")
                return self._facelet_status
            self._facelets[index] = sticker

        complete_faces = [
            face_index
            for face_index in range(len(FACES))
            if all(sticker != "?" for sticker in self._facelets[face_index * 9 : face_index * 9 + 9])
        ]
        empty_faces = [
            face_index
            for face_index in range(len(FACES))
            if all(sticker == "?" for sticker in self._facelets[face_index * 9 : face_index * 9 + 9])
        ]

        if len(complete_faces) == 6:
            self._facelet_status = "complete_state_observed"
            self._prepare_solution("".join(self._facelets))
        elif len(complete_faces) == 5 and len(empty_faces) == 1:
            inference = infer_missing_face("".join(self._facelets))
            if inference.status is not PartialInferenceStatus.UNIQUE or inference.facelets is None:
                self._facelet_status = f"five_face_{inference.status.value}"
                self.phase = RuntimePhase.REORIENT
                return self._facelet_status
            self._facelet_status = "unique_five_face_completion"
            self._prepare_solution(inference.facelets)
        else:
            self._facelet_status = "need_more_faces"
            self.phase = RuntimePhase.REORIENT
        return self._facelet_status

    def step(self, observation: dict | None = None) -> RuntimeStep:
        """Plan and execute at most one skill using the current structured observation."""
        if observation is not None:
            if not isinstance(observation, dict):
                raise TypeError("observation must be a structured dictionary")
            self._latest_observation = dict(observation)
        phase_before = self.phase
        self._sequence_id += 1
        if self.phase is RuntimePhase.COMPLETE:
            step = RuntimeStep(
                sequence_id=self._sequence_id,
                phase_before=phase_before,
                phase_after=self.phase,
                command=None,
                execution=None,
                expected_cube_move=None,
                facelet_status=self._facelet_status,
            )
            self._history.append(step)
            return step

        expected_move = self._remaining_moves[0] if self.phase is RuntimePhase.ROTATE else None
        context = PlannerContext(
            task_id=self.task_id,
            objective=self.objective,
            stage=self.phase.value,
            scenario_mode=self.scenario_mode,
            observation=self._planner_observation(),
            available_skills=_AVAILABLE_SKILLS[self.phase],
            expected_cube_move=expected_move,
        )

        try:
            command = self.planner.plan(context)
        except Exception as exc:
            self._enter_recovery(f"planner failed: {exc}")
            return self._record_step(phase_before, None, None, expected_move, str(exc))

        if not isinstance(command, SkillCommand):
            message = "planner did not return a SkillCommand"
            self._enter_recovery(message)
            return self._record_step(phase_before, None, None, expected_move, message)
        if command.task_id != self.task_id:
            message = "planner command task_id does not match runtime task"
            self._enter_recovery(message)
            return self._record_step(phase_before, command, None, expected_move, message)
        try:
            command = parse_skill_command(
                json.dumps({"skill": command.skill, "parameters": command.parameters}),
                context,
            )
        except (TypeError, ValueError) as exc:
            message = f"planner returned an invalid skill command: {exc}"
            self._enter_recovery(message)
            return self._record_step(phase_before, command, None, expected_move, message)

        try:
            execution = self.executor.execute(command)
        except Exception as exc:
            self._enter_recovery(f"executor failed: {exc}")
            return self._record_step(phase_before, command, None, expected_move, str(exc))

        if not isinstance(execution, SkillExecutionResult):
            message = "executor returned an invalid SkillExecutionResult"
            self._enter_recovery(message)
            return self._record_step(phase_before, command, None, expected_move, message)

        self._apply_execution(command, execution, expected_move)
        return self._record_step(
            phase_before,
            command,
            execution,
            expected_move,
            self._recovery_reason if self.phase is RuntimePhase.RECOVERY else None,
        )

    def _apply_execution(
        self,
        command: SkillCommand,
        execution: SkillExecutionResult,
        expected_move: str | None,
    ) -> None:
        if not execution.success:
            self._enter_recovery(execution.error or f"{command.skill} failed")
            return
        if execution.postcondition != _POSTCONDITIONS[command.skill]:
            self._enter_recovery(
                f"{command.skill} postcondition mismatch: {execution.postcondition}"
            )
            return

        if command.skill == "stop_and_reobserve":
            self._reset_observation_and_solution()
            self.phase = RuntimePhase.OBSERVE
            self._facelet_status = "awaiting_fresh_observation"
            self._recovery_reason = None
            self._latest_observation = {}
            if execution.facelet_observation is not None:
                self.submit_facelet_observation(execution.facelet_observation)
        elif command.skill == "inspect_cube_state":
            if execution.facelet_observation is None:
                self._facelet_status = "awaiting_observation"
            else:
                self.submit_facelet_observation(execution.facelet_observation)
        elif command.skill == "reorient_cube":
            self.phase = RuntimePhase.OBSERVE
            self._facelet_status = "awaiting_post_reorientation_observation"
        elif command.skill == "rotate_face":
            if execution.completed_move != expected_move:
                self._enter_recovery(
                    f"executor move mismatch: expected {expected_move}, got {execution.completed_move}"
                )
                return
            if execution.facelet_observation is None:
                self._enter_recovery("face turn completed without a post-turn facelet observation")
                return
            self._verify_post_turn_observation(expected_move, execution.facelet_observation)
            if self.phase is RuntimePhase.RECOVERY:
                return
            self._remaining_moves.pop(0)
            self.phase = RuntimePhase.ROTATE if self._remaining_moves else RuntimePhase.RELEASE
        elif command.skill == "place_and_release_cube":
            self.phase = RuntimePhase.FINISH
        elif command.skill == "finish_task":
            self.phase = RuntimePhase.COMPLETE

    def _verify_post_turn_observation(
        self,
        expected_move: str | None,
        observation: FaceletVisionResult,
    ) -> None:
        if not isinstance(observation, FaceletVisionResult):
            self._enter_recovery("executor returned an invalid FaceletVisionResult")
            return
        if self._inferred_facelets is None or expected_move is None:
            self._enter_recovery("face turn has no predicted logical state")
            return
        if observation.status != "partial_faces" or observation.partial_facelets is None:
            self._enter_recovery("post-turn visual observation is ambiguous")
            return

        observed = observation.partial_facelets
        if len(observed) != 54 or any(sticker not in FACES and sticker != "?" for sticker in observed):
            self._enter_recovery("post-turn visual observation is malformed")
            return
        if all(sticker == "?" for sticker in observed):
            self._enter_recovery("post-turn visual observation contains no known facelets")
            return

        previous_state = self._inferred_facelets
        predicted = Cube.from_string(previous_state).move(expected_move).as_string()
        changed_facelets = [
            index for index, (before, after) in enumerate(zip(previous_state, predicted, strict=True))
            if before != after
        ]
        if not any(observed[index] != "?" for index in changed_facelets):
            self._enter_recovery("post-turn observation does not show evidence of the requested face turn")
            return
        for index, sticker in enumerate(observed):
            if sticker != "?" and sticker != predicted[index]:
                self._enter_recovery(f"post-turn facelet mismatch at index {index}")
                return

        alternative_moves = (
            face + suffix
            for face in FACES
            for suffix in ("", "'", "2")
            if face + suffix != expected_move
        )
        for alternative_move in alternative_moves:
            alternative_state = Cube.from_string(previous_state).move(alternative_move).as_string()
            if all(sticker == "?" or sticker == alternative_state[index] for index, sticker in enumerate(observed)):
                self._enter_recovery(
                    f"post-turn observation cannot distinguish {expected_move} from {alternative_move}"
                )
                return

        self._inferred_facelets = predicted
        self._facelets = list(observed)
        self._facelet_status = "post_turn_observation_verified"

    def _prepare_solution(self, facelets: str) -> None:
        try:
            solution = solve_facelets(facelets)
        except ValueError:
            self._facelet_status = "invalid_cube_state"
            self._reset_observation_and_solution()
            self.phase = RuntimePhase.REORIENT
            return
        self._inferred_facelets = facelets
        self._remaining_moves = list(solution.moves)
        self.phase = RuntimePhase.ROTATE if self._remaining_moves else RuntimePhase.RELEASE

    def _enter_recovery(self, message: str) -> None:
        self._facelet_status = "reobserve_required"
        self._latest_observation = {"recovery_reason": message}
        self.phase = RuntimePhase.RECOVERY
        self._facelets = ["?"] * 54
        self._recovery_reason = message

    def _reset_observation_and_solution(self) -> None:
        self._facelets = ["?"] * 54
        self._remaining_moves = []
        self._inferred_facelets = None

    def _planner_observation(self) -> dict:
        return {
            **self._latest_observation,
            "facelet_status": self._facelet_status,
            "known_facelets": sum(sticker != "?" for sticker in self._facelets),
            "remaining_solver_moves": len(self._remaining_moves),
            "cube_state_ready": self._inferred_facelets is not None,
        }

    @staticmethod
    def _command_move(command: SkillCommand) -> str | None:
        if command.skill != "rotate_face":
            return None
        face = command.parameters.get("face")
        turns = command.parameters.get("quarter_turns")
        if not isinstance(face, str) or face not in FACES:
            return None
        if type(turns) is not int or turns not in {-2, -1, 1, 2}:
            return None
        suffix = "2" if turns in {-2, 2} else ("'" if turns == -1 else "")
        return f"{face}{suffix}"

    def _record_step(
        self,
        phase_before: RuntimePhase,
        command: SkillCommand | None,
        execution: SkillExecutionResult | None,
        expected_move: str | None,
        error: str | None,
    ) -> RuntimeStep:
        step = RuntimeStep(
            sequence_id=self._sequence_id,
            phase_before=phase_before,
            phase_after=self.phase,
            command=command,
            execution=execution,
            expected_cube_move=expected_move,
            facelet_status=self._facelet_status,
            error=error,
        )
        self._history.append(step)
        return step
