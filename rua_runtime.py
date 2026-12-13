"""One-skill-at-a-time coordination for the tabletop Rubik's cube task.

This module joins canonical RGB-D facelet observations, deterministic cube
validation/solving, and the existing constrained semantic-skill planner. The
executor is an injected boundary. No robot or simulator control is performed
by this module itself.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from time import perf_counter
from typing import Protocol

from cube_facelets_vision import FaceletVisionResult
from cube_kinematics import verify_turn_facelets
from rua_planner import PlannerContext, SkillCommand, parse_skill_command
from rubik_partial import PartialInferenceStatus, infer_from_five_complete_faces
from rubik_solver_adapter import solve_facelets
from rubik_state import FACES


class RuntimePhase(str, Enum):
    TRACK = "TRACK_CUBE_UNTIL_STABLE"
    GRASP = "GRASP_AND_STABILIZE_CUBE"
    REGRASP = "REGRASP_CUBE"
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
    target_report: dict | None = None
    held: bool | None = None
    held_target_id: str | None = None
    observation_ref: str | None = None
    elapsed_ms: float = 0.0


class OneStepSkillExecutor(Protocol):
    def execute(self, command: SkillCommand) -> SkillExecutionResult:
        """Execute one semantic skill and report its verified postcondition."""


@dataclass(frozen=True)
class RuntimeStep:
    sequence_id: int
    task_id: str
    phase_before: RuntimePhase
    phase_after: RuntimePhase
    command: SkillCommand | None
    execution: SkillExecutionResult | None
    expected_cube_move: str | None
    facelet_status: str
    observation_ref: str | None = None
    elapsed_ms: float = 0.0
    error: str | None = None


_AVAILABLE_SKILLS = {
    RuntimePhase.TRACK: ("track_cube_until_stable", "stop_and_reobserve"),
    RuntimePhase.GRASP: ("grasp_and_stabilize_cube", "stop_and_reobserve"),
    RuntimePhase.REGRASP: ("regrasp", "stop_and_reobserve"),
    RuntimePhase.OBSERVE: ("inspect_cube_state", "stop_and_reobserve"),
    RuntimePhase.REORIENT: ("reorient_cube", "stop_and_reobserve"),
    RuntimePhase.ROTATE: ("rotate_face", "stop_and_reobserve"),
    RuntimePhase.RELEASE: ("place_and_release_cube", "stop_and_reobserve"),
    RuntimePhase.FINISH: ("finish_task", "stop_and_reobserve"),
    RuntimePhase.RECOVERY: ("stop_and_reobserve",),
    RuntimePhase.COMPLETE: (),
}
_POSTCONDITIONS = {
    "track_cube_until_stable": "target_reported",
    "grasp_and_stabilize_cube": "cube_held_stable",
    "regrasp": "cube_regrasped",
    "inspect_cube_state": "cube_state_observed",
    "inspect_missing_faces": "cube_state_observed",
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
        initial_facelets: str | None = None,
        inspect_missing_faces: bool = False,
        minimum_stable_duration_s: float = 0.8,
        minimum_target_confidence: float = 0.25,
        maximum_linear_speed_m_s: float = 0.01,
        maximum_angular_speed_rad_s: float = 0.08,
    ):
        if not task_id.strip():
            raise ValueError("task_id is required")
        if not math.isfinite(minimum_stable_duration_s) or minimum_stable_duration_s <= 0:
            raise ValueError("minimum_stable_duration_s must be positive and finite")
        if not math.isfinite(minimum_target_confidence) or not 0.0 <= minimum_target_confidence <= 1.0:
            raise ValueError("minimum_target_confidence must be between zero and one")
        if not math.isfinite(maximum_linear_speed_m_s) or maximum_linear_speed_m_s <= 0:
            raise ValueError("maximum_linear_speed_m_s must be positive and finite")
        if not math.isfinite(maximum_angular_speed_rad_s) or maximum_angular_speed_rad_s <= 0:
            raise ValueError("maximum_angular_speed_rad_s must be positive and finite")
        self._supplied_solution = solve_facelets(initial_facelets) if initial_facelets is not None else None
        self.planner = planner
        self.executor = executor
        self.task_id = task_id
        self.objective = objective
        self.scenario_mode = scenario_mode
        self._inspect_missing_faces = inspect_missing_faces
        self.minimum_stable_duration_s = minimum_stable_duration_s
        self.minimum_target_confidence = minimum_target_confidence
        self.maximum_linear_speed_m_s = maximum_linear_speed_m_s
        self.maximum_angular_speed_rad_s = maximum_angular_speed_rad_s
        self.phase = RuntimePhase.TRACK
        self._stable_target_id: str | None = None
        self._last_target_observation_ref: str | None = None
        self._seen_target_observation_refs: set[str] = set()
        self._held = False
        self._held_target_id: str | None = None
        self._released = False
        self._facelets = ["?"] * 54
        self._seen_facelet_observation_refs: set[str] = set()
        self._remaining_moves: list[str] = []
        self._inferred_facelets: str | None = None
        self._facelet_status = "awaiting_observation"
        self._latest_observation: dict = {}
        self._recovery_reason: str | None = None
        self._sequence_id = 0
        self._history: list[RuntimeStep] = []

    @property
    def stable_target_id(self) -> str | None:
        return self._stable_target_id

    @property
    def is_held(self) -> bool:
        return self._held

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

    def submit_facelet_observation(
        self,
        result: FaceletVisionResult,
        *,
        observation_ref: str | None = None,
    ) -> str:
        """Merge one canonical decoder result and update the deterministic phase."""
        if not isinstance(result, FaceletVisionResult):
            self._enter_recovery("executor returned an invalid FaceletVisionResult")
            return self._facelet_status
        if not self._held:
            self._facelet_status = "cube_must_be_held_before_facelet_inspection"
            return self._facelet_status
        if self.phase in {RuntimePhase.RECOVERY, RuntimePhase.COMPLETE}:
            return self._facelet_status
        if not self._accept_facelet_observation_ref(observation_ref):
            self._enter_recovery("facelet observation reference is missing or replayed")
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
        if len(complete_faces) == 6:
            self._facelet_status = "complete_state_observed"
            self._prepare_solution("".join(self._facelets))
        elif len(complete_faces) == 5:
            inference = infer_from_five_complete_faces("".join(self._facelets))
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
        started = perf_counter()
        phase_before = self.phase
        if observation is not None:
            if not isinstance(observation, dict):
                raise TypeError("observation must be a structured dictionary")
            self._latest_observation = dict(observation)
            if "target_report" in observation:
                report = observation["target_report"]
                if self._held:
                    if not self._accept_held_target_report(report):
                        self._clear_stable_target()
                        self._enter_recovery("tracked cube target was lost or changed during the task")
                elif self.phase is RuntimePhase.GRASP:
                    target_id = report.get("target_id") if isinstance(report, dict) else None
                    if self._stable_target_id is not None and target_id != self._stable_target_id:
                        self._consume_target_report_reference(report)
                        self._clear_stable_target()
                        self.phase = RuntimePhase.TRACK
                        self._facelet_status = "target_changed_before_grasp"
                    elif not self._accept_target_report(report):
                        self._clear_stable_target()
                        self.phase = RuntimePhase.TRACK
                        self._facelet_status = "target_moved_before_grasp"
                    self._latest_observation["target_report"] = report
                    self._latest_observation["target_stable"] = False
                    if isinstance(report, dict):
                        self._latest_observation["observation_ref"] = report.get("observation_ref")
        self._sequence_id += 1
        if self.phase is RuntimePhase.GRASP and self._stable_target_id is None:
            self.phase = RuntimePhase.TRACK
        if self.phase in {RuntimePhase.OBSERVE, RuntimePhase.REORIENT, RuntimePhase.ROTATE, RuntimePhase.RELEASE} and not self._held:
            self._enter_recovery(f"{self.phase.value} requires a verified held cube")
        if self.phase is RuntimePhase.FINISH:
            solved_facelets = "U" * 9 + "R" * 9 + "F" * 9 + "D" * 9 + "L" * 9 + "B" * 9
            if self._held or not self._released or self._inferred_facelets != solved_facelets:
                self._enter_recovery("finish requires a released, visually verified solved cube")
        if self.phase is RuntimePhase.COMPLETE:
            step = RuntimeStep(
                sequence_id=self._sequence_id,
                task_id=self.task_id,
                phase_before=phase_before,
                phase_after=self.phase,
                command=None,
                execution=None,
                expected_cube_move=None,
                facelet_status=self._facelet_status,
                observation_ref=self._latest_observation.get("observation_ref"),
                elapsed_ms=(perf_counter() - started) * 1000.0,
            )
            self._history.append(step)
            return step

        expected_move = self._remaining_moves[0] if self.phase is RuntimePhase.ROTATE else None
        available_skills = _AVAILABLE_SKILLS[self.phase]
        if self._inspect_missing_faces and self.phase is RuntimePhase.REORIENT:
            available_skills = ("inspect_missing_faces", "stop_and_reobserve")
        context = PlannerContext(
            task_id=self.task_id,
            objective=self.objective,
            stage=self.phase.value,
            scenario_mode=self.scenario_mode,
            observation=self._planner_observation(),
            available_skills=available_skills,
            expected_cube_move=expected_move,
        )

        try:
            command = self.planner.plan(context)
        except Exception as exc:
            self._enter_recovery(f"planner failed: {exc}")
            return self._record_step(phase_before, None, None, expected_move, str(exc), started)

        if not isinstance(command, SkillCommand):
            message = "planner did not return a SkillCommand"
            self._enter_recovery(message)
            return self._record_step(phase_before, None, None, expected_move, message, started)
        if command.task_id != self.task_id:
            message = "planner command task_id does not match runtime task"
            self._enter_recovery(message)
            return self._record_step(phase_before, command, None, expected_move, message, started)
        try:
            command = parse_skill_command(
                json.dumps({"skill": command.skill, "parameters": command.parameters}),
                context,
            )
        except (TypeError, ValueError) as exc:
            message = f"planner returned an invalid skill command: {exc}"
            self._enter_recovery(message)
            return self._record_step(phase_before, command, None, expected_move, message, started)

        try:
            execution = self.executor.execute(command)
        except Exception as exc:
            self._enter_recovery(f"executor failed: {exc}")
            return self._record_step(phase_before, command, None, expected_move, str(exc), started)

        if not isinstance(execution, SkillExecutionResult):
            message = "executor returned an invalid SkillExecutionResult"
            self._enter_recovery(message)
            return self._record_step(phase_before, command, None, expected_move, message, started)

        self._handoff_execution_observation(execution)
        if self._held and command.skill not in {"place_and_release_cube", "finish_task"}:
            if (
                command.skill == "rotate_face" and not execution.success
                and execution.held is False and execution.held_target_id == self._held_target_id
            ):
                self._held = False
                self._held_target_id = None
                self._released = False
                self._clear_stable_target()
                self._latest_observation["held_target_id"] = None
                self._enter_recovery(execution.error or "face turn lost the verified hold")
                return self._record_step(phase_before, command, execution, expected_move, self._recovery_reason, started)
            if execution.held is False or (
                execution.held is True and execution.held_target_id != self._held_target_id
            ) or (
                execution.held_target_id is not None
                and execution.held_target_id != self._held_target_id
            ):
                self._enter_recovery("executor contradicted the verified held-target state")
                return self._record_step(phase_before, command, execution, expected_move, self._recovery_reason, started)
        if command.skill == "finish_task" and (
            execution.held is True or execution.held_target_id is not None
        ):
            self._enter_recovery("finish result contradicted the released cube state")
            return self._record_step(phase_before, command, execution, expected_move, self._recovery_reason, started)
        if self._held and execution.target_report is not None and not self._accept_held_target_report(execution.target_report):
            self._clear_stable_target()
            self._enter_recovery("executor target report lost or changed the held cube")
            return self._record_step(phase_before, command, execution, expected_move, self._recovery_reason, started)
        self._apply_execution(command, execution, expected_move)
        return self._record_step(
            phase_before,
            command,
            execution,
            expected_move,
            self._recovery_reason if self.phase is RuntimePhase.RECOVERY else None,
            started,
        )

    def _apply_execution(
        self,
        command: SkillCommand,
        execution: SkillExecutionResult,
        expected_move: str | None,
    ) -> None:
        if (
            not execution.success
            and command.skill == "rotate_face"
            and (execution.error == "needs_regrasp" or execution.postcondition == "needs_regrasp")
        ):
            if self._held and self._stable_target_id is not None:
                self.phase = RuntimePhase.REGRASP
                self._facelet_status = "regrasp_required"
            else:
                self._enter_recovery("regrasp was requested without a verified held target")
            return
        if not execution.success and command.skill != "track_cube_until_stable":
            self._enter_recovery(execution.error or f"{command.skill} failed")
            return
        if execution.success and execution.postcondition != _POSTCONDITIONS[command.skill]:
            self._enter_recovery(
                f"{command.skill} postcondition mismatch: {execution.postcondition}"
            )
            return

        if command.skill == "stop_and_reobserve":
            was_held = self._held
            held_target_id = self._held_target_id
            if was_held and (execution.held is not True or execution.held_target_id != held_target_id):
                self._enter_recovery("reobservation did not confirm the previously held target")
                return
            self._reset_observation_and_solution()
            self._clear_stable_target()
            if was_held:
                self._stable_target_id = held_target_id
            self._released = False
            self.phase = RuntimePhase.OBSERVE if was_held else RuntimePhase.TRACK
            self._facelet_status = "awaiting_fresh_observation"
            self._recovery_reason = None
            self._latest_observation = {
                "cube_held": was_held,
                "held_target_id": held_target_id if was_held else None,
            }
            if was_held and execution.facelet_observation is not None:
                self.submit_facelet_observation(
                    execution.facelet_observation,
                    observation_ref=execution.observation_ref,
                )
            elif not self._accept_facelet_observation_ref(execution.observation_ref):
                self._enter_recovery("reobservation reference is missing or replayed")
                return
            if execution.target_report is not None and self._accept_target_report(execution.target_report):
                if was_held and self._stable_target_id != held_target_id:
                    self._enter_recovery("reobserved target identity changed while held")
                    return
                if not was_held:
                    self.phase = RuntimePhase.GRASP
        elif command.skill == "track_cube_until_stable":
            if not execution.success or execution.target_report is None:
                self._clear_stable_target()
                self.phase = RuntimePhase.TRACK
                self._facelet_status = execution.error or "target_not_stable"
                return
            if not self._accept_target_report(execution.target_report):
                self.phase = RuntimePhase.TRACK
                self._facelet_status = "target_not_stable"
                return
            self.phase = RuntimePhase.GRASP
        elif command.skill == "grasp_and_stabilize_cube":
            if (
                self._stable_target_id is None
                or execution.held is not True
                or execution.held_target_id != self._stable_target_id
            ):
                self._enter_recovery("grasp result did not confirm holding the stable target")
                return
            self._held = True
            self._held_target_id = self._stable_target_id
            self._latest_observation["cube_held"] = True
            self._latest_observation["held_target_id"] = self._stable_target_id
            self.phase = RuntimePhase.OBSERVE
            if self._supplied_solution is not None:
                solution = self._supplied_solution
                self._supplied_solution = None
                self._set_solution(solution.input_facelets, solution.moves)
                self._facelet_status = "supplied_state_accepted"
        elif command.skill == "regrasp":
            if (
                self._stable_target_id is None
                or execution.held is not True
                or execution.held_target_id != self._stable_target_id
            ):
                self._enter_recovery("regrasp result did not confirm holding the same target")
                return
            self._held = True
            self._held_target_id = self._stable_target_id
            self._reset_observation_and_solution()
            self._facelet_status = "awaiting_fresh_observation_after_regrasp"
            self.phase = RuntimePhase.OBSERVE
        elif command.skill in {"inspect_cube_state", "inspect_missing_faces"}:
            if not self._held:
                self._enter_recovery("cube-state inspection requires a verified held cube")
                return
            if command.skill == "inspect_missing_faces" and (
                execution.facelet_observation is None
                or execution.held is not True
                or execution.held_target_id != self._held_target_id
            ):
                self._enter_recovery("missing-face inspection requires a fresh observation of the held target")
            elif execution.facelet_observation is None:
                self._facelet_status = "awaiting_observation"
            else:
                self.submit_facelet_observation(
                    execution.facelet_observation,
                    observation_ref=execution.observation_ref,
                )
        elif command.skill == "reorient_cube":
            if not self._held:
                self._enter_recovery("cube reorientation requires a verified held cube")
                return
            if execution.facelet_observation is not None:
                self.submit_facelet_observation(
                    execution.facelet_observation,
                    observation_ref=execution.observation_ref,
                )
            elif not self._accept_facelet_observation_ref(execution.observation_ref):
                self._enter_recovery("reorientation reference is missing or replayed")
                return
            else:
                self.phase = RuntimePhase.OBSERVE
                self._facelet_status = "awaiting_post_reorientation_observation"
        elif command.skill == "rotate_face":
            if not self._held:
                self._enter_recovery("face rotation requires a verified held cube")
                return
            if execution.completed_move != expected_move:
                self._enter_recovery(
                    f"executor move mismatch: expected {expected_move}, got {execution.completed_move}"
                )
                return
            if execution.facelet_observation is None:
                self._enter_recovery("face turn completed without a post-turn facelet observation")
                return
            if not self._accept_facelet_observation_ref(execution.observation_ref):
                self._enter_recovery("post-turn facelet observation reference is missing or replayed")
                return
            self._verify_post_turn_observation(expected_move, execution.facelet_observation)
            if self.phase is RuntimePhase.RECOVERY:
                return
            self._remaining_moves.pop(0)
            self.phase = RuntimePhase.ROTATE if self._remaining_moves else RuntimePhase.RELEASE
        elif command.skill == "place_and_release_cube":
            solved_facelets = "U" * 9 + "R" * 9 + "F" * 9 + "D" * 9 + "L" * 9 + "B" * 9
            if (
                not self._held
                or execution.held is not False
                or execution.held_target_id != self._held_target_id
            ):
                self._enter_recovery("release result did not confirm that the held cube was released")
                return
            if self._inferred_facelets != solved_facelets:
                self._enter_recovery("release requires a visually verified solved cube")
                return
            self._held = False
            self._held_target_id = None
            self._released = True
            self._latest_observation["cube_held"] = False
            self.phase = RuntimePhase.FINISH
        elif command.skill == "finish_task":
            solved_facelets = "U" * 9 + "R" * 9 + "F" * 9 + "D" * 9 + "L" * 9 + "B" * 9
            if self._held or not self._released or self._inferred_facelets != solved_facelets:
                self._enter_recovery("task completion requires a released, verified solved cube")
                return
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
        try:
            predicted = verify_turn_facelets(self._inferred_facelets, expected_move, observed)
        except ValueError as exc:
            self._enter_recovery(str(exc))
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
        self._set_solution(facelets, solution.moves)

    def _set_solution(self, facelets: str, moves: tuple[str, ...]) -> None:
        self._inferred_facelets = facelets
        self._remaining_moves = list(moves)
        self.phase = RuntimePhase.ROTATE if self._remaining_moves else RuntimePhase.RELEASE

    def _enter_recovery(self, message: str) -> None:
        self._facelet_status = "reobserve_required"
        self._latest_observation["recovery_reason"] = message
        self.phase = RuntimePhase.RECOVERY
        self._facelets = ["?"] * 54
        self._recovery_reason = message

    def _clear_stable_target(self) -> None:
        self._stable_target_id = None
        self._latest_observation["target_stable"] = False

    def _accept_held_target_report(self, report: object) -> bool:
        reference = report.get("observation_ref") if isinstance(report, dict) else None
        if (
            not isinstance(reference, str)
            or not reference.strip()
            or reference in self._seen_target_observation_refs
        ):
            return False
        self._seen_target_observation_refs.add(reference)
        self._last_target_observation_ref = reference
        parsed = self._validated_stable_target(report)
        if parsed is None or parsed["target_id"] != self._held_target_id:
            return False
        self._latest_observation["target_report"] = parsed
        self._latest_observation["target_stable"] = True
        self._latest_observation["observation_ref"] = reference
        return True

    def _consume_target_report_reference(self, report: object) -> None:
        reference = report.get("observation_ref") if isinstance(report, dict) else None
        if isinstance(reference, str) and reference.strip():
            self._seen_target_observation_refs.add(reference)
            self._last_target_observation_ref = reference

    def _accept_facelet_observation_ref(self, observation_ref: str | None) -> bool:
        if (
            not isinstance(observation_ref, str)
            or not observation_ref.strip()
            or observation_ref in self._seen_facelet_observation_refs
        ):
            return False
        self._seen_facelet_observation_refs.add(observation_ref)
        return True

    def _accept_target_report(self, report: object) -> bool:
        reference = report.get("observation_ref") if isinstance(report, dict) else None
        if (
            not isinstance(reference, str)
            or not reference.strip()
            or reference in self._seen_target_observation_refs
        ):
            self._clear_stable_target()
            return False
        self._seen_target_observation_refs.add(reference)
        self._last_target_observation_ref = reference
        parsed = self._validated_stable_target(report)
        if parsed is None:
            self._clear_stable_target()
            return False
        self._stable_target_id = parsed["target_id"]
        self._latest_observation["target_report"] = parsed
        self._latest_observation["target_stable"] = True
        self._latest_observation["observation_ref"] = parsed["observation_ref"]
        return True

    def _validated_stable_target(self, report: object) -> dict | None:
        if not isinstance(report, dict) or report.get("tracked") is not True:
            return None
        target_id = report.get("target_id")
        pose = report.get("target_pose_world")
        if not isinstance(target_id, str) or not target_id.strip() or not isinstance(pose, dict):
            return None
        position = pose.get("position")
        orientation = pose.get("orientation_xyzw")
        if (
            not isinstance(position, (list, tuple))
            or len(position) != 3
            or not isinstance(orientation, (list, tuple))
            or len(orientation) != 4
        ):
            return None
        numbers = [*position, *orientation]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in numbers):
            return None
        orientation_norm = math.sqrt(sum(value * value for value in orientation))
        if not 0.95 <= orientation_norm <= 1.05:
            return None
        try:
            confidence = float(report["confidence"])
            linear_speed = float(report["linear_speed_m_s"])
            angular_speed = float(report["angular_speed_rad_s"])
            stable_duration = float(report["stable_duration_s"])
        except (KeyError, TypeError, ValueError):
            return None
        if any(not math.isfinite(value) for value in (confidence, linear_speed, angular_speed, stable_duration)):
            return None
        observation_ref = report.get("observation_ref")
        if not isinstance(observation_ref, str) or not observation_ref.strip():
            return None
        if (
            confidence < self.minimum_target_confidence
            or linear_speed < 0
            or linear_speed > self.maximum_linear_speed_m_s
            or angular_speed < 0
            or angular_speed > self.maximum_angular_speed_rad_s
            or stable_duration < self.minimum_stable_duration_s
        ):
            return None
        return dict(report)

    def _handoff_execution_observation(self, execution: SkillExecutionResult) -> None:
        if execution.target_report is not None:
            self._latest_observation["target_report"] = execution.target_report
            if isinstance(execution.target_report, dict):
                reference = execution.target_report.get("observation_ref")
                if reference is not None:
                    self._latest_observation["observation_ref"] = reference
        elif execution.observation_ref is not None:
            self._latest_observation["observation_ref"] = execution.observation_ref
        if execution.held is not None:
            self._latest_observation["cube_held"] = execution.held
        if execution.held_target_id is not None:
            self._latest_observation["held_target_id"] = execution.held_target_id

    def _reset_observation_and_solution(self) -> None:
        self._facelets = ["?"] * 54
        self._remaining_moves = []
        self._inferred_facelets = None

    def _planner_observation(self) -> dict:
        return {
            **self._latest_observation,
            "facelet_status": self._facelet_status,
            "known_facelets": sum(sticker != "?" for sticker in self._facelets),
            "incomplete_faces": [
                face for index, face in enumerate(FACES) if "?" in self._facelets[index * 9 : index * 9 + 9]
            ],
            "remaining_solver_moves": len(self._remaining_moves),
            "cube_state_ready": self._inferred_facelets is not None,
            "target_stable": self._stable_target_id is not None,
            "stable_target_id": self._stable_target_id,
            "cube_held": self._held,
            "cube_released": self._released,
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
        started: float,
    ) -> RuntimeStep:
        step = RuntimeStep(
            sequence_id=self._sequence_id,
            task_id=self.task_id,
            phase_before=phase_before,
            phase_after=self.phase,
            command=command,
            execution=execution,
            expected_cube_move=expected_move,
            facelet_status=self._facelet_status,
            observation_ref=self._latest_observation.get("observation_ref"),
            elapsed_ms=max(0.0, (perf_counter() - started) * 1000.0),
            error=error,
        )
        self._history.append(step)
        return step
