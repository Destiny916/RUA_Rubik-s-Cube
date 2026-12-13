"""Adapt live G2 tabletop controller evidence to the RUA skill contract."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass

from cube_facelets_vision import FaceletVisionResult
from rua_planner import SkillCommand
from rua_runtime import SkillExecutionResult
from rubik_state import FACES


@dataclass(frozen=True)
class WristFacelets:
    observation: FaceletVisionResult
    observation_ref: str


@dataclass(frozen=True)
class TurnEvidence:
    move: str
    success: bool
    wrist: WristFacelets | None
    reason: str | None = None
    held: bool | None = None


class G2TabletopSkills:
    """Run simulator callbacks only when requested by CubeTaskRuntime.

    The runtime validates stage, target stability, and solver moves. The
    callbacks perform physical operations and provide their observed evidence.
    Inspection and reobservation callbacks must verify the cube is still held
    and obtain fresh RGB-D captures with references assigned at capture time.
    """

    def __init__(
        self,
        scenario_mode: str,
        *,
        track: Callable[[], dict],
        grasp: Callable[[dict], dict],
        inspect: Callable[[], WristFacelets],
        turn: Callable[[str], TurnEvidence],
        stop_and_reobserve: Callable[[], WristFacelets] | None = None,
        place: Callable[[], dict] | None = None,
        inspect_missing_faces: Callable[[], WristFacelets] | None = None,
        supported_moves: Collection[str] = ("U",),
    ):
        self.scenario_mode = scenario_mode
        self.supported_moves = frozenset(supported_moves)
        self._track = track
        self._grasp = grasp
        self._inspect = inspect
        self._inspect_missing_faces = inspect_missing_faces
        self._turn = turn
        self._reobserve = stop_and_reobserve
        self._place = place
        self._target_report: dict | None = None
        self._held_target_id: str | None = None
        self._released = False

    def execute(self, command: SkillCommand) -> SkillExecutionResult:
        skill = command.skill
        if skill == "track_cube_until_stable":
            return self._track_target(command.parameters)
        if skill == "grasp_and_stabilize_cube":
            return self._grasp_target()
        if skill == "inspect_cube_state":
            return self._observe(self._inspect, "cube_state_observed")
        if skill == "inspect_missing_faces" and self._inspect_missing_faces is not None:
            if command.parameters:
                return _failed("missing_face_inspection_does_not_accept_parameters")
            return self._observe(self._inspect_missing_faces, "cube_state_observed")
        if skill == "rotate_face":
            return self._rotate_face(command.parameters)
        if skill == "stop_and_reobserve" and self._reobserve is not None:
            return self._observe(self._reobserve, "reobserved")
        if skill == "place_and_release_cube" and self._place is not None:
            return self._release_cube()
        if skill == "finish_task" and self._released:
            return SkillExecutionResult(True, "task_finished", held=False)
        return _failed(f"tabletop_skill_unavailable:{skill}")

    def _track_target(self, parameters: dict) -> SkillExecutionResult:
        if parameters.get("scenario_mode") != self.scenario_mode:
            return _failed("scenario_mode_mismatch")
        if self._held_target_id is not None:
            return _failed("tracking_requires_an_unheld_cube")
        self._target_report = None
        report = self._track()
        if not isinstance(report, dict):
            return _failed("tracker_report_unavailable")
        if report.get("tracked") is not True:
            return _failed("cube_not_tracked")
        if not _has_reference(report.get("observation_ref")) or not _has_reference(report.get("target_id")):
            return _failed("tracker_report_missing_target_or_reference")
        self._target_report = dict(report)
        self._released = False
        return SkillExecutionResult(True, "target_reported", target_report=dict(report))

    def _grasp_target(self) -> SkillExecutionResult:
        if self._target_report is None or self._held_target_id is not None:
            return _failed("grasp_requires_a_tracked_unheld_cube")
        target = self._target_report
        self._target_report = None
        report = self._grasp(target)
        if not isinstance(report, dict):
            return _failed("handoff_report_unavailable")
        if report.get("handoff_succeeded") is not True or not _left_hold_verified(report):
            return _failed(report.get("reason") or "left_hold_not_verified")
        self._held_target_id = target["target_id"]
        return SkillExecutionResult(
            True, "cube_held_stable", held=True, held_target_id=self._held_target_id,
        )

    def _observe(self, capture: Callable[[], WristFacelets], postcondition: str) -> SkillExecutionResult:
        if self._held_target_id is None:
            return _failed("observation_requires_a_verified_held_cube")
        wrist = capture()
        if not _has_wrist_observation(wrist):
            return _failed("wrist_observation_or_reference_unavailable")
        return SkillExecutionResult(
            True, postcondition, facelet_observation=wrist.observation,
            held=True, held_target_id=self._held_target_id, observation_ref=wrist.observation_ref,
        )

    def _rotate_face(self, parameters: dict) -> SkillExecutionResult:
        if self._held_target_id is None:
            return _failed("face_turn_requires_a_verified_held_cube")
        face = parameters.get("face")
        turns = parameters.get("quarter_turns")
        if not isinstance(face, str) or len(face) != 1 or face not in FACES:
            return _failed("invalid_face_turn")
        if type(turns) is not int or turns not in (-2, -1, 1, 2):
            return _failed("invalid_face_turn")
        suffix = "2" if abs(turns) == 2 else ("'" if turns == -1 else "")
        move = face + suffix
        if move not in self.supported_moves:
            return _failed(f"tabletop_move_unavailable:{move}")
        evidence = self._turn(move)
        if not isinstance(evidence, TurnEvidence):
            return _failed("contact_turn_evidence_unavailable")
        if not evidence.success:
            if evidence.move == move and evidence.held is not None:
                target_id = self._held_target_id
                if evidence.held is False:
                    self._held_target_id = None
                    self._released = False
                return SkillExecutionResult(
                    False, "skill_failed", error=evidence.reason or "contact_turn_failed",
                    held=evidence.held, held_target_id=target_id,
                )
            return _failed(evidence.reason or "contact_turn_failed")
        if evidence.move != move:
            return _failed("contact_turn_did_not_match_command")
        wrist = evidence.wrist
        if not _has_wrist_observation(wrist):
            return _failed("post_turn_wrist_observation_unavailable")
        return SkillExecutionResult(
            True, "move_applied", completed_move=move, facelet_observation=wrist.observation,
            held=True, held_target_id=self._held_target_id, observation_ref=wrist.observation_ref,
        )

    def _release_cube(self) -> SkillExecutionResult:
        if self._held_target_id is None:
            return _failed("placement_requires_a_verified_held_cube")
        report = self._place()
        if not isinstance(report, dict):
            return _failed("placement_report_unavailable")
        if (
            report.get("success") is not True
            or report.get("table_supported") is not True
            or not _positive_count(report.get("open_table_samples"))
        ):
            return _failed(report.get("reason") or "table_supported_release_not_verified")
        target_id = self._held_target_id
        self._held_target_id = None
        self._released = True
        return SkillExecutionResult(True, "cube_released", held=False, held_target_id=target_id)


def _positive_count(value: object) -> bool:
    return type(value) is int and value > 0


def _left_hold_verified(report: dict) -> bool:
    phases = report.get("phases")
    hold = phases.get("left_hold") if isinstance(phases, dict) else None
    if not isinstance(hold, dict):
        return False
    samples = hold.get("samples")
    return (
        _positive_count(samples)
        and hold.get("left_only_samples") == samples
        and hold.get("table_samples") == 0
        and hold.get("collision_pairs") == []
    )


def _has_reference(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_wrist_observation(value: object) -> bool:
    return (
        isinstance(value, WristFacelets)
        and isinstance(value.observation, FaceletVisionResult)
        and _has_reference(value.observation_ref)
    )


def _failed(reason: str) -> SkillExecutionResult:
    return SkillExecutionResult(False, "skill_failed", error=reason)
