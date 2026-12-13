"""Run the RUA one-skill loop against the live G2 MuJoCo tabletop scene."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from uuid import uuid4

import mujoco

from cube_facelets_vision import FaceletVisionResult, RGBDFaceletDecoder
from rua_planner import SkillPlanner
from rua_runtime import CubeTaskRuntime, RuntimePhase
from rubik_state import SOLVED_FACELETS, validate_facelets
from scripts.compare_g2_grasp_contact import GraspTrial, _target_pose
from scripts.g2_tabletop_skills import G2TabletopSkills, TurnEvidence, WristFacelets
from scripts.run_g2_contact_turn import measure_facelets
from scripts.run_g2_layered_tabletop import (
    HeldCubeInspection,
    INSPECTED_TURN_LEFT_HOLD_RAD,
    LowerLayerHandoff,
    MOTION_TURN_CENTER_M,
    TURN_CENTER_M,
    TURN_LEFT_HOLD_RAD,
    VisualTabletopTurn,
    _check_supplied_facelets,
    build_layered_tabletop,
)
from scripts.run_mujoco_scenario import _capture_wrist_views, observe_tabletop


class ScriptedRuntimeClient:
    """Select the runtime's offered next step for explicit integration checks."""

    def complete(self, messages):
        context = json.loads(messages[-1]["content"])
        skill = context["available_skills"][0]
        parameters = {}
        if skill == "track_cube_until_stable":
            parameters = {"scenario_mode": context["scenario_mode"]}
        elif skill == "rotate_face":
            move = context["expected_cube_move"]
            suffix = move[1:]
            parameters = {"face": move[0], "quarter_turns": {"": 1, "'": -1, "2": 2}[suffix]}
        return json.dumps({"skill": skill, "parameters": parameters})


class RuntimeTabletopTurn(VisualTabletopTurn):
    """Keep inspection separate from the model-requested face turn."""

    def _read_unlocked_cube(self, data, command, advance):
        if self.initial_facelets is not None and self.initial_facelets != SOLVED_FACELETS:
            return LowerLayerHandoff._read_unlocked_cube(self, data, command, advance)
        return HeldCubeInspection._read_unlocked_cube(self, data, command, advance)


class LiveG2Callbacks:
    def __init__(self, model, data, manifest, pickup, *, initial_facelets=None):
        self.model, self.data = model, data
        self.manifest, self.pickup = manifest, pickup
        self.controller = None
        self.command = None
        self.advance = None
        self.runtime = None
        self.evidence = {}
        self.motion_facelets = None
        self.initial_facelets = initial_facelets

    def track(self):
        captures = []
        decoder = RGBDFaceletDecoder(sampling_white_value_min=100)

        def capture_facelets(views, timestamp_s, observation_ref):
            observation = decoder.decode_multiview(views)
            captures.append({
                "time_s": timestamp_s,
                "observation_ref": observation_ref,
                "partial_facelets": observation.partial_facelets,
            })

        capture_callback = capture_facelets if self.manifest["mode"] == "motion_then_stop" else None
        scenario = observe_tabletop(
            self.model, self.data, self.manifest, capture_callback=capture_callback,
        )
        if capture_callback is not None:
            consensus = _motion_facelet_consensus(captures)
            self.motion_facelets = consensus["partial_facelets"]
            self.evidence["tracking_facelet_consensus"] = consensus
        self.evidence["tracking"] = scenario
        return scenario["observations"][-1]["target_report"]

    def grasp(self, target_report):
        scenario = self.evidence["tracking"]
        center, rotation, reference = _target_pose(scenario)
        if reference != target_report["observation_ref"]:
            raise ValueError("grasp_target_does_not_match_live_tracking")
        motion = self.manifest["mode"] == "motion_then_stop"
        tabletop = self._capture("tabletop-before-grasp")
        self.controller = RuntimeTabletopTurn(
            self.pickup, motion=motion, place=False,
            tabletop_facelets=tabletop.observation.partial_facelets,
            motion_facelets=self.motion_facelets,
        )
        self.controller.initial_facelets = self.initial_facelets
        plan = self.pickup.plan(
            center, rotation, dynamic_arm=True, dynamic_tilt_rad=0.30 if motion else 0.25,
        )

        def retain_controller(data, command, advance):
            if data is not self.data:
                raise ValueError("handoff_replaced_live_physics_state")
            self.command = command.copy()
            self.advance = advance
            return {"runtime_continuation_ready": True}

        def handoff(data, command):
            return self.controller.run(data, command, on_left_hold=retain_controller)

        report = self.pickup.run(plan, servo=True, dynamic_arm=True, data=self.data, on_hold=handoff)
        self.evidence["grasp"] = report
        self.evidence["tabletop_observation"] = asdict(tabletop)
        return report

    def move(self, label, duration, goal, **kwargs):
        if self.advance is None or self.command is None:
            raise ValueError("live_controller_is_not_held")
        try:
            report = self.advance(label, duration, goal, **kwargs)
        except ValueError as error:
            self.evidence.setdefault("controller_phase_failures", []).append({
                "phase": label, "reason": str(error),
            })
            raise
        self.evidence.setdefault("controller_phases", []).append({"phase": label, **report})
        self.command[:] = goal
        return report

    def inspect(self):
        report = self.controller._unlock_layer(self.data, self.command, self.move)
        self.evidence["inspection"] = report
        view = report["unlocked_wrist_observation"]
        partial = view["inspection"]["partial_facelets"]
        observation = FaceletVisionResult(
            "partial_faces", partial, (), view["center_world_m"], view["rotation_world"], None,
        )
        return WristFacelets(observation, self._reference("held-inspection"))

    def turn(self, move):
        if move != "U" or self.runtime is None or self.runtime.inferred_facelets is None:
            return TurnEvidence(move, False, None, "live_turn_capability_unavailable")
        before = self.runtime.inferred_facelets
        if self.initial_facelets is not None:
            preparation = self.controller._unlock_layer(self.data, self.command, self.move)
            self.evidence["supplied_turn_preparation"] = preparation
            carry_pose = preparation["unlocked_wrist_observation"]
            _check_supplied_facelets(before, carry_pose["partial_facelets"])
            state_source = "supplied"
            if self.controller.motion:
                left_angles = self.controller._plan_turn_support(self.data, carry_pose)
                center_hint = MOTION_TURN_CENTER_M
            else:
                left_angles = TURN_LEFT_HOLD_RAD
                center_hint = TURN_CENTER_M
        else:
            observation = self._capture("pre-turn-alignment").observation
            carry_pose = self.controller._carry_observation(observation)
            left_angles = INSPECTED_TURN_LEFT_HOLD_RAD
            center_hint = None
            state_source = "wrist_rgbd"
        target = self.command.copy()
        target[self.controller.left_qpos] = left_angles
        self.controller._check_carry_path(self.data, self.command, target, carry_pose)
        self.move("align_for_turn", 2.0, target, require_left=True)
        self.move("aligned_hold", 0.6, target, require_left=True)
        report = self.controller._execute_quarter_turn(
            self.data, self.command, self.move, before, center_hint=center_hint, state_source=state_source,
        )
        self.evidence["turn"] = report
        if not report["success"]:
            return TurnEvidence(move, False, None, report.get("reason") or "physical_U_turn_not_verified")
        wrist = self._capture("post-turn")
        self.evidence["post_turn_observation"] = asdict(wrist)
        return TurnEvidence(move, True, wrist)

    def reobserve(self):
        self.move("runtime_reobserve_hold", 0.25, self.command, require_left=True)
        return self._capture("reobserve")

    def place(self):
        if self.runtime is None or self.runtime.inferred_facelets != SOLVED_FACELETS:
            raise ValueError("release_requires_verified_solved_cube")
        if self.runtime.facelet_status == "supplied_state_accepted":
            self.inspect()
            held_view = self.evidence["inspection"]["unlocked_wrist_observation"]["inspection"]
            if held_view["resolved_facelets"] != SOLVED_FACELETS:
                raise ValueError("release_requires_verified_solved_cube")
        report = self.controller._place_cube(self.data, self.command, self.move, None)
        self.evidence["placement"] = report
        return report

    def _capture(self, label):
        reference = self._reference(label)
        mujoco.mj_forward(self.model, self.data)
        with mujoco.Renderer(self.model, width=640, height=480) as renderer:
            views, _ = _capture_wrist_views(self.model, self.data, renderer, None, self.data.time)
        observation = RGBDFaceletDecoder(max_face_plane_error_m=0.0025).decode_multiview(views)
        return WristFacelets(observation, reference)

    def _reference(self, label):
        return f"g2-{label}-{self.data.time:.6f}-{uuid4().hex}"


def _motion_facelet_consensus(captures):
    """Keep only repeated colors from frames compatible with the stopped view."""
    unresolved = "?" * 54
    report = {
        "partial_facelets": unresolved,
        "known_facelets": 0,
        "consistent_observation_refs": [],
        "capture_count": len(captures),
    }
    if not captures:
        return report

    stopped = captures[-1].get("partial_facelets")
    if (
        not isinstance(stopped, str) or len(stopped) != 54
        or any(color not in "URFDLB?" for color in stopped)
    ):
        return report
    consistent = [
        capture for capture in captures
        if isinstance(capture.get("partial_facelets"), str)
        and len(capture["partial_facelets"]) == 54
        and all(color in "URFDLB?" for color in capture["partial_facelets"])
        and all(
            previous == "?" or current == "?" or previous == current
            for previous, current in zip(capture["partial_facelets"], stopped, strict=True)
        )
    ]

    facelets = []
    for index in range(54):
        colors = Counter(
            capture["partial_facelets"][index]
            for capture in consistent
            if capture["partial_facelets"][index] != "?"
        )
        facelet = "?"
        if len(colors) == 1:
            color, count = next(iter(colors.items()))
            if count >= 2:
                facelet = color
        facelets.append(facelet)
    report.update(
        partial_facelets="".join(facelets),
        known_facelets=sum(color != "?" for color in facelets),
        consistent_observation_refs=[capture["observation_ref"] for capture in consistent],
    )
    return report


def run_runtime(
    scene: Path, *, planner=None, max_steps=20, scripted_planner=False, initial_facelets: str | None = None,
):
    """Keep one MjData and controller alive across sequential runtime steps.

    Current contact motion is calibrated for a single U. Other turns and
    model-requested whole-cube reorientation stop with an incomplete report.
    A completed report still requires the runtime's solved, released condition.
    """
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    if planner is not None and scripted_planner:
        raise ValueError("provide either a planner or scripted_planner")
    if initial_facelets is not None and not validate_facelets(initial_facelets):
        raise ValueError("initial facelets must encode a legal fixed-center URFDLB state")
    planner_source = "provided"
    if planner is None:
        planner_source = "scripted_integration_check" if scripted_planner else "configured_planner"
        planner = SkillPlanner(ScriptedRuntimeClient()) if scripted_planner else SkillPlanner.from_environment()
    manifest = json.loads(scene.with_suffix(".json").read_text(encoding="utf-8"))
    if not validate_facelets(manifest["facelets_urfdlb"]):
        raise ValueError("the scene manifest must describe a legal cube")
    if initial_facelets is not None and initial_facelets != manifest["facelets_urfdlb"]:
        raise ValueError("initial facelets do not match the scene manifest")
    model = build_layered_tabletop(scene)
    pickup = GraspTrial(model)
    data = mujoco.MjData(model)
    data.qpos[:] = pickup.home.qpos
    data.eq_active[pickup.loops] = False
    mujoco.mj_forward(model, data)
    if measure_facelets(model, data) != manifest["facelets_urfdlb"]:
        raise ValueError("cube sticker geometry does not match the manifest")

    callbacks = LiveG2Callbacks(model, data, manifest, pickup, initial_facelets=initial_facelets)
    skills = G2TabletopSkills(
        manifest["mode"], track=callbacks.track, grasp=callbacks.grasp, inspect=callbacks.inspect,
        turn=callbacks.turn, stop_and_reobserve=callbacks.reobserve, place=callbacks.place,
    )
    runtime = CubeTaskRuntime(
        planner=planner, executor=skills, task_id=f"g2-tabletop-{manifest['seed']}-{uuid4().hex[:8]}",
        objective="solve_cube", scenario_mode=manifest["mode"], initial_facelets=initial_facelets,
    )
    callbacks.runtime = runtime
    reason = "runtime_step_limit"
    status = "incomplete"
    for _ in range(max_steps):
        if runtime.phase is RuntimePhase.COMPLETE:
            reason, status = None, "complete"
            break
        if runtime.phase is RuntimePhase.REORIENT:
            reason = "whole_cube_reorientation_requires_controller_binding"
            break
        if runtime.phase is RuntimePhase.ROTATE and (
            runtime.remaining_moves[0] != "U" or "turn" in callbacks.evidence
        ):
            reason = f"next_contact_turn_requires_controller_binding:{runtime.remaining_moves[0]}"
            break
        step = runtime.step()
        if step.error:
            reason, status = step.error, "failed"
            break
    if runtime.phase is RuntimePhase.COMPLETE:
        reason, status = None, "complete"
    return {
        "success": status == "complete", "status": status, "reason": reason,
        "planner_source": planner_source,
        "mode": manifest["mode"], "seed": manifest["seed"],
        "phase": runtime.phase.value, "held": runtime.is_held,
        "facelet_status": runtime.facelet_status, "inferred_facelets": runtime.inferred_facelets,
        "remaining_moves": runtime.remaining_moves, "steps": [asdict(step) for step in runtime.history],
        "final_time_s": float(data.time), "evidence": callbacks.evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--scripted-planner", action="store_true", help="Use the explicit integration-check client.")
    parser.add_argument(
        "--initial-facelets",
        help="Supply a legal URFDLB state matching the scene and checked against fresh wrist RGB-D.",
    )
    args = parser.parse_args()
    try:
        report = run_runtime(
            args.scene, max_steps=args.max_steps, scripted_planner=args.scripted_planner,
            initial_facelets=args.initial_facelets,
        )
    except (EnvironmentError, ValueError, RuntimeError, OSError) as error:
        report = {
            "success": False,
            "status": "failed",
            "reason": str(error),
            "scene": str(args.scene),
            "steps": [],
        }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["status"], report.get("phase", "INITIALIZATION"), report.get("reason") or "")
    if report["status"] != "complete":
        raise SystemExit(2 if report["status"] == "incomplete" else 1)


if __name__ == "__main__":
    main()
