"""Run the RUA one-skill loop against the live G2 MuJoCo tabletop scene."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from copy import copy
from dataclasses import asdict
import json
from pathlib import Path
from uuid import uuid4

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cube_facelets_vision import FaceletVisionResult, RGBDFaceletDecoder
from cube_kinematics import KinematicCube
from cube_pose import FACE_NORMALS
from rua_planner import SkillPlanner
from rua_runtime import CubeTaskRuntime, RuntimePhase
from rubik_state import FACES, SOLVED_FACELETS, validate_facelets
from scripts.compare_g2_grasp_contact import GraspTrial, _target_pose
from scripts.g2_d_face_turn import run_d2
from scripts.g2_d_regrasp import prepare_d_turn
from scripts.g2_r_face_turn import R2Turn
from scripts.g2_tabletop_skills import G2TabletopSkills, TurnEvidence, WristFacelets
from scripts.run_g2_contact_turn import HINGE_NAME, measure_facelets
from scripts.run_g2_handoff import MIN_CONTACT_N
from scripts.run_g2_layered_tabletop import (
    HeldCubeInspection,
    INSPECTED_TURN_LEFT_HOLD_RAD,
    LEFT_GRASP_SEED_RAD,
    LowerLayerHandoff,
    LOWER_LAYER_SEED_RAD,
    LOWER_LAYER_VIEW_RAD,
    MOTION_TURN_CENTER_M,
    TURN_CENTER_M,
    TURN_LEFT_HOLD_RAD,
    TURN_PREGRASP_SEED_RAD,
    TURN_RIGHT_SEED_RAD,
    VisualTabletopTurn,
    _check_supplied_facelets,
    _solve_wrist,
    build_layered_tabletop,
)
from scripts.run_mujoco_scenario import _capture_wrist_views, observe_tabletop
from scripts.switchable_cube_layer import SwitchableCubeLayer


_D_WORKCELL_RIGHT_VIEW_RAD = np.array([
    0.9070335222962086, -0.9132430633923436, -1.1163851379841643,
    -1.864084413298722, 0.0988246802817336, -0.04807067983467902, -0.1494439541933507,
])
DEFAULT_MAX_STEPS = 40
_ADDITIONAL_INSPECTION_ROLLS = (-50.0, -30.0, 30.0, 50.0)
_OBLIQUE_INSPECTION_ANGLES = (-120.0, 32.0)


def _require_left_support(label, evidence, *, max_slip_m):
    samples = evidence.get("samples")
    if (
        not isinstance(samples, int) or samples <= 0
        or evidence.get("left_bilateral_samples") != samples
        or evidence.get("table_samples")
        or evidence.get("collision_pairs")
        or evidence.get("max_cube_displacement_in_left_wrist_m", float("inf")) > max_slip_m
    ):
        raise ValueError(f"{label}_left_support_or_clearance_unverified")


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
        return HeldCubeInspection._read_unlocked_cube(
            self, data, command, advance, defer_extra_view=self.initial_facelets is None,
        )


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
        self.cube_layers = SwitchableCubeLayer(model, data) if model is not None and data is not None else None
        self.turn_handlers = {"U": self._turn_u}
        if manifest.get("mode") == "stationary_random":
            self.turn_handlers["D2"] = self._turn_d2
            if sys.platform != "win32" and initial_facelets is None:
                self.turn_handlers["R2"] = self._turn_r2
        self.turns = {}
        self.inspection_rolls = None

    @property
    def supported_moves(self):
        return tuple(self.turn_handlers)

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
            # The controller retains the target as its next interpolation origin.
            report = self.advance(label, duration, goal.copy(), **kwargs)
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

    def inspect_missing_faces(self):
        controller = self.controller
        initial = self.evidence["inspection"]["unlocked_wrist_observation"]
        attempts = self.evidence.setdefault("missing_face_inspections", [])
        previous = attempts[-1]["restored_pose"] if attempts else initial["restored_pose"]
        observed = self.runtime.accumulated_facelets
        counts = {face: observed[index * 9 : index * 9 + 9].count("?") for index, face in enumerate(FACES)}
        target_face = max(counts, key=counts.get)
        hinge = self.data.joint(HINGE_NAME)
        angle = float(hinge.qpos[0])

        def move(label, duration, goal):
            return self.move(label, duration, goal, require_left=True)

        if not attempts and controller.motion:
            result, displacement, rotation_error = controller._inspect_motion_additional_view(
                self.data, self.command, move, initial, "?" * 54,
            )
            partial, restored = result["partial_facelets"], result["restored_pose"]
            report = result["report"]
        else:
            if not attempts:
                roll, shift, phase = -75.0, (0.0, 0.03, 0.03), "inspection_bottom"
            else:
                roll = self._next_inspection_roll(target_face, previous)
                shift, phase = (0.0, 0.0, 0.06), f"inspection_missing_{len(attempts) + 1}"
            partial, restored, displacement, rotation_error = controller._inspect_view(
                self.data, self.command, move, previous, initial, roll, shift,
                phase=phase, travel=3.0, right_camera_angles=_OBLIQUE_INSPECTION_ANGLES,
            )
            report = {"roll_degrees": roll}
        if abs(float(hinge.qpos[0]) - angle) >= 0.02 or abs(float(hinge.qvel[0])) >= 0.04:
            raise ValueError("missing_face_inspection_layer_drift")
        reference = self._reference("missing-face-inspection")
        attempts.append({
            **report, "target_face": target_face, "partial_facelets": partial, "observation_ref": reference,
            "known_facelets": 54 - controller._merge_view(observed, partial).count("?"),
            "restored_pose": restored, "restored_center_error_m": displacement,
            "restored_rotation_error_rad": rotation_error,
        })
        observation = FaceletVisionResult(
            "partial_faces", partial, (), restored["center_world_m"], restored["rotation_world"], None,
        )
        return WristFacelets(observation, reference)

    def _next_inspection_roll(self, face, pose):
        if self.inspection_rolls is None:
            normal = np.asarray(pose["rotation_world"]) @ FACE_NORMALS[face]
            yaw, elevation = np.deg2rad(_OBLIQUE_INSPECTION_ANGLES)
            camera_direction = np.array((
                np.cos(yaw) * np.cos(elevation), np.sin(yaw) * np.cos(elevation), np.sin(elevation),
            ))
            self.inspection_rolls = sorted(
                _ADDITIONAL_INSPECTION_ROLLS,
                key=lambda roll: Rotation.from_euler("x", roll, degrees=True).apply(normal) @ camera_direction,
            )
        if not self.inspection_rolls:
            raise ValueError("missing_face_inspection_views_exhausted")
        return self.inspection_rolls.pop()

    def turn(self, move):
        handler = self.turn_handlers.get(move)
        if handler is None or self.runtime is None or self.runtime.inferred_facelets is None:
            return TurnEvidence(move, False, None, "live_turn_capability_unavailable")
        return handler(self.runtime.inferred_facelets)

    def _turn_u(self, before):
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
            return TurnEvidence("U", False, None, report.get("reason") or "physical_U_turn_not_verified")
        wrist = self._capture("post-turn")
        self.evidence["post_turn_observation"] = asdict(wrist)
        result = TurnEvidence("U", True, wrist)
        self.turns["U"] = result
        return result

    def _turn_d2(self, before):
        controller = self.controller
        if controller is None or self.cube_layers is None or self.cube_layers.active_face != "U":
            return TurnEvidence("D2", False, None, "D2_requires_the_verified_U_turn_and_held_cube")
        if self.cube_layers.facelets() != before:
            return TurnEvidence("D2", False, None, "D2_geometry_disagrees_with_the_verified_runtime_state")

        controller.cube_layers = self.cube_layers
        setup = {"success": False, "phases": {}}
        self.evidence["D2_setup"] = setup
        setup["stage"] = "place_d_face_up"
        try:
            setup["placement"] = controller._place_cube(
                self.data, self.command, self.move, None, d_face_up=True,
            )
            setup["stage"] = "select_d_layer"
            self.cube_layers.select("D", verified_facelets=before)
            setup["active_face"] = self.cube_layers.active_face
            setup["stage"] = "d_layer_regrasp"
            setup["regrasp"] = prepare_d_turn(
                controller, self.data, self.command, self.move, setup["placement"], before,
                right_seeds=(TURN_RIGHT_SEED_RAD, TURN_PREGRASP_SEED_RAD),
                left_view_seed=LOWER_LAYER_VIEW_RAD,
                left_grasp_seeds=(LOWER_LAYER_SEED_RAD, LEFT_GRASP_SEED_RAD, INSPECTED_TURN_LEFT_HOLD_RAD),
            )
            setup["stage"] = "align_d_workcell"
            setup["workcell_alignment"] = self._align_d_workcell(before, setup["regrasp"]["final_visual"])
            setup["stage"] = "execute_d2"
            setup["d2"] = run_d2(
                controller, self.data, self.command, self.move, self.cube_layers, before,
                center_hint=setup["workcell_alignment"]["center_world_m"], first_yaw_degrees=0.0,
                verify_after_release=True,
            )
            if not setup["d2"]["success"]:
                setup["failed_stage"] = setup["d2"].get("stage")
                return self._failed_d2(setup, setup["d2"]["reason"] or "D2_contact_turn_failed")

            vision = setup["d2"].get("post_turn_vision", {})
            partial = vision.get("partial_facelets")
            expected = KinematicCube.from_facelets(before).apply_move("D2").facelets
            if not vision.get("verified") or setup["d2"].get("expected_facelets") != expected:
                setup["failed_stage"] = setup["stage"]
                return self._failed_d2(setup, "D2_post_turn_verification_failed")
            wrist = WristFacelets(
                FaceletVisionResult(
                    vision.get("status", "invalid"), partial, (),
                    vision.get("center_world_m"), vision.get("rotation_world"), vision.get("reason"),
                ),
                self._reference("post-D2"),
            )
            setup["success"] = True
            setup["stage"] = "complete"
            self.evidence["D2"] = setup
            result = TurnEvidence("D2", True, wrist)
            self.turns["D2"] = result
            return result
        except (ValueError, RuntimeError) as error:
            setup["failed_stage"] = setup["stage"]
            return self._failed_d2(setup, str(error))

    def _turn_r2(self, before):
        d2 = self.evidence.get("D2")
        if not d2 or not d2["success"]:
            return TurnEvidence("R2", False, None, "R2_requires_the_verified_D2_hold")
        hint = d2["d2"]["post_turn_vision"]["center_world_m"]
        turn = R2Turn(self.controller, self.data, self.command, self.move, self.cube_layers)
        self.evidence["R2"] = turn.report
        try:
            observation = turn.execute(before, hint)
        except (ValueError, RuntimeError) as error:
            return self._failed_turn("R2", turn.report, str(error))
        wrist = WristFacelets(observation, self._reference("post-R2"))
        result = TurnEvidence("R2", True, wrist)
        self.turns["R2"] = result
        return result

    def _failed_d2(self, setup, reason):
        return self._failed_turn("D2", setup, reason)

    def _failed_turn(self, move, setup, reason):
        # A failed placement or regrasp can leave the cube on the table.
        mujoco.mj_forward(self.model, self.data)
        loads, on_table = self.controller._contacts(self.data, set())
        held = bool(not on_table and (np.all(loads[:2] > MIN_CONTACT_N) or np.all(loads[2:] > MIN_CONTACT_N)))
        if held:
            hold_state = "held"
        elif on_table and np.all(loads <= MIN_CONTACT_N):
            hold_state = "on_table"
        else:
            hold_state = "unverified"
        setup.update(reason=reason, hold_state=hold_state)
        return TurnEvidence(move, False, None, reason, held=held)

    def _align_d_workcell(self, before, visual_pose):
        controller = self.controller
        if self.cube_layers.active_face != "D" or self.cube_layers.facelets() != before:
            raise ValueError("D workcell alignment requires the verified D layer")
        center = np.asarray(visual_pose["center_world_m"], dtype=float)
        rotation = self.cube_layers.body_rotation(np.asarray(visual_pose["rotation_world"], dtype=float))
        if center.shape != (3,) or rotation.shape != (3, 3):
            raise ValueError("D workcell alignment requires a fresh visual cube pose")

        mujoco.mj_forward(self.model, self.data)
        wrist_position = self.data.xpos[controller.left_base].copy()
        wrist_rotation = self.data.xmat[controller.left_base].reshape(3, 3).copy()
        seeds = (
            self.command[controller.left_qpos].copy(), LOWER_LAYER_SEED_RAD,
            INSPECTED_TURN_LEFT_HOLD_RAD, self.pickup.home.qpos[controller.left_qpos],
        )
        candidates = (
            (0.70, -0.04, 0.86, 0.0, 0.0),
            (0.72, -0.10, 0.86, -10.0, -5.0),
            (0.70, -0.08, 0.84, 0.0, 0.0),
            (0.72, -0.08, 0.86, -5.0, 0.0),
            (0.68, -0.06, 0.84, 0.0, 5.0),
        )
        if sys.platform != "win32":
            candidates = ((0.70, -0.04, 0.875, 0.0, 0.0), *candidates)
        candidate_failures = []
        selected = None
        for x, y, z, yaw, tilt in candidates:
            center_target = np.array((x, y, z))
            rotation_target = Rotation.from_euler(
                "xyz", (-15.0, 15.0 + tilt, -120.0 + yaw), degrees=True,
            ).as_matrix()
            delta = rotation_target @ rotation.T
            target_position = center_target + delta @ (wrist_position - center)
            target_rotation = delta @ wrist_rotation
            for seed in seeds:
                try:
                    angles = _solve_wrist(
                        self.model, copy(self.data), controller.left_arm, controller.left_base,
                        target_position, target_rotation, seed,
                    )
                    target = self.command.copy()
                    target[controller.left_qpos] = angles
                    controller._check_carry_path(
                        self.data, self.command, target,
                        {"center_world_m": center, "rotation_world": rotation},
                    )
                except ValueError as error:
                    candidate_failures.append({"target": (x, y, z, yaw, tilt), "reason": str(error)})
                    continue
                selected = center_target, rotation_target, target
                break
            if selected is not None:
                break
        if selected is None:
            raise ValueError(f"D workcell alignment path unavailable: {candidate_failures[-1]}")
        center_target, rotation_target, target = selected

        for geom, index in controller.tip_index.items():
            if index < 2:
                self.model.geom_friction[geom, 0] = 2.0
                self.model.geom_friction[geom, 1] = 0.12
        phases = {}
        for label, duration, goal in (
            ("d_workcell_align", 3.5, target),
            ("d_workcell_hold", 0.6, target),
        ):
            evidence = self.move(label, duration, goal, require_left=True)
            _require_left_support(label, evidence, max_slip_m=0.005)
            phases[label] = evidence

        try:
            controller._check_right_observation_path(
                self.data, self.command, _D_WORKCELL_RIGHT_VIEW_RAD,
            )
            right_view = _D_WORKCELL_RIGHT_VIEW_RAD
        except ValueError:
            right_view = controller._plan_right_observation(
                self.data, self.command, center_target, (-120.0, 60.0), 0.25,
            )
        camera_target = self.command.copy()
        camera_target[self.pickup.arm_qpos] = right_view
        camera_phase = self.move("d_workcell_camera", 1.8, camera_target, require_left=True)
        _require_left_support("d_workcell_camera", camera_phase, max_slip_m=0.005)
        phases["d_workcell_camera"] = camera_phase

        wrist = self._capture("d-workcell-alignment", center_hint=center_target)
        if wrist.observation.partial_facelets is None:
            raise ValueError(wrist.observation.reason or "D workcell RGB-D facelets unavailable")
        if any(
            observed not in ("?", actual)
            for observed, actual in zip(wrist.observation.partial_facelets, before, strict=True)
        ):
            raise ValueError("D workcell RGB-D disagrees with the verified runtime state")
        if wrist.observation.cube_center_world is None or wrist.observation.cube_rotation_world is None:
            raise ValueError(wrist.observation.reason or "D workcell RGB-D pose unavailable")

        observed_center = np.asarray(wrist.observation.cube_center_world)
        observed_rotation = self.cube_layers.body_rotation(np.asarray(wrist.observation.cube_rotation_world))
        position_error = float(np.linalg.norm(observed_center - center_target))
        rotation_error = float(Rotation.from_matrix(observed_rotation @ rotation_target.T).magnitude())
        if position_error > 0.012 or rotation_error > np.deg2rad(7.0):
            raise ValueError("D workcell RGB-D pose is outside the calibrated tolerance")
        return {
            "center_world_m": observed_center.tolist(),
            "target_center_world_m": center_target.tolist(),
            "target_rotation_world": rotation_target.tolist(),
            "position_error_m": position_error,
            "rotation_error_rad": rotation_error,
            "observation_ref": wrist.observation_ref,
            "phases": phases,
        }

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

    def _capture(self, label, *, center_hint=None):
        reference = self._reference(label)
        mujoco.mj_forward(self.model, self.data)
        with mujoco.Renderer(self.model, width=640, height=480) as renderer:
            views, _ = _capture_wrist_views(self.model, self.data, renderer, None, self.data.time)
        observation = RGBDFaceletDecoder(max_face_plane_error_m=0.0025).decode_multiview(
            views, cube_center_hint_world=center_hint,
        )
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
    scene: Path, *, planner=None, max_steps=DEFAULT_MAX_STEPS, scripted_planner=False, initial_facelets: str | None = None,
):
    """Keep one MjData and controller alive across sequential runtime steps.

    The live controller binds the contact turns calibrated for the scene.
    Unbound solver moves stop with an incomplete report.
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
        inspect_missing_faces=callbacks.inspect_missing_faces,
        supported_moves=callbacks.supported_moves,
    )
    runtime = CubeTaskRuntime(
        planner=planner, executor=skills, task_id=f"g2-tabletop-{manifest['seed']}-{uuid4().hex[:8]}",
        objective="solve_cube", scenario_mode=manifest["mode"], initial_facelets=initial_facelets,
        inspect_missing_faces=True,
    )
    callbacks.runtime = runtime
    reason = "runtime_step_limit"
    status = "incomplete"
    for _ in range(max_steps):
        if runtime.phase is RuntimePhase.COMPLETE:
            reason, status = None, "complete"
            break
        if runtime.phase is RuntimePhase.ROTATE:
            next_move = runtime.remaining_moves[0]
            if next_move not in callbacks.supported_moves or next_move in callbacks.turns:
                reason = f"next_contact_turn_requires_controller_binding:{next_move}"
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
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Maximum skill calls (default: %(default)s).")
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
