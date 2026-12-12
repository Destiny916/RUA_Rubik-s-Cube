"""Track, pick up, and hand off the same layered cube in one MuJoCo run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

from rubik_state import validate_facelets
from scripts.compare_g2_grasp_contact import GraspTrial, _target_pose, configure_gripper_dynamics
from scripts.run_g2_contact_turn import HINGE_NAME, _fixture_tree, measure_facelets
from scripts.run_g2_handoff import HandoffTrial, LEFT_APPROACHES
from scripts.run_mujoco_scenario import observe_tabletop


LAYER_LOCK = "hold_layer_for_grasp"
TABLETOP_APPROACHES = {
    "lower_front": (LEFT_APPROACHES["lower"][0], 0.0, 0.164),
    "lower_shallow": (LEFT_APPROACHES["lower"][0], 0.2, 0.164),
    "higher_wide": (LEFT_APPROACHES["higher"][0], 0.42, 0.174),
    **LEFT_APPROACHES,
}


def build_layered_tabletop(scene_path: Path) -> mujoco.MjModel:
    scene = _fixture_tree(scene_path, keep_free_joint=True)
    # The detent keeps the layer aligned during transport. A turn controller
    # can release this constraint while the cube is supported by the hands.
    equality = scene.getroot().find("equality")
    ET.SubElement(
        equality, "joint", name=LAYER_LOCK, joint1=HINGE_NAME,
        polycoef="0 0 0 0 0", solref="0.003 1",
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))
    configure_gripper_dynamics(model)
    return model


def run_trial(scene: Path, *, preferred_observation: str | None = None) -> dict:
    manifest = json.loads(scene.with_suffix(".json").read_text(encoding="utf-8"))
    if not validate_facelets(manifest["facelets_urfdlb"]):
        raise ValueError("the scene manifest must describe a legal cube")
    model = build_layered_tabletop(scene)
    pickup = GraspTrial(model)
    data = mujoco.MjData(model)
    data.qpos[:] = pickup.home.qpos
    data.eq_active[pickup.loops] = False
    mujoco.mj_forward(model, data)
    if measure_facelets(model, data) != manifest["facelets_urfdlb"]:
        raise ValueError("cube sticker geometry does not match the manifest")

    scenario = observe_tabletop(model, data, manifest)
    stopped_time = float(data.time)
    report = {
        "mode": manifest["mode"], "seed": manifest["seed"],
        "settled_time_s": stopped_time, "tracking": scenario["observations"],
    }
    try:
        center, rotation, reference = _target_pose(scenario)
        motion = manifest["mode"] == "motion_then_stop"
        plan = pickup.plan(center, rotation, dynamic_arm=True, dynamic_tilt_rad=0.30 if motion else 0.25)
    except ValueError as error:
        report.update(success=False, reason=str(error))
        return report

    if preferred_observation is None:
        preferred_observation = "higher_wide" if motion else "nominal"
    handoff = HandoffTrial(pickup, preferred_observation, approaches=TABLETOP_APPROACHES)
    handoff_report = pickup.run(plan, servo=True, dynamic_arm=True, data=data, on_hold=handoff.run)
    try:
        final_facelets = measure_facelets(model, data)
    except ValueError:
        final_facelets = None
    facelets_unchanged = final_facelets == manifest["facelets_urfdlb"]
    report.update(
        success=handoff_report["handoff_succeeded"] and facelets_unchanged,
        handoff=handoff_report, grasp_observation_ref=reference,
        final_time_s=float(data.time), final_geometry_facelets=final_facelets,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--preferred-observation", choices=TABLETOP_APPROACHES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_trial(args.scene, preferred_observation=args.preferred_observation)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["mode"], report["success"], report.get("reason") or report.get("handoff", {}).get("reason", ""))
    if not report["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
