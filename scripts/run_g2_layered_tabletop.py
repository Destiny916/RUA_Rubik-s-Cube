"""Track, pick up, and hand off the same layered cube in one MuJoCo run."""

from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from rubik_state import validate_facelets
from scripts.compare_g2_grasp_contact import GraspTrial, _target_pose, configure_gripper_dynamics
from scripts.run_g2_contact_turn import HINGE_NAME, _fixture_tree, measure_facelets
from scripts.run_g2_handoff import HandoffTrial, LEFT_APPROACHES, _solve_wrist
from scripts.run_mujoco_scenario import observe_tabletop


LAYER_LOCK = "hold_layer_for_grasp"
TABLETOP_APPROACHES = {
    "lower_front": (LEFT_APPROACHES["lower"][0], 0.0, 0.164),
    "lower_shallow": (LEFT_APPROACHES["lower"][0], 0.2, 0.164),
    "higher_wide": (LEFT_APPROACHES["higher"][0], 0.42, 0.174),
    **LEFT_APPROACHES,
}



# This pose exposes the side and top stickers during the seed-41 transfer.
LOWER_LAYER_VIEW_RAD = np.array([
    0.565198990449132, -1.7142520149547718, -0.5035235388115201, -1.1612744982663656,
    1.2975803670335215, 0.9839917146413758, -0.31722024829105067,
])
LOWER_LAYER_SEED_RAD = np.array([
    0.35181184515873143, -1.7244159466286748, -0.2730660919095113, -0.9179824887760419,
    0.684847993096514, 1.008496939830567, 0.05640952855096069,
])


class LowerLayerHandoff(HandoffTrial):
    """Transfer the cube by its body and verify support with the layer unlocked."""

    def __init__(self, pickup):
        super().__init__(pickup, "nominal", approaches={
            "nominal": LEFT_APPROACHES["nominal"],
            "lower_layer": (None, np.deg2rad(-30.0), 0.142),
        })
        self.layer = self.model.geom("layer_contact").id
        torso = {
            self.model.geom(name).id for name in (
                "body_link2_collision", "body_link3_collision", "body_link5_collision", "head_link3_collision"
            )
        }
        shoulder = self.model.geom("arm_l_link1_collision").id
        mount = self.model.geom("body_link5_collision").id
        self.torso_pairs = tuple(
            (arm, body) for arm in self.left_geoms for body in torso if (arm, body) != (shoulder, mount)
        )

    def _plan_left_observation(self, proxy, offset):
        if offset is not None:
            return super()._plan_left_observation(proxy, offset)
        if not self._left_path_clear(proxy, proxy.qpos[self.left_qpos], LOWER_LAYER_VIEW_RAD):
            raise ValueError("lower_layer_observation_path_blocked")
        return LOWER_LAYER_VIEW_RAD

    def _plan_left_grasp(self, data, vision, heading, standoff):
        if vision.cube_center_world is None or vision.cube_rotation_world is None:
            raise ValueError("lower_layer_pose_unavailable")
        if heading == 0.0:
            raise ValueError("lower_layer_view_required")
        center = np.asarray(vision.cube_center_world)
        rotation = np.asarray(vision.cube_rotation_world)
        closing = rotation[:, 0]
        forward = np.array([np.cos(heading), np.sin(heading), -0.25])
        approach = forward - closing * np.dot(closing, forward)
        approach /= np.linalg.norm(approach)
        orientation = np.column_stack((np.cross(closing, approach), closing, approach))
        position = center - 0.025 * rotation[:, 2] - standoff * approach
        proxy = copy(data)
        cube_qpos = self.pickup.cube_qpos
        proxy.qpos[cube_qpos : cube_qpos + 7] = [
            *center, *np.roll(Rotation.from_matrix(rotation).as_quat(), 1),
        ]
        grasp = _solve_wrist(
            self.model, proxy, self.left_arm, self.left_base, position, orientation, LOWER_LAYER_SEED_RAD
        )
        if not self._left_path_clear(proxy, data.qpos[self.left_qpos], grasp):
            raise ValueError("lower_layer_grasp_path_blocked")
        return grasp

    def _contacts(self, data, collisions):
        force, table = super()._contacts(data, collisions)
        for index in range(data.ncon):
            pair = set(map(int, data.contact[index].geom))
            if self.layer in pair and pair & self.left_geoms:
                collisions.add("left_arm_touches_rotating_layer")
        for arm, body in self.torso_pairs:
            if mujoco.mj_geomDistance(self.model, data, arm, body, 0.01, None) < -0.0001:
                collisions.add("/".join((self.model.geom(arm).name, self.model.geom(body).name)))
        return force, table

    def run(self, data, command):
        # Model the left pads' resistance to twisting, as in the isolated turn trial.
        for tip, index in self.tip_index.items():
            if index < 2:
                self.model.geom_condim[tip] = 4
                self.model.geom_friction[tip, 1] = 0.015
        return super().run(data, command, on_left_hold=self._unlock_layer)

    def _unlock_layer(self, data, command, advance):
        model = self.model
        hinge = model.joint(HINGE_NAME)
        angle_address = hinge.qposadr[0]
        lock = model.equality(LAYER_LOCK).id
        angle_before = float(data.qpos[angle_address])
        data.eq_active[lock] = False
        evidence = advance("unlocked_left_hold", 1.0, command)
        if evidence["left_only_samples"] != evidence["samples"]:
            raise ValueError("unlocked_layer_lost_left_support")
        angle_after = float(data.qpos[angle_address])
        if abs(angle_after - angle_before) >= 0.02:
            raise ValueError("unlocked_layer_drift")
        return {
            "layer_unlocked": not bool(data.eq_active[lock]),
            "layer_angle_before_unlock_rad": angle_before,
            "layer_angle_after_hold_rad": angle_after,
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


def run_trial(
    scene: Path, *, preferred_observation: str | None = None, lower_layer: bool = False,
) -> dict:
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
    handoff = (
        LowerLayerHandoff(pickup) if lower_layer
        else HandoffTrial(pickup, preferred_observation, approaches=TABLETOP_APPROACHES)
    )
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
    parser.add_argument(
        "--lower-layer", action="store_true",
        help="Transfer support to the lower two layers and check that the passive hinge can be unlocked.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.lower_layer and args.preferred_observation:
        parser.error("--lower-layer uses its own observation poses")
    report = run_trial(args.scene, preferred_observation=args.preferred_observation, lower_layer=args.lower_layer)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["mode"], report["success"], report.get("reason") or report.get("handoff", {}).get("reason", ""))
    if not report["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
