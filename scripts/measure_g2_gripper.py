"""Measure the Ominipicker linkage on a converted G2 model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares


def _find_joint(model: mujoco.MjModel, suffix: str) -> int:
    matches = [
        joint_id
        for joint_id in range(model.njnt)
        if model.joint(joint_id).name.endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one joint ending in {suffix!r}, got {len(matches)}")
    return matches[0]


class FingerLinkage:
    def __init__(self, model: mujoco.MjModel, side: str, finger: str):
        prefix = f"gripper_{side}_{finger}"
        drive, first, second, terminal = (
            _find_joint(model, f"_{prefix}_joint{index}") for index in (1, 3, 4, 0)
        )
        self.addresses = model.jnt_qposadr[[drive, first, second, terminal]]
        self.follower_limits = model.jnt_range[[first, second]].T
        self.drive_limits = model.jnt_range[drive].tolist()
        self.first_follower = first
        self.moving_site = next(
            site_id for site_id in range(model.nsite)
            if model.site(site_id).name.endswith(f"_{prefix}_joint2_site2")
        )
        fixed_site_name = model.site(self.moving_site).name.removesuffix("2") + "1"
        self.fixed_site = model.site(fixed_site_name).id
        self.tip_geom = model.geom(f"{prefix}_link4_collision").id
        proximal = np.linalg.norm(model.body_pos[model.jnt_bodyid[second]])
        distal = np.linalg.norm(model.body_pos[model.jnt_bodyid[terminal]])
        self.planar_reach_m = [float(abs(proximal - distal)), float(proximal + distal)]
        if model.body_parentid[model.jnt_bodyid[second]] != model.jnt_bodyid[first]:
            raise ValueError(f"unexpected follower topology for {prefix}")

    def measure(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        drive_rad: float,
        previous: np.ndarray,
    ) -> tuple[dict, np.ndarray]:
        lower, upper = self.follower_limits

        def error(followers: np.ndarray) -> np.ndarray:
            data.qpos[self.addresses] = [drive_rad, *followers, 0.0]
            mujoco.mj_kinematics(model, data)
            return data.site_xpos[self.moving_site] - data.site_xpos[self.fixed_site]

        # Multiple seeds test both linkage branches. Keep the branch nearest
        # the preceding sample when the residuals agree within 10 nm.
        seeds = (previous, (-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5))
        fits = [
            least_squares(error, np.clip(seed, lower, upper), bounds=(lower, upper),
                          ftol=1e-10, xtol=1e-10, gtol=1e-12)
            for seed in seeds
        ]
        best_residual = min(np.linalg.norm(fit.fun) for fit in fits)
        selected = min(
            (fit for fit in fits if np.linalg.norm(fit.fun) <= best_residual + 1e-8),
            key=lambda fit: np.linalg.norm(fit.x - previous),
        )
        residual = error(selected.x)
        delta = data.site_xpos[self.fixed_site] - data.xanchor[self.first_follower]
        axis = data.xaxis[self.first_follower]
        radial_m = np.linalg.norm(delta - np.dot(delta, axis) * axis)
        at_limit = np.any(np.minimum(selected.x - lower, upper - selected.x) < 1e-5)

        return {
            "drive_rad": drive_rad,
            "inside_drive_limits": self.drive_limits[0] <= drive_rad <= self.drive_limits[1],
            "follower_angles_rad": selected.x.tolist(),
            "follower_at_limit": bool(at_limit),
            "closure_residual_m": float(np.linalg.norm(residual)),
            "target_radial_m": float(radial_m),
        }, selected.x


def measure_grippers(model: mujoco.MjModel, commands_rad: list[float]) -> dict:
    """Fit geometric endpoints with fixed synchronized drive angles and zero terminal angle."""
    hands = {}
    for side in ("l", "r"):
        inner = FingerLinkage(model, side, "inner")
        outer = FingerLinkage(model, side, "outer")
        data = mujoco.MjData(model)
        measurements = {}
        for mode, direction in (("eva_direction", -1), ("reversed_direction", 1)):
            mujoco.mj_resetData(model, data)
            inner_seed = np.zeros(2)
            outer_seed = np.zeros(2)
            samples = []
            for command in commands_rad:
                inner_result, inner_seed = inner.measure(model, data, direction * command, inner_seed)
                outer_result, outer_seed = outer.measure(model, data, -direction * command, outer_seed)
                tip_distance_m = mujoco.mj_geomDistance(model, data, inner.tip_geom, outer.tip_geom, 1.0, None)
                samples.append({
                    "command_magnitude_rad": command,
                    "inner": inner_result,
                    "outer": outer_result,
                    "tip_mesh_signed_distance_m": tip_distance_m,
                })
            measurements[mode] = samples
        hands[side] = {
            "planar_reach_m": {"inner": inner.planar_reach_m, "outer": outer.planar_reach_m},
            "sweeps": measurements,
        }
    return {"terminal_angle_rad": 0.0, "hands": hands}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Converted G2 MJCF")
    parser.add_argument("--max-angle", type=float, default=0.785)
    parser.add_argument("--samples", type=int, default=101)
    parser.add_argument("--output", type=Path, help="Write JSON to this path instead of stdout")
    args = parser.parse_args()
    if not np.isfinite(args.max_angle) or args.max_angle <= 0 or args.samples < 2:
        parser.error("provide a positive finite max angle and at least two samples")

    model = mujoco.MjModel.from_xml_path(str(args.model))
    commands = np.linspace(0, args.max_angle, args.samples).tolist()
    report = json.dumps(measure_grippers(model, commands), indent=2, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
