"""Run a seeded tabletop cube placement or move-then-stop scenario."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import random
from collections import deque
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from cube_facelets_vision import RGBDCubePoseTracker, RGBDObservation

try:
    from .convert_g2_to_mjcf import INITIAL_JOINT_POSITIONS, _set_initial_joint_positions
except ImportError:
    from convert_g2_to_mjcf import INITIAL_JOINT_POSITIONS, _set_initial_joint_positions


def _set_cube_pose(data: mujoco.MjData, qpos_address: int, position: np.ndarray, yaw: float) -> None:
    data.qpos[qpos_address : qpos_address + 3] = position
    data.qpos[qpos_address + 3 : qpos_address + 7] = (
        math.cos(yaw / 2),
        0.0,
        0.0,
        math.sin(yaw / 2),
    )


def _make_waypoints(manifest: dict, duration: float, seed: int) -> list[tuple[float, float, float, float]]:
    rng = random.Random(seed ^ 0x5A17)
    x_min, x_max, y_min, y_max = manifest["cube_position_bounds_xy_m"]
    x, y, z = manifest["cube_initial_position_world_m"]
    waypoints = [(0.0, x, y, manifest["cube_initial_yaw_rad"])]
    time = 0.0
    while time < duration:
        time = min(duration, time + rng.uniform(0.28, 0.52))
        x = rng.uniform(x_min, x_max)
        y = rng.uniform(y_min, y_max)
        yaw = rng.uniform(-math.pi, math.pi)
        waypoints.append((time, x, y, yaw))
    return waypoints


def _interpolate_pose(waypoints: list[tuple[float, float, float, float]], time: float, z: float):
    for left, right in zip(waypoints, waypoints[1:]):
        if time <= right[0]:
            fraction = (time - left[0]) / max(right[0] - left[0], 1e-9)
            smooth_fraction = fraction * fraction * (3.0 - 2.0 * fraction)
            x = left[1] + smooth_fraction * (right[1] - left[1])
            y = left[2] + smooth_fraction * (right[2] - left[2])
            yaw_delta = (right[3] - left[3] + math.pi) % (2 * math.pi) - math.pi
            yaw = left[3] + smooth_fraction * yaw_delta
            return np.array([x, y, z]), yaw
    last = waypoints[-1]
    return np.array([last[1], last[2], z]), last[3]


def _capture_wrist_views(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    output: Path | None,
    timestamp: float,
):
    views = []
    image_shapes = {}
    for name in ("wrist_left_rgbd", "wrist_right_rgbd"):
        camera = model.camera(name)
        renderer.update_scene(data, camera=camera.id)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        try:
            depth = renderer.render()
        finally:
            renderer.disable_depth_rendering()
        if output is not None:
            Image.fromarray(rgb).save(output / f"{name}_{timestamp:05.2f}.png")
            np.save(output / f"{name}_{timestamp:05.2f}_depth.npy", depth)
        image_shapes[name] = {"rgb": list(rgb.shape), "depth": list(depth.shape)}
        views.append((
            rgb, depth, math.radians(model.cam_fovy[camera.id]),
            tuple(data.cam_xpos[camera.id]), data.cam_xmat[camera.id].reshape(3, 3).copy(),
        ))
    return views, image_shapes


def run_scenario(
    scene_path: Path,
    *,
    output_dir: Path,
    move_duration: float = 1.5,
    settle_duration: float = 1.2,
    observation_hz: float = 10.0,
) -> dict:
    manifest_path = scene_path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    _set_initial_joint_positions(model, data)
    final = observe_tabletop(
        model, data, manifest, output_dir=output_dir, move_duration=move_duration,
        settle_duration=settle_duration, observation_hz=observation_hz,
    )
    final["cube_checkpoint"]["scene_sha256"] = sha256(scene_path.read_bytes()).hexdigest()
    (output_dir / "scenario_report.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    return final


def observe_tabletop(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    manifest: dict,
    *,
    output_dir: Path | None = None,
    move_duration: float = 1.5,
    settle_duration: float = 1.2,
    observation_hz: float = 10.0,
    capture_callback: Callable[[list[RGBDObservation], float, str], None] | None = None,
) -> dict:
    """Track the cube and leave the settled physics state in the supplied data."""
    cube_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rubiks_cube_free")
    if cube_joint < 0:
        raise ValueError("scene is missing rubiks_cube_free")
    cube_qpos = int(model.jnt_qposadr[cube_joint])
    cube_qvel = int(model.jnt_dofadr[cube_joint])
    table_top = float(manifest["table_top_z_m"])
    initial_position = np.asarray(manifest["cube_initial_position_world_m"], dtype=np.float64)
    yaw = float(manifest["cube_initial_yaw_rad"])
    _set_cube_pose(data, cube_qpos, initial_position, yaw)
    mujoco.mj_forward(model, data)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    fixed_joints = [model.joint(name).id for name in INITIAL_JOINT_POSITIONS]
    fixed_qpos = model.jnt_qposadr[fixed_joints]
    fixed_qvel = model.jnt_dofadr[fixed_joints]
    fixed_positions = data.qpos[fixed_qpos].copy()
    step = float(model.opt.timestep)
    observation_interval = 1.0 / observation_hz
    report_rows = []
    start_time = float(data.time)
    last_observation = start_time - observation_interval
    last_pose = None
    last_pose_time = None
    stability_window = deque()
    image_shapes = {}
    renderer = mujoco.Renderer(model, height=480, width=640)
    tracker = RGBDCubePoseTracker()

    def record(row: dict, time: float) -> None:
        nonlocal image_shapes, last_observation
        views, image_shapes = _capture_wrist_views(model, data, renderer, output_dir, time)
        observation_ref = f"wrist-rgbd-{len(report_rows):06d}"
        row["target_report"] = tracker.observe(
            views,
            timestamp_s=time,
            target_id="tabletop-cube",
            observation_ref=observation_ref,
        )
        if capture_callback is not None:
            capture_callback(views, time, observation_ref)
        report_rows.append(row)
        last_observation = time

    try:
        if manifest["mode"] == "motion_then_stop":
            waypoints = _make_waypoints(manifest, move_duration, int(manifest["seed"]))
            for frame_index in range(round(move_duration / step) + 1):
                elapsed = frame_index * step
                time = start_time + elapsed
                position, yaw = _interpolate_pose(waypoints, elapsed, table_top + 0.028)
                _set_cube_pose(data, cube_qpos, position, yaw)
                data.time = time
                mujoco.mj_forward(model, data)
                if time + 1e-9 >= last_observation + observation_interval:
                    row = {
                        "time_s": time,
                        "phase": "moving",
                        "cube_position_world_m": data.qpos[cube_qpos : cube_qpos + 3].tolist(),
                        "linear_speed_m_s": None,
                        "angular_speed_rad_s": None,
                        "stable": False,
                    }
                    record(row, time)

        final_position = data.qpos[cube_qpos : cube_qpos + 3].copy()
        _set_cube_pose(data, cube_qpos, final_position, yaw)
        data.qvel[cube_qvel : cube_qvel + 6] = 0
        mujoco.mj_forward(model, data)

        settle_start = start_time + (move_duration if manifest["mode"] == "motion_then_stop" else 0.0)
        settle_steps = round(settle_duration / step)
        for frame_index in range(settle_steps + 1):
            data.qpos[fixed_qpos] = fixed_positions
            data.qvel[fixed_qvel] = 0
            mujoco.mj_step(model, data)
            time = settle_start + frame_index * step
            if time + 1e-9 < last_observation + observation_interval and frame_index != settle_steps:
                continue

            position = data.qpos[cube_qpos : cube_qpos + 3].copy()
            if last_pose is None:
                linear_speed = 0.0
                angular_speed = 0.0
            else:
                elapsed = time - last_pose_time
                linear_speed = float(np.linalg.norm(position - last_pose) / elapsed)
                angular_speed = float(np.linalg.norm(data.qvel[cube_qvel + 3 : cube_qvel + 6]))
            last_pose = position
            last_pose_time = time
            stable_now = linear_speed < 0.01 and angular_speed < 0.08
            stability_window.append((time, stable_now))
            while stability_window and time - stability_window[0][0] > 0.8:
                stability_window.popleft()
            stable = len(stability_window) >= 5 and all(value for _, value in stability_window)

            row = {
                "time_s": time,
                "phase": "stopped",
                "cube_position_world_m": position.tolist(),
                "linear_speed_m_s": linear_speed,
                "angular_speed_rad_s": angular_speed,
                "stable": stable,
            }
            mujoco.mj_forward(model, data)
            record(row, time)

    finally:
        renderer.close()
    final = {
        "mode": manifest["mode"],
        "seed": manifest["seed"],
        "facelets_urfdlb": manifest["facelets_urfdlb"],
        "stable_at_end": report_rows[-1]["stable"] if report_rows else False,
        "final_cube_position_world_m": report_rows[-1]["cube_position_world_m"] if report_rows else None,
        # Restore the stopped object for the downstream simulation, while
        # keeping its exact physical state out of the grasp planner.
        "cube_checkpoint": {
            "observation_ref": report_rows[-1]["target_report"]["observation_ref"],
            "qpos": data.qpos[cube_qpos : cube_qpos + 7].tolist(),
            "qvel": data.qvel[cube_qvel : cube_qvel + 6].tolist(),
        },
        "observation_count": len(report_rows),
        "image_shapes": image_shapes,
        "observations": report_rows,
    }
    return final


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--move-duration", type=float, default=1.5)
    parser.add_argument("--settle-duration", type=float, default=1.2)
    parser.add_argument("--observation-hz", type=float, default=10.0)
    args = parser.parse_args()
    result = run_scenario(
        args.scene,
        output_dir=args.output_dir,
        move_duration=args.move_duration,
        settle_duration=args.settle_duration,
        observation_hz=args.observation_hz,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "observations"}, indent=2))


if __name__ == "__main__":
    main()
