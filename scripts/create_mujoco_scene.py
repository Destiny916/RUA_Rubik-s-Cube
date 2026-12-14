"""Add a tabletop and a seeded, stickered cube to a converted G2 MJCF."""

from __future__ import annotations

import argparse
import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from rubik_state import FACES, prepare_scramble, validate_facelets


STICKER_COLORS = {
    "U": "0.96 0.96 0.92 1",
    "R": "0.8 0.04 0.03 1",
    "F": "0.05 0.62 0.12 1",
    "D": "0.96 0.78 0.02 1",
    "L": "1.0 0.34 0.02 1",
    "B": "0.02 0.18 0.85 1",
}
DEFAULT_CUBE_REGION = (0.76, 0.87, -0.10, 0.10)


def _add_stickered_cube(
    worldbody: ET.Element,
    assets: ET.Element,
    *,
    position: tuple[float, float, float],
    yaw: float,
    facelets: str,
) -> None:
    for face, color in STICKER_COLORS.items():
        ET.SubElement(assets, "material", {"name": f"sticker_{face}", "rgba": color, "roughness": "0.75"})
    ET.SubElement(assets, "material", {"name": "cube_core", "rgba": "0.035 0.035 0.04 1"})

    cube = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "rubiks_cube",
            "pos": " ".join(f"{value:.6f}" for value in position),
            "euler": f"0 0 {yaw:.6f}",
        },
    )
    ET.SubElement(cube, "freejoint", {"name": "rubiks_cube_free"})
    ET.SubElement(
        cube,
        "geom",
        {
            "name": "cube_core_geom",
            "type": "box",
            "size": "0.0275 0.0275 0.0275",
            "mass": "0.065",
            "material": "cube_core",
            "friction": "0.9 0.005 0.0001",
            "solref": "0.005 1",
        },
    )

    half = 0.0275
    offset = 0.0185
    sticker_half = 0.0082
    thickness = 0.00035
    faces = {
        "U": lambda row, col: ((1 - row) * offset, (1 - col) * offset, half, (0, 0, 0)),
        "D": lambda row, col: ((row - 1) * offset, (1 - col) * offset, -half, (math.pi, 0, 0)),
        "F": lambda row, col: (-half, (1 - col) * offset, (1 - row) * offset, (0, -math.pi / 2, 0)),
        "B": lambda row, col: (half, (col - 1) * offset, (1 - row) * offset, (0, math.pi / 2, 0)),
        "R": lambda row, col: ((col - 1) * offset, -half, (1 - row) * offset, (math.pi / 2, 0, 0)),
        "L": lambda row, col: ((1 - col) * offset, half, (1 - row) * offset, (-math.pi / 2, 0, 0)),
    }
    for face in FACES:
        face_index = FACES.index(face)
        for row in range(3):
            for col in range(3):
                cell_index = face_index * 9 + row * 3 + col
                sticker_color = facelets[cell_index]
                x, y, z, euler = faces[face](row, col)
                if face == "U":
                    z += thickness / 2
                elif face == "D":
                    z -= thickness / 2
                elif face == "F":
                    x -= thickness / 2
                elif face == "B":
                    x += thickness / 2
                elif face == "R":
                    y -= thickness / 2
                else:
                    y += thickness / 2
                ET.SubElement(
                    cube,
                    "geom",
                    {
                        "name": f"sticker_{face}_{row}_{col}",
                        "type": "box",
                        "pos": f"{x:.6f} {y:.6f} {z:.6f}",
                        "euler": " ".join(f"{value:.6f}" for value in euler),
                        "size": f"{sticker_half:.6f} {sticker_half:.6f} {thickness:.6f}",
                        "material": f"sticker_{sticker_color}",
                        "contype": "0",
                        "conaffinity": "0",
                        "group": "2",
                    },
                )


def create_scene(
    robot_mjcf: Path,
    output: Path,
    *,
    mode: str,
    seed: int,
    table_center: tuple[float, float, float],
    cube_region: tuple[float, float, float, float],
    initial_facelets: str | None = None,
) -> dict:
    if mode not in {"stationary_random", "motion_then_stop"}:
        raise ValueError(f"unsupported scene mode: {mode}")
    scramble = prepare_scramble(seed=seed, move_count=25) if initial_facelets is None else None
    facelets = scramble.facelets if scramble is not None else initial_facelets
    if not validate_facelets(facelets):
        raise ValueError("cube scene requires a legal fixed-center URFDLB state")

    tree = ET.parse(robot_mjcf)
    root = tree.getroot()
    assets = root.find("asset")
    worldbody = root.find("worldbody")
    if assets is None or worldbody is None:
        raise ValueError("converted robot model must contain asset and worldbody sections")
    if root.find("option") is None:
        root.insert(1, ET.Element("option", {"timestep": "0.002", "gravity": "0 0 -9.81"}))

    table = ET.SubElement(assets, "material", {"name": "table_material", "rgba": "0.54 0.43 0.30 1"})
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "table",
            "type": "box",
            "pos": " ".join(f"{value:.6f}" for value in table_center),
            "size": "0.50 0.60 0.035",
            "material": table.attrib["name"],
            "friction": "0.9 0.005 0.0001",
            "condim": "4",
        },
    )
    table_top = table_center[2] + 0.035

    randomizer = random.Random(seed)
    x = randomizer.uniform(cube_region[0], cube_region[1])
    y = randomizer.uniform(cube_region[2], cube_region[3])
    yaw = randomizer.choice((0.0, math.pi / 2, math.pi, 3 * math.pi / 2))
    cube_position = (x, y, table_top + 0.028)
    _add_stickered_cube(
        worldbody,
        assets,
        position=cube_position,
        yaw=yaw,
        facelets=facelets,
    )

    ET.SubElement(
        worldbody,
        "light",
        {"name": "table_key_light", "pos": "0.6 0.5 2.2", "dir": "0 0 -1", "directional": "true", "diffuse": "0.85 0.85 0.85"},
    )
    ET.SubElement(
        worldbody,
        "light",
        {"name": "table_fill_light", "pos": "1.3 -0.7 1.8", "dir": "0 0 -1", "directional": "true", "diffuse": "0.35 0.35 0.35"},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output, encoding="utf-8", xml_declaration=True)
    manifest = {
        "mode": mode,
        "seed": seed,
        "scramble": scramble.moves if scramble is not None else None,
        "facelets_urfdlb": facelets,
        "legal": True,
        "table_top_z_m": table_top,
        "cube_initial_position_world_m": list(cube_position),
        "cube_initial_yaw_rad": yaw,
        "cube_face_normals_world_at_yaw_0": {
            "U": [0, 0, 1],
            "R": [0, -1, 0],
            "F": [-1, 0, 0],
            "D": [0, 0, -1],
            "L": [0, 1, 0],
            "B": [1, 0, 0],
        },
        "cube_position_bounds_xy_m": list(cube_region),
    }
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("robot_mjcf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("stationary_random", "motion_then_stop"), default="stationary_random")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--initial-facelets", help="Legal fixed-center URFDLB state to render.")
    parser.add_argument("--table-center", nargs=3, type=float, default=(0.90, 0.0, 0.69))
    parser.add_argument("--cube-region", nargs=4, type=float, default=DEFAULT_CUBE_REGION)
    args = parser.parse_args()
    try:
        result = create_scene(
            args.robot_mjcf,
            args.output,
            mode=args.mode,
            seed=args.seed,
            table_center=tuple(args.table_center),
            cube_region=tuple(args.cube_region),
            initial_facelets=args.initial_facelets,
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
