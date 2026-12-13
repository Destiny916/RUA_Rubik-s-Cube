"""Read visible, oriented sticker grids from calibrated RGB-D observations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import ceil, isfinite

import cv2
import numpy as np

from rubik_state import FACES


COLOR_TO_FACE = {
    "white": "U",
    "red": "R",
    "green": "F",
    "yellow": "D",
    "orange": "L",
    "blue": "B",
}
FACE_AXIS = {
    "U": (2, 1),
    "D": (2, -1),
    "R": (1, -1),
    "L": (1, 1),
    "F": (0, -1),
    "B": (0, 1),
}
# Two wrist cameras can each contribute candidates for the six canonical faces.
_MAX_ORIENTATION_CANDIDATES = 2 * len(FACES)
RGBDObservation = tuple[np.ndarray, np.ndarray, float, tuple[float, float, float], np.ndarray]


@dataclass(frozen=True)
class VisibleFaceGrid:
    face_id: str
    cells: tuple[tuple[str | None, str | None, str | None], ...]
    confidence: float
    normal_world: tuple[float, float, float]


@dataclass(frozen=True)
class FaceletVisionResult:
    status: str
    partial_facelets: str | None
    visible_faces: tuple[VisibleFaceGrid, ...]
    cube_center_world: tuple[float, float, float] | None
    cube_rotation_world: tuple[tuple[float, float, float], ...] | None
    reason: str | None


@dataclass(frozen=True)
class _PoseSample:
    target_id: str
    timestamp_s: float
    center_world: np.ndarray
    rotation_world: np.ndarray


class RGBDCubePoseTracker:
    """Build RUA target reports from calibrated RGB-D frames of a single cube.

    Supply one synchronized camera bundle per capture, with calibration in a
    common world frame, an increasing capture timestamp in seconds, and a
    unique observation reference. The caller owns target identity and must
    supply a different ID if the physical cube changes. A tracker lives for
    one task. Confidence is the lowest observed face's sticker coverage.
    """

    def __init__(
        self,
        *,
        decoder: RGBDFaceletDecoder | None = None,
        minimum_target_confidence: float = 0.25,
        maximum_linear_speed_m_s: float = 0.01,
        maximum_angular_speed_rad_s: float = 0.08,
        maximum_frame_gap_s: float = 0.25,
    ):
        if not 0 <= minimum_target_confidence <= 1:
            raise ValueError("minimum_target_confidence must be between zero and one")
        for name, value in (
            ("maximum_linear_speed_m_s", maximum_linear_speed_m_s),
            ("maximum_angular_speed_rad_s", maximum_angular_speed_rad_s),
            ("maximum_frame_gap_s", maximum_frame_gap_s),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        self.decoder = RGBDFaceletDecoder() if decoder is None else decoder
        self.minimum_target_confidence = minimum_target_confidence
        self.maximum_linear_speed_m_s = maximum_linear_speed_m_s
        self.maximum_angular_speed_rad_s = maximum_angular_speed_rad_s
        self.maximum_frame_gap_s = maximum_frame_gap_s
        self._seen_refs: set[str] = set()
        self._latest_timestamp_s = float("-inf")
        self._previous: _PoseSample | None = None
        self._stable_since_s: float | None = None

    def observe(
        self,
        observations: list[RGBDObservation],
        *,
        timestamp_s: float,
        observation_ref: str,
        target_id: str,
    ) -> dict:
        """Report the current pose and the duration of consecutive still intervals.

        An empty bundle signals lost visibility. An initial or reacquired pose
        has unknown speeds until the next valid sample. The runtime applies its
        required still duration before permitting a grasp.
        """
        report = {
            "tracked": False,
            "target_id": target_id,
            "observation_ref": observation_ref,
            "confidence": 0.0,
            "target_pose_world": None,
            "linear_speed_m_s": None,
            "angular_speed_rad_s": None,
            "stable_duration_s": 0.0,
        }
        # Only a successful, timely pose sample may restore this window.
        previous, self._previous = self._previous, None
        stable_since_s, self._stable_since_s = self._stable_since_s, None
        if not observation_ref.strip() or not target_id.strip():
            raise ValueError("target_id and observation_ref are required")
        replayed = observation_ref in self._seen_refs
        self._seen_refs.add(observation_ref)
        if replayed:
            return dict(report, reason="replayed_observation")
        if not isfinite(timestamp_s) or timestamp_s <= self._latest_timestamp_s:
            return dict(report, reason="invalid_capture_timestamp")
        self._latest_timestamp_s = timestamp_s
        if not observations:
            return dict(report, reason="no_rgbd_observation")

        # Table constraints can hide vertical motion and are for facelet reads.
        result = self.decoder.decode_multiview(observations)
        if (
            result.status != "partial_faces"
            or not result.visible_faces
            or result.cube_center_world is None
            or result.cube_rotation_world is None
        ):
            return dict(report, reason=result.reason or "cube_pose_unavailable")
        center = np.asarray(result.cube_center_world, dtype=np.float64)
        rotation = np.asarray(result.cube_rotation_world, dtype=np.float64)
        confidence = min(face.confidence for face in result.visible_faces)
        if not np.all(np.isfinite(center)) or not np.all(np.isfinite(rotation)):
            return dict(report, reason="cube_pose_unavailable")
        if confidence < self.minimum_target_confidence:
            return dict(report, confidence=confidence, reason="low_face_coverage")

        rotation_vector = cv2.Rodrigues(rotation)[0].ravel()
        half_angle = np.linalg.norm(rotation_vector) / 2
        orientation_xyzw = np.append(
            0.5 * np.sinc(half_angle / np.pi) * rotation_vector, np.cos(half_angle)
        )
        report.update(
            tracked=True,
            confidence=confidence,
            target_pose_world={"position": center.tolist(), "orientation_xyzw": orientation_xyzw.tolist()},
        )
        self._previous = _PoseSample(target_id, timestamp_s, center, rotation)
        if previous is None or previous.target_id != target_id:
            return report
        elapsed_s = timestamp_s - previous.timestamp_s
        if elapsed_s > self.maximum_frame_gap_s:
            return report

        linear_speed = float(np.linalg.norm(center - previous.center_world) / elapsed_s)
        relative = previous.rotation_world.T @ rotation
        skew_vector = np.array(
            (relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0], relative[1, 0] - relative[0, 1])
        )
        angle = np.arctan2(np.linalg.norm(skew_vector), np.trace(relative) - 1)
        angular_speed = float(angle / elapsed_s)
        report.update(linear_speed_m_s=linear_speed, angular_speed_rad_s=angular_speed)
        if linear_speed <= self.maximum_linear_speed_m_s and angular_speed <= self.maximum_angular_speed_rad_s:
            self._stable_since_s = previous.timestamp_s if stable_since_s is None else stable_since_s
            report["stable_duration_s"] = timestamp_s - self._stable_since_s
        return report


@dataclass(frozen=True)
class _Sticker:
    color_name: str
    point_world: np.ndarray
    normal_world: np.ndarray
    pixels: int


@dataclass(frozen=True)
class _PlaneGroup:
    stickers: tuple[_Sticker, ...]
    normal_world: np.ndarray
    face_center_world: np.ndarray
    cube_center_world: np.ndarray
    face_id: str
    grid_basis_world: np.ndarray
    grid_center_world: np.ndarray
    grid_centers_world: np.ndarray
    grid_center_sticker: _Sticker


class RGBDFaceletDecoder:
    """Decode visible faces without simulator pose or sticker-state inputs.

    The decoder uses only the RGB image, metric depth, camera calibration,
    configured center-color mapping, and physical cube size. It returns a
    partial canonical facelet string only when plane/grid orientation is
    geometrically identifiable. Ambiguous views request reorientation.
    """

    def __init__(
        self,
        *,
        cube_size_m: float = 0.055,
        sticker_thickness_m: float = 0.00035,
        color_to_face: dict[str, str] | None = None,
        minimum_face_stickers: int = 5,
        max_face_plane_error_m: float | None = None,
        sampling_white_value_min: int = 100,
    ):
        if cube_size_m <= 0 or sticker_thickness_m < 0:
            raise ValueError("cube size must be positive and sticker thickness non-negative")
        mapping = COLOR_TO_FACE if color_to_face is None else color_to_face
        if set(mapping.values()) != set(FACES) or len(mapping) != 6:
            raise ValueError("color_to_face must map six distinct colors to URFDLB")
        self.cube_size_m = cube_size_m
        self.sticker_thickness_m = sticker_thickness_m
        self.color_to_face = dict(mapping)
        self.minimum_face_stickers = minimum_face_stickers
        if max_face_plane_error_m is not None and (
            not isfinite(max_face_plane_error_m) or max_face_plane_error_m <= 0
        ):
            raise ValueError("max_face_plane_error_m must be positive and finite")
        if type(sampling_white_value_min) is not int or not 0 <= sampling_white_value_min <= 255:
            raise ValueError("sampling_white_value_min must be an integer from 0 to 255")
        self.max_face_plane_error_m = max_face_plane_error_m
        self.sampling_white_value_min = sampling_white_value_min

    def decode(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        *,
        fovy_rad: float,
        camera_position_world: tuple[float, float, float],
        camera_rotation_world: np.ndarray,
        table_plane_world: tuple[tuple[float, float, float], float] | None = None,
    ) -> FaceletVisionResult:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or depth_m.shape != rgb.shape[:2]:
            raise ValueError("RGB and depth inputs must have matching H×W dimensions")
        if not 0 < fovy_rad < np.pi:
            raise ValueError("fovy_rad must be between zero and pi")
        camera_rotation = np.asarray(camera_rotation_world, dtype=np.float64)
        if camera_rotation.shape != (3, 3):
            raise ValueError("camera_rotation_world must be 3×3")

        stickers = self._find_stickers(
            rgb,
            depth_m,
            fovy_rad,
            np.asarray(camera_position_world, dtype=np.float64),
            camera_rotation,
        )
        view = (rgb, depth_m, fovy_rad, np.asarray(camera_position_world, dtype=np.float64), camera_rotation)
        return self._decode_stickers(stickers, [view], table_plane_world)

    def decode_multiview(
        self,
        observations: list[RGBDObservation],
        *,
        table_plane_world: tuple[tuple[float, float, float], float] | None = None,
        cube_center_hint_world: tuple[float, float, float] | None = None,
    ) -> FaceletVisionResult:
        """Merge synchronized RGB-D observations from at most two wrist cameras.

        Orientation selection is bounded to twelve fitted face candidates.
        Use a center hint from a recent observation of the same held cube to
        reject lattice centers more than half a cell from that observation.
        """
        if not observations:
            raise ValueError("at least one RGB-D camera observation is required")
        center_hint = None
        if cube_center_hint_world is not None:
            center_hint = np.asarray(cube_center_hint_world, dtype=np.float64)
            if center_hint.shape != (3,) or not np.isfinite(center_hint).all():
                raise ValueError("cube_center_hint_world must contain three finite coordinates")
        stickers = []
        views = []
        for rgb, depth, fovy, camera_position, camera_rotation in observations:
            if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
                raise ValueError("RGB and depth inputs must have matching H×W dimensions")
            if not 0 < fovy < np.pi:
                raise ValueError("fovy_rad must be between zero and pi")
            rotation = np.asarray(camera_rotation, dtype=np.float64)
            if rotation.shape != (3, 3):
                raise ValueError("camera_rotation_world must be 3×3")
            camera_position_array = np.asarray(camera_position, dtype=np.float64)
            views.append((rgb, depth, fovy, camera_position_array, rotation))
            stickers.extend(
                self._find_stickers(
                    rgb,
                    depth,
                    fovy,
                    camera_position_array,
                    rotation,
                )
            )
        return self._decode_stickers(stickers, views, table_plane_world, center_hint)

    def _decode_stickers(
        self,
        stickers: list[_Sticker],
        views: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]],
        table_plane_world: tuple[tuple[float, float, float], float] | None,
        center_hint: np.ndarray | None = None,
    ) -> FaceletVisionResult:
        groups = self._group_planes(stickers)
        face_groups = []
        for group in groups:
            face_group = (
                self._fit_face_grid(group) if center_hint is None else self._fit_face_grid(group, center_hint)
            )
            if face_group is not None:
                face_groups.append(face_group)

        if len(face_groups) < 2:
            return self._needs_reorient("fewer_than_two_oriented_faces", face_groups)
        if len(face_groups) > _MAX_ORIENTATION_CANDIDATES:
            return self._needs_reorient("cube_orientation_ambiguous", face_groups)

        consistent_groups = self._select_center_consistent_face_groups(face_groups)
        if consistent_groups is None:
            return self._needs_reorient("cube_orientation_ambiguous", face_groups)
        face_groups = consistent_groups

        rotation = self._cube_rotation(face_groups)
        if rotation is None:
            return self._needs_reorient("cube_orientation_ambiguous", face_groups)

        centers = np.asarray([group.cube_center_world for group in face_groups])
        if table_plane_world is not None:
            face_groups = self._constrain_center_with_table(face_groups, rotation, table_plane_world)
            centers = np.asarray([group.cube_center_world for group in face_groups])
        cube_center = np.mean(centers, axis=0)
        partial = ["?"] * 54
        visible = []

        for group in face_groups:
            cells: list[list[str | None]] = [[None] * 3 for _ in range(3)]
            assigned = set()
            face_index = FACES.index(group.face_id)
            predicted = self._canonical_sticker_centers(group.face_id, cube_center, rotation)
            for cell, world_point in enumerate(predicted):
                row, column = divmod(cell, 3)
                facelet_color = self._sample_color_at_world_point(world_point, group, views)
                if facelet_color is not None:
                    cells[row][column] = facelet_color
                    partial[face_index * 9 + row * 3 + column] = facelet_color
                    assigned.add(cell)
            coverage = len(assigned) / 9
            if cells[1][1] != group.face_id:
                return self._needs_reorient("center_color_or_grid_orientation_ambiguous", face_groups)
            visible.append(
                VisibleFaceGrid(
                    face_id=group.face_id,
                    cells=tuple(tuple(row) for row in cells),
                    confidence=coverage,
                    normal_world=tuple(float(value) for value in group.normal_world),
                )
            )

        return FaceletVisionResult(
            status="partial_faces",
            partial_facelets="".join(partial),
            visible_faces=tuple(visible),
            cube_center_world=tuple(float(value) for value in cube_center),
            cube_rotation_world=tuple(tuple(float(value) for value in row) for row in rotation),
            reason=None,
        )

    def _select_center_consistent_face_groups(
        self, groups: list[_PlaneGroup]
    ) -> list[_PlaneGroup] | None:
        """Select the largest unique center-consistent, orientable face set."""
        # Allow fit noise up to half a pitch while rejecting one-cell shifts.
        center_tolerance_m = self.cube_size_m / 6
        maximum_unique_faces = min(len(groups), len(FACES))
        for cluster_size in range(maximum_unique_faces, 1, -1):
            consistent_clusters = []
            for indices in combinations(range(len(groups)), cluster_size):
                if len({groups[index].face_id for index in indices}) != cluster_size:
                    continue
                if all(
                    np.linalg.norm(
                        groups[first].cube_center_world - groups[second].cube_center_world
                    )
                    <= center_tolerance_m
                    for first, second in combinations(indices, 2)
                ):
                    consistent_clusters.append(indices)
            if not consistent_clusters:
                continue
            if len(consistent_clusters) != 1:
                return None
            selected_groups = [groups[index] for index in consistent_clusters[0]]
            if self._cube_rotation(selected_groups) is None:
                return None
            return selected_groups
        return None

    def _sample_color_at_world_point(
        self,
        world_point: np.ndarray,
        group: _PlaneGroup,
        views: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]],
    ) -> str | None:
        best_counts: dict[str, int] = {}
        for rgb, depth, fovy, camera_position, camera_rotation in views:
            if np.dot(group.normal_world, camera_position - world_point) <= 0:
                continue
            point_camera = camera_rotation.T @ (world_point - camera_position)
            depth_expected = -float(point_camera[2])
            if depth_expected <= 0:
                continue
            focal = (rgb.shape[0] / 2) / np.tan(fovy / 2)
            pixel_x = int(round(rgb.shape[1] / 2 + focal * point_camera[0] / depth_expected))
            pixel_y = int(round(rgb.shape[0] / 2 - focal * point_camera[1] / depth_expected))
            if not (1 <= pixel_x < rgb.shape[1] - 1 and 1 <= pixel_y < rgb.shape[0] - 1):
                continue
            depth_patch = depth[pixel_y - 1 : pixel_y + 2, pixel_x - 1 : pixel_x + 2]
            valid = depth_patch[np.isfinite(depth_patch) & (depth_patch > 0)]
            if len(valid) < 3 or abs(float(np.median(valid)) - depth_expected) > max(0.025, depth_expected * 0.035):
                continue

            on_face = np.isfinite(depth_patch) & (depth_patch > 0)
            if self.max_face_plane_error_m is not None:
                rows, cols = np.mgrid[pixel_y - 1 : pixel_y + 2, pixel_x - 1 : pixel_x + 2]
                patch_depth = np.where(on_face, depth_patch, 0.0)
                points_camera = np.stack((
                    (cols - rgb.shape[1] / 2) * patch_depth / focal,
                    (rgb.shape[0] / 2 - rows) * patch_depth / focal,
                    -patch_depth,
                ), axis=-1)
                points_world = camera_position + points_camera @ camera_rotation.T
                plane_error = np.abs((points_world - group.face_center_world) @ group.normal_world)
                on_face &= plane_error <= self.max_face_plane_error_m
                if np.count_nonzero(on_face) < 4:
                    continue

            rgb_patch = rgb[pixel_y - 1 : pixel_y + 2, pixel_x - 1 : pixel_x + 2]
            for color_name, mask in _sticker_color_masks(
                rgb_patch, white_value_min=self.sampling_white_value_min,
            ).items():
                best_counts[color_name] = max(best_counts.get(color_name, 0), int((mask & on_face).sum()))
        supported = sorted(
            ((count, name) for name, count in best_counts.items() if count >= 4), reverse=True,
        )
        if supported:
            if len(supported) > 1 and supported[0][0] == supported[1][0]:
                return None
            return self.color_to_face[supported[0][1]]
        if self.max_face_plane_error_m is not None:
            return self._sample_sticker_neighborhood(world_point, group, views, self.max_face_plane_error_m)
        return None

    def _sample_sticker_neighborhood(
        self,
        world_point: np.ndarray,
        group: _PlaneGroup,
        views: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]],
        plane_tolerance: float,
    ) -> str | None:
        # A gripper may cover the projected center while leaving part of the
        # sticker visible. Sample within its grid cell and on the fitted face.
        pitch = self.cube_size_m / 3
        radii = pitch * np.array([0.164, 0.245, 0.327, 0.409])
        candidates = set()
        for rgb, depth, fovy, camera_position, camera_rotation in views:
            if np.dot(group.normal_world, camera_position - world_point) <= 0:
                continue
            point_camera = camera_rotation.T @ (world_point - camera_position)
            expected_depth = -float(point_camera[2])
            if expected_depth <= 0:
                continue
            height, width = depth.shape
            focal = (height / 2) / np.tan(fovy / 2)
            x = round(width / 2 + focal * point_camera[0] / expected_depth)
            y = round(height / 2 - focal * point_camera[1] / expected_depth)
            half = max(4, ceil(focal * radii[-1] / expected_depth) + 2)
            left, right = max(0, x - half), min(width, x + half + 1)
            top, bottom = max(0, y - half), min(height, y + half + 1)
            if left >= right or top >= bottom:
                continue
            patch = depth[top:bottom, left:right]
            valid = np.isfinite(patch) & (patch > 0)
            depth_m = np.where(valid, patch, 0.0)
            rows, cols = np.mgrid[top:bottom, left:right]
            points_camera = np.stack((
                (cols - width / 2) * depth_m / focal,
                (height / 2 - rows) * depth_m / focal,
                -depth_m,
            ), axis=-1)
            points_world = camera_position + points_camera @ camera_rotation.T
            on_face = valid & (
                np.abs((points_world - group.face_center_world) @ group.normal_world) <= plane_tolerance
            )
            offsets = points_world - world_point
            normal_offsets = offsets @ group.normal_world
            distance = np.linalg.norm(offsets - normal_offsets[..., None] * group.normal_world, axis=-1)
            colors = _sticker_color_masks(
                rgb[top:bottom, left:right], white_value_min=self.sampling_white_value_min,
            )
            for radius in radii:
                nearby = on_face & (distance <= radius)
                counts = [(name, np.count_nonzero(mask & nearby)) for name, mask in colors.items()]
                present = [(name, count) for name, count in counts if count]
                if len(present) > 1:
                    break
                if present and present[0][1] >= 4:
                    candidates.add(present[0][0])
                    break
        if len(candidates) == 1:
            return self.color_to_face[next(iter(candidates))]
        return None

    def _find_stickers(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        fovy_rad: float,
        camera_position: np.ndarray,
        camera_rotation: np.ndarray,
    ) -> list[_Sticker]:
        color_masks = _sticker_color_masks(rgb)
        focal = (rgb.shape[0] / 2) / np.tan(fovy_rad / 2)
        kernel = np.ones((2, 2), dtype=np.uint8)
        stickers = []
        for color_name, mask in color_masks.items():
            eroded = cv2.erode(mask.astype(np.uint8), kernel)
            count, labels, stats, centers = cv2.connectedComponentsWithStats(eroded, 8)
            for label in range(1, count):
                x, y, width, height, area = (int(value) for value in stats[label])
                if area < 5 or not 0.5 <= width / max(height, 1) <= 2.0:
                    continue
                ys, xs = np.where(labels == label)
                depths = depth_m[ys, xs]
                valid = np.isfinite(depths) & (depths > 0.08) & (depths < 1.8)
                if np.count_nonzero(valid) < 6:
                    continue
                xs, ys, depths = xs[valid], ys[valid], depths[valid]
                median_depth = float(np.median(depths))
                expected_sticker_width_px = focal * (self.cube_size_m / 3) / median_depth
                maximum_area = int(np.ceil(expected_sticker_width_px**2 * 1.5))
                if area > maximum_area:
                    continue
                x_camera = (xs - rgb.shape[1] / 2) * depths / focal
                y_camera = (rgb.shape[0] / 2 - ys) * depths / focal
                points_camera = np.column_stack((x_camera, y_camera, -depths))
                points_world = camera_position + points_camera @ camera_rotation.T
                point = np.mean(points_world, axis=0)
                if len(points_world) < 8:
                    continue
                centered = points_world - point
                covariance = centered.T @ centered / len(centered)
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                if eigenvalues[1] <= 1e-10 or eigenvalues[0] / eigenvalues[1] > 0.35:
                    continue
                normal = eigenvectors[:, 0]
                if np.dot(normal, camera_position - point) < 0:
                    normal = -normal
                stickers.append(_Sticker(color_name, point, normal, int(len(points_world))))
        return stickers

    def _group_planes(self, stickers: list[_Sticker]) -> list[tuple[_Sticker, ...]]:
        tolerance = np.cos(np.deg2rad(20))
        remaining = set(range(len(stickers)))
        groups = []
        while remaining:
            seed = remaining.pop()
            seed_sticker = stickers[seed]
            seed_plane = float(np.dot(seed_sticker.normal_world, seed_sticker.point_world))
            group_indices = {seed}
            frontier = [seed]
            while frontier:
                frontier.pop()
                neighbors = []
                for candidate in remaining:
                    b = stickers[candidate]
                    same_normal = float(np.dot(seed_sticker.normal_world, b.normal_world)) >= tolerance
                    same_plane = (
                        abs(float(np.dot(seed_sticker.normal_world, b.point_world)) - seed_plane) < 0.012
                    )
                    if same_normal and same_plane:
                        neighbors.append(candidate)
                for neighbor in neighbors:
                    remaining.remove(neighbor)
                    group_indices.add(neighbor)
                    frontier.append(neighbor)
            if len(group_indices) >= self.minimum_face_stickers:
                groups.append(tuple(stickers[index] for index in group_indices))
        return groups

    def _fit_face_grid(
        self, stickers: tuple[_Sticker, ...], center_hint: np.ndarray | None = None,
    ) -> _PlaneGroup | None:
        normals = np.asarray([sticker.normal_world for sticker in stickers])
        normal = np.mean(normals, axis=0)
        normal /= np.linalg.norm(normal)
        if any(np.dot(normal, item) < np.cos(np.deg2rad(20)) for item in normals):
            return None
        points = np.asarray([sticker.point_world for sticker in stickers])
        plane_offset = float(np.mean(points @ normal))
        projected = points - np.outer(points @ normal - plane_offset, normal)
        pitch = self.cube_size_m / 3
        surface_offset = self.cube_size_m / 2 + self.sticker_thickness_m
        surface_hint = None if center_hint is None else center_hint + normal * surface_offset
        grid_fit = self._fit_grid_lattice(projected, normal, pitch, surface_hint)
        if grid_fit is None:
            return None
        grid_center, basis, assigned = grid_fit
        center_sticker_index = assigned.get(4)
        if center_sticker_index is None:
            return None
        face_id = self.color_to_face[stickers[center_sticker_index].color_name]
        cube_center = grid_center - normal * surface_offset
        grid_centers = np.asarray(
            [
                grid_center
                + basis[:, 0] * ((row - 1) * pitch)
                + basis[:, 1] * ((column - 1) * pitch)
                for row in range(3)
                for column in range(3)
            ]
        )
        return _PlaneGroup(
            stickers=stickers,
            normal_world=normal,
            face_center_world=grid_center,
            cube_center_world=cube_center,
            face_id=face_id,
            grid_basis_world=basis,
            grid_center_world=grid_center,
            grid_centers_world=grid_centers,
            grid_center_sticker=stickers[center_sticker_index],
        )

    @staticmethod
    def _fit_grid_lattice(
        points_world: np.ndarray,
        normal_world: np.ndarray,
        pitch: float,
        surface_hint: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, int]] | None:
        """RANSAC a two-axis sticker-center lattice under perspective projection."""
        seed_basis = np.linalg.eigh(np.cov(points_world.T))[1][:, -2:]
        origin = np.mean(points_world, axis=0)
        seed_coordinates = (points_world - origin) @ seed_basis
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]
        short_vectors = []
        for first in range(len(points_world)):
            for second in range(first + 1, len(points_world)):
                vector = seed_coordinates[second] - seed_coordinates[first]
                length = float(np.linalg.norm(vector))
                if 0.72 * pitch <= length <= 1.30 * pitch:
                    unit = vector / length
                    if not any(abs(float(np.dot(unit, existing))) > 0.985 for existing in short_vectors):
                        short_vectors.append(unit)
                    negative = -unit
                    if not any(abs(float(np.dot(negative, existing))) > 0.985 for existing in short_vectors):
                        short_vectors.append(negative)

        best = None
        best_score = (-1, -1, float("inf"))
        tolerance = pitch * 0.36
        for first_index, row_axis in enumerate(short_vectors):
            for column_axis in short_vectors[first_index + 1 :]:
                if abs(float(np.dot(row_axis, column_axis))) > 0.30:
                    continue
                basis_2d = np.column_stack((row_axis, column_axis))
                basis_3d = seed_basis @ basis_2d
                for anchor_index, anchor in enumerate(seed_coordinates):
                    for row_offset, column_offset in offsets:
                        center_2d = anchor - row_axis * row_offset * pitch - column_axis * column_offset * pitch
                        center_world = origin + seed_basis @ center_2d
                        if surface_hint is not None and np.linalg.norm(center_world - surface_hint) > pitch / 2:
                            continue
                        coordinates = (seed_coordinates - center_2d) @ basis_2d
                        lattice = np.rint(coordinates / pitch).astype(int)
                        residuals = np.linalg.norm(coordinates - lattice * pitch, axis=1)
                        assignments: dict[int, int] = {}
                        for sticker_index, (row_index, column_index) in enumerate(lattice):
                            if not (-1 <= row_index <= 1 and -1 <= column_index <= 1):
                                continue
                            if residuals[sticker_index] > tolerance:
                                continue
                            cell_index = int((row_index + 1) * 3 + column_index + 1)
                            previous = assignments.get(cell_index)
                            if previous is None or residuals[sticker_index] < residuals[previous]:
                                assignments[cell_index] = sticker_index
                        residual = (
                            float(np.mean([residuals[index] for index in assignments.values()]))
                            if assignments
                            else float("inf")
                        )
                        score = (len(assignments), int(4 in assignments), -residual)
                        if score > best_score:
                            best_score = score
                            best = (center_world, basis_3d, assignments)
        if best is None or best_score[0] < 5 or best_score[1] != 1:
            return None
        return best

    def _face_grid_centers(
        self,
        face_id: str,
        grid_center: np.ndarray,
        basis: np.ndarray,
        axis_centers: np.ndarray,
    ) -> np.ndarray:
        pitch = self.cube_size_m / 3
        coordinates = {
            "U": lambda row, column: ((1 - row) * pitch, (1 - column) * pitch),
            "D": lambda row, column: ((row - 1) * pitch, (1 - column) * pitch),
            "F": lambda row, column: ((1 - column) * pitch, (1 - row) * pitch),
            "B": lambda row, column: ((column - 1) * pitch, (1 - row) * pitch),
            "R": lambda row, column: ((column - 1) * pitch, (1 - row) * pitch),
            "L": lambda row, column: ((1 - column) * pitch, (1 - row) * pitch),
        }
        points = []
        for row in range(3):
            for column in range(3):
                offset = np.asarray(coordinates[face_id](row, column))
                points.append(grid_center + basis @ offset)
        return np.asarray(points)

    def _cube_rotation(self, groups: list[_PlaneGroup]) -> np.ndarray | None:
        columns: list[np.ndarray | None] = [None, None, None]
        for group in groups:
            axis, sign = FACE_AXIS[group.face_id]
            candidate = group.normal_world * sign
            if columns[axis] is not None and np.dot(columns[axis], candidate) < 0.8:
                return None
            columns[axis] = candidate if columns[axis] is None else columns[axis] + candidate
        present = [index for index, column in enumerate(columns) if column is not None]
        if len(present) < 2:
            return None
        for index in present:
            columns[index] /= np.linalg.norm(columns[index])
        if columns[0] is None:
            columns[0] = np.cross(columns[1], columns[2])
        elif columns[1] is None:
            columns[1] = np.cross(columns[2], columns[0])
        elif columns[2] is None:
            columns[2] = np.cross(columns[0], columns[1])
        matrix = np.column_stack(columns)
        if np.linalg.det(matrix) < 0.8:
            return None
        left, _, right = np.linalg.svd(matrix)
        rotation = left @ right
        return rotation if np.linalg.det(rotation) > 0 else None

    def _canonical_sticker_centers(self, face_id: str, center: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        half = self.cube_size_m / 2 + self.sticker_thickness_m
        pitch = self.cube_size_m / 3
        local_positions = {
            "U": lambda row, col: ((1 - row) * pitch, (1 - col) * pitch, half),
            "D": lambda row, col: ((row - 1) * pitch, (1 - col) * pitch, -half),
            "F": lambda row, col: (-half, (1 - col) * pitch, (1 - row) * pitch),
            "B": lambda row, col: (half, (col - 1) * pitch, (1 - row) * pitch),
            "R": lambda row, col: ((col - 1) * pitch, -half, (1 - row) * pitch),
            "L": lambda row, col: ((1 - col) * pitch, half, (1 - row) * pitch),
        }
        return np.asarray(
            [center + rotation @ np.asarray(local_positions[face_id](row, col)) for row in range(3) for col in range(3)]
        )

    def _constrain_center_with_table(
        self,
        groups: list[_PlaneGroup],
        rotation: np.ndarray,
        table_plane_world: tuple[tuple[float, float, float], float],
    ) -> list[_PlaneGroup]:
        normal = np.asarray(table_plane_world[0], dtype=np.float64)
        offset = float(table_plane_world[1])
        if normal.shape != (3,) or not np.all(np.isfinite(normal)):
            raise ValueError("table plane normal must be a finite, non-zero 3D vector")
        if not np.isfinite(offset):
            raise ValueError("table plane offset must be finite")
        normal_magnitude = float(np.linalg.norm(normal))
        if not np.isfinite(normal_magnitude) or normal_magnitude == 0:
            raise ValueError("table plane normal must be a finite, non-zero 3D vector")
        normal = normal / normal_magnitude
        offset /= normal_magnitude
        if np.max(np.abs(normal @ rotation)) < np.cos(np.deg2rad(20)):
            raise ValueError("table plane normal is inconsistent with the cube's face normals")
        # The tabletop supports the cube from below in world coordinates.
        # Cube orientation does not determine the sign of the plane equation.
        if normal[2] < 0:
            normal = -normal
            offset = -offset
        target_height = offset + self.cube_size_m / 2
        constrained = []
        for group in groups:
            center = group.cube_center_world + normal * (
                target_height - float(np.dot(normal, group.cube_center_world))
            )
            constrained.append(
                _PlaneGroup(
                    stickers=group.stickers,
                    normal_world=group.normal_world,
                    face_center_world=group.face_center_world,
                    cube_center_world=center,
                    face_id=group.face_id,
                    grid_basis_world=group.grid_basis_world,
                    grid_center_world=group.grid_center_world,
                    grid_centers_world=group.grid_centers_world,
                    grid_center_sticker=group.grid_center_sticker,
                )
            )
        return constrained

    @staticmethod
    def _needs_reorient(reason: str, groups: list[_PlaneGroup]) -> FaceletVisionResult:
        visible = tuple(
            VisibleFaceGrid(
                face_id=group.face_id,
                cells=((None, None, None), (None, group.face_id, None), (None, None, None)),
                confidence=min(max(len(group.stickers) / 9, 0.0), 1.0),
                normal_world=tuple(float(value) for value in group.normal_world),
            )
            for group in groups
        )
        return FaceletVisionResult("needs_reorient", None, visible, None, None, reason)


def _sticker_color_masks(rgb: np.ndarray, *, white_value_min: int = 135) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    return {
        "red": (((hue < 8) | (hue > 172)) & (saturation > 85) & (value > 35)),
        "orange": ((hue >= 8) & (hue < 23) & (saturation > 100) & (value > 35)),
        "yellow": ((hue >= 23) & (hue < 40) & (saturation > 85) & (value > 35)),
        "green": ((hue >= 38) & (hue < 92) & (saturation > 60) & (value > 25)),
        "blue": ((hue >= 92) & (hue < 140) & (saturation > 60) & (value > 25)),
        "white": ((saturation < 55) & (value > white_value_min)),
    }
