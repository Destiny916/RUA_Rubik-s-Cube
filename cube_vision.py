"""RGB-D Rubik's cube detection and conservative target-stability gating."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import tan

import cv2
import numpy as np


@dataclass(frozen=True)
class CubeDetection:
    pixel_center: tuple[float, float]
    depth_m: float
    track_point_world_m: tuple[float, float, float]
    bbox_xywh: tuple[int, int, int, int]
    sticker_components: int
    confidence: float
    appearance_signature: tuple[float, ...]


@dataclass(frozen=True)
class CubeTargetReport:
    status: str
    target_id: str | None
    track_point_world_m: tuple[float, float, float] | None
    linear_speed_m_s: float | None
    appearance_change: float | None
    confidence: float
    stable_duration_s: float
    sticker_components: int


@dataclass(frozen=True)
class _StickerComponent:
    center_x: float
    center_y: float
    depth_m: float
    area: int
    x: int
    y: int
    width: int
    height: int


class RGBDCubeDetector:
    """Detect sticker clusters and back-project their visible-surface centroid."""

    def __init__(
        self,
        *,
        minimum_depth_m: float = 0.08,
        maximum_depth_m: float = 1.8,
        minimum_components: int = 6,
    ):
        self.minimum_depth_m = minimum_depth_m
        self.maximum_depth_m = maximum_depth_m
        self.minimum_components = minimum_components

    def detect(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        *,
        fovy_rad: float,
        camera_position_world: tuple[float, float, float],
        camera_rotation_world: np.ndarray,
    ) -> CubeDetection | None:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or depth_m.shape != rgb.shape[:2]:
            raise ValueError("RGB and depth inputs must have matching H×W dimensions")
        if fovy_rad <= 0 or fovy_rad >= np.pi:
            raise ValueError("fovy_rad must be between zero and pi")
        rotation = np.asarray(camera_rotation_world, dtype=np.float64)
        if rotation.shape != (3, 3):
            raise ValueError("camera_rotation_world must be a 3×3 matrix")

        components = self._sticker_components(rgb, depth_m)
        clusters = self._cluster_components(components, rgb.shape[1], rgb.shape[0])
        if not clusters:
            return None

        best = max(clusters, key=self._cluster_score)
        pixel_x = float(np.mean([component.center_x for component in best]))
        pixel_y = float(np.mean([component.center_y for component in best]))
        depth = float(np.median([component.depth_m for component in best]))
        focal = (rgb.shape[0] / 2) / tan(fovy_rad / 2)
        x = (pixel_x - rgb.shape[1] / 2) * depth / focal
        y = (rgb.shape[0] / 2 - pixel_y) * depth / focal
        point_camera = np.array([x, y, -depth], dtype=np.float64)
        point_world = np.asarray(camera_position_world, dtype=np.float64) + rotation @ point_camera

        left = min(component.x for component in best)
        top = min(component.y for component in best)
        right = max(component.x + component.width for component in best)
        bottom = max(component.y + component.height for component in best)
        signature = self._appearance_signature(rgb, (left, top, right - left, bottom - top))
        depth_spread = max(component.depth_m for component in best) - min(component.depth_m for component in best)
        confidence = min(1.0, len(best) / 18.0) * max(0.0, 1.0 - depth_spread / 0.25)
        return CubeDetection(
            pixel_center=(pixel_x, pixel_y),
            depth_m=depth,
            track_point_world_m=tuple(float(value) for value in point_world),
            bbox_xywh=(left, top, right - left, bottom - top),
            sticker_components=len(best),
            confidence=confidence,
            appearance_signature=signature,
        )

    def _sticker_components(self, rgb: np.ndarray, depth_m: np.ndarray) -> list[_StickerComponent]:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue, saturation, value = cv2.split(hsv)
        masks = (
            (((hue < 8) | (hue > 170)) & (saturation > 90) & (value > 45)),
            ((hue > 18) & (hue < 40) & (saturation > 90) & (value > 45)),
            ((hue > 36) & (hue < 92) & (saturation > 75) & (value > 30)),
            ((hue > 92) & (hue < 140) & (saturation > 70) & (value > 30)),
            ((hue > 8) & (hue <= 28) & (saturation > 140) & (value > 60)),
            ((saturation < 45) & (value > 150)),
        )
        components = []
        for mask in masks:
            count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
            for label in range(1, count):
                x, y, width, height, area = (int(item) for item in stats[label])
                if not 4 <= area <= 250 or not 0.4 <= width / max(height, 1) <= 2.5:
                    continue
                depth_pixels = depth_m[labels == label]
                valid_depths = depth_pixels[
                    np.isfinite(depth_pixels)
                    & (depth_pixels >= self.minimum_depth_m)
                    & (depth_pixels <= self.maximum_depth_m)
                ]
                if len(valid_depths) < max(3, area // 5):
                    continue
                candidate = _StickerComponent(
                    center_x=float(centers[label, 0]),
                    center_y=float(centers[label, 1]),
                    depth_m=float(np.median(valid_depths)),
                    area=area,
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                )
                duplicate = any(
                    abs(candidate.center_x - existing.center_x) < 2.0
                    and abs(candidate.center_y - existing.center_y) < 2.0
                    and abs(candidate.depth_m - existing.depth_m) < 0.025
                    for existing in components
                )
                if not duplicate:
                    components.append(candidate)
        return components

    def _cluster_components(
        self,
        components: list[_StickerComponent],
        image_width: int,
        image_height: int,
    ) -> list[list[_StickerComponent]]:
        radius = max(18.0, min(image_width, image_height) * 0.11)
        available = set(range(len(components)))
        clusters = []
        while available:
            seed = available.pop()
            cluster_indices = {seed}
            frontier = [seed]
            while frontier:
                current = frontier.pop()
                a = components[current]
                neighbors = []
                for candidate in available:
                    b = components[candidate]
                    distance = np.hypot(a.center_x - b.center_x, a.center_y - b.center_y)
                    if distance <= radius and abs(a.depth_m - b.depth_m) <= 0.16:
                        neighbors.append(candidate)
                for neighbor in neighbors:
                    available.remove(neighbor)
                    cluster_indices.add(neighbor)
                    frontier.append(neighbor)
            if len(cluster_indices) >= self.minimum_components:
                cluster = [components[index] for index in cluster_indices]
                width = max(item.x + item.width for item in cluster) - min(item.x for item in cluster)
                height = max(item.y + item.height for item in cluster) - min(item.y for item in cluster)
                if width <= image_width * 0.3 and height <= image_height * 0.3:
                    clusters.append(cluster)
        return clusters

    @staticmethod
    def _cluster_score(cluster: list[_StickerComponent]) -> float:
        depth_spread = max(item.depth_m for item in cluster) - min(item.depth_m for item in cluster)
        return len(cluster) - depth_spread * 10.0

    @staticmethod
    def _appearance_signature(rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[float, ...]:
        x, y, width, height = bbox
        patch = rgb[y : y + height, x : x + width]
        if patch.size == 0:
            return ()
        resized = cv2.resize(patch, (24, 24), interpolation=cv2.INTER_AREA)
        return tuple(float(value) / 255.0 for value in resized.reshape(-1))


class StableCubeTracker:
    """Require still translation and stable normalized sticker appearance."""

    def __init__(
        self,
        *,
        stable_window_s: float = 0.8,
        minimum_frames: int = 5,
        maximum_linear_speed_m_s: float = 0.01,
        maximum_appearance_change: float = 0.045,
        minimum_confidence: float = 0.25,
    ):
        self.stable_window_s = stable_window_s
        self.minimum_frames = minimum_frames
        self.maximum_linear_speed_m_s = maximum_linear_speed_m_s
        self.maximum_appearance_change = maximum_appearance_change
        self.minimum_confidence = minimum_confidence
        self._observations: deque[tuple[float, CubeDetection]] = deque()
        self._last_detection: CubeDetection | None = None
        self._last_timestamp: float | None = None

    def update(self, timestamp_s: float, detection: CubeDetection | None) -> CubeTargetReport:
        if not np.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite")
        if self._last_timestamp is not None and timestamp_s <= self._last_timestamp:
            raise ValueError("timestamps must strictly increase")
        self._last_timestamp = timestamp_s
        if detection is None:
            self.reset()
            self._last_timestamp = timestamp_s
            return CubeTargetReport("lost", None, None, None, None, 0.0, 0.0, 0)
        if detection.confidence < self.minimum_confidence:
            self._observations.clear()
            self._last_detection = None
            return CubeTargetReport(
                "tracking",
                "rubiks-cube",
                detection.track_point_world_m,
                None,
                None,
                detection.confidence,
                0.0,
                detection.sticker_components,
            )

        speed = 0.0
        appearance_change = 0.0
        elapsed = 0.0
        if self._last_detection is not None:
            elapsed = timestamp_s - self._observations[-1][0]
            position_delta = np.asarray(detection.track_point_world_m) - np.asarray(
                self._last_detection.track_point_world_m
            )
            speed = float(np.linalg.norm(position_delta) / elapsed)
            appearance_change = self._appearance_difference(
                detection.appearance_signature,
                self._last_detection.appearance_signature,
            )

        still = speed <= self.maximum_linear_speed_m_s and appearance_change <= self.maximum_appearance_change
        if not still:
            self._observations.clear()
        self._observations.append((timestamp_s, detection))
        while self._observations and timestamp_s - self._observations[0][0] > self.stable_window_s:
            self._observations.popleft()
        self._last_detection = detection

        duration = timestamp_s - self._observations[0][0] if self._observations else 0.0
        stable = (
            len(self._observations) >= self.minimum_frames
            and duration + 1e-9 >= self.stable_window_s
        )
        return CubeTargetReport(
            status="stable" if stable else "tracking",
            target_id="rubiks-cube",
            track_point_world_m=detection.track_point_world_m,
            linear_speed_m_s=speed,
            appearance_change=appearance_change,
            confidence=detection.confidence,
            stable_duration_s=duration,
            sticker_components=detection.sticker_components,
        )

    @staticmethod
    def _appearance_difference(first: tuple[float, ...], second: tuple[float, ...]) -> float:
        if not first or len(first) != len(second):
            return 1.0
        return float(np.mean(np.abs(np.asarray(first) - np.asarray(second))))

    def reset(self) -> None:
        self._observations.clear()
        self._last_detection = None
