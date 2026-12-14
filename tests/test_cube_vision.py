from dataclasses import replace

import numpy as np

from cube_vision import CubeDetection, RGBDCubeDetector, StableCubeTracker


STICKER_RGB = (
    (245, 245, 235),
    (220, 25, 20),
    (20, 165, 35),
    (245, 205, 20),
    (250, 115, 20),
    (20, 70, 220),
)


def _synthetic_rgbd_cube():
    rgb = np.full((240, 320, 3), (185, 150, 115), dtype=np.uint8)
    depth = np.full((240, 320), 1.8, dtype=np.float32)
    colors = [STICKER_RGB[index % len(STICKER_RGB)] for index in range(18)]
    cell = 8
    gap = 2
    start_x = 130
    start_y = 90
    for face_index, (face_x, face_y) in enumerate(((0, 0), (0, 1))):
        for row in range(3):
            for col in range(3):
                color = colors[face_index * 9 + row * 3 + col]
                x = start_x + face_x * (3 * cell + 4) + col * (cell + gap)
                y = start_y + face_y * (3 * cell + 4) + row * (cell + gap)
                rgb[y : y + cell, x : x + cell] = color
                depth[y : y + cell, x : x + cell] = 0.5
    rgb[5:12, 5:12] = (245, 25, 20)
    depth[5:12, 5:12] = 0.3
    return rgb, depth


def test_rgbd_detector_finds_a_cluster_of_colored_stickers():
    rgb, depth = _synthetic_rgbd_cube()
    detector = RGBDCubeDetector()

    detection = detector.detect(
        rgb,
        depth,
        fovy_rad=np.deg2rad(70),
        camera_position_world=(0.0, 0.0, 1.0),
        camera_rotation_world=np.eye(3),
    )

    assert detection is not None
    assert detection.sticker_components >= 12
    assert 135 <= detection.pixel_center[0] <= 180
    assert 95 <= detection.pixel_center[1] <= 145
    assert 0.49 <= detection.depth_m <= 0.51
    assert detection.track_point_world_m[2] > 0.45
    assert detection.confidence > 0.5


def test_rgbd_detector_returns_none_without_sticker_evidence():
    rgb = np.full((120, 160, 3), (185, 150, 115), dtype=np.uint8)
    depth = np.ones((120, 160), dtype=np.float32)

    detection = RGBDCubeDetector().detect(
        rgb,
        depth,
        fovy_rad=np.deg2rad(70),
        camera_position_world=(0.0, 0.0, 1.0),
        camera_rotation_world=np.eye(3),
    )

    assert detection is None


def _detection(position, appearance):
    return CubeDetection(
        pixel_center=(100.0, 100.0),
        depth_m=0.5,
        track_point_world_m=position,
        bbox_xywh=(80, 80, 40, 40),
        sticker_components=18,
        confidence=0.95,
        appearance_signature=appearance,
    )


def test_stability_gate_requires_a_continuous_pose_and_appearance_window():
    tracker = StableCubeTracker(stable_window_s=0.8, minimum_frames=5)
    still = _detection((0.5, 0.0, 0.3), (0.2, 0.4, 0.6))
    reports = [tracker.update(index / 5, still) for index in range(6)]
    assert reports[-1].status == "stable"

    moved = _detection((0.53, 0.0, 0.3), (0.2, 0.4, 0.6))
    moving_report = tracker.update(1.2, moved)
    assert moving_report.status == "tracking"
    assert moving_report.linear_speed_m_s > 0.01

    rotated_pattern = _detection((0.53, 0.0, 0.3), (0.9, 0.1, 0.1))
    rotation_report = tracker.update(1.4, rotated_pattern)
    assert rotation_report.status == "tracking"
    assert rotation_report.appearance_change > 0.045


def test_low_confidence_detection_never_establishes_stability():
    tracker = StableCubeTracker(stable_window_s=0.8, minimum_frames=5)
    uncertain = replace(_detection((0.5, 0.0, 0.3), (0.2, 0.4, 0.6)), confidence=0.2)

    reports = [tracker.update(index / 5, uncertain) for index in range(8)]

    assert all(report.status == "tracking" for report in reports)
    assert all(report.stable_duration_s == 0 for report in reports)
