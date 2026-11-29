"""Tests for one-shot metric monocular target initialization."""

import unittest
from dataclasses import replace

import cv2
import numpy as np

from hand_object_detection.initial_depth import (
    UltrasonicBuffer,
    UltrasonicMeasurement,
    UltrasonicSample,
    combine_initial_depth_estimates,
    estimate_from_metric_depth_map,
    fuse_monocular_and_ultrasonic,
    parse_ultrasonic_packet,
    target_world_xyz,
    visual_stationary_check,
)


class TestInitialDepth(unittest.TestCase):

    def setUp(self):
        self.camera_matrix = np.array(
            (
                (100.0, 0.0, 49.5),
                (0.0, 100.0, 39.5),
                (0.0, 0.0, 1.0),
            ),
            dtype=np.float64,
        )

    def test_uses_target_surface_instead_of_box_edge_background(self):
        depth = np.full((80, 100), 4.0, dtype=np.float32)
        # The middle of the detector box is the product at 2 m, while its
        # outer portion includes shelf/background at 4 m.
        depth[25:55, 35:65] = 2.0
        estimate = estimate_from_metric_depth_map(
            depth,
            (25, 15, 50, 50),
            self.camera_matrix,
        )
        self.assertIsNotNone(estimate)
        self.assertAlmostEqual(estimate.depth_m, 2.0, places=5)
        self.assertLess(estimate.median_absolute_deviation_m, 1e-6)

    def test_back_projection_has_opencv_and_application_signs(self):
        depth = np.full((80, 100), 2.0, dtype=np.float32)
        estimate = estimate_from_metric_depth_map(
            depth,
            (60, 40, 20, 20),
            self.camera_matrix,
        )
        self.assertIsNotNone(estimate)
        opencv_x, opencv_y, z = estimate.camera_xyz_opencv_m
        app_x, app_y, app_z = estimate.camera_xyz_application_m
        self.assertGreater(opencv_x, 0.0)
        self.assertGreater(opencv_y, 0.0)
        self.assertAlmostEqual(app_x, -opencv_x)
        self.assertAlmostEqual(app_y, -opencv_y)
        self.assertEqual(app_z, z)

    def test_rejects_sparse_or_invalid_depth(self):
        depth = np.full((80, 100), np.nan, dtype=np.float32)
        depth[40:42, 50:52] = 2.0
        estimate = estimate_from_metric_depth_map(
            depth,
            (25, 15, 50, 50),
            self.camera_matrix,
        )
        self.assertIsNone(estimate)

    def test_shelf_validation_rejects_target_behind_surroundings(self):
        depth = np.full((80, 100), 2.0, dtype=np.float32)
        depth[25:55, 35:65] = 3.0
        estimate = estimate_from_metric_depth_map(
            depth,
            (30, 20, 40, 40),
            self.camera_matrix,
        )
        self.assertIsNone(estimate)

    def test_cluttered_surroundings_disable_shelf_rejection(self):
        depth = np.full((80, 100), np.nan, dtype=np.float32)
        # Four incompatible surrounding depths represent nearby products and
        # clutter, not one reliable shelf plane.
        depth[4:20, 14:86] = 1.0
        depth[60:76, 14:86] = 2.0
        depth[20:60, 14:30] = 4.0
        depth[20:60, 70:86] = 5.0
        depth[20:60, 30:70] = 3.0
        estimate = estimate_from_metric_depth_map(
            depth,
            (30, 20, 40, 40),
            self.camera_matrix,
        )
        self.assertIsNotNone(estimate)
        self.assertAlmostEqual(estimate.depth_m, 3.0, places=5)
        self.assertIsNone(estimate.shelf_depth_m)

    def test_three_frame_consensus_rejects_one_depth_outlier(self):
        estimates = []
        for depth_m in (2.0, 2.04, 4.0):
            depth = np.full((80, 100), depth_m, dtype=np.float32)
            estimates.append(
                estimate_from_metric_depth_map(
                    depth,
                    (40, 30, 20, 20),
                    self.camera_matrix,
                )
            )
        combined = combine_initial_depth_estimates(estimates)
        self.assertIsNotNone(combined)
        self.assertAlmostEqual(combined.depth_m, 2.02, places=5)
        self.assertEqual(combined.frame_count, 2)

    def test_single_stationary_frame_can_initialize_when_requested(self):
        depth = np.full((80, 100), 2.0, dtype=np.float32)
        estimate = estimate_from_metric_depth_map(
            depth,
            (40, 30, 20, 20),
            self.camera_matrix,
        )
        combined = combine_initial_depth_estimates(
            (estimate,),
            minimum_consensus_frames=1,
        )
        self.assertIsNotNone(combined)
        self.assertAlmostEqual(combined.depth_m, 2.0, places=5)
        self.assertEqual(combined.frame_count, 1)

    def test_visual_stationary_check_rejects_shifted_frame(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for y in range(20, 230, 20):
            for x in range(20, 310, 20):
                cv2.circle(frame, (x, y), 3, (255, 255, 255), -1)
        stationary, stationary_motion = visual_stationary_check(frame, frame)
        shifted = cv2.warpAffine(
            frame,
            np.float32(((1.0, 0.0, 6.0), (0.0, 1.0, 0.0))),
            (frame.shape[1], frame.shape[0]),
        )
        moving, moving_motion = visual_stationary_check(frame, shifted)
        self.assertTrue(stationary)
        self.assertLess(stationary_motion, 0.1)
        self.assertFalse(moving)
        self.assertGreater(moving_motion, 5.0)

    def test_world_target_uses_capture_pose_once(self):
        depth = np.full((80, 100), 2.0, dtype=np.float32)
        estimate = estimate_from_metric_depth_map(
            depth,
            (40, 30, 20, 20),
            self.camera_matrix,
        )
        transform = np.eye(4, dtype=np.float64)
        transform[:3, 3] = (1.0, 2.0, 3.0)
        world = target_world_xyz(estimate, transform)
        camera = estimate.camera_xyz_opencv_m
        self.assertAlmostEqual(world[0], camera[0] + 1.0)
        self.assertAlmostEqual(world[1], camera[1] + 2.0)
        self.assertAlmostEqual(world[2], camera[2] + 3.0)

    def test_ultrasonic_packet_units_are_explicit(self):
        meters = parse_ultrasonic_packet("U,0.82", received_at=12.0)
        centimeters = parse_ultrasonic_packet("UCM,82", received_at=12.0)
        timestamped = parse_ultrasonic_packet(
            "U,123456,0.82",
            received_at=12.0,
        )
        self.assertAlmostEqual(meters.distance_m, 0.82)
        self.assertAlmostEqual(centimeters.distance_m, 0.82)
        self.assertAlmostEqual(timestamped.distance_m, 0.82)
        self.assertEqual(timestamped.timestamp, 12.0)

    def test_ultrasonic_buffer_filters_an_outlier(self):
        buffer = UltrasonicBuffer()
        for index, distance in enumerate((1.00, 1.01, 4.00, 0.99)):
            buffer.add(UltrasonicSample(10.0 + index * 0.1, distance))
        measurement = buffer.measurement(
            minimum_distance_m=0.1,
            maximum_distance_m=5.0,
            now=10.35,
        )
        self.assertIsNotNone(measurement)
        self.assertAlmostEqual(measurement.distance_m, 1.0, places=5)
        self.assertEqual(measurement.sample_count, 3)

    def test_ultrasonic_buffer_rejects_stale_samples(self):
        buffer = UltrasonicBuffer(maximum_age_seconds=0.5)
        for timestamp in (1.0, 1.1, 1.2):
            buffer.add(UltrasonicSample(timestamp, 1.0))
        self.assertIsNone(
            buffer.measurement(
                minimum_distance_m=0.1,
                maximum_distance_m=5.0,
                now=2.0,
            )
        )

    def test_fused_depth_uses_ultrasonic_shelf_scale(self):
        depth = np.full((80, 100), 3.0, dtype=np.float32)
        depth[20:60, 30:70] = 2.0
        monocular = estimate_from_metric_depth_map(
            depth,
            (30, 20, 40, 40),
            self.camera_matrix,
        )
        self.assertIsNotNone(monocular)
        self.assertAlmostEqual(monocular.shelf_depth_m, 3.0)
        monocular = replace(monocular, depth_map_m=depth.copy())
        fused = fuse_monocular_and_ultrasonic(
            monocular,
            UltrasonicMeasurement(3.3, 0.01, 5, 12.0),
            ultrasonic_role="shelf",
        )
        self.assertAlmostEqual(fused.depth_m, 2.2, places=5)
        self.assertAlmostEqual(fused.shelf_depth_m, 3.3, places=5)
        self.assertEqual(fused.source, "fused:shelf-scale")
        self.assertIsNotNone(fused.depth_map_m)
        self.assertAlmostEqual(
            float(np.median(fused.depth_map_m)),
            3.3,
            places=5,
        )

    def test_fused_depth_rejects_inconsistent_ultrasonic_scale(self):
        depth = np.full((80, 100), 3.0, dtype=np.float32)
        depth[20:60, 30:70] = 2.0
        monocular = estimate_from_metric_depth_map(
            depth,
            (30, 20, 40, 40),
            self.camera_matrix,
        )
        fused = fuse_monocular_and_ultrasonic(
            monocular,
            UltrasonicMeasurement(5.0, 0.01, 5, 12.0),
            ultrasonic_role="shelf",
        )
        self.assertAlmostEqual(fused.depth_m, monocular.depth_m)
        self.assertEqual(fused.source, "fused:monocular-fallback")


if __name__ == "__main__":
    unittest.main()
