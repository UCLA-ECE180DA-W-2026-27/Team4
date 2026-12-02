"""Focused tests for VIO timing, IMU compatibility, and pose history."""

import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from hand_object_detection.vio_pose import (
    DepthAssistedVisualOdometry,
    ImuBuffer,
    ImuSample,
    MicrocontrollerClockSynchronizer,
    PoseHistory,
    ReplayVioPoseProvider,
    VioPose,
    VisualInertialOdometry,
    parse_imu_packet,
    pose_motion,
    solve_depth_assisted_camera_pose,
)


class TestVioPose(unittest.TestCase):

    def test_depth_assisted_pnp_recovers_metric_camera_translation(self):
        camera_matrix = np.array(
            ((600.0, 0.0, 320.0), (0.0, 600.0, 240.0), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        random = np.random.default_rng(7)
        world_points = np.column_stack(
            (
                random.uniform(-1.0, 1.0, 120),
                random.uniform(-0.7, 0.7, 120),
                random.uniform(1.5, 4.0, 120),
            )
        )
        # The reference depth frame is the world coordinate system. Moving
        # the camera right, up, and forward makes camera-from-world translate
        # by the negative camera position.
        expected_position = np.array((0.20, -0.10, 0.30), dtype=np.float64)
        camera_points = world_points - expected_position
        image_points = np.column_stack(
            (
                600.0 * camera_points[:, 0] / camera_points[:, 2] + 320.0,
                600.0 * camera_points[:, 1] / camera_points[:, 2] + 240.0,
            )
        )
        solved = solve_depth_assisted_camera_pose(
            world_points,
            image_points,
            camera_matrix,
            2.0,
        )
        self.assertIsNotNone(solved)
        pose, inliers, reprojection_error = solved
        np.testing.assert_allclose(
            np.asarray(pose.position_m),
            expected_position,
            atol=1e-4,
        )
        self.assertGreaterEqual(len(inliers), 100)
        self.assertLess(reprojection_error, 1e-3)

    def test_camera_only_reference_excludes_product_box(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for y in range(10, 240, 15):
            for x in range(10, 320, 15):
                cv2.circle(frame, (x, y), 2, (255, 255, 255), -1)
        depth = np.full((240, 320), 2.0, dtype=np.float32)
        camera_matrix = np.array(
            ((300.0, 0.0, 159.5), (0.0, 300.0, 119.5), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        estimator = DepthAssistedVisualOdometry(camera_matrix)
        estimator.initialize(
            frame,
            depth,
            1.0,
            excluded_box=(120, 80, 80, 80),
        )
        points = estimator.last_tracked_points_px
        self.assertGreaterEqual(len(points), 60)
        self.assertGreaterEqual(estimator.last_occupied_grid_cells, 30)
        self.assertEqual(estimator.grid_cell_count, 40)
        # The implementation pads the excluded target by at least 20 pixels.
        in_excluded_region = (
            (points[:, 0] >= 100)
            & (points[:, 0] < 220)
            & (points[:, 1] >= 60)
            & (points[:, 1] < 180)
        )
        self.assertFalse(np.any(in_excluded_region))

    def test_camera_only_flow_recovers_lateral_and_vertical_motion(self):
        random = np.random.default_rng(2)
        frame = np.zeros((360, 480, 3), dtype=np.uint8)
        for x, y in random.integers(
            (10, 10),
            (470, 350),
            size=(500, 2),
        ):
            cv2.circle(frame, (int(x), int(y)), 3, (255, 255, 255), -1)
        depth = np.full((360, 480), 2.0, dtype=np.float32)
        camera_matrix = np.array(
            ((400.0, 0.0, 239.5), (0.0, 400.0, 179.5), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        estimator = DepthAssistedVisualOdometry(camera_matrix)
        estimator.initialize(
            frame,
            depth,
            1.0,
            excluded_box=(190, 130, 100, 100),
        )
        # For a fronto-parallel plane at 2 m, a camera movement of +0.10 m
        # right and -0.05 m up moves the scene -20 px and +10 px.
        transform = np.float32(((1.0, 0.0, -20.0), (0.0, 1.0, 10.0)))
        moved_frame = cv2.warpAffine(frame, transform, (480, 360))
        pose = estimator.update_frame(moved_frame, 2.0)
        self.assertTrue(pose.tracking)
        np.testing.assert_allclose(
            np.asarray(pose.position_m),
            np.asarray((0.10, -0.05, 0.0)),
            atol=0.005,
        )
        self.assertGreater(estimator.last_inliers, 100)

    def test_incremental_flow_keeps_absolute_original_world_pose(self):
        random = np.random.default_rng(11)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        for x, y in random.integers(
            (20, 20),
            (620, 340),
            size=(900, 2),
        ):
            cv2.circle(frame, (int(x), int(y)), 3, (255, 255, 255), -1)
        depth = np.full((360, 640), 2.0, dtype=np.float32)
        camera_matrix = np.array(
            ((400.0, 0.0, 319.5), (0.0, 400.0, 179.5), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        estimator = DepthAssistedVisualOdometry(camera_matrix)
        estimator.initialize(
            frame,
            depth,
            1.0,
            excluded_box=(270, 130, 100, 100),
        )
        pose = None
        # Each optical-flow step is only 10 px, but the final image is 80 px
        # from the reference. PnP must still report the absolute 0.40 m camera
        # displacement in the original metric world.
        for step in range(1, 9):
            transform = np.float32(
                ((1.0, 0.0, -10.0 * step), (0.0, 1.0, 0.0))
            )
            moved_frame = cv2.warpAffine(frame, transform, (640, 360))
            pose = estimator.update_frame(moved_frame, 1.0 + step * 0.05)
            self.assertTrue(pose.tracking)
            self.assertEqual(estimator.last_track_mode, "incremental")
        self.assertIsNotNone(pose)
        np.testing.assert_allclose(
            np.asarray(pose.position_m),
            np.asarray((0.40, 0.0, 0.0)),
            atol=0.015,
        )

    def test_team_four_column_packet_is_converted_to_si(self):
        sample = parse_imu_packet(
            "100,1000,-200,16000",
            MicrocontrollerClockSynchronizer(),
            received_at=12.5,
        )
        self.assertEqual(sample.timestamp, 12.5)
        self.assertFalse(sample.full_gyro)
        self.assertFalse(sample.sensor_timestamped)
        self.assertAlmostEqual(sample.gyro_rad_s[2], math.radians(0.875))
        self.assertAlmostEqual(sample.accel_m_s2[2], 9.5712904)

    def test_timestamped_six_axis_packet_preserves_si_values(self):
        clock = MicrocontrollerClockSynchronizer()
        sample = parse_imu_packet(
            "I,1000000,0.1,0.2,0.3,1.0,2.0,3.0",
            clock,
            received_at=20.0,
        )
        self.assertAlmostEqual(sample.timestamp, 20.0)
        self.assertEqual(sample.gyro_rad_s, (0.1, 0.2, 0.3))
        self.assertEqual(sample.accel_m_s2, (1.0, 2.0, 3.0))
        self.assertTrue(sample.full_gyro)
        self.assertTrue(sample.sensor_timestamped)

    def test_pose_history_interpolates_position_and_orientation(self):
        history = PoseHistory(maximum_gap_seconds=2.0)
        history.add(VioPose.identity(10.0))
        history.add(
            VioPose(
                timestamp=12.0,
                position_m=(2.0, 0.0, 0.0),
                quaternion_xyzw=(0.0, 0.0, 1.0, 0.0),
            )
        )
        middle = history.pose_at(11.0)
        self.assertIsNotNone(middle)
        self.assertEqual(middle.position_m, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(abs(middle.quaternion_xyzw[2]), math.sqrt(0.5))
        self.assertAlmostEqual(abs(middle.quaternion_xyzw[3]), math.sqrt(0.5))

    def test_pose_motion_reports_metric_translation_and_rotation(self):
        start = VioPose.identity(1.0)
        end = VioPose(
            timestamp=2.0,
            position_m=(0.0, 0.0, 2.0),
            quaternion_xyzw=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
        )
        translation, rotation = pose_motion(start, end)
        self.assertAlmostEqual(translation, 2.0)
        self.assertAlmostEqual(rotation, 90.0)

    def test_replay_aligns_recorded_time_to_first_camera_query(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "poses.csv"
            path.write_text(
                "timestamp,x,y,z,qx,qy,qz,qw\n"
                "5,0,0,0,0,0,0,1\n"
                "6,1,0,0,0,0,0,1\n",
                encoding="utf-8",
            )
            replay = ReplayVioPoseProvider.from_csv(path)
            self.assertEqual(replay.pose_at(100.0).position_m, (0.0, 0.0, 0.0))
            self.assertEqual(replay.pose_at(101.0).position_m, (1.0, 0.0, 0.0))

    def test_stationary_frames_and_imu_do_not_create_translation(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for y in range(30, 220, 30):
            for x in range(30, 300, 30):
                cv2.circle(frame, (x, y), 3, (255, 255, 255), -1)
        camera_matrix = np.array(
            ((300.0, 0.0, 159.5), (0.0, 300.0, 119.5), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        imu = ImuBuffer()
        estimator = VisualInertialOdometry(camera_matrix, imu)
        estimator.update_frame(frame, 10.0)
        for index in range(1, 11):
            imu.add(
                ImuSample(
                    timestamp=10.0 + index * 0.01,
                    gyro_rad_s=(0.0, 0.0, 0.0),
                    accel_m_s2=(0.0, 0.0, 9.80665),
                    full_gyro=False,
                    sensor_timestamped=False,
                )
            )
        pose = estimator.update_frame(frame, 10.11)
        self.assertLess(np.linalg.norm(pose.position_m), 1e-9)
        self.assertTrue(estimator.metric_translation_available)


if __name__ == "__main__":
    unittest.main()
