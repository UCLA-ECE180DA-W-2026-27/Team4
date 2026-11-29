"""Geometry tests for fixed-world VIO target reprojection."""

import unittest

import numpy as np

from hand_object_detection.target_projection import FixedWorldTarget
from hand_object_detection.vio_pose import VioPose


class TestTargetProjection(unittest.TestCase):

    def setUp(self):
        self.camera_matrix = np.asarray(
            ((100.0, 0.0, 100.0), (0.0, 100.0, 75.0), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        self.box = (80, 55, 40, 40)
        self.capture_pose = VioPose.identity(1.0)
        self.target = FixedWorldTarget.from_detection(
            self.box,
            2.0,
            self.camera_matrix,
            self.capture_pose,
        )

    def test_identity_pose_reproduces_original_box(self):
        projected = self.target.project(
            VioPose.identity(2.0),
            self.camera_matrix,
            200,
            150,
        )
        self.assertIsNotNone(projected)
        self.assertEqual(projected.box, self.box)
        self.assertAlmostEqual(projected.depth_m, 2.0)
        self.assertAlmostEqual(projected.area_scale, 1.0)

    def test_forward_camera_motion_enlarges_box_and_radius_scale(self):
        # The camera advances one meter toward a target initially two meters
        # away, so the projected width and height double.
        moved_pose = VioPose(
            timestamp=2.0,
            position_m=(0.0, 0.0, 1.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        projected = self.target.project(
            moved_pose,
            self.camera_matrix,
            200,
            150,
        )
        self.assertIsNotNone(projected)
        self.assertEqual(projected.box, (60, 35, 80, 80))
        self.assertAlmostEqual(projected.depth_m, 1.0)
        self.assertAlmostEqual(projected.area_scale, 2.0)

    def test_camera_motion_right_moves_target_left(self):
        moved_pose = VioPose(
            timestamp=2.0,
            position_m=(0.2, 0.0, 0.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        projected = self.target.project(
            moved_pose,
            self.camera_matrix,
            200,
            150,
        )
        self.assertIsNotNone(projected)
        self.assertEqual(projected.box, (70, 55, 40, 40))

    def test_out_of_view_target_is_preserved_but_not_projected(self):
        moved_pose = VioPose(
            timestamp=2.0,
            position_m=(10.0, 0.0, 0.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        self.assertIsNone(
            self.target.project(
                moved_pose,
                self.camera_matrix,
                200,
                150,
            )
        )


if __name__ == "__main__":
    unittest.main()
