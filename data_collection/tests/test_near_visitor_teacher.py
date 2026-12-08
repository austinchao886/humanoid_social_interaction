import math
import unittest

from data_collection.scripts.near_visitor_teacher import HandoverFrame


class NearTurnTest(unittest.TestCase):
    def test_left_and_right_are_relative_to_initial_pelvis(self):
        yaw = 1.25
        controller = HandoverFrame(yaw)
        for angle in [-math.pi / 6, math.pi / 6]:
            offset = [0.95 * math.cos(yaw + angle), 0.95 * math.sin(yaw + angle)]
            mode, direction, facing, speed = controller.near_turn(0, 50, yaw, offset)
            self.assertAlmostEqual(math.atan2(direction[1], direction[0]), angle)
            self.assertAlmostEqual(math.atan2(facing[1], facing[0]), 1.32 * angle)
            self.assertEqual((mode, speed), (1, 0.22))

    def test_stop_translation_and_keep_facing(self):
        controller = HandoverFrame(0)
        self.assertEqual(controller.near_turn(19, 50, 0, [1, 0])[0], 1)
        mode, move, facing, speed = controller.near_turn(20, 50, 0, [1, 0])
        self.assertEqual((mode, move, speed), (0, [0, 0, 0], 0))
        self.assertEqual(facing, [1, 0, 0])
