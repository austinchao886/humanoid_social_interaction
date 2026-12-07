"""Exercise the SONIC manager handshake without starting a controller."""
import importlib.util
import unittest
from unittest.mock import Mock


@unittest.skipUnless(importlib.util.find_spec("gear_sonic"), "Requires the SONIC environment")
class SonicSimSessionTests(unittest.TestCase):
    def setUp(self):
        from robot_control.sonic.scripts.sim_session import SonicSimSession

        self.child = Mock()
        self.child.poll.return_value = None
        self.stream = Mock()
        self.log = Mock()
        self.session = SonicSimSession(self.child, self.stream, self.log)

    def test_waits_advance_physics_and_accept_split_messages(self):
        held_step = Mock()
        free_step = Mock()
        self.log.read.side_effect = [
            "", "Init Do", "ne", "", "transitioning to CONTROL",
            "", "ZMQ streaming enabled",
        ]

        self.session.wait_initialized(held_step)
        self.session.enter_control(held_step)
        self.session.enable_streaming(free_step)

        self.assertEqual(held_step.call_count, 3)
        free_step.assert_called_once_with()
        self.assertGreaterEqual(self.stream.send.call_count, 2)

    def test_request_planner_keeps_the_running_controller(self):
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message

        self.session.request_planner()

        self.stream.send.assert_called_once_with(build_command_message(False, False, True))
        self.child.terminate.assert_not_called()

    def test_next_status_in_same_read_is_preserved(self):
        advance = Mock()
        self.log.read.side_effect = ["Init Done\ntransitioning to CONTROL\n", ""]
        self.session.wait_initialized(advance)
        self.session.enter_control(advance)
        advance.assert_not_called()

    def test_failed_tracker_stops_wait_before_stepping(self):
        advance = Mock()
        self.child.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "SONIC exited"):
            self.session.enable_streaming(advance)
        advance.assert_not_called()
