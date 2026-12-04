import json
import unittest
from unittest.mock import Mock


class ReferenceReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util

        if any(importlib.util.find_spec(name) is None for name in ("gear_sonic", "numpy", "scipy", "zmq")):
            raise unittest.SkipTest("The native stream tests use the SONIC simulation environment")

    def test_protocol_v1_reorders_both_channels_by_name(self):
        import numpy as np
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import HEADER_SIZE
        from robot_control.sonic.scripts.reference_stream import G1_ISAACLab_ORDER, send_reference

        socket = Mock()
        names = G1_ISAACLab_ORDER[::-1]
        q = np.arange(29, dtype=np.float32)
        send_reference(socket, joint_names=names, joint_pos_rad=q, joint_vel_rad_s=-q,
                       root_quat_wxyz=[1, 0, 0, 0], first_frame=37)
        packet = socket.send.call_args.args[0]
        self.assertEqual(packet[:4], b"pose")
        header = json.loads(packet[4:4 + HEADER_SIZE].rstrip(b"\0"))
        self.assertEqual(header["v"], 1)
        offset = 4 + HEADER_SIZE
        fields = {}
        for field in header["fields"]:
            dtype = np.dtype({"f32": "<f4", "i64": "<i8"}[field["dtype"]])
            shape = tuple(field["shape"])
            values = np.frombuffer(packet, dtype, int(np.prod(shape)), offset)
            fields[field["name"]] = values.reshape(shape)
            offset += values.nbytes
        self.assertEqual(len(packet), offset)
        np.testing.assert_array_equal(fields["joint_pos"], q[None, ::-1])
        np.testing.assert_array_equal(fields["joint_vel"], -q[None, ::-1])
        np.testing.assert_array_equal(fields["body_quat_w"], [[1, 0, 0, 0]])
        np.testing.assert_array_equal(fields["frame_index"], [37])

    def test_irregular_timestamps_and_sign_equivalent_quaternions(self):
        import numpy as np
        from data_collection.scripts.replay import Episode, resample_episode

        times = np.array([0, 0.015, 0.035])
        channel = times[:, None]
        rotations = np.array([[1, 0, 0, 0], [-1, 0, 0, 0], [1, 0, 0, 0]])
        episode = Episode("measured", times, ("test_joint",), channel, channel * 2, rotations)
        q, dq, quat = resample_episode(episode)
        np.testing.assert_allclose(q[:, 0], [0, 0.02, 0.035])
        np.testing.assert_allclose(dq, 2 * q)
        np.testing.assert_allclose(quat, np.tile([1, 0, 0, 0], (3, 1)))
