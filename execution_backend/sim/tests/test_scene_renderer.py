import unittest

import numpy as np

from execution_backend.sim.scripts.scene_renderer import ReplayScene


class RendererTests(unittest.TestCase):
    def test_snapshot_survives_next_frame(self):
        scene = ReplayScene("execution_backend/sim/scenes/g1_visitor.xml")
        roots = np.array([[x, 0, .8, 1, 0, 0, 0] for x in (0, 1)])
        poses = scene.joint_trajectory_to_qpos(roots, [], np.empty((2, 0)))
        with scene.open_renderer(width=160, height=128) as renderer:
            renderer.set_pose(poses[0], (2, 2, 0))
            position, rotation = renderer.body_pose("pelvis")
            renderer.set_pose(poses[1], (2, 2, 0))

            np.testing.assert_allclose(position, roots[0, :3])
            np.testing.assert_allclose(rotation, np.eye(3))
            self.assertEqual(renderer.body_pose("pelvis")[0][0], 1)
            with self.assertRaises(KeyError):
                renderer.body_pose("unknown_body")
