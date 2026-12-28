from contextlib import ExitStack
import os
import sys
import unittest

import numpy as np

try:
    import mujoco
    from execution_backend.sim.scripts.scene_renderer import ReplayScene
except ImportError as error:
    if "EGL" not in str(error) and "OpenGL" not in str(error):
        raise
    raise unittest.SkipTest(f"OpenGL unavailable: {error}") from error


class RendererTests(unittest.TestCase):
    def test_snapshot_survives_next_frame(self):
        if getattr(mujoco, "GLContext", None) is None:
            self.skipTest("MuJoCo OpenGL support is disabled")
        backend = os.environ.get("MUJOCO_GL", "").lower()
        if sys.platform.startswith("linux") and backend in ("", "glfw") and not os.getenv("DISPLAY"):
            self.skipTest("GLFW needs a display on Linux; use MUJOCO_GL=egl for headless rendering")
        scene = ReplayScene("execution_backend/sim/scenes/g1_visitor.xml")
        roots = np.array([[x, 0, .8, 1, 0, 0, 0] for x in (0, 1)])
        poses = scene.joint_trajectory_to_qpos(roots, [], np.empty((2, 0)))
        with ExitStack() as stack:
            try:
                renderer = stack.enter_context(scene.open_renderer(width=160, height=128))
            except (mujoco.FatalError, RuntimeError) as error:
                if not any(term in str(error).lower() for term in ("opengl", "gladloadgl", "egl context")):
                    raise
                self.skipTest(f"Cannot create OpenGL context: {error}")
            renderer.set_pose(poses[0], (2, 2, 0))
            position, rotation = renderer.body_pose("pelvis")
            renderer.set_pose(poses[1], (2, 2, 0))

            np.testing.assert_allclose(position, roots[0, :3])
            np.testing.assert_allclose(rotation, np.eye(3))
            self.assertEqual(renderer.body_pose("pelvis")[0][0], 1)
            with self.assertRaises(KeyError):
                renderer.body_pose("unknown_body")
