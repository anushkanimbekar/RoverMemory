"""Run with the simulator Python: python tools/test_depth_mask.py. No simulator is launched."""
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

# Load observations.py alone: the navigation mdp package needs a running Isaac Sim app.
_spec = importlib.util.spec_from_file_location(
    "nav_observations", Path(__file__).parents[1] / "rover_envs/envs/navigation/mdp/observations.py")
observations = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(observations)


def env_with_depth(depth):
    return NS(scene=NS(sensors={"tiled_camera": NS(data=NS(output={"depth": depth}))}))


class DepthMaskTests(unittest.TestCase):
    def setUp(self):
        self.depth = torch.full((2, 64, 64, 1), 5.0)
        self.depth[0, 0, 0, 0] = float("inf")
        self.depth[0, 0, 1, 0] = float("nan")
        self.depth[1, 60, 25, 0] = 0.4  # own-body pixel, close to the camera

    def test_unmasked_depth_normalized_with_no_hits_far(self):
        out = observations.normalized_depth(env_with_depth(self.depth)).view(2, 64, 64)
        self.assertEqual(out.shape, (2, 64, 64))
        self.assertEqual(out[0, 0, 0].item(), 1.0)
        self.assertEqual(out[0, 0, 1].item(), 1.0)
        self.assertAlmostEqual(out[1, 60, 25].item(), .04, places=6)
        self.assertAlmostEqual(out[1, 10, 10].item(), .5)

    def test_own_body_box_is_constant_and_rest_untouched(self):
        r0, r1, c0, c1 = observations.OWN_BODY_MASK_64
        out = observations.normalized_depth(env_with_depth(self.depth), own_body_mask=(r0, r1, c0, c1),
                                            mask_value=0.0).view(2, 64, 64)
        self.assertTrue(torch.all(out[:, r0:r1, c0:c1] == 0.0))
        outside = torch.ones(64, 64, dtype=torch.bool)
        outside[r0:r1, c0:c1] = False
        self.assertTrue(torch.allclose(out[1][outside], torch.full_like(out[1][outside], .5)))
        self.assertAlmostEqual(self.depth[1, 60, 25, 0].item(), 0.4, places=6)  # sensor buffer not modified in place
        # Measured body pixels (rows 56-63, cols 22-32) lie inside the box with a 1-pixel margin.
        self.assertTrue(r0 <= 55 and r1 >= 64 and c0 <= 21 and c1 >= 33)

    def test_mask_rejects_other_resolutions(self):
        with self.assertRaisesRegex(ValueError, "64x64"):
            observations.normalized_depth(env_with_depth(torch.ones(1, 32, 32, 1)),
                                          own_body_mask=observations.OWN_BODY_MASK_64)


if __name__ == "__main__":
    unittest.main()
