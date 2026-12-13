"""Save the terrain heightmap and rock mask (teaser_video/terrain_map.npz) used to draw the video's maps.

Run once with the simulator Python, from the repository root:
    /isaac-sim/python.sh teaser_video/export_terrain_map.py --out teaser_video/terrain_map.npz --viz none
"""
import argparse, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.enable_cameras = True
sys.argv = [sys.argv[0]]
app = AppLauncher(args).app
import gymnasium as gym, numpy as np
from isaaclab_tasks.utils import parse_env_cfg
import rover_envs.envs.navigation.robots  # noqa: F401
task = "AAURoverEnvDepthObstacleShapedIsolatedHeldoutSmallNoLowRocks-v0"
env = gym.make(task, cfg=parse_env_cfg(task, device="cuda:0", num_envs=1))
t = env.unwrapped.scene.terrain._terrainManager
hm = t._heightmap_manager
np.savez_compressed(args.out, heights=np.asarray(hm.heightmap), rocks=np.asarray(t.rock_mask),
                    min_x=hm.min_x, min_y=hm.min_y, resolution=hm.resolution_in_m)
print("[MAP] saved", np.asarray(hm.heightmap).shape)
env.close(); app.close()
