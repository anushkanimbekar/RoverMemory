# Depth-camera PPO baseline

`AAURoverEnvDepth-v0` uses an upright 64 x 64 simulated depth camera.
It is not stereo reconstruction: the simulator supplies metric depth directly.
Depth is clipped to 0–10 metres, divided by 10, and flattened after five inputs:
previous action (2), goal distance, goal bearing, and desired heading error.
Missing/positive-infinite depth maps to the far limit. No RGB or height map enters the policy.

The actor and critic each have a trainable depth CNN and a feedforward MLP.
There is no recurrent memory. The camera keeps the corrected RGB camera pose and
field of view; the resolution and modality differ from the RGB baseline.

## Run inside the training container

```bash
cd /workspace/rlroverlab
python examples/02_training/train.py --task AAURoverEnvDepth-v0 \
  --num_envs 64 --steps 100000 --checkpoint-interval 5000 --seed 42 --viz none
```

This collects 6.4 million transitions with 3,840 transitions per PPO rollout.
The former four-rover camera runs collected 400,000 transitions. This run changes
both observation/encoder and experience budget; it does not isolate depth's benefit.
The CLI seed currently seeds SKRL after environment creation, so it does not ensure
identical initial terrain sampling across launches.

Logs: `logs/skrl/rover_ppo_depth/<run>/`.

## Local hardware benchmark (RTX 5090, 32 GB)

Short 120-step runs, including two PPO updates, completed with 16, 32 and 64 rovers.
16 rovers: approximately 126 transitions/s; 64: approximately 426 transitions/s.
128 rovers exhausted GPU memory during renderer setup and the failed process was stopped.
64 was selected. Short-run throughput is an estimate, not a long-run guarantee.
Logs are saved as `logs/depth_benchmark_<count>.log`.

## Depth preview

```bash
python examples/03_inference/eval.py --task AAURoverEnvDepth-v0 \
  --num_envs 1 --checkpoint PATH_TO_CHECKPOINT --steps 200 --viz none \
  --camera-data-type depth --camera-output-dir outputs/depth_preview
```

PNG and GIF previews use dark for near surfaces and bright for far/no-hit pixels.
They are visualization images; the policy receives floating-point normalized depth.

## Model checks

```bash
python tools/test_depth_policy.py
```

Checks that the CNN receives exactly the depth slice, depth affects actions and
values, gradients reach the CNN, and incompatible image dimensions are rejected.
