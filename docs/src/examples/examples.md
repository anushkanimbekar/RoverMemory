
We provide a number of examples on how to use the suite, these can be found in the examples directory. Below we show how to run the files.
## Training a new agent
In the example we show how to train a new agent using the suite:
```bash
# Run training script or evaluate pre-trained policy
cd examples/02_training/train.py
python train.py --task="AAURoverEnv-v0" --num_envs=128
python train.py --task="AAURoverEnvSimple-v0" --num_envs=128
```
## Using pre-trained agent
```bash
# Run training script or evaluate pre-trained policy
cd examples/03_inference
python eval.py --task="AAURoverEnv-v0" --num_envs=32
python eval.py --task="AAURoverEnvSimple-v0" --num_envs=32
```
### Checkpoints trained before the input fixes

Two fixes in October 2026 changed what a policy observes: the encoder observation
slice (it used to pass the last navigation input to the encoder and drop the final
height-scan/feature value) and the mast camera orientation (images used to be upside
down). Checkpoints trained before them need the old layout:

- `eval.py --legacy-inputs auto` (default) enables it only for a task's bundled
  `best_agent_*.pt`, which was trained upstream with the old layout.
- `--legacy-inputs on` for your own pre-fix checkpoints; `off` to force the new layout.
- `train.py --legacy-inputs` when resuming a pre-fix checkpoint.

Depth models were always trained with the corrected layout and reject the flag.

## Recording data
```bash
# Run training script or evaluate pre-trained policy
cd examples/03_inference
python eval.py --task="AAURoverEnv-v0" --num_envs=32 --dataset_name="dataset_name" --dataset_dir="../../datasets"
python eval.py --task="AAURoverEnvSimple-v0" --num_envs=32 --dataset_name="dataset_name" --dataset_dir="../../datasets"
```

See [Dataset Recordings](../dataset_recordings.md) for the legacy
robomimic-style HDF5 format and the optimized RGB-D format.
