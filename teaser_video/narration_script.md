# Teaser video narration (3:07)

Read at a normal pace (about 150 words per minute). Each block matches one segment of `teaser.mp4`.

| Time | Segment | Narration |
|---|---|---|
| 0:00–0:07 | Title | Hi, I'm Anushka Nimbekar. This project asks: does a depth-only rover need memory to avoid rocks? |
| 0:07–0:23 | Motivation | The rover sees only a small 64 by 64 depth image, about ten meters ahead. To get around a rock it has to turn, and the rock can leave the image. So I expected a policy with memory to do better than one that sees only the current frame. |
| 0:23–0:42 | Task | I built the task in RLRoverLab, in Isaac Sim, with the AAU Mars rover. Every route has a rock blocking the straight line to the goal. The policy gets the depth image and the goal direction, but no map. Training uses one part of the map, and testing uses 256 fixed routes from a part it never saw. |
| 0:42–0:58 | Policies | I compared three policies trained with PPO. They share the same encoder, output head, reward and training budget. The only difference is memory: none, an LSTM, or a gated LSTM that learns how much of its memory to use. |
| 0:58–1:13 | Route clip 1 | Here are the three policies on the same held-out route. The depth image at the bottom is all the policy sees. The feedforward and gated policies drive around the rock and reach the goal. The LSTM drives into it. |
| 1:13–1:31 | Route clip 2 | On a second route, the feedforward policy goes around the rock, reaches the goal, and then turns in place to match the required heading. The gated policy also succeeds. The LSTM collides again. These are single examples; the numbers come from the full test set. |
| 1:31–1:48 | Step 1 | Step one: memory did not help. On 256 test routes, the feedforward policy succeeded 77 percent of the time, against 65 percent for the LSTM, a significant difference. Early on, memory looked essential, but that was because my first PPO runs stopped exploring. An entropy bonus fixed it. |
| 1:48–2:01 | Step 2 | Step two: I let the policy choose how much memory to use. The gated policy landed in between, at 72 percent, and its gate stayed near an even mix. |
| 2:01–2:16 | Step 3 | Step three: maybe the task was too hard. On an easier version, every policy improved, but the order stayed the same: 89 percent for feedforward, 84 for gated, and 76 for the LSTM. |
| 2:16–2:28 | Training curves | The training curves show that the memory policies learn faster at first, but become unstable later, while the feedforward policy keeps improving and stays steady. |
| 2:28–2:47 | Step 4 | Step four: do they use their memory at all? I reset or shuffled the hidden state at every step during testing. The LSTM scored exactly the same with its memory erased, so its memory added nothing. The gated policy did depend on its memory, but it still scored below the feedforward policy. |
| 2:47–3:02 | Conclusion | So for a single rock, with the goal direction given at every step, the current frame is enough. Next, I'll build tasks that really need memory, like several rocks or a narrower view, and train with more seeds. |
| 3:02–3:07 | End | Thanks for watching. |

## Adding the narration

Either:

- Open `teaser.mp4` in any video editor (Clipchamp, iMovie, DaVinci Resolve, CapCut), record a voiceover while it plays, and export; or
- Record the narration as one audio file, save it as `teaser_video/narration.m4a` (or `.mp3`/`.wav`), and rebuild:

```bash
docker exec rover-lab-base bash /workspace/rlroverlab/teaser_video/assemble.sh
```

## Rebuilding the video from scratch

```bash
python3 teaser_video/build_frames.py                                  # frames and slides -> teaser_video/build/
docker exec rover-lab-base bash /workspace/rlroverlab/teaser_video/assemble.sh   # -> teaser_video/teaser.mp4
```

The rover clips are fresh rollouts of the best checkpoints on held-out validation routes 14 and 0 of the easier
task, recorded earlier with `examples/03_inference/record_trajectories.py`. `terrain_map.npz` holds the terrain
heightmap and rock mask exported once from the simulator with `export_terrain_map.py`.
