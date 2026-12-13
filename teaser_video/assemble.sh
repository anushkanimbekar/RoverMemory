#!/bin/bash
# Encode teaser_video/build/ (from build_frames.py) into teaser_video/teaser.mp4.
# Needs ffmpeg with libx264; on this machine run it inside the rover-lab-base container:
#   docker exec rover-lab-base bash /workspace/rlroverlab/teaser_video/assemble.sh
# Optional narration: put narration.m4a (or .mp3/.wav) next to this script and it is mixed in.
set -euo pipefail
cd "$(dirname "$0")"
B=build
PY=$(command -v python3 || echo /isaac-sim/kit/python/bin/python3)
FPS=$($PY -c "import json;print(json.load(open('$B/segments.json'))['fps'])")
rm -rf $B/clips && mkdir -p $B/clips
: > $B/clips/list.txt
$PY - "$B" <<'PY' | while IFS='|' read -r name kind src secs; do
import json, sys
b = sys.argv[1]
for s in json.load(open(f"{b}/segments.json"))["segments"]:
    kind, src = ("still", s["still"]) if "still" in s else ("frames", s["frames"])
    print(f'{s["name"]}|{kind}|{src}|{s["seconds"]:.3f}')
PY
  out=$B/clips/$name.mp4
  fade="fade=t=in:st=0:d=0.35,fade=t=out:st=$($PY -c "print(max($secs-0.35,0))"):d=0.35,format=yuv420p"
  if [ "$kind" = still ]; then
    ffmpeg -nostdin -loglevel error -y -loop 1 -framerate $FPS -t $secs -i $B/$src -vf "$fade" \
      -c:v libx264 -preset medium -crf 18 -r $FPS $out
  else
    ffmpeg -nostdin -loglevel error -y -framerate $FPS -i $B/$src/%05d.png -vf "$fade" \
      -c:v libx264 -preset medium -crf 18 -r $FPS $out
  fi
  echo "file '$name.mp4'" >> $B/clips/list.txt
  echo "[video] $name ($secs s)"
done
ffmpeg -nostdin -loglevel error -y -f concat -safe 0 -i $B/clips/list.txt -c copy $B/silent.mp4
audio=$(ls narration.* 2>/dev/null | head -1 || true)
if [ -n "$audio" ]; then
  ffmpeg -nostdin -loglevel error -y -i $B/silent.mp4 -i "$audio" -c:v copy -c:a aac -b:a 160k -shortest teaser.mp4
  echo "[video] teaser.mp4 with narration from $audio"
else
  cp $B/silent.mp4 teaser.mp4
  echo "[video] teaser.mp4 (no narration file found; silent)"
fi
