#!/usr/bin/env python3
"""Overlay an AgentSTAR run's match renders onto the original capture frames.

The harness renders one RGBA "match" image per keyframe from the known camera;
alpha-compositing it over that frame's source image is the overlay. Between
keyframes the previous overlay is held (poses only exist at keyframes).

Usage:
  overlay_run.py --run-dir runs/black_box_kf_... --capture captures/black_box \
                 --out out/blackbox_overlay --fps 10
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image


def latest_pass(run_dir: Path) -> Path | None:
    passes = sorted(run_dir.glob("iterations/*/renders/*"))
    for p in reversed(passes):
        if list(p.glob("match_*.png")):
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--capture", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--pass-dir", type=Path, default=None)
    args = ap.parse_args()

    layout = json.loads((args.run_dir / "layout.json").read_text())
    # layout.json records sandbox paths; the host copy is the capture we pass in.
    frames_dir = args.capture / "frames"
    if not frames_dir.is_dir():
        frames_dir = Path(layout["frames_dir"])
    stems = [Path(f).stem for f in layout["frames"]]

    pass_dir = args.pass_dir or latest_pass(args.run_dir)
    if pass_dir is None:
        print("no pass with match renders yet", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    overlay_dir = args.out / "frames"
    overlay_dir.mkdir(exist_ok=True)

    made = 0
    for stem in stems:
        render = pass_dir / f"match_{stem}.png"
        src = frames_dir / next((p.name for p in frames_dir.glob(f"{stem}.*")), f"{stem}.png")
        if not render.is_file() or not src.is_file():
            continue
        base = Image.open(src).convert("RGBA")
        over = Image.open(render).convert("RGBA").resize(base.size, Image.LANCZOS)
        Image.alpha_composite(base, over).convert("RGB").save(overlay_dir / f"{stem}.png")
        made += 1
    print(f"composited {made} keyframes from {pass_dir}")

    # Timeline: the capture frames are a strided subset of the source video;
    # one capture step = `step` video frames. Hold each overlay until the next.
    idxs = sorted(int(s) for s in stems)
    step = int(np.median(np.diff(idxs))) if len(idxs) > 1 else 1
    total = idxs[-1]
    video_frames = args.out / "video_frames"
    video_frames.mkdir(exist_ok=True)
    for name in ("original.png",):
        pass
    by_idx = {i: overlay_dir / f"{i:06d}.png" for i in idxs if (overlay_dir / f"{i:06d}.png").is_file()}
    current = None
    for i in idxs:  # pre-first-keyframe frames use the first overlay
        break
    for i in range(idxs[0], total + 1):
        if i in by_idx:
            current = by_idx[i]
        frame = current if current is not None else None
        if frame is None:
            continue
        target = video_frames / f"v{i:06d}.png"
        if not target.exists():
            shutil.copy2(frame, target)

    mp4 = args.out / "overlay.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
           "-pattern_type", "glob", "-i", str(video_frames / "v*.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4)]
    subprocess.run(cmd, check=True)
    print(f"step={step} wrote {mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
