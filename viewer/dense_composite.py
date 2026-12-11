#!/usr/bin/env python3
"""Composite dense (per-frame) match renders onto their source frames -> 30 fps mp4."""
import argparse
import subprocess
from pathlib import Path

from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--audio", type=Path, default=None)
    ap.add_argument("--stills", type=int, default=6)
    args = ap.parse_args()

    src = sorted(args.frames.glob("*.png"))
    composed = args.out / "frames"
    composed.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in src:
        r = args.renders / f"match_{p.stem}.png"
        if not r.is_file():
            continue
        base = Image.open(p).convert("RGBA")
        over = Image.open(r).convert("RGBA").resize(base.size, Image.LANCZOS)
        Image.alpha_composite(base, over).convert("RGB").save(composed / p.name, compress_level=1)
        n += 1
    print(f"composited {n} frames")

    stills = args.out / "stills"
    stills.mkdir(exist_ok=True)
    files = sorted(composed.glob("*.png"))
    for f in files[:: max(1, len(files) // args.stills)][: args.stills]:
        Image.open(f).save(stills / f.name)

    out = args.out / "overlay_30fps.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-framerate", str(args.fps), "-pattern_type", "glob", "-i", str(composed / "*.png")]
    if args.audio and args.audio.is_file():
        cmd += ["-i", str(args.audio), "-map", "0:v:0", "-map", "1:a:0", "-shortest",
                "-c:a", "aac", "-b:a", "96k"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
