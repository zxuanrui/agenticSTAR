#!/usr/bin/env python3
"""Dense (30 fps) per-frame overlay for a finished AgentSTAR run.

Keyframe poses live in mesh/pose.json and are relative to each frame's camera.
Between keyframes the object's camera-relative pose is interpolated (quaternion
slerp + translation lerp), so every source frame gets its own render instead of
holding the previous keyframe.

Inputs:
  --run-dir    finished run (mesh/pose.json, scene.py, layout.json)
  --src-frames dir of dense PNG frames (same geometry as the capture frames),
               named NNNNNN.png in temporal order
  --capture    the capture the run was built from (cameras.npz, K)
  --out        output dir (renders, overlay frames, mp4)

The mapping between the capture's keyframe names and the dense frames is found
by an explicit --map "capture_frame=dense_index,..." or by assuming the capture
frames are a stride-3 subset starting at the given --first-index.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def slerp(q0, q1, t):
    q0 = np.asarray(q0, dtype=np.float64); q1 = np.asarray(q1, dtype=np.float64)
    q0 /= np.linalg.norm(q0); q1 /= np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        out = q0 + t * (q1 - q0)
        return (out / np.linalg.norm(out)).tolist()
    theta = math.acos(max(-1.0, min(1.0, dot)))
    return ((math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / math.sin(theta)).tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--src-frames", required=True, type=Path)
    ap.add_argument("--capture", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--first-index", type=int, default=2,
                    help="dense frame index (1-based) of the capture's first frame")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N frames")
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    dense = sorted(p.name for p in args.src_frames.glob("*.png"))
    n_dense = len(dense)
    pose = json.loads((args.run_dir / "mesh" / "pose.json").read_text())
    cap_frames = list(pose["frames"].keys())

    # dense index (0-based) for every capture keyframe
    def dense_index(cap_i: int) -> int:
        return (args.first_index - 1) + cap_i * args.stride

    anchors = []
    for i, name in enumerate(cap_frames):
        d = dense_index(i)
        if 0 <= d < n_dense:
            anchors.append((d, pose["frames"][name]))
    print(f"anchors: {len(anchors)} of {len(cap_frames)}; dense frames: {n_dense}")

    # per-dense-frame interpolated pose
    frames = []
    a = np.array([x[0] for x in anchors])
    for d in range(n_dense):
        if d <= a[0]:
            src = anchors[0][1]
        elif d >= a[-1]:
            src = anchors[-1][1]
        else:
            j = int(np.searchsorted(a, d, side="right") - 1)
            d0, e0 = anchors[j]; d1, e1 = anchors[j + 1]
            t = (d - d0) / max(1, (d1 - d0))
            p0, p1 = e0["object_pose"], e1["object_pose"]
            src = {"object_pose": {
                "quaternion": slerp(p0["quaternion"], p1["quaternion"], t),
                "translation": list(np.array(p0["translation"]) * (1 - t) + np.array(p1["translation"]) * t),
                "scale": p0["scale"],
            }, "joints": e0.get("joints", {})}
        frames.append((dense[d][:-4], src))

    # dense tracking: every frame shares the capture intrinsics; the c2w seed is
    # the nearest keyframe's (unused once a pose is authored).
    cam = np.load(args.capture / "tracking" / "cameras.npz")
    c2w_k, K, size = cam["c2w"], cam["intrinsics"], cam["size"]
    idx = np.clip(np.searchsorted(a, np.arange(n_dense), side="left") - 0, 0, len(a) - 1)
    nearest = np.clip(idx, 0, len(c2w_k) - 1)
    track = args.out / "tracking"
    track.mkdir(parents=True, exist_ok=True)
    np.savez(track / "cameras.npz", c2w=c2w_k[nearest], intrinsics=K[nearest], size=size)
    (track / "keyframes.json").write_text(json.dumps([
        {"view": i, "frame_index": i, "frame_name": f"{d}",
         "time_s": round(i / 30.0, 4)}
        for i, d in enumerate(dense)
    ]))

    # dense scene: same geometry, FRAMES = interpolated poses
    scene_src = (args.run_dir / "scene.py").read_text()
    keep = []
    for line in scene_src.splitlines():
        if line.startswith(("FRAMES", "FRAMES ")):
            break
        keep.append(line)
    head = "\n".join(keep)
    lines = [head, "FRAMES = {"]
    for name, e in frames:
        p = e["object_pose"]
        q = ", ".join(f"{v:.9f}" for v in p["quaternion"])
        t = ", ".join(f"{v:.9f}" for v in p["translation"])
        lines.append(f'    "{name}.png": {{"moved": True, "pose": {{"quaternion": ({q}), '
                     f'"translation": ({t})}}}},')
    lines.append("}")
    scene = args.run_dir / "scene_dense_overlay.py"  # textures/ resolve beside it
    scene.write_text("\n".join(lines))
    first = dense[0][:-4]
    print(f"scene: {scene} (frames {dense[0]}..{dense[-1]})")

    render_root = args.out / "renders"
    if not args.skip_render:
        names = list(dense)  # include the extension: render.sh matches by name
        if args.limit:
            names = names[: args.limit]
        cmd = ["bash", str(ROOT / "harness" / "render.sh"), str(scene), str(render_root),
               "--views", "match", "--frames", ",".join(names),
               "--ref-frame", dense[0],
               "--match-res", str(args.src_frames / dense[0]),
               "--tracking", str(track),
               "--engine", "BLENDER_EEVEE_NEXT", "--samples", str(args.samples)]
        env = {"BLENDER": str(ROOT / ".runtime" / "blender" / "blender"),
               "PATH": f"{ROOT}/.runtime/blender:{ROOT}/.runtime/bin:" + __import__("os").environ["PATH"]}
        print("rendering...", flush=True)
        r = subprocess.run(cmd, env=env)
        if r.returncode != 0:
            print("render failed", file=sys.stderr)
            return r.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
