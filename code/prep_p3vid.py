"""prep_p3vid.py - KITTI-MOTS frames + OXTS ego-motion -> data/kmots_vid.npz (video SSL input). CPU, a few minutes.

    python p3/prep_p3vid.py
For each training sequence 0000-0020: image_02 frames (the KITTI-MOTS copy) resized to 64 x 192 RGB (uint8), and
per frame the OXTS forward speed vf (m/s) and yaw rate wz (rad/s) - the clip-probe targets.
"""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, Run  # noqa: E402

IMG = Path(os.environ.get("P1_KMIMG", "<data_root>/OD_MOT/home/Physical_AI/datasets/KITTI_MOTS/training/image_02"))
OXTS = Path(os.environ.get("P3_DS", "<data_root>/Physical_AI/datasets")) / "KITTI_tracking" / "training" / "oxts"
H, W = 64, 192


def main():
    out, n = {}, 0
    for s in range(21):
        seq = f"{s:04d}"
        files = sorted((IMG / seq).glob("*.png"))
        ox = OXTS / f"{seq}.txt"
        if not files or not ox.exists():
            continue
        o = np.loadtxt(ox, ndmin=2)
        k = min(len(files), len(o))
        out[f"f_{seq}"] = np.stack([np.asarray(Image.open(f).convert("RGB").resize((W, H), Image.BILINEAR))
                                    for f in files[:k]])
        out[f"m_{seq}"] = o[:k][:, [8, 19]].astype(np.float32)                    # vf, wz
        n += k
    if not out:
        sys.exit(f"STOP: no sequences under {IMG} with OXTS under {OXTS}")
    np.savez_compressed(DATA / "kmots_vid.npz", **out)
    Run("prep_p3vid", "PREP", "prep", 60).finish("pass", "frames written", "frames", n,
                                                 notes=f"{len(out) // 2} sequences, 64 x 192 RGB + OXTS vf / wz")
    print(f"PREP: OK {len(out) // 2} sequences, {n} frames -> {DATA / 'kmots_vid.npz'}")


if __name__ == "__main__":
    main()
