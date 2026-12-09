#!/usr/bin/env python3
"""Validate custom-image detections before GDRN inference.

Checks bbox bounds/size and writes a clamped+optionally-expanded detections JSON.
Input format: {"img.png": [[x,y,w,h,obj_id], ...]}
"""

import argparse
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--detections', type=Path, required=True)
    p.add_argument('--image-width', type=int, required=True)
    p.add_argument('--image-height', type=int, required=True)
    p.add_argument('--expand', type=float, default=0.0, help='fractional expand per side (e.g. 0.15)')
    p.add_argument('--min-size', type=float, default=8.0)
    p.add_argument('--output', type=Path, default=Path('detections_checked.json'))
    return p.parse_args()


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def main():
    args = parse_args()
    dets = json.loads(args.detections.read_text())
    out = {}
    H, W = args.image_height, args.image_width

    for name, arr in dets.items():
        out[name] = []
        for d in arr:
            x, y, w, h = map(float, d[:4])
            obj_id = int(d[4]) if len(d) > 4 else -1

            cx, cy = x + 0.5 * w, y + 0.5 * h
            w *= (1.0 + 2.0 * args.expand)
            h *= (1.0 + 2.0 * args.expand)

            x1 = clamp(cx - 0.5 * w, 0.0, W - 1.0)
            y1 = clamp(cy - 0.5 * h, 0.0, H - 1.0)
            x2 = clamp(cx + 0.5 * w, 0.0, W - 1.0)
            y2 = clamp(cy + 0.5 * h, 0.0, H - 1.0)

            nw, nh = x2 - x1, y2 - y1
            if nw < args.min_size or nh < args.min_size:
                print(f"[WARN] skip tiny bbox in {name}: {[x,y,w,h,obj_id]} -> {[x1,y1,nw,nh,obj_id]}")
                continue

            out[name].append([round(x1, 3), round(y1, 3), round(nw, 3), round(nh, 3), obj_id])

    args.output.write_text(json.dumps(out, indent=2))
    print(f"Saved checked detections to: {args.output}")


if __name__ == '__main__':
    main()
