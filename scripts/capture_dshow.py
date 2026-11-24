"""One-shot DSHOW capture: save a frame from each selected camera index.

  python scripts/capture_dshow.py --tag before --idx 0,2

Saves data/cam_align/<tag>_cam<idx>.png. Use for mount-detection A/B captures.
"""
import argparse
from pathlib import Path

import cv2

OUT = Path("data/cam_align")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--idx", default="0,2")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for i in (int(x) for x in args.idx.split(",")):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ok, img = cap.read()
        cap.release()
        if not ok:
            print(f"cam{i}: FAIL")
            continue
        out = OUT / f"{args.tag}_cam{i}.png"
        cv2.imwrite(str(out), img)
        print("saved", out)


if __name__ == "__main__":
    main()
