"""Crop + Nx zoom a region with an original-pixel coordinate grid, for precise
tip-center measurement.

  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/zoom_grid.py \
      --img data/cam_align/home_wrist.png --box 170,395,345,480 --scale 6
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path("data/cam_align")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--box", required=True, help="u0,v0,u1,v1 original px")
    ap.add_argument("--scale", type=int, default=6)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    u0, v0, u1, v1 = (int(x) for x in args.box.split(","))
    s = args.scale

    im = Image.open(args.img).convert("RGB")
    crop = im.crop((u0, v0, u1, v1))
    out = Image.new("RGB", (crop.width * s, crop.height * s))
    out.paste(crop.resize((crop.width * s, crop.height * s), Image.LANCZOS), (0, 0))
    d = ImageDraw.Draw(out)
    # grid every 20 original px, labels every 40
    u = u0 - u0 % 20 + 20
    while u < u1:
        x = (u - u0) * s
        d.line([(x, 0), (x, out.height)], fill=(255, 255, 0), width=1)
        if u % 40 == 0:
            d.text((x + 2, 2), str(u), fill=(255, 255, 0))
        u += 20
    v = v0 - v0 % 20 + 20
    while v < v1:
        y = (v - v0) * s
        d.line([(0, y), (out.width, y)], fill=(255, 255, 0), width=1)
        if v % 40 == 0:
            d.text((2, y + 2), str(v), fill=(255, 255, 0))
        v += 20
    path = OUT / f"grid_{args.tag}.png"
    out.save(path)
    print("saved", path, out.size)


if __name__ == "__main__":
    main()
