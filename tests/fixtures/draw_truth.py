"""Render a frame's ground-truth boxes to .cache/truth-<frame>.jpg for checking by eye.

Usage: python tests/fixtures/draw_truth.py gso_toys-wrist
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
ROOT = HERE.parents[1]

stem = sys.argv[1]
img = Image.open(HERE / "frames" / f"{stem}.jpg").convert("RGB")
draw = ImageDraw.Draw(img)
for i, o in enumerate(json.loads((HERE / "truth" / f"{stem}.json").read_text())["objects"]):
    draw.rectangle(o["box"], outline="red", width=3)
    draw.text((o["box"][0] + 4, o["box"][1] + 4), f"{i} {o['name']}", fill="yellow")
out = ROOT / ".cache" / f"truth-{stem}.jpg"
out.parent.mkdir(exist_ok=True)
img.save(out)
print(out)
