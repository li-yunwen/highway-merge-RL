"""Draw the two left-lane starts on held-out dense road 1925.

From Highway: python3 -B report/05_final_report/scripts/goal_paired_1925.py --out-dir report/05_final_report/assets
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
from xml.etree import ElementTree as ET

from goal_sequences import ROOT, SEED
from replay_art import ASSETS, SVG, XLINK, render
from task import car, label

HERE = Path(__file__).resolve().parent
W, H = 516, 75
FRAME = 113
LANE = 12.192
SX, SY = 1.5926, LANE / 3.5
# One camera per time, shared by both commands. Distances are in metres.
XMIN = (-17.4, -9, 18.45, 30.03)
COLUMNS = (0, 167, 285, 403)
HIGH = 16.5
LOW = H - HIGH
GOLD = "#ffca56"

# IDs are lane and persistent simulator queue slot, never proximity ranks.
# Body, highlight, side, shadow and outline in the Fig. 1 paint gradients.
PALETTE = {
    "Right-10": ("#f1f3f4", "#ffffff", "#dde4e7", "#a4b0b8", "#5f7079"),
    "Right-11": ("#27a8ef", "#8cddff", "#1488d0", "#126397", "#083b60"),
    "Right-12": ("#eee579", "#fff8bb", "#cebd51", "#99882a", "#635414"),
    "Left-15": ("#ec5661", "#ff9b9d", "#d73a48", "#a62634", "#681624"),
    "Left-16": ("#52d59d", "#a1f4cc", "#2dad7a", "#217958", "#0d4837"),
    "Left-17": ("#bb93ef", "#e2ccff", "#966bce", "#73529f", "#49326b"),
}


def paint_defs():
    """Keep the glass, lights, shadows and body geometry from Fig. 1."""
    defs = ET.parse(ASSETS / "Fig1_tasks.svg").getroot().find(f"{{{SVG}}}defs")
    by_id = {elem.get("id"): ET.tostring(elem, encoding="unicode") for elem in defs}
    template = by_id["car2407_body"] + by_id["car2407_roof"] + by_id["white"]
    for name, colors in PALETTE.items():
        body = template.replace('id="white"', f'id="{name}"')
        for part in ("body", "roof"):
            body = body.replace(f"car2407_{part}", f"{name}_{part}")
        for original, color in zip(PALETTE["Right-10"], colors):
            body = body.replace(original, color)
        yield body


def frame(data, trial, step, center):
    """Project the current poses and the previous 1.6 s of the recorded ego path."""
    left = COLUMNS[step]

    def project(x, y):
        return (x - XMIN[step]) * SX, (1.75 - y) * SY

    start, goal = (project(u, 0)[0] for u in (-10, data["goal"]))
    a = LANE
    outline = f'M-20 {-a}H{FRAME+20}V{a}H-20Z'
    parts = [f'<g transform="translate({left} {center})" clip-path="url(#camera)">',
             f'<path d="{outline}" fill="none" stroke="#7d8890" stroke-width="1.49" stroke-linejoin="round"/>',
             f'<path d="{outline}" fill="url(#asphalt)" stroke="white" stroke-width=".65"/>',
             f'<path d="M{start-26.65} 0H{FRAME+20}" '
             'stroke="#e1e6e8" stroke-width=".58" stroke-dasharray="7.137 6.245" fill="none"/>']

    if step == 3:
        cy = -a/2 if trial["target"] == "Left" else a/2
        parts.append(f'<path d="M{goal} {-a-3.5}v3.5M{goal} {a}v3.5" stroke="#101923" stroke-width=".74"/>'
                     f'<path d="M{goal} {-a}V{a}" stroke="white" stroke-width=".98"/>')
        for color, weight in (("#19232d", 2.38), (GOLD, 1.56)):
            parts.append(f'<path d="M106.5 {cy-2.68}l2.97 2.68 -2.97 2.68" stroke="{color}" '
                         f'stroke-width="{weight}" stroke-linejoin="round" fill="none"/>')

    poses = trial["frames"][step]
    if step:
        tick = (len(trial["path"]) - 1) * step / 3
        points = [project(*p) for p in trial["path"][math.ceil(tick-16):math.ceil(tick)]]
        points.append(project(*poses[0][1:3]))
        path = "M" + " ".join(f"{u:.3f},{v:.3f}" for u, v in points)
        parts.append(f'<path d="{path}" fill="none" stroke="url(#trail)" stroke-width="1.46" '
                     'stroke-linejoin="round" stroke-linecap="round"/>')

    for name, x, y, psi in reversed(poses):
        c, s = math.cos(psi), math.sin(psi)
        u, v = project(x + data["offset"] * c, y + data["offset"] * s)
        if u < -7.3 or u > FRAME + 7.3:
            continue
        angle = -math.degrees(math.atan2(SY * s, SX * c))
        assert name == "ego" or name in PALETTE
        parts.append(f'<g data-vehicle="{name}" transform="translate({u:.4f} {v:.4f}) '
                     f'rotate({angle:.4f}) scale(.14571)">{car(name, 0, 0)}</g>')
    parts.append("</g>")
    return "".join(parts)


def build(data):
    assert SEED == 1925
    left, right = [p for p in data["panels"] if p["origin"] == "Left lane"]
    assert (left["target"], right["target"]) == ("Left", "Right")
    assert left["seconds"] == right["seconds"] == 8.5
    assert left["frames"][0] == right["frames"][0]

    def text(x, y, string, size=9.4, bold=False):
        return label(x, y, string, color="black", bold=bold, size=size)

    def timestamp(x, y, seconds):
        return text(x, y, f'<tspan font-style="italic">t</tspan> = {seconds} s')

    mid = (HIGH + LOW) / 2
    parts = [text(FRAME/2, mid-LANE-6, "Same initial state", 10.1, True),
             frame(data, left, 0, mid), timestamp(FRAME/2, mid+LANE+12, "0"),
             f'<path d="M115 {mid}h2.1q2.3 0 2.3 -2.5V{HIGH+6.5}q0 -2.5 2.5 -2.5H161.5'
             f'M117.1 {mid}q2.3 0 2.3 2.5V{LOW+1.5}q0 2.5 2.5 2.5H161.5" '
             'fill="none" stroke="#283846" stroke-width=".76"/>']
    for trial, center in ((left, HIGH), (right, LOW)):
        parts.append(text(142.7, center+.35, trial["target"] + " goal", 8.85, True))
        parts.append(f'<path d="M159.5 {center+2.1}l4.9 1.9 -4.9 1.9Z" fill="#283846"/>')
        for step in (1, 2, 3):
            parts.append(frame(data, trial, step, center))
    for step in (1, 2, 3):
        parts.append(timestamp(COLUMNS[step]+FRAME/2, mid+2.9, f'{left["seconds"]*step/3:.1f}'))

    return f"""<svg xmlns="{SVG}" xmlns:xlink="{XLINK}" width="{W}pt" height="{H}pt"
        viewBox="0 0 {W} {H}" font-family="Times New Roman">
        <title>Two goal commands from the same left-lane start on held-out road 1925</title>
        <desc>The orange 94M A2C vehicle stays left or moves right. Each surrounding
        vehicle retains its color across both trials. Both trips finish in 8.5 seconds.</desc>
        <defs>
          <clipPath id="camera"><rect x="0" y="{-HIGH}" width="{FRAME}" height="{2*HIGH}"/></clipPath>
          <linearGradient id="trail" x1="0" x2="1" y1="0" y2="0">
            <stop stop-color="{GOLD}" stop-opacity="0"/>
            <stop offset=".42" stop-color="{GOLD}"/><stop offset="1" stop-color="{GOLD}"/>
          </linearGradient>
          {"".join(paint_defs())}
        </defs>
        {"".join(parts)}
    </svg>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE.parent / "build/figures")
    dest = parser.parse_args().out_dir
    dest.mkdir(parents=True, exist_ok=True)
    # The replay checks all poses against the archived 94M held-out evaluation.
    output = subprocess.check_output([ROOT / ".venv/bin/python", "-B", HERE / "goal_sequences.py",
                                      "--replay"], cwd=ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        layout = Path(tmp) / "paired.svg"
        layout.write_text(build(json.loads(output)))
        render(layout, dest / "goal_paired_1925", [])
