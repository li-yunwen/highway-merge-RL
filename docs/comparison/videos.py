"""Render synchronized PD, Current and History videos from the comparison traces."""
import json
from math import cos, sin
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "assets"
BLUE, INK, RUST = "#174e89", "#273746", "#983915"
FONT = ImageFont.truetype("DejaVuSans.ttf", 20)
TITLE = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
SMALL = ImageFont.truetype("DejaVuSans.ttf", 17)


def panel(case, run, name, tick):
    image = Image.new("RGB", (1280, 240), "white")
    draw = ImageDraw.Draw(image)
    i = min(tick, len(run["frames"]) - 1)
    states = run["frames"][i]
    ego = states[0]
    x = lambda a: 770 + (a - ego[0]) * 17
    y = lambda b: 119 - (b - 1.75) * 17
    ramp = case["road"] == "ramp"
    end = x(35) if ramp else 1280
    draw.polygon([(0,y(5.25)),(x(10) if ramp else 1280,y(5.25)),(end,y(1.75)),
                  (1280,y(1.75)),(1280,y(-1.75)),(0,y(-1.75))], fill="#e8edf1")
    opening = x(case["opening"])
    if opening > 0:
        draw.line((0,119,opening,119), fill=INK, width=3)
    for a in range(round(opening),round(min(1280,end)),42):
        draw.line((a,119,min(a+23,end),119), fill="#788999", width=2)

    pd = name == "PD"
    terminal = i >= round(run["elapsed"]*10)
    reference = None
    path = [(-200,0),(400,0)]
    if terminal:
        status = "Merged" if run["status"] == "success" else run["status"].title()
        command = f"{status} at {run['elapsed']:.1f} s"
        detail = "IDM" if run["idm"] else "End of episode"
    elif pd:
        gaps, role, reference, acceleration = run["decisions"][i]
        committed = run["start"] is not None and i >= round(run["start"]*10)
        path = run["path"] if committed else [(-200,3.5),(400,3.5)]
        command = "Tracking merge" if committed else "Holding lane"
        detail = role + (f" · V{reference}" if reference else "")
        if gaps and not committed:
            left, right = 0, 1280
            for a,b,*_ in states[1:]:
                if abs(b) <= 1.05:
                    if a < ego[0]:
                        left = max(left,x(a+2.625))
                    else:
                        right = min(right,x(a-2.35))
            draw.rectangle((left,y(1.4),right,y(-1.4)),fill="#c8ebe2",outline="#277867",width=2)
    else:
        action, offset, _ = run["decisions"][i//5]
        path = [(-200,3.5-offset),(400,3.5-offset)]
        command = f"Action {action} · " + ["Brake","Hold speed","Accelerate"][action%3]
        detail = f"Reference {offset:.1f} m"
    if not terminal or run["idm"]:
        draw.line([(x(a),y(b)) for a,b in path], fill=BLUE, width=3)
    for j,(a,b,h,v) in enumerate(states):
        color = BLUE if j == 0 else RUST if j == reference else "#506070"
        def point(u,w):
            return x(a+u*cos(h)-w*sin(h)), y(b+u*sin(h)+w*cos(h))
        draw.polygon([point(u,w) for u,w in [(-2.35,1.05),(2.625,1.05),(2.625,-1.05),(-2.35,-1.05)]],fill=color)
        draw.line([point(1.95,-.8),point(1.95,.8)],fill="white",width=3)
        draw.text((x(a),32 if b>1.75 else 205), "Ego" if j==0 else f"V{j}",font=FONT,anchor="mm",fill=color)
    draw.rectangle((0,0,273,239),fill="white")
    draw.text((18,28),name,font=TITLE,fill=INK)
    draw.text((18,78),command,font=FONT,fill=RUST if terminal and not run["idm"] else BLUE)
    draw.text((18,115),detail,font=FONT,fill=INK)
    draw.text((18,174),f"{i/10:.1f} s     {ego[3]:.1f} m/s",font=SMALL,fill=INK)
    draw.line((0,239,1280,239),fill="#b1bdc8")
    return image


def render(case):
    runs = [case["pd"]] + [case["runs"][case["choices"][key][0]] for key in ("current_0","history_0")]
    path = OUT / f"matched_{case['key']}.mp4"
    with imageio.get_writer(path, fps=10, codec="libx264", quality=8, ffmpeg_params=["-movflags","+faststart"]) as writer:
        for tick in range(max(len(r["frames"]) for r in runs)):
            frame = Image.new("RGB",(1280,720))
            for row,(name,run) in enumerate(zip(("PD","A2C · Current","A2C · History"),runs)):
                frame.paste(panel(case,run,name,tick),(0,row*240))
            writer.append_data(np.asarray(frame))
            if tick == 0:
                frame.save(path.with_suffix(".jpg"),quality=92)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    cases = json.loads((ROOT / "data.js").read_text().split("=",1)[1].rstrip(";\n"))
    for case in cases:
        if case["key"] in ("22","21","medium_03","16","3"):
            render(case)
