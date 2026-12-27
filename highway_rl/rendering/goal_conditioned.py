"""Single-camera replay with both ramps and a goal marker in the requested lane."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import FPS, camera, draw_ramp, draw_vehicles, write_video

INK = "#192d40"
BLUE = "#1464b3"
RED = "#bb4226"
ASPHALT = "#434f5b"
CAR_DETAILS = (
    (-1.5, 1.55, -0.86, 0.86, INK),
    (-0.97, 0.85, -0.79, 0.79, None),
    (2.39, 2.6, -0.82, -0.52, "white"),
    (-2.34, -2.13, -0.82, -0.52, "#c63226"),
    (2.39, 2.6, 0.52, 0.82, "white"),
    (-2.34, -2.13, 0.52, 0.82, "#c63226"),
)


def frames(title, trip, goal):
    gx, gy = goal
    states, acceleration, rate, traffic, end, result = trip
    font = ImageFont.truetype("DejaVuSans.ttf", 21)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
    for j, state in enumerate(states):
        x, _, _, speed, _ = state
        xy = camera(x, (366, 199), 18, center_y=1.75)
        image = Image.new("RGB", (960, 408), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 50, 960, 347), "#e0e6df")
        draw.rectangle((0, xy(0, 5.25)[1], 960, xy(0, -1.75)[1]), ASPHALT)
        for inner, outer in ((-1.75, -5.25), (5.25, 8.75)):
            draw_ramp(draw, xy, end, inner, outer, ASPHALT, 3)
        for u in range(int(x // 5)*5 - 25, int(x) + 36, 5):
            for y in (-1.75, 1.75, 5.25):
                if y == 1.75 or -10 <= u < end:
                    draw.line([xy(u, y), xy(u + 2.5, y)], "white", 2)
        draw.line([xy(gx, gy - 1.75), xy(gx, gy + 1.75)], "#60f4c7", 6)
        draw_vehicles(draw, xy, state, traffic[j], radius=36, ego_color="#ffb340",
                      traffic_color="#cbd7e0", details=CAR_DETAILS)

        draw.text((20, 11), title, font=bold, fill=INK)
        draw.text((931, 11), f"{j/FPS:.1f} s", font=bold, fill=INK, anchor="ra")
        if j == len(states) - 1:
            draw.text((590, 11), result.upper(), font=bold, anchor="ma",
                      fill=BLUE if result == "success" else RED)
        labels = (f"Speed   {speed:.1f} m/s", f"Accel   {acceleration[j]:+.1f} m/s²",
                  f"Steer rate   {np.degrees(rate[j]):+.1f}°/s", f"Goal   {gx-x:.0f} m")
        for left, label in zip((20, 235, 454, 740), labels):
            draw.text((left, 364), label, font=font, fill=INK)
        yield image


def render(path, title, trip, goal):
    write_video(path, frames(title, trip, goal), crf=17, hold_frames=9, poster=True)
