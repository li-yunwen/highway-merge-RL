"""Synchronized four-controller replay for the single-ramp task."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import FPS, camera, draw_ramp, draw_vehicles, write_video

W, H = 800, 320
INK = "#162d46"
ASPHALT = "#465565"
FONT = ImageFont.truetype("DejaVuSans.ttf", 18)
BOLD = ImageFont.truetype("DejaVuSans-Bold.ttf", 21)
CAR_DETAILS = (
    (-1.5, 1.55, -0.83, 0.83, INK),
    (-0.9, 0.8, -0.78, 0.78, None),
    (2.38, 2.6, -0.8, -0.52, "white"),
    (-2.35, -2.13, -0.8, -0.52, "#c42e26"),
    (2.38, 2.6, 0.5, 0.78, "white"),
    (-2.35, -2.13, 0.5, 0.78, "#c42e26"),
)


def panel(title, trace, tick, end, result):
    # Each panel freezes at its first terminal event.
    j = min(tick, len(trace) - 1)
    state, acceleration, rate, traffic = trace[j]
    x, _, _, speed, _ = state
    xy = camera(x, (300, 151), 14)
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 52, W - 1, 251), "#dee6dc")
    draw.rectangle((0, xy(0, 5.25)[1], W - 1, xy(0, -1.75)[1]), ASPHALT)
    draw_ramp(draw, xy, end, -1.75, -5.25, ASPHALT, 2)
    draw.line([xy(-100, 5.25), xy(500, 5.25)], "white", 2)
    for i in range(-100, 500, 5):
        if x - 25 < i < x + 40:
            draw.line([xy(i, 1.75), xy(i + 2.5, 1.75)], "white", 2)
            if -10 <= i < end:
                draw.line([xy(i, -1.75), xy(min(i + 2.5, end), -1.75)], "white", 2)
    draw_vehicles(draw, xy, state, traffic, radius=41, ego_color="#ffba48",
                  traffic_color="#c6d4e0", details=CAR_DETAILS)

    draw.text((16, 12), title, font=BOLD, fill=INK)
    if j == len(trace) - 1:
        draw.text((418, 12), result.upper(), font=BOLD, anchor="ma",
                  fill="#12734e" if result == "success" else "#b53b19")
    draw.text((W - 18, 12), f"{j/FPS:.1f} s", font=BOLD, fill=INK, anchor="ra")
    labels = (f"v   {speed:.1f} m/s", f"a   {acceleration:+.1f} m/s²",
              f"δ rate   {np.degrees(rate):+.1f}°/s", f"Ramp   {end-x:.0f} m")
    for k, label in enumerate(labels):
        draw.text((16 + 195*k, 270), label, font=FONT, fill=INK)
    draw.rectangle((0, 0, W - 1, H - 1), outline="#bdcbd4", width=2)
    return image


def frames(views, titles):
    for tick in range(max(len(trace) for trace, _, _ in views)):
        canvas = Image.new("RGB", (2*W, 2*H), "white")
        for i, (title, (trace, end, result)) in enumerate(zip(titles, views, strict=True)):
            view = panel(title, trace, tick, end, result)
            canvas.paste(view, (i % 2 * W, i // 2 * H))
        yield canvas


def render(path, views, titles):
    write_video(path, frames(views, titles), crf=18, hold_frames=10)
