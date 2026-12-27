"""Drawing and H.264 export shared by the 10 Hz replay galleries."""

from contextlib import closing
from itertools import chain

import imageio_ffmpeg
import numpy as np

from highway_rl.simulation.vehicle import FRONT, REAR, WIDTH

FPS = 10


def camera(ego_x, origin, scale, center_y=0):
    """Project world coordinates onto a camera that follows Ego longitudinally."""
    ox, oy = origin

    def project(x, y):
        return round(ox + scale * (x - ego_x)), round(oy - scale * (y - center_y))

    return project


def draw_ramp(draw, xy, end, inner, outer, asphalt, line_width):
    edge = [xy(-10, outer), xy(end - 20, outer), xy(end, inner)]
    draw.polygon([xy(-10, inner), *edge], fill=asphalt)
    draw.line([*edge, xy(end + 500, inner)], "white", line_width)


def draw_vehicles(draw, xy, state, traffic, *, radius, ego_color, traffic_color, details):
    """Paint traffic first, then Ego. Detail rectangles use local vehicle coordinates."""
    x, y, heading = state[:3]

    def car(u, v, angle, paint):
        c, s = np.cos(angle), np.sin(angle)

        def rect(left, right, bottom, top, color):
            corners = ((left, bottom), (right, bottom), (right, top), (left, top))
            draw.polygon([xy(u + c*i - s*j, v + s*i + c*j) for i, j in corners], fill=color)

        rect(REAR, FRONT, -WIDTH, WIDTH, paint)
        for left, right, bottom, top, color in details:
            rect(left, right, bottom, top, color or paint)

    for lane, positions in enumerate(traffic):
        for u in positions[np.abs(positions - x) < radius]:
            car(u, lane * 3.5, 0, traffic_color)
    car(x, y, heading, ego_color)


def write_video(path, frames, *, crf, hold_frames, poster=False):
    """Stream RGB frames, optionally saving the first image and holding the last."""
    first = next(frames)
    if poster:
        first.save(path.with_suffix(".jpg"), quality=92)
    encoder = imageio_ffmpeg.write_frames(
        str(path), first.size, fps=FPS, codec="libx264", macro_block_size=1,
        output_params=["-crf", str(crf), "-movflags", "+faststart"],
    )
    with closing(encoder):
        encoder.send(None)
        for frame in chain((first,), frames):
            pixels = frame.tobytes()
            encoder.send(pixels)
        for _ in range(hold_frames):
            encoder.send(pixels)
