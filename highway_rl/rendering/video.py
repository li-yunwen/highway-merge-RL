"""Draw recorded simulation frames and export them as an MP4."""

from math import cos, sin
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from highway_rl.simulation.env import Frame
from highway_rl.simulation.scene import Scene


def render_frame(scene: Scene, frame: Frame) -> np.ndarray:
    """Bird's-eye view, with a camera following the first vehicle."""
    width, height, scale = 1280, 640, 18
    ego = frame.states[0]
    image = Image.new("RGB", (width, height), "#f5f5f5")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)

    def screen(point):
        x, y = point
        return (width / 2 + (x - ego.x - 15) * scale,
                height / 2 - (y - ego.y) * scale)

    for polygon in scene.lane_polygons:
        points = [screen(point) for point in polygon]
        draw.polygon(points, fill="#d9dde2")
        draw.line(points + [points[0]], fill="#889096", width=2)

    for index, (vehicle, state) in enumerate(zip(scene.vehicles, frame.states)):
        rotation = np.array([[cos(state.psi), -sin(state.psi)],
                             [sin(state.psi), cos(state.psi)]])
        corners = np.asarray(vehicle.geometry.outline) @ rotation.T + [state.x, state.y]
        color = "#174a8b" if index == 0 else "#66717e"
        draw.polygon([screen(point) for point in corners], fill=color, outline="black", width=2)
        front = (state.x + vehicle.geometry.lf * cos(state.psi),
                 state.y + vehicle.geometry.lf * sin(state.psi))
        draw.line([screen((state.x, state.y)), screen(front)], fill="white", width=3)
        x, y = screen((state.x, state.y))
        draw.text((x - 20, y - 45), "Ego" if index == 0 else f"Car {index}", font=font, fill=color)

    draw.text((24, 24), f"t = {frame.time:.1f} s    vx = {ego.vx:.2f} m/s", font=font, fill="black")
    if frame.collision:
        draw.text((24, 58), "Collision", font=font, fill="#9b2424")
    if frame.offroad:
        draw.text((24, 90), "Vehicle outside road", font=font, fill="#9b2424")
    return np.asarray(image)


def export_video(scene: Scene, frames: list[Frame], path: str | Path) -> None:
    """Use the recorded time spacing for playback at real simulation speed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = 1.0 / (frames[1].time - frames[0].time)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(render_frame(scene, frame))
