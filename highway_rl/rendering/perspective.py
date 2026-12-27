"""Vehicle-relative video frames drawn from a local observation."""

from math import cos, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString

from highway_rl.simulation.observation import Observation
from highway_rl.simulation.scene import Scene


BLUE, INK, GRAY = "#245b94", "#303942", "#737c86"
AMBER = "#a34b00"
TEAL = "#08776d"
FONT_DIRECTORY = Path("/usr/share/fonts/truetype/dejavu")


def render_perspective(
    scene: Scene, observation: Observation, route: LineString, time: float,
    acceleration: float, desired_speed: float | None, history: np.ndarray,
    time_limit: float, focus: int | None, opening_x: float | None, reference: tuple[str, int | None] | None, outcome: str = "",
    ego_label: str = "", gap_check=None,
) -> np.ndarray:
    own = observation.vehicle.state
    ego = observation.identifier == 0
    color = BLUE if ego else INK
    image = Image.new("RGB", (960, 640), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(str(FONT_DIRECTORY / "DejaVuSans-Bold.ttf"), 27)
    font = ImageFont.truetype(str(FONT_DIRECTORY / "DejaVuSans.ttf"), 21)
    small = ImageFont.truetype(str(FONT_DIRECTORY / "DejaVuSans.ttf"), 15)
    label_font = ImageFont.truetype(str(FONT_DIRECTORY / "DejaVuSans-Bold.ttf"), 17)
    label = f"ENVIRONMENT DRIVER · V{observation.identifier}"
    if ego:
        label = "EGO · A2C" if desired_speed is None else "EGO · PD"
        label += " · Hold lane" if route is scene.routes[0] else " · Track lane change"
    if ego and ego_label:
        label = "EGO · " + ego_label
    if ego and opening_x is not None and own.x < opening_x:
        label = f"EGO · Lane change allowed in {opening_x - own.x:.1f} m"
    draw.text((35, 23), label, fill=color, font=title_font)
    draw.text((790, 28), f"t = {time:.1f} s", fill=INK, font=font)
    cruise = "" if desired_speed is None else f"    cruise = {desired_speed:.1f} m/s"
    draw.text((35, 72), f"v = {own.vx:.1f} m/s{cruise}    a_cmd = {acceleration:+.2f} m/s²", fill=INK, font=font)
    draw.text((35, 108), f"Observation radius {observation.radius:g} m · {len(observation.neighbors)} observed vehicles", fill=GRAY, font=small)

    width, height, scale = 880, 260, 8.8
    road_image = Image.new("RGB", (width, height), "#fafbfc")
    road = ImageDraw.Draw(road_image)
    c, s = cos(own.psi), sin(own.psi)

    def screen(point):
        dx, dy = point[0] - own.x, point[1] - own.y
        forward, left = c * dx + s * dy, -s * dx + c * dy
        return ((forward + 45) * scale, height / 2 - left * scale)

    for polygon in scene.lane_polygons:
        road.polygon([screen(point) for point in polygon], fill="#e6e9ed", outline="#a6afb8", width=1)
    if opening_x is not None:
        road.line([screen((-200, 1.75)), screen((opening_x, 1.75))], fill=INK, width=3)
    road.line([screen(point) for point in route.coords], fill=color, width=2)
    if gap_check is not None:
        gaps, minimum, start = gap_check
        # The current opening uses the nearest bumpers. A different car can
        # set the smallest predicted clearance during the maneuver.
        if start is None or round(time, 1) <= start:
            target = scene.routes[1].coords[0][1]
            left, right = own.x - observation.radius, own.x + observation.radius
            for other in observation.neighbors:
                x, y = other.position
                if abs(y - target) <= other.width / 2:
                    if x < own.x:
                        left = max(left, x + other.length / 2)
                    else:
                        right = min(right, x - other.length / 2)
            if left < right:
                road.rectangle([screen((left, target + 1.35)), screen((right, target - 1.35))],
                               fill="#b6e6dc", outline=TEAL, width=2)
            rear, _, front, _ = observation.vehicle.bounds
            road.rectangle([screen((own.x + rear, target + 1.05)), screen((own.x + front, target - 1.05))],
                           outline=BLUE, width=3)
            for side, bumper, sign in (("rear", rear, -1), ("front", front, 1)):
                edge = own.x + bumper + sign * minimum
                tint = AMBER if side in gaps and gaps[side][0] < minimum else TEAL
                road.line([screen((edge, target + 1.6)), screen((edge, target - 1.6))], fill=tint, width=4)
                road.line([screen((own.x + bumper, target)), screen((edge, target))], fill=tint, width=3)
    bodies = [(observation.identifier, observation.vehicle.footprint, (own.x, own.y))]
    bodies += [(other.identifier, other.footprint, other.position) for other in observation.neighbors]
    selected = reference[1] if reference else None
    for identifier, footprint, center in bodies:
        body_color = BLUE if identifier == 0 else INK if identifier == focus else GRAY
        if identifier == selected:
            body_color = AMBER
        points = [screen(point) for point in footprint.exterior.coords]
        road.polygon(points, fill=body_color, outline="white", width=2)
        x, y = screen(center)
        if identifier == selected:
            road.rounded_rectangle((x - 29, y - 16, x + 29, y + 16), radius=5, outline=AMBER, width=3)
        name = "Ego" if identifier == 0 else f"V{identifier}"
        road.text((x, y - 29 if identifier == 0 else y + 20), name, fill=body_color, font=label_font, anchor="mt")
    if selected is not None:
        road.text((15, 12), f"Ego · {reference[0]} · V{selected}", fill=AMBER, font=label_font)
    if gap_check is not None:
        accepted = start is not None and round(time, 1) >= start
        blocked = any(gap < minimum for gap, _ in gaps.values())
        status = f"Accepted at {start:.1f} s" if accepted else "Blocked" if blocked else "Clear"
        road.text((width - 15, 12), f"Gap · {status} · {minimum:g} m minimum",
                  fill=AMBER if blocked else INK, font=label_font, anchor="rt")
        # Mirrored bars meet the outer tick at the required clearance.
        for side, sign in (("rear", -1), ("front", 1)):
            gap = gaps.get(side)
            x = width // 2 + sign * 56
            end = x + sign * 130
            road.line((x, 59, end, 59), fill="#dbe0e6", width=12)
            if gap:
                fraction = min(1, max(0, gap[0] / minimum))
                road.line((x, 59, x + sign * 130 * fraction, 59),
                          fill=TEAL if fraction == 1 else AMBER, width=12)
            road.line((end, 48, end, 70), fill=INK, width=2)
            road.text((end + sign * 10, 59), side.title(), fill=INK, font=label_font,
                      anchor="lm" if sign > 0 else "rm")
        road.text((width // 2, 59), "Last check" if accepted else "Forecast",
                  fill=INK, font=label_font, anchor="mm")
        for side, x in (("rear", 15), ("front", width // 2 + 15)):
            gap = gaps.get(side)
            value = f"V{gap[1]} · {gap[0]:.2f} m" if gap else "No car in view"
            label = "Last check" if accepted else "Forecast"
            road.text((x, height - 29), f"{label} · {side} · {value}",
                      fill=AMBER if gap and gap[0] < minimum else INK, font=label_font)
    image.paste(road_image, (40, 150))
    draw.rectangle((40, 150, 920, 410), outline="#dbe0e6")
    for tick in (-40, -20, 0, 20, 40):
        x = 40 + (tick + 45) * scale
        draw.line((x, 411, x, 417), fill=GRAY)
        draw.text((x, 422), str(tick), fill=GRAY, font=small, anchor="mt")
    draw.text((480, 446), "Forward from this vehicle (m)", fill=GRAY, font=small, anchor="mt")

    left, top, right, bottom = 95, 492, 915, 593
    max_speed = 25 if desired_speed is None else 20
    for speed in range(0, max_speed + 1, 5):
        y = bottom - speed / max_speed * (bottom - top)
        draw.line((left, y, right, y), fill="#e6e9ed")
        draw.text((left - 12, y), str(speed), fill=GRAY, font=small, anchor="rm")
    for tick in (0, 5, 10, 15, 20):
        x = left + tick / time_limit * (right - left)
        draw.text((x, bottom + 7), str(tick), fill=GRAY, font=small, anchor="mt")
    if desired_speed is not None:
        target_y = bottom - desired_speed / max_speed * (bottom - top)
        for x in range(left, right, 12):
            draw.line((x, target_y, min(x + 6, right), target_y), fill=GRAY, width=1)
    points = [(left + t / time_limit * (right - left), bottom - v / max_speed * (bottom - top)) for t, v in history]
    if len(points) > 1:
        draw.line(points, fill=color, width=3)
    draw.text((40, 473), "Speed (m/s)" if desired_speed is None else "Speed (m/s) · solid: measured · dashed: cruise", fill=INK, font=small)
    if outcome:
        draw.rectangle((35, 104, 925, 140), fill="white")
        draw.text((35, 108), outcome, fill=color, font=label_font)
    return np.asarray(image)
