"""Render paired, vehicle-relative views of the project's merging road.

Run from the repository root: uv run python docs/driver_behavior/generate.py
"""

import json
from math import sqrt
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import transforms
from matplotlib.patches import Circle, Polygon
import numpy as np
from shapely import get_parts
from shapely.geometry import Point

from highway_rl.drivers.traffic import DriverParameters, TrafficDriver
from highway_rl.simulation.dynamics import Control
from highway_rl.simulation.env import Environment
from highway_rl.simulation.scenarios import Scenario, TrafficCar, build_scene, change_path


ASSETS = Path(__file__).resolve().parent / "assets"
EGO, ENV, MUTED = "#245b94", "#303942", "#737c86"
COLORS, NAMES = (EGO, ENV), ("Ego", "Env car")
EXAMPLES = {
    "window": dict(distances=(-55, 10), speeds=(6, 10), parameters=DriverParameters(desired_speed=12), seconds=8, feature="window"),
    "idm": dict(distances=(-40, -8), speeds=(6, 8), parameters=DriverParameters(desired_speed=12), seconds=10, feature="idm"),
    "clear": dict(distances=(35, 15), speeds=(6, 6), parameters=DriverParameters(desired_speed=8, go_first=4), seconds=12, feature="decision"),
    "yield": dict(distances=(35, 38), speeds=(6, 6), parameters=DriverParameters(desired_speed=8, yielding=4), seconds=12, feature="decision"),
    "first": dict(distances=(35, 35), speeds=(6, 6), parameters=DriverParameters(desired_speed=8, go_first=4), seconds=12, feature="decision"),
    "ego": dict(distances=(55, 52), speeds=(10, 10), parameters=DriverParameters(desired_speed=10, go_first=4), seconds=12, feature="ego"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "text.color": ENV,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "svg.fonttype": "none", "savefig.facecolor": "white",
})


def ego_acceleration(key, time):
    if key == "ego":
        return -1.2 if time < 2 else 0.0 if time < 4 else 1.2 if time < 6 else 0.0
    return 0.0


def make_scene(key, example):
    ego_x, env_x = (-d for d in example["distances"])
    speed, env_speed = example["speeds"]
    road = "parallel" if key in ("window", "idm") else "ramp"
    car = TrafficCar(env_x, env_speed, example["parameters"])
    scene = build_scene(Scenario(key, "demo", key, "", ego_x, speed, (car,), road, approach_length=0))
    if key in ("window", "idm"):
        scene.vehicle_routes[0] = 1
        scene.vehicles[0].state.y = 0
    else:
        # Script Ego alone to isolate the other driver's response.
        lead_in = 36 if key == "ego" else 15
        scene.routes[0] = change_path(*scene.routes, ego_x + lead_in, 22)
    return scene


def inspect_driver(observation, driver):
    """All display quantities come from this car's own perception and path."""
    own = observation.vehicle
    route, p = driver.route, driver.parameters
    following, gap = None, None
    leader_speed = own.state.vx
    if observation.neighbors:
        other = observation.neighbors[0]
        following = driver.following(own, other)
        station = route.project(Point(own.state.x, own.state.y))
        other_stations = [route.project(Point(xy)) for xy in other.footprint.exterior.coords]
        bounds = own.geometry.outline_as_polygon.bounds
        if route.project(Point(other.position)) > station:
            gap = min(other_stations) - station - bounds[2]
        else:
            gap = station + bounds[0] - max(other_stations)
        if following is not None:
            gap, leader_speed = following
    desired_gap = p.minimum_gap + max(0, own.state.vx * p.time_headway +
        own.state.vx * (own.state.vx - leader_speed) / (2 * sqrt(p.acceleration * p.braking)))
    penalty = p.gap_penalty(own.state.vx, leader_speed, gap) if following is not None else 0
    baseline = p.acceleration * (1 - (own.state.vx / p.desired_speed) ** 4 - penalty)
    baseline = float(np.clip(baseline, *own.parameters.acc_limits))
    return dict(baseline=baseline, leader=following is not None, gap=gap, desired_gap=desired_gap)


def record(key, example):
    scene = make_scene(key, example)
    env = Environment(scene)
    driver = TrafficDriver(scene.routes[scene.vehicle_routes[1]], example["parameters"])
    tracker = TrafficDriver(scene.routes[scene.vehicle_routes[0]])
    drivers = (tracker, driver)
    commands, observations, perceptions = [], [], []
    steps = round(example["seconds"] / env.dt)
    for step in range(steps + 1):
        seen = (env.observe(0), env.observe(1))
        controls = [Control(ego_acceleration(key, step * env.dt), tracker._steering(seen[0].vehicle)),
                    driver.control(seen[1])]
        commands.append([control.acceleration for control in controls])
        observations.append(seen)
        perceptions.append(tuple(inspect_driver(observation, own_driver) for observation, own_driver in zip(seen, drivers)))
        if step < steps:
            frame = env.step(controls)
            assert not frame.collision and not frame.offroad, f"{key} at {frame.time:.1f} s"
    return dict(scene=scene, drivers=drivers, frames=env.frames, commands=np.asarray(commands),
                observations=observations, perceptions=perceptions)


def world_to_view(car, ax):
    return transforms.Affine2D().translate(-car.state.x, -car.state.y).rotate(-car.state.psi) + ax.transData


def plot_polygon(ax, shape, **style):
    return [ax.add_patch(Polygon(np.asarray(part.exterior.coords), **style))
            for part in get_parts(shape) if part.area > 0]


def setup_map(ax, recording, view):
    artists = []
    for polygon in recording["scene"].lane_polygons:
        artists.append(ax.add_patch(Polygon(polygon, facecolor="#edf0f2", edgecolor="#b5bcc4", linewidth=0.7)))
    # The road map and the driver's own planned path are known; no other route is drawn.
    route = recording["drivers"][view].route
    artists.extend(ax.plot(*route.xy, color=COLORS[view], linestyle=(0, (5, 4)), linewidth=1.5))
    ax.set_xlim(-40, 45)
    ax.set_ylim(-10, 10)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Forward from this vehicle (m)", fontsize=13)
    ax.set_ylabel("Left (m)", fontsize=13)
    ax.tick_params(labelsize=12)
    return artists


def paint_map(ax, recording, index, view, artists):
    observation = recording["observations"][index][view]
    own = observation.vehicle
    transform = world_to_view(own, ax)
    for artist in artists:
        artist.set_transform(transform)
    dynamic = []
    bodies = [(view, own.footprint, (own.state.x, own.state.y))]
    bodies += [(other.identifier, other.footprint, other.position) for other in observation.neighbors]
    for identifier, footprint, position in bodies:
        dynamic += plot_polygon(ax, footprint, facecolor=COLORS[identifier], edgecolor="white", linewidth=1.0)
        offset = 2.1 if identifier == 0 else -3.2
        dynamic.append(ax.text(position[0], position[1] + offset, NAMES[identifier], ha="center", fontsize=13,
                               color=COLORS[identifier], weight="bold"))
    for artist in dynamic:
        artist.set_transform(transform)
    return dynamic


def decision(acceleration, diagnostic):
    if diagnostic["leader"]:
        return "IDM follows Ego ahead"
    difference = acceleration - diagnostic["baseline"]
    if abs(difference) < 0.01:
        return "Free road"
    return "Go first" if difference > 0 else "Yield"


def draw_bottom(ax, recording, index, view, feature):
    ax.clear()
    times = [f.time for f in recording["frames"][:index + 1]]
    diagnostic = recording["perceptions"][index][1]
    if feature == "window":
        observations = [seen[view] for seen in recording["observations"][:index + 1]]
        distances = [
            np.hypot(seen.neighbors[0].position[0] - seen.vehicle.state.x,
                     seen.neighbors[0].position[1] - seen.vehicle.state.y)
            if seen.neighbors else None for seen in observations
        ]
        ax.plot(times, distances, color=COLORS[view], linewidth=2, label="Observed range")
        ax.axhline(observations[-1].radius, color=MUTED, linestyle="--", linewidth=1.4, label="Window boundary")
        ax.set_ylim(0, 70)
        ax.set_ylabel("Range (m)", fontsize=13)
        ax.set_title("Range appears when the neighbor enters", loc="left", fontsize=15)
        ax.legend(loc="lower left", frameon=False, fontsize=11)
    elif feature == "idm":
        gaps = [p[view]["gap"] for p in recording["perceptions"][:index + 1]]
        ax.plot(times, gaps, color=COLORS[view], linewidth=2, label="Bumper gap")
        if view == 1:
            ax.plot(times, [p[1]["desired_gap"] for p in recording["perceptions"][:index + 1]],
                    color=MUTED, linestyle="--", linewidth=1.6, label="IDM desired gap")
        ax.set_ylabel("Gap (m)", fontsize=13)
        ax.set_ylim(0, 40)
        ax.set_title("Gap to Ego ahead" if view == 1 else "Gap to env car behind", loc="left", fontsize=15)
        ax.legend(loc="upper right", frameon=False, fontsize=11)
    else:
        ax.plot(times, recording["commands"][:index + 1, view], color=COLORS[view], linewidth=2)
        ax.axhline(0, color="#c9ced4", linewidth=0.8)
        ax.set_ylabel("a (m/s²)", fontsize=13)
        if feature == "decision" and view == 1:
            ax.plot(times, [p[1]["baseline"] for p in recording["perceptions"][:index+1]],
                    color=EGO, linestyle="--", linewidth=1.4, label="IDM alone")
            ax.legend(loc="lower left", frameon=False, fontsize=11)
        ax.set_ylim(min(-3, recording["commands"][:, view].min() - 0.5), 3.5)
        ax.set_title("Environment response" if view == 1 else "Ego's issued command", loc="left", fontsize=15)
    ax.set_xlim(0, recording["frames"][-1].time)
    ax.set_xlabel("Elapsed time (s)", fontsize=13)
    ax.grid(color="#e4e7eb", linewidth=0.7)
    ax.set_axisbelow(True)


def render(key, example, recording, view):
    role = "env" if view == 1 else "ego"
    fig = plt.figure(figsize=(11.2, 8.4), dpi=80)
    fig.text(0.06, 0.94, "ENVIRONMENT DRIVER" if view == 1 else "EGO", color=COLORS[view], fontsize=21, weight="bold")
    clock = fig.text(0.94, 0.94, "", ha="right", fontsize=17)
    state_text = fig.text(0.06, 0.875, "", fontsize=18)
    status = fig.text(0.06, 0.815, "", fontsize=16, color=COLORS[view])
    map_ax = fig.add_axes([0.075, 0.38, 0.88, 0.37])
    bottom_ax = fig.add_axes([0.13, 0.085, 0.79, 0.17])
    artists = setup_map(map_ax, recording, view)
    if example["feature"] == "window":
        radius = recording["observations"][0][view].radius
        map_ax.set_xlim(-75, 75)
        map_ax.set_ylim(-12, 12)
        map_ax.add_patch(Circle((0, 0), radius, fill=False, edgecolor=COLORS[view], linestyle="--", linewidth=1.5))
        map_ax.text(60, 10, "60 m", fontsize=13, color=COLORS[view], ha="center")
        map_ax.text(-60, 10, "60 m", fontsize=13, color=COLORS[view], ha="center")
    dynamic = []
    with imageio.get_writer(ASSETS / f"{key}_{role}.mp4", fps=10, codec="libx264", quality=7,
                            ffmpeg_params=["-movflags", "+faststart"]) as writer:
        for index, frame in enumerate(recording["frames"]):
            own = recording["observations"][index][view].vehicle
            for artist in dynamic:
                artist.remove()
            dynamic = paint_map(map_ax, recording, index, view, artists)
            acceleration = recording["commands"][index, view]
            state_text.set_text(f"v = {own.state.vx:.1f} m/s     a = {acceleration:+.2f} m/s²")
            clock.set_text(f"t = {frame.time:.1f} s")
            diagnostic = recording["perceptions"][index][1]
            if example["feature"] == "window":
                seen = recording["observations"][index][view]
                status.set_text(f"Observation radius {seen.radius:g} m · observed neighbors: {len(seen.neighbors)}")
            elif view == 1:
                status.set_text(f"IDM baseline {diagnostic['baseline']:+.2f} m/s² · " +
                                decision(acceleration, diagnostic))
            elif key == "ego":
                phase = "Brake" if frame.time < 2 else "Hold speed" if frame.time < 4 else "Accelerate" if frame.time < 6 else "Hold speed"
                status.set_text(f"Ego command: {phase.lower()} · scripted lane change")
            else:
                status.set_text(f"Ego command: hold {example['speeds'][0]:g} m/s · track own path")
            draw_bottom(bottom_ax, recording, index, view, example["feature"])
            fig.canvas.draw()
            rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            writer.append_data(rgb)
            if index == 0:
                imageio.imwrite(ASSETS / f"{key}_{role}.jpg", rgb)
    plt.close(fig)
    print(f"{key}_{role}: {len(recording['frames'])} frames", flush=True)


def window_figure(recording):
    """Show the full circular window from each vehicle's own frame."""
    visible = [i for i, seen in enumerate(recording["observations"]) if seen[0].neighbors and seen[1].neighbors]
    index = min(visible[0] + 5, len(recording["frames"]) - 1)
    time = recording["frames"][index].time
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6))
    for ax, view in zip(axes, (1, 0)):
        artists = setup_map(ax, recording, view)
        paint_map(ax, recording, index, view, artists)
        for label in ax.texts:
            x, y = label.get_position()
            label.set_position((x, y + (7 if label.get_text() == "Ego" else -7)))
        radius = recording["observations"][index][view].radius
        ax.set_xlim(-72, 72)
        ax.set_ylim(-72, 72)
        ax.add_patch(Circle((0, 0), radius, fill=False, edgecolor=COLORS[view], linestyle="--", linewidth=1.6))
        ax.text(4, radius / 2, "R = 60 m", fontsize=13, color=COLORS[view])
        ax.set_title(f"{'Env driver' if view == 1 else 'Ego'} · t = {time:.1f} s", loc="left", fontsize=15)
        ax.tick_params(labelsize=11)
    fig.tight_layout(pad=1.8, w_pad=3)
    fig.savefig(ASSETS / "observation_windows.svg")
    plt.close(fig)


def main():
    ASSETS.mkdir(exist_ok=True)
    metadata = {}
    for key, example in EXAMPLES.items():
        recording = record(key, example)
        changes = [i for i, perceived in enumerate(recording["perceptions"])
                   if not perceived[1]["leader"] and abs(recording["commands"][i, 1] - perceived[1]["baseline"]) > 0.2]
        index = changes[0] if changes else 0
        first = recording["perceptions"][index][1]
        metadata[key] = dict(seconds=example["seconds"], baseline=round(first["baseline"], 3),
                             acceleration=round(float(recording["commands"][index, 1]), 3), time=round(recording["frames"][index].time, 1))
        if key == "window":
            window_figure(recording)
        for view in (1, 0):
            render(key, example, recording, view)
        print(f"{key}: both views share one collision-free rollout", flush=True)
    (ASSETS / "examples.js").write_text("window.driverExamples = " + json.dumps(metadata, indent=2) + ";\n")


if __name__ == "__main__":
    main()
