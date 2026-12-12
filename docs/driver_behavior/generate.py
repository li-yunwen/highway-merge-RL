"""Render paired, vehicle-relative views of the project's merging road.

Run from the repository root: uv run python docs/driver_behavior/generate.py
"""

import json
from math import atan2, isfinite, sqrt
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import transforms
from matplotlib.patches import Circle, Polygon
import numpy as np
from shapely import get_parts, line_merge
from shapely.geometry import Point
from shapely.ops import unary_union

from highway_rl.drivers.conflicts import arrival_time, future_corridor, predict_motion, route_conflicts
from highway_rl.drivers.traffic import DriverParameters, TrafficDriver
from highway_rl.simulation.dynamics import Control, State
from highway_rl.simulation.env import Environment
from highway_rl.simulation.scene import load_scene


ASSETS = Path(__file__).resolve().parent / "assets"
EGO, ENV, MUTED = "#245b94", "#303942", "#737c86"
COLORS, NAMES = (EGO, ENV), ("Ego", "Env car")
EXAMPLES = {
    "window": dict(distances=(-55, 10), speeds=(6, 10), parameters=DriverParameters(desired_speed=12), seconds=8, feature="window"),
    "idm": dict(distances=(-40, -8), speeds=(6, 8), parameters=DriverParameters(desired_speed=12), seconds=10, feature="idm"),
    "zone": dict(distances=(40, 42), speeds=(10, 10), parameters=DriverParameters(desired_speed=10, yielding=4), seconds=12, feature="zone"),
    "clear": dict(distances=(35, 15), speeds=(6, 6), parameters=DriverParameters(desired_speed=8, yielding=100, go_first=100), seconds=12, feature="decision"),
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


def make_scene(example):
    scene = load_scene((0, 1))
    shared = line_merge(scene.routes[0].intersection(scene.routes[1]))
    join = Point(shared.coords[0])
    for index, (distance, speed) in enumerate(zip(example["distances"], example["speeds"])):
        route = scene.routes[scene.vehicle_routes[index]]
        station = route.project(join) - distance
        point, ahead = route.interpolate(station), route.interpolate(station + 0.1)
        scene.vehicles[index].state = State(
            x=point.x, y=point.y, psi=atan2(ahead.y - point.y, ahead.x - point.x), vx=speed, delta=0,
        )
    return scene


def inspect_driver(observation, driver):
    """All display quantities come from this car's own perception and path."""
    own = observation.vehicle
    route, p = driver.route, driver.parameters
    own_corridor = future_corridor(route, own, p.prediction_horizon)
    motion, other_corridor, regions = None, None, []
    following, gap = None, None
    leader_speed = own.state.vx
    if observation.neighbors:
        other = observation.neighbors[0]
        motion = predict_motion(other, p.prediction_horizon)
        own_corridor, other_corridor, regions = route_conflicts(route, own, motion, p.prediction_horizon, p.minimum_gap)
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
            regions = []
    desired_gap = p.minimum_gap + max(0, own.state.vx * p.time_headway +
        own.state.vx * (own.state.vx - leader_speed) / (2 * sqrt(p.acceleration * p.braking)))
    penalty = driver._gap_penalty(own.state.vx, leader_speed, gap) if following is not None else 0
    baseline = p.acceleration * (1 - (own.state.vx / p.desired_speed) ** 4 - penalty)
    baseline = float(np.clip(baseline, *own.parameters.acc_limits))
    return dict(baseline=baseline, leader=following is not None, gap=gap, desired_gap=desired_gap,
                regions=regions, motion=motion, own_corridor=own_corridor, other_corridor=other_corridor)


def record(key, example):
    scene = make_scene(example)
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


def occupancy(recording, index, view, acceleration):
    perceived = recording["perceptions"][index][view]
    regions = perceived["regions"]
    if not regions:
        return None
    own = recording["observations"][index][view].vehicle
    other_speed = perceived["motion"].speed
    baseline = perceived["baseline"] if view == 1 else recording["commands"][index, view]

    def windows(region, command):
        own_window = (arrival_time(region.entry, own.state.vx, command, own.parameters.vx_limits[1]),
                      arrival_time(region.exit, own.state.vx, command, own.parameters.vx_limits[1]))
        other_window = (arrival_time(region.other_entry, other_speed), arrival_time(region.other_exit, other_speed))
        return own_window, other_window

    active = []
    for region in regions:
        own_window, other_window = windows(region, baseline)
        if not (own_window[1] <= other_window[0] or other_window[1] <= own_window[0]):
            active.append(region)
    region = min(active or regions, key=lambda patch: patch.entry)
    own_window, other_window = windows(region, acceleration)
    return region, own_window, other_window


def paint_map(ax, recording, index, view, artists, show_zone):
    observation = recording["observations"][index][view]
    perceived = recording["perceptions"][index][view]
    own = observation.vehicle
    transform = world_to_view(own, ax)
    for artist in artists:
        artist.set_transform(transform)
    dynamic = []
    if show_zone:
        dynamic += plot_polygon(ax, perceived["own_corridor"], facecolor="none", edgecolor=COLORS[view], linewidth=1.5)
        if perceived["motion"] is not None:
            dynamic += plot_polygon(ax, perceived["other_corridor"], facecolor="none", edgecolor=COLORS[1 - view], linewidth=0.8)
            dynamic.extend(ax.plot(*perceived["motion"].path.xy, color=COLORS[1 - view], linestyle=":", linewidth=1.5))
        zone = unary_union([patch.region for patch in perceived["regions"]])
        dynamic += plot_polygon(ax, zone, facecolor="white", edgecolor=EGO, hatch="////", linewidth=0.7)
        selected = occupancy(recording, index, view, recording["commands"][index, view])
        if selected is not None:
            dynamic += plot_polygon(ax, selected[0].region, facecolor="none", edgecolor=EGO, linewidth=2.2)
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


def window_label(window):
    start, end = window
    if not isfinite(start):
        return "wait outside"
    return f"{start:.1f}–{end:.1f} s" if isfinite(end) else f"from {start:.1f} s"


def decision(recording, index, acceleration, diagnostic):
    if diagnostic["leader"]:
        return "IDM follows Ego ahead"
    predicted = occupancy(recording, index, 1, diagnostic["baseline"])
    if predicted is None:
        return "No predicted overlap"
    _, own, other = predicted
    if own[1] <= other[0] or other[1] <= own[0]:
        return "IDM already gives clearance"
    _, chosen, other = occupancy(recording, index, 1, acceleration)
    if chosen[1] <= other[0] + 1e-8:
        return "Pass before Ego"
    if other[1] <= chosen[0] + 1e-8:
        return "Let Ego pass first"
    return "Reduce predicted overlap"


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
    elif feature == "ego":
        ax.plot(times, recording["commands"][:index + 1, view], color=COLORS[view], linewidth=2)
        ax.axhline(0, color="#c9ced4", linewidth=0.8)
        ax.set_ylabel("a (m/s²)", fontsize=13)
        ax.set_ylim(-3, 3)
        ax.set_title("Environment response" if view == 1 else "Ego's issued command", loc="left", fontsize=15)
    else:
        predicted = occupancy(recording, index, view, recording["commands"][index, view])
        ax.set_xlim(0, 8)
        ax.set_ylim(-0.8, 1.8)
        ax.set_yticks([1, 0], ["Own forecast", "Observed motion"], fontsize=12)
        ax.set_xlabel("Time from this frame (s)", fontsize=13)
        if predicted is None:
            ax.text(0.1, 0.8, "No predicted conflict patch", transform=ax.transAxes, fontsize=16)
        else:
            for row, interval, color in ((1, predicted[1], COLORS[view]), (0, predicted[2], COLORS[1 - view])):
                start, end = interval
                if isfinite(start):
                    ax.barh(row, max(0, min(end, 8) - start), left=start, height=0.3, color=color)
                ax.text(0.02, 0.92 if row else 0.40, window_label(interval), transform=ax.transAxes,
                        color=color, fontsize=13, va="top")
        ax.grid(axis="x", color="#e4e7eb", linewidth=0.7)
        ax.set_axisbelow(True)
        return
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
    bottom_ax = fig.add_axes([0.27 if example["feature"] in ("zone", "decision") else 0.13, 0.085,
                              0.65 if example["feature"] in ("zone", "decision") else 0.79, 0.17])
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
            dynamic = paint_map(map_ax, recording, index, view, artists, example["feature"] not in ("idm", "window"))
            acceleration = recording["commands"][index, view]
            state_text.set_text(f"v = {own.state.vx:.1f} m/s     a = {acceleration:+.2f} m/s²")
            clock.set_text(f"t = {frame.time:.1f} s")
            diagnostic = recording["perceptions"][index][1]
            if example["feature"] == "window":
                seen = recording["observations"][index][view]
                status.set_text(f"Observation radius {seen.radius:g} m · observed neighbors: {len(seen.neighbors)}")
            elif view == 1:
                status.set_text(f"IDM baseline {diagnostic['baseline']:+.2f} m/s² · " +
                                decision(recording, index, acceleration, diagnostic))
            elif key == "ego":
                phase = "Brake" if frame.time < 2 else "Hold speed" if frame.time < 4 else "Accelerate" if frame.time < 6 else "Hold speed"
                status.set_text(f"Ego command: {phase.lower()} · route tracking follows the ramp")
            else:
                status.set_text(f"Ego command: hold {example['speeds'][0]:g} m/s · follow assigned route")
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
        paint_map(ax, recording, index, view, artists, False)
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


def zone_figure(recording):
    active = [i for i, perceived in enumerate(recording["perceptions"]) if perceived[1]["regions"]]
    indices = (0, active[0] + min(5, active[-1] - active[0]), min(active[-1] + 10, len(recording["frames"]) - 1))
    fig, axes = plt.subplots(3, 2, figsize=(12.8, 7.6))
    for row, index in enumerate(indices):
        time = recording["frames"][index].time
        for column, view in enumerate((1, 0)):
            ax = axes[row, column]
            artists = setup_map(ax, recording, view)
            paint_map(ax, recording, index, view, artists, True)
            ax.set_title(f"{'Env driver' if view == 1 else 'Ego'} · t = {time:.1f} s", loc="left", fontsize=14)
            ax.tick_params(labelsize=10)
            ax.xaxis.label.set_fontsize(11)
            ax.yaxis.label.set_fontsize(11)
    fig.tight_layout(pad=1.8, h_pad=2, w_pad=2)
    fig.savefig(ASSETS / "zone_perspectives.svg")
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
        elif key == "zone":
            zone_figure(recording)
        for view in (1, 0):
            render(key, example, recording, view)
        print(f"{key}: both views share one collision-free rollout", flush=True)
    (ASSETS / "examples.js").write_text("window.driverExamples = " + json.dumps(metadata, indent=2) + ";\n")


if __name__ == "__main__":
    main()
