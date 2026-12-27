"""Evaluate the fixed PD baseline and build its local HTML report.

Run: uv run python -m highway_rl.baselines.evaluate
"""

from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
import csv
import json

import imageio.v2 as imageio
import numpy as np
from shapely.geometry import LineString

from highway_rl.baselines.pd import PDDriver, PDParameters
from highway_rl.rendering.replay import idm_steps
from highway_rl.rendering.perspective import render_perspective
from highway_rl.simulation.merge import MergeGoal
from highway_rl.simulation.env import Environment, Frame
from highway_rl.simulation.observation import Observation
from highway_rl.simulation.scenarios import SCENARIOS, Scenario, build_scene, build_traffic, scenario_catalog
from highway_rl.simulation.scene import Scene


REPORT = Path(__file__).resolve().parents[2] / "docs/pd_baseline"
PARAMETERS = PDParameters()


@dataclass
class Rollout:
    scenario: Scenario
    scene: Scene
    frames: list[Frame]
    observations: list[tuple[Observation, Observation]]  # environment focus, Ego
    commands: np.ndarray
    metrics: dict
    ego_path: LineString
    forecasts: list
    references: list[tuple[str, int | None]]
    idm: list[float]

    @property
    def hold_frames(self):
        return 0 if self.idm else 20


def actor_name(index):
    return "Ego" if index == 0 else f"V{index}"


def run_scenario(scenario: Scenario) -> Rollout:
    scene = build_scene(scenario)
    env = Environment(scene)
    ego = PDDriver(*scene.routes, scenario.opening_x, PARAMETERS, env.dt)
    traffic = build_traffic(scene, scenario)
    goal = MergeGoal(scene.lane_polygons[1])
    start_time = None
    forecasts = []
    commands, observations, references = [], [], []
    minimum_clearance = min(env.vehicles[0].footprint.distance(vehicle.footprint) for vehicle in env.vehicles[1:])
    collision_pairs, offroad_actors = [], []
    status = "timeout"

    for step in range(round(scenario.time_limit / env.dt)):
        seen = [env.observe(index) for index in range(len(scene.vehicles))]
        controls = [ego.control(seen[0])] + [driver.control(seen[i + 1]) for i, driver in enumerate(traffic)]
        if ego.start_x is not None and start_time is None:
            start_time = round(env.time, 1)
        references.append(ego.reference)
        forecasts.append(ego.forecast)
        observations.append((seen[scenario.focus], seen[0]))
        commands.append([[control.acceleration, control.steering_rate] for control in controls])
        frame = env.step(controls)
        shapes = [vehicle.footprint for vehicle in env.vehicles]
        minimum_clearance = min(minimum_clearance, *(shapes[0].distance(shape) for shape in shapes[1:]))
        if frame.collision:
            collision_pairs = [[i, j] for i, j in combinations(range(len(shapes)), 2) if shapes[i].intersects(shapes[j])]
            status = "collision" if any(0 in pair for pair in collision_pairs) else "traffic_collision"
            break
        if frame.offroad:
            offroad_actors = [i for i, shape in enumerate(shapes) if not scene.road.covers(shape)]
            status = "offroad" if 0 in offroad_actors else "traffic_offroad"
            break
        if goal.reached(env.observe(0)):
            status = "success"
            break
    speed = np.asarray([frame.states[0].vx for frame in env.frames])
    acceleration = np.diff(speed) / env.dt
    metrics = dict(
        identifier=scenario.identifier, level=scenario.level, status=status,
        elapsed=round(frame.time, 3), completion_time=round(frame.time, 3) if status == "success" else None,
        merge_time=round(frame.time, 3) if status == "success" else None,
        minimum_clearance=round(minimum_clearance, 3),
        mean_speed=round(float(np.mean(speed)), 3),
        acceleration_rms=round(float(np.sqrt(np.mean(acceleration ** 2))), 3),
        peak_braking=round(float(max(0, -np.min(acceleration))), 3),
        waiting_time=round(float(np.sum(speed[1:] < 0.5) * env.dt), 3),
        road=scenario.road, start_time=start_time,
        start_x=round(ego.start_x, 2) if ego.start_x is not None else None,
        distance=round(frame.states[0].x - scenario.ego_x, 3),
        collision_pairs=collision_pairs, offroad_actors=offroad_actors,
    )
    ego_path = ego.route
    idm = []
    if status == "success":
        for controls in idm_steps(env, ego, traffic):
            observations.append((env.observe(scenario.focus), env.observe(0)))
            references.append(("IDM", None))
            commands.append([[c.acceleration, c.steering_rate] for c in controls])
            idm.append(round(controls[0].acceleration, 3))
    observations.append((env.observe(scenario.focus), env.observe(0)))
    references.append(references[-1])
    commands.append(commands[-1])
    return Rollout(scenario, scene, env.frames, observations, np.asarray(commands), metrics,
                   ego_path, forecasts, references, idm)


def outcome_label(metrics):
    status = metrics["status"]
    if status == "success":
        return "Merge completed"
    if status.endswith("collision"):
        pairs = ["–".join(actor_name(i) for i in pair) for pair in metrics["collision_pairs"]]
        return "Collision: " + ", ".join(pairs)
    if status.endswith("offroad"):
        return "Road departure: " + ", ".join(actor_name(i) for i in metrics["offroad_actors"])
    return "20 s time limit reached"


def export_videos(rollout: Rollout):
    assets = REPORT / "assets"
    scene, scenario = rollout.scene, rollout.scenario
    for perspective, actor, role in ((0, scenario.focus, "env"), (1, 0, "ego")):
        route = scene.routes[scene.vehicle_routes[actor]]
        target = PARAMETERS.desired_speed if actor == 0 else scenario.traffic[actor - 1].parameters.desired_speed
        history = np.asarray([[frame.time, frame.states[actor].vx] for frame in rollout.frames])
        last_check = None
        path = assets / f"{scenario.identifier}_{role}.mp4"
        with imageio.get_writer(path, fps=10, codec="libx264", quality=7, ffmpeg_params=["-movflags", "+faststart"]) as writer:
            for index, frame in enumerate(rollout.frames):
                start = rollout.metrics["start_time"]
                following = rollout.references[index][0] == "IDM"
                if actor == 0 and following:
                    route = scene.routes[1]
                    target = None
                elif actor == 0 and start is not None and round(frame.time, 1) >= start:
                    route = rollout.ego_path
                if actor == 0 and index < len(rollout.forecasts) and rollout.forecasts[index] is not None:
                    last_check = rollout.forecasts[index]
                image = render_perspective(
                    scene, rollout.observations[index][perspective], route, frame.time,
                    rollout.commands[index, actor, 0], target, history[:index + 1],
                    max(scenario.time_limit, rollout.frames[-1].time), scenario.focus, scenario.opening_x, rollout.references[index],
                    "EGO ON IDM" if following else outcome_label(rollout.metrics) if index == len(rollout.frames) - 1 else "",
                    ego_label="IDM · lane following" if following else "",
                    gap_check=(last_check, PARAMETERS.minimum_gap, start) if actor == 0 and not following else None,
                )
                writer.append_data(image)
                if index == 0:
                    imageio.imwrite(assets / f"{scenario.identifier}_{role}.jpg", image)
            for _ in range(rollout.hold_frames):
                writer.append_data(image)


def initial_scene_svg(scene: Scene, scenario: Scenario) -> str:
    def screen(x, y):
        return (45 + (x + 145) * 4.8, 90 - y * 4.8)
    def coordinates(points):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in (screen(*point) for point in points))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 180"><rect width="1000" height="180" fill="white"/>']
    for polygon in scene.lane_polygons:
        parts.append(f'<polygon points="{coordinates(polygon)}" fill="#e6e9ed" stroke="#b5bcc4" stroke-width="1"/>')
    x, y = screen(scenario.opening_x, 1.75)
    parts.append(f'<path d="M0 {y} H{x}" stroke="#303942" stroke-width="2"/>')
    parts.append(f'<path d="M{x} {y} V36" stroke="#303942" stroke-dasharray="3 3"/>')
    parts.append(f'<text x="{x}" y="29" text-anchor="middle" font-family="sans-serif" font-size="13">Lane change allowed</text>')
    for i, vehicle in enumerate(scene.vehicles):
        color = "#245b94" if i == 0 else "#303942" if i == scenario.focus else "#737c86"
        parts.append(f'<polygon points="{coordinates(vehicle.footprint.exterior.coords)}" fill="{color}"/>')
        x, y = screen(vehicle.state.x, vehicle.state.y)
        y += -15 if i == 0 else 24
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" text-anchor="middle" font-family="sans-serif" font-size="13">{actor_name(i)}</text>')
    for value in (-140, -100, -60, -20, 20):
        x, _ = screen(value, 0)
        parts.append(f'<text x="{x:.1f}" y="169" fill="#737c86" text-anchor="middle" font-family="sans-serif" font-size="12">{value} m</text>')
    return "".join(parts) + "</svg>"


def save_results(rollouts):
    metadata = dict(
        controller="Gap selection, PD gap and preview-heading tracking", parameters=asdict(PARAMETERS),
        dt=0.1, observation_radius=60, failure_hold=2,
        scenarios=[dict(**asdict(r.scenario), metrics=r.metrics, frames=len(r.frames),
                        forecasts=[gap for gap in r.forecasts if gap is not None],
                        references=[(round(r.frames[i].time, 1), role, car)
                                    for i, (role, car) in enumerate(r.references)
                                    if i == 0 or r.references[i] != r.references[i - 1]],
                        video_duration=(len(r.frames) + r.hold_frames) / 10) for r in rollouts],
    )
    (REPORT / "assets/results.js").write_text("window.baselineResults = " + json.dumps(metadata, indent=2) + ";\n")
    rows = [{k: v for k, v in r.metrics.items() if k not in ("collision_pairs", "offroad_actors")} for r in rollouts]
    with (REPORT / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (REPORT / "scenarios.json").write_text(json.dumps(scenario_catalog(), indent=2) + "\n")


def main():
    (REPORT / "assets").mkdir(parents=True, exist_ok=True)
    rollouts = []
    for scenario in SCENARIOS:
        rollout = run_scenario(scenario)
        rollouts.append(rollout)
        print(f"{scenario.identifier}: {rollout.metrics['status']} at {rollout.metrics['elapsed']:.1f} s; clearance {rollout.metrics['minimum_clearance']:.2f} m", flush=True)
    save_results(rollouts)
    for rollout in rollouts:
        export_videos(rollout)
        (REPORT / f"assets/{rollout.scenario.identifier}_initial.svg").write_text(initial_scene_svg(rollout.scene, rollout.scenario))
        print(f"Rendered {rollout.scenario.identifier}: Env + Ego", flush=True)
    print(f"Report: {REPORT / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
