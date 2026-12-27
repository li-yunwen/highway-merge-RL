"""Export local driver and Ego views of a recorded RL episode."""

import imageio.v2 as imageio
import numpy as np

from highway_rl.drivers.traffic import TrafficDriver
from highway_rl.rendering.perspective import render_perspective


def continue_with_idm(env, info):
    """Append two seconds of unscored car following to a successful replay."""
    if info["status"] != "success":
        return []
    return [round(controls[0].acceleration, 3)
            for controls in idm_steps(env.sim, env.tracker, env.traffic)]


def idm_steps(sim, tracker, traffic):
    """Expose each command before advancing so replay overlays match the frame."""
    tracker.route = tracker.target
    driver = TrafficDriver(tracker.target)
    for _ in range(round(2 / sim.dt)):
        acceleration = driver.control(sim.observe(0)).acceleration
        ego = tracker.track(sim.vehicles[0], acceleration)
        controls = [ego] + [d.control(sim.observe(i)) for i, d in enumerate(traffic, 1)]
        yield controls
        frame = sim.step(controls)
        if frame.collision or frame.offroad:
            break


def render(env, case, actions, key, info, assets, plans, idm):
    sim = env.sim
    frames = sim.frames
    focus = case.focus
    if info["status"] == "collision":
        ego = sim.vehicles[0]
        focus = next((i for i, v in enumerate(sim.vehicles[1:], 1)
                      if v.footprint.intersects(ego.footprint)), focus)
    # Reconstruct both local observations from the recorded frame and its predecessor.
    speeds = np.array([[s.vx for s in frame.states] for frame in frames])
    times = np.array([frame.time for frame in frames])
    for actor, role in [(focus, "env"), (0, "ego")]:
        route = sim.scene.routes[sim.scene.vehicle_routes[actor]]
        desired = case.traffic[actor-1].parameters.desired_speed if actor else None
        history = np.column_stack((times, speeds[:, actor]))
        with imageio.get_writer(assets / f"{key}_{role}.mp4", fps=10, codec="libx264",
                                quality=7, ffmpeg_params=["-movflags", "+faststart"]) as writer:
            for i, frame in enumerate(frames):
                sim.frames = frames[max(0, i-1):i+1]
                for vehicle, state in zip(sim.vehicles, frame.states):
                    vehicle.state = state
                label = ""
                step = i - (len(frames) - 1 - len(idm))
                following = bool(idm) and step >= 0
                if not actor and following:
                    route, label = env.tracker.target, "IDM · lane following"
                elif not actor:
                    route, label = plans[min(i // 5, len(plans)-1)]
                if actor:
                    acceleration = env.traffic[actor-1].control(sim.observe(actor)).acceleration
                elif following:
                    acceleration = idm[min(step, len(idm)-1)]
                else:
                    acceleration = (-2, 0, 2)[actions[min(i // 5, len(actions)-1)] % 3]
                outcome = info["status"].upper() if i == len(frames)-1 else ""
                if following:
                    outcome = "EGO ON IDM" if not frame.collision else "IDM · COLLISION"
                image = render_perspective(sim.scene, sim.observe(actor), route, frame.time,
                    acceleration, desired, history[:i+1], case.time_limit, focus=None,
                    opening_x=case.opening_x if case.approach_length else None, reference=None, outcome=outcome, ego_label=label)
                writer.append_data(image)
                if i == 0:
                    imageio.imwrite(assets / f"{key}_{role}.jpg", image)
            for _ in range(0 if idm else 10):
                writer.append_data(image)
    sim.frames = frames
    return focus, speeds[-1, 0]


