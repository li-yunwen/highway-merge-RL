"""Run three vehicles with continuously parameterized traffic drivers."""

import argparse
from math import atan2
from pathlib import Path

from highway_rl.drivers.traffic import DriverParameters, TrafficDriver
from highway_rl.rendering.video import export_video
from highway_rl.simulation.dynamics import State
from highway_rl.simulation.env import Environment
from highway_rl.simulation.scene import load_scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yielding", type=float, default=0.8, help="Preference for passing after another car")
    parser.add_argument("--go-first", type=float, default=0.0, help="Preference for passing before another car")
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/simulation/traffic.mp4"))
    args = parser.parse_args()

    scene = load_scene((0, 1, 2))
    # The ramp car starts ahead of the rear main-lane car, with another car further ahead.
    for index, progress in enumerate((125.0, 115.0, 160.0)):
        route = scene.routes[scene.vehicle_routes[index]]
        point = route.interpolate(progress)
        ahead = route.interpolate(progress + 0.5)
        scene.vehicles[index].state = State(
            x=point.x, y=point.y, psi=atan2(ahead.y - point.y, ahead.x - point.x), vx=10, delta=0,
        )

    drivers = [
        TrafficDriver(scene.routes[scene.vehicle_routes[0]], DriverParameters(desired_speed=11, yielding=1.0)),
        TrafficDriver(scene.routes[scene.vehicle_routes[1]], DriverParameters(yielding=args.yielding, go_first=args.go_first)),
        TrafficDriver(scene.routes[scene.vehicle_routes[2]]),
    ]
    env = Environment(scene)
    for _ in range(round(args.seconds / env.dt)):
        controls = [driver.control(env.observe(index)) for index, driver in enumerate(drivers)]
        frame = env.step(controls)
        if frame.collision or frame.offroad:
            break
    export_video(scene, env.frames, args.output)
    print(f"Saved {len(env.frames)} frames to {args.output}")


if __name__ == "__main__":
    main()
