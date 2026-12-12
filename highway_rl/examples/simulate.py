"""Run one vehicle with a constant command, then export its motion."""

import argparse
from pathlib import Path

from highway_rl.rendering.video import export_video
from highway_rl.simulation.dynamics import Control
from highway_rl.simulation.env import Environment
from highway_rl.simulation.scene import load_scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/simulation/straight.mp4"))
    args = parser.parse_args()

    scene = load_scene()
    env = Environment(scene, dt=0.1)
    control = Control(acceleration=0.5, steering_rate=0.0)
    for _ in range(round(args.seconds / env.dt)):
        frame = env.step([control])
        if frame.collision or frame.offroad:
            break

    export_video(scene, env.frames, args.output)
    print(f"Saved {len(env.frames)} frames to {args.output}")


if __name__ == "__main__":
    main()
