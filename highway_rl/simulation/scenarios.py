"""Fifteen fixed merging scenarios, defined independently of the ego controller."""

from dataclasses import asdict, dataclass, replace
from typing import Literal
from functools import cache

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from highway_rl.drivers.traffic import TrafficDriver, DriverParameters
from highway_rl.simulation.dynamics import State
from highway_rl.simulation.scene import Scene, load_scene


@dataclass(frozen=True)
class TrafficCar:
    x: float  # initial world x coordinate (m)
    speed: float  # m/s
    parameters: DriverParameters = DriverParameters()
    route: int = 1  # 0: source lane, 1: target lane


@dataclass(frozen=True)
class Scenario:
    identifier: str
    level: str
    title: str
    description: str
    ego_x: float
    ego_speed: float
    traffic: tuple[TrafficCar, ...]
    road: Literal["ramp", "parallel"] = "ramp"
    focus: int = 1  # environment vehicle shown in the paired video
    time_limit: float = 20.0  # s
    approach_length: float = 20.0  # solid lane divider from Ego's starting position

    @property
    def opening_x(self) -> float:
        return self.ego_x + self.approach_length


SCENARIOS = (
    Scenario("simple_01", "simple", "Clear gap ahead",
        "A main-lane car is far ahead. Ego can approach the merge at cruising speed.", -65, 8, (
            TrafficCar(-25, 9, DriverParameters(desired_speed=10)),
        )),
    Scenario("simple_02", "simple", "Yielding neighbor",
        "A nearby main-lane driver favors passing after Ego.", -55, 7, (
            TrafficCar(-58, 7, DriverParameters(desired_speed=8, yielding=4)),
        ), road="parallel"),
    Scenario("simple_03", "simple", "Faster car from behind",
        "A faster main-lane driver approaches from behind and favors passing first.", -55, 8, (
            TrafficCar(-78, 11, DriverParameters(desired_speed=12, go_first=4)),
        )),
    Scenario("simple_04", "simple", "Slow source-lane leader",
        "Ego follows a slower vehicle in its current lane.", -65, 9, (
            TrafficCar(-40, 5, DriverParameters(desired_speed=6), route=0),
        ), road="parallel"),
    Scenario("simple_05", "simple", "Ego arrives first",
        "Ego starts faster and ahead of a slower main-lane car.", -50, 11, (
            TrafficCar(-95, 7, DriverParameters(desired_speed=8)),
        )),
    Scenario("medium_01", "medium", "Merge between moving cars",
        "A front car and a rear car bound the initial main-lane gap.", -65, 9, (
            TrafficCar(-35, 8, DriverParameters(desired_speed=9)),
            TrafficCar(-82, 9, DriverParameters(desired_speed=10)),
            TrafficCar(-125, 9, DriverParameters(desired_speed=10)),
        ), road="parallel", focus=2),
    Scenario("medium_02", "medium", "Rear driver opens a gap",
        "The nearest rear main-lane driver has a strong yielding preference.", -55, 8, (
            TrafficCar(-22, 8, DriverParameters(desired_speed=9)),
            TrafficCar(-64, 8, DriverParameters(desired_speed=10, yielding=4)),
            TrafficCar(-108, 8, DriverParameters(desired_speed=9)),
        ), focus=2),
    Scenario("medium_03", "medium", "Rear driver wants to pass",
        "A faster rear driver favors going first while another car occupies the space ahead.", -55, 8, (
            TrafficCar(-18, 10, DriverParameters(desired_speed=11)),
            TrafficCar(-72, 12, DriverParameters(desired_speed=13, go_first=4, time_headway=1.0)),
            TrafficCar(-128, 10, DriverParameters(desired_speed=11)),
        ), road="parallel", focus=2),
    Scenario("medium_04", "medium", "Slow main-lane flow",
        "Ego approaches faster than a main-lane queue led by a slow car.", -55, 10, (
            TrafficCar(-18, 5, DriverParameters(desired_speed=5)),
            TrafficCar(-62, 7, DriverParameters(desired_speed=8, time_headway=1.5)),
            TrafficCar(-108, 8, DriverParameters(desired_speed=9)),
        ), focus=2),
    Scenario("medium_05", "medium", "Source-lane leader and competing traffic",
        "A source-lane leader slows Ego while two main-lane cars approach the same road space.", -58, 8, (
            TrafficCar(-32, 5, DriverParameters(desired_speed=6), route=0),
            TrafficCar(-48, 8, DriverParameters(desired_speed=9, go_first=2)),
            TrafficCar(-96, 10, DriverParameters(desired_speed=11, go_first=4)),
        ), road="parallel", focus=2),
    Scenario("crowded_01", "crowded", "Short main-lane gaps",
        "Six main-lane cars form a slow stream with roughly twenty-meter spacing.", -65, 7, (
            TrafficCar(-10, 6, DriverParameters(desired_speed=7)),
            TrafficCar(-30, 6, DriverParameters(desired_speed=7)),
            TrafficCar(-50, 6, DriverParameters(desired_speed=7)),
            TrafficCar(-70, 6, DriverParameters(desired_speed=7)),
            TrafficCar(-90, 6, DriverParameters(desired_speed=7)),
            TrafficCar(-110, 6, DriverParameters(desired_speed=7)),
        ), road="parallel", focus=4),
    Scenario("crowded_02", "crowded", "Closing platoon",
        "Rear cars are faster than the front of the stream; nearby drivers favor going first.", -52, 8, (
            TrafficCar(-5, 5, DriverParameters(desired_speed=6)),
            TrafficCar(-26, 6, DriverParameters(desired_speed=7)),
            TrafficCar(-47, 7, DriverParameters(desired_speed=8, go_first=2)),
            TrafficCar(-68, 8, DriverParameters(desired_speed=10, go_first=4, time_headway=1.0)),
            TrafficCar(-89, 9, DriverParameters(desired_speed=10)),
            TrafficCar(-110, 10, DriverParameters(desired_speed=11)),
        ), focus=4),
    Scenario("crowded_03", "crowded", "Cooperative slow stream",
        "Several drivers favor yielding, but the available gaps are short.", -62, 6, (
            TrafficCar(-10, 5, DriverParameters(desired_speed=6, yielding=1)),
            TrafficCar(-31, 5, DriverParameters(desired_speed=6, yielding=2)),
            TrafficCar(-52, 5, DriverParameters(desired_speed=6, yielding=3)),
            TrafficCar(-73, 5, DriverParameters(desired_speed=6, yielding=4)),
            TrafficCar(-94, 5, DriverParameters(desired_speed=6, yielding=2)),
            TrafficCar(-115, 5, DriverParameters(desired_speed=6, yielding=1)),
        ), road="parallel", focus=4),
    Scenario("crowded_04", "crowded", "Parallel queue beside a platoon",
        "A slow source-lane leader constrains Ego while five main-lane cars pass nearby.", -70, 6, (
            TrafficCar(-43, 4, DriverParameters(desired_speed=5), route=0),
            TrafficCar(-10, 5, DriverParameters(desired_speed=6)),
            TrafficCar(-32, 6, DriverParameters(desired_speed=7)),
            TrafficCar(-54, 6, DriverParameters(desired_speed=8, yielding=2)),
            TrafficCar(-76, 7, DriverParameters(desired_speed=8, go_first=3)),
            TrafficCar(-98, 7, DriverParameters(desired_speed=8)),
        ), road="parallel", focus=4),
    Scenario("crowded_05", "crowded", "Late approach to a tight gap",
        "Ego starts near the ramp end beside a dense main-lane stream.", -30, 9, (
            TrafficCar(10, 6, DriverParameters(desired_speed=8)),
            TrafficCar(-8, 6, DriverParameters(desired_speed=8)),
            TrafficCar(-26, 7, DriverParameters(desired_speed=9, yielding=1)),
            TrafficCar(-44, 7, DriverParameters(desired_speed=9, go_first=4)),
            TrafficCar(-62, 8, DriverParameters(desired_speed=10)),
            TrafficCar(-80, 8, DriverParameters(desired_speed=10)),
        ), focus=4),
)


def change_path(source: LineString, target: LineString, x: float, length: float) -> LineString:
    """A smooth lateral shift starting at x on these straight lanes."""
    y0, y1 = source.coords[0][1], target.coords[0][1]
    points = [(x + length*u, y0 + (y1-y0)*u*u*(3-2*u)) for u in np.linspace(0, 1, 31)]
    return LineString([source.coords[0], *points, target.coords[-1]])


@cache
def _vehicle_template():
    # Only geometry and limits are reused. Every start gets its own state.
    return load_scene().vehicles[0]


def build_traffic(scene, scenario):
    return [
        TrafficDriver(scene.routes[car.route], car.parameters)
        for car in scenario.traffic
    ]


def build_scene(scenario: Scenario) -> Scene:
    """Lane 0 is the starting lane. Ego can initiate a move to lane 1 from opening_x onward."""
    template = _vehicle_template()
    end = 10 if scenario.road == "ramp" else 400
    source = LineString([(-200, 3.5), (end, 3.5)])
    target = LineString([(-200, 0), (400, 0)])
    lanes = [source, target]
    # The ramp loses width over the last 25 m beyond its full-width section.
    edge = 35 if scenario.road == "ramp" else end
    polygons = [Polygon([(-200, 1.75), (edge, 1.75), (end, 5.25), (-200, 5.25)]),
                target.buffer(1.75, cap_style=2)]
    starts = [(0, scenario.ego_x, scenario.ego_speed)] + [
        (car.route, car.x, car.speed) for car in scenario.traffic
    ]
    vehicles = []
    for lane, x, speed in starts:
        state = State(x=x, y=lanes[lane].coords[0][1], psi=0, vx=speed, delta=0)
        vehicles.append(replace(template, state=state))
    return Scene([np.asarray(p.exterior.coords) for p in polygons], lanes,
                 [lane for lane, _, _ in starts], unary_union(polygons), vehicles)


def scenario_catalog() -> list[dict]:
    return [asdict(scenario) for scenario in SCENARIOS]
