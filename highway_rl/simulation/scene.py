"""Load the first merging road and its initial vehicle states."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from shapely.geometry.base import BaseGeometry
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from dg_commons.sim.scenarios import load_commonroad_scenario
from dg_commons.sim.scenarios.model_from_dyn_obstacle import infer_model_from_cr_dyn_obstacle

from highway_rl.simulation.dynamics import Vehicle


SCENARIO_DIRECTORY = (
    Path(__file__).resolve().parents[2]
    / "student-group-pdm4ar-2024hs-ex12-tailgaters-master/src/pdm4ar/exercises_def/ex12"
)


@dataclass
class Scene:
    lane_polygons: list[np.ndarray]
    routes: list[LineString]
    vehicle_routes: list[int]
    road: BaseGeometry
    vehicles: list[Vehicle]


def load_scene(vehicle_indices: tuple[int, ...] = (0,)) -> Scene:
    """Read the ZAM merging map. By default, include only the ego vehicle."""
    scenario, _ = load_commonroad_scenario("ZAM_Zip-1_64_T-1", str(SCENARIO_DIRECTORY))
    network = scenario.lanelet_network
    lanes = [network.find_lanelet_by_id(i) for i in (25, 26, 27, 28, 24)]
    polygons = [np.vstack((lane.left_vertices, lane.right_vertices[::-1])) for lane in lanes]
    routes = []
    for lane_ids in ((25, 28, 24), (26, 27, 24)):
        first, *following = [network.find_lanelet_by_id(i).center_vertices for i in lane_ids]
        # Adjacent lanelets share their endpoint; include that point once.
        routes.append(LineString(np.vstack([first, *(points[1:] for points in following)])))
    vehicles = []
    for index in vehicle_indices:
        model = infer_model_from_cr_dyn_obstacle(scenario.dynamic_obstacles[index], color="royalblue")
        # Highway traffic stops at zero speed instead of reversing when braking.
        parameters = replace(model.vp, vx_limits=(0.0, model.vp.vx_limits[1]))
        vehicles.append(Vehicle(model.get_state(), model.model_geometry, parameters))
    return Scene(
        lane_polygons=polygons,
        routes=routes,
        vehicle_routes=[
            int(np.argmin([route.distance(Point(car.state.x, car.state.y)) for route in routes]))
            for car in vehicles
        ],
        road=unary_union([Polygon(points) for points in polygons]),
        vehicles=vehicles,
    )
