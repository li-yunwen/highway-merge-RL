"""Local perception, motion-based conflicts, and IDM following."""

from dataclasses import replace
from math import atan2, inf, nextafter
import unittest

from dg_commons.sim.models.vehicle_structures import VehicleGeometry
from dg_commons.sim.models.vehicle_utils import VehicleParameters
from shapely import line_merge
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from highway_rl.drivers.conflicts import acceleration_to_reach, arrival_time, predict_motion, route_conflicts
from highway_rl.drivers.traffic import DriverParameters, TrafficDriver
from highway_rl.simulation.dynamics import Control, State, Vehicle
from highway_rl.simulation.env import Environment
from highway_rl.simulation.scene import Scene, load_scene


def make_scene(routes, positions):
    vehicles = []
    for route, (progress, speed) in zip(routes, positions):
        point, ahead = route.interpolate(progress), route.interpolate(progress + 0.1)
        vehicles.append(Vehicle(
            State(x=point.x, y=point.y, psi=atan2(ahead.y - point.y, ahead.x - point.x), vx=speed, delta=0),
            VehicleGeometry.default_car(),
            replace(VehicleParameters.default_car(), vx_limits=(0.0, 36.0)),
        ))
    return Scene([], routes, list(range(len(routes))), unary_union([r.buffer(5) for r in routes]), vehicles)


def crossing(distance=40.0):
    return make_scene([LineString([(-80, 0), (80, 0)]), LineString([(0, -80), (0, 80)])],
                      [(80 - distance, 10), (80 - distance, 10)])


def conflicts(route, observation):
    other, = observation.neighbors
    motion = predict_motion(other, 5)
    return route_conflicts(route, observation.vehicle, motion, 5, 2)[2]


class TrafficTests(unittest.TestCase):
    def test_travel_times_include_stopping_and_speed_saturation(self):
        for distance, speed, time, limit in ((40, 10, 3, 36), (40, 10, 5, 36), (80, 10, 5, 20)):
            a = acceleration_to_reach(distance, speed, time, limit)
            self.assertAlmostEqual(arrival_time(distance, speed, a, limit), time)
        self.assertEqual(arrival_time(20, 10, -3), inf)
        boundary = acceleration_to_reach(4, 10, 3, 36)
        self.assertEqual(arrival_time(4, 10, nextafter(boundary, -inf)), inf)
        self.assertLess(arrival_time(4, 10, nextafter(boundary, inf)), 3)

    def test_observation_window_limits_which_cars_affect_control(self):
        route = LineString([(-80, 0), (80, 0)])
        scene = make_scene([route, route], [(60, 10), (91, 0)])
        env = Environment(scene)
        driver = TrafficDriver(route, DriverParameters(desired_speed=10))
        hidden = env.observe(0, radius=30)
        visible = env.observe(0, radius=40)
        self.assertEqual(hidden.neighbors, ())
        self.assertEqual(len(visible.neighbors), 1)
        self.assertEqual(driver.control(hidden).acceleration, 0)
        self.assertLess(driver.control(visible).acceleration, 0)
        env.step([Control(), Control()])
        self.assertEqual(hidden.vehicle.state.x, -20)

    def test_other_routes_and_steering_inputs_do_not_enter_the_observation(self):
        scene = crossing()
        env = Environment(scene)
        driver = TrafficDriver(scene.routes[0], DriverParameters(desired_speed=10, yielding=4))
        initial = env.observe(0)
        command = driver.control(initial)
        scene.vehicle_routes[1] = 0
        env.vehicles[1].state.delta = 0.8
        self.assertEqual(env.observe(0).neighbors, initial.neighbors)
        self.assertEqual(driver.control(env.observe(0)), command)

    def test_observed_lateral_velocity_comes_from_visible_motion(self):
        route = LineString([(-80, 0), (80, 0)])
        scene = make_scene([route, route], [(60, 10), (80, 10)])
        scene.vehicles[1].state.delta = 0.2
        env = Environment(scene)
        self.assertEqual(env.observe(0).neighbors[0].velocity[1], 0)
        env.step([Control(), Control()])
        other, = env.observe(0).neighbors
        self.assertGreater(other.velocity[1], 0)
        self.assertGreater(other.yaw_rate, 0)
        motion = predict_motion(other, 5)
        self.assertGreater(motion.path.coords[-1][1], other.position[1])
        straight = predict_motion(replace(other, yaw_rate=0), 5)
        self.assertGreater(motion.path.coords[-1][1], straight.path.coords[-1][1])

    def test_preferences_choose_feasible_passing_orders(self):
        scene = crossing()
        observation = Environment(scene).observe(0)
        regions = conflicts(scene.routes[0], observation)
        first = TrafficDriver(scene.routes[0], DriverParameters(desired_speed=10, go_first=4)).control(observation)
        after = TrafficDriver(scene.routes[0], DriverParameters(desired_speed=10, yielding=4)).control(observation)
        self.assertGreater(first.acceleration, 0)
        self.assertLess(after.acceleration, 0)
        for region in regions:
            for command in (first, after):
                self.assertTrue(
                    arrival_time(region.exit, 10, command.acceleration) <= arrival_time(region.other_entry, 10) + 1e-10
                    or arrival_time(region.other_exit, 10) <= arrival_time(region.entry, 10, command.acceleration) + 1e-10,
                )
        near = crossing(distance=12)
        command = TrafficDriver(near.routes[0], DriverParameters(desired_speed=10, go_first=100)).control(Environment(near).observe(0))
        self.assertLess(command.acceleration, 0)

    def test_clear_arrivals_and_parallel_motion_keep_idm(self):
        scene = crossing()
        scene.vehicles[1].state.y = -55
        p = DriverParameters(desired_speed=10, yielding=100, go_first=100)
        self.assertEqual(TrafficDriver(scene.routes[0], p).control(Environment(scene).observe(0)).acceleration, 0)
        scene.vehicles[1].state = State(x=-40, y=3.5, psi=0, vx=10, delta=0)
        # Its private route still crosses the own path; observed motion does not.
        self.assertEqual(conflicts(scene.routes[0], Environment(scene).observe(0)), [])
        self.assertEqual(TrafficDriver(scene.routes[0], p).control(Environment(scene).observe(0)).acceleration, 0)

    def test_lateral_incursion_is_predicted_without_a_merging_route(self):
        main = LineString([(-80, 0), (80, 0)])
        parallel = LineString([(-80, 3.5), (80, 3.5)])
        scene = make_scene([main, parallel], [(55, 10), (55, 10)])
        scene.vehicles[1].state.psi = -0.1
        observation = Environment(scene).observe(0)
        self.assertTrue(conflicts(main, observation))
        command = TrafficDriver(main, DriverParameters(desired_speed=10, yielding=4)).control(observation)
        self.assertLess(command.acceleration, 0)

    def test_idm_follows_an_observed_leader_after_merging(self):
        scene = load_scene((0, 1))
        shared = line_merge(scene.routes[0].intersection(scene.routes[1]))
        join = Point(shared.coords[0])
        for index, distance, speed in ((0, 35, 5), (1, 20, 10)):
            route = scene.routes[scene.vehicle_routes[index]]
            station = route.project(join) + distance
            point, ahead = route.interpolate(station), route.interpolate(station + 0.1)
            scene.vehicles[index].state = State(x=point.x, y=point.y, psi=atan2(ahead.y - point.y, ahead.x - point.x), vx=speed, delta=0)
        driver = TrafficDriver(scene.routes[1], DriverParameters(go_first=100))
        observation = Environment(scene).observe(1)
        self.assertIsNotNone(driver.following(observation.vehicle, observation.neighbors[0]))
        self.assertLess(driver.control(observation).acceleration, 0)

    def test_stationary_crosswise_body_remains_an_obstacle(self):
        scene = crossing(distance=15)
        scene.vehicles[1].state.y = 0
        scene.vehicles[1].state.vx = 0
        env = Environment(scene)
        driver = TrafficDriver(scene.routes[0], DriverParameters(desired_speed=10, go_first=100))
        for _ in range(40):
            frame = env.step([driver.control(env.observe(0)), Control()])
            self.assertFalse(frame.collision)
        self.assertLess(env.vehicles[0].state.vx, 0.1)

    def test_vehicle_dimensions_extend_occupancy(self):
        scene = crossing()
        short = conflicts(scene.routes[0], Environment(scene).observe(0))
        scene.vehicles[0].geometry = replace(scene.vehicles[0].geometry, lf=3, lr=3)
        long = conflicts(scene.routes[0], Environment(scene).observe(0))
        self.assertLess(min(r.entry for r in long), min(r.entry for r in short))
        self.assertGreater(max(r.exit for r in long), max(r.exit for r in short))

    def test_tracks_the_map_through_the_merge(self):
        scene = load_scene()
        driver = TrafficDriver(scene.routes[scene.vehicle_routes[0]], DriverParameters(desired_speed=10))
        env = Environment(scene)
        for _ in range(120):
            frame = env.step([driver.control(env.observe(0))])
            self.assertFalse(frame.offroad)
        self.assertGreater(env.vehicles[0].state.x, 0)


if __name__ == "__main__":
    unittest.main()
