from curses import init_color
import random
from dataclasses import dataclass
from tkinter import NO
from turtle import distance
from networkx import cubical_graph
from shapely import difference
import shapely
from shapely.geometry import Point, LineString, Polygon
from shapely.affinity import translate
from typing import List, Sequence, Mapping

from commonroad.scenario.lanelet import LaneletNetwork
from dg_commons import PlayerName
from dg_commons.sim.goals import PlanningGoal
from dg_commons.sim import SimObservations, InitSimObservations
from dg_commons.sim.agents import Agent
from dg_commons.sim.models.obstacles import StaticObstacle
from dg_commons.sim.models.vehicle import VehicleCommands
from dg_commons.sim.models.vehicle_structures import VehicleGeometry
from dg_commons.sim.models.vehicle_utils import VehicleParameters
import numpy as np
import cvxpy as cp
import math

from sympy import GoldenRatio

from pdm4ar.exercises.ex02.structures import X
from pdm4ar.exercises_def.ex08 import sim_context


@dataclass(frozen=True)
class Pdm4arAgentParams:
    param1: float = 0.2


class Pdm4arAgent(Agent):
    """This is the PDM4AR agent.
    Do *NOT* modify the naming of the existing methods and the input/output types.
    Feel free to add additional methods, objects and functions that help you to solve the task"""

    name: PlayerName
    goal: PlanningGoal
    sg: VehicleGeometry
    sp: VehicleParameters
    integrator: float
    last_error: float | None
    speed_limit: float
    speed_min: float
    lanlet_network: LaneletNetwork
    goal_line: LineString
    ddelta: float
    vx_des: float
    last_vx_error: float | None
    vx_integrator: float
    allow_merge: bool
    car_near: List[PlayerName]
    merge_complete: bool
    first_merge: bool
    last_speed_reference: str | None
    reset_vx_pid: bool
    distance_to_front: float
    sub_chosen: bool
    sub: int

    def __init__(self):
        # feel free to remove/modify  the following
        self.params = Pdm4arAgentParams()
        self.myplanner = ()
        self.last_error: float | None = None
        self.last_last_error: float | None = None
        self.last_deriv: float | None = None
        self.last_last_deriv: float | None = None
        self.speed_limit = 25
        self.speed_min = 5
        self.vx_des = None
        self.last_vx_error = None
        self.vx_integrator = 0
        self.allow_merge = False
        self.merge_complete = False
        self.first_merge = True
        self.last_speed_reference = None
        self.reset_vx_pid = False
        self.distance_to_front = 1000

    def on_episode_init(self, init_obs: InitSimObservations):
        """This method is called by the simulator only at the beginning of each simulation.
        Do not modify the signature of this method."""
        self.name = init_obs.my_name
        self.goal = init_obs.goal
        self.sg = init_obs.model_geometry
        self.sp = init_obs.model_params
        self.lanlet_network = init_obs.dg_scenario.lanelet_network
        x0, y0 = self.goal.ref_lane.control_points[0].q.p
        x1, y1 = self.goal.goal_polygon.centroid.bounds[0:2]
        starting_point = (x0, y0)
        end_point = (x1, y1)
        goal_lane = LineString([starting_point, end_point])
        self.goal_line = extend_linestring(goal_lane)
        self.sub_chosen = False
        self.sub = 0

    def get_commands(self, sim_obs: SimObservations) -> VehicleCommands:
        """On initial call check which submission to use, then after that use that for every call."""
        if not self.sub_chosen:
            self.sub = self.get_sub_nr(sim_obs)
            self.sub_chosen = True
            print(f"ChosenSubmission: {self.sub}")

        if self.sub == 1:
            return self.get_commands_sub1(sim_obs)
        elif self.sub == 3:
            return self.get_commands_sub3(sim_obs)
        else:
            raise ValueError

    def get_sub_nr(self, sim_obs: SimObservations) -> int:
        """Get the number of the submission logic to use (1 for testcase 1&2, 3 for the testcase 3)."""
        x2 = sim_obs.players["Ego"].state.x
        y2 = sim_obs.players["Ego"].state.y

        current_point = Point(x2, y2)

        our_progress_on_lane = self.goal_line.project(current_point)
        rear_bumper_dist = self.sg.bumpers_length[1] + self.sg.lr
        front_bumper_dist = self.sg.bumpers_length[0] + self.sg.lf

        car_name_close = []

        for id, car in enumerate(sim_obs.players):
            if car == "Ego":
                continue
            current_point_car = Point(sim_obs.players[car].state.x, sim_obs.players[car].state.y)
            distance_to_lane = current_point_car.distance(self.goal_line)
            # if distance smaller than half of lane width, the car is on the lane
            if distance_to_lane > self.goal.ref_lane.control_points[0].r:
                continue

            # create buffer region where no cars are allowed to be in in order to merge
            # Create buffer of 7 car lenghts, front and back each 3 car length buffer
            back_safety = our_progress_on_lane - 3 * self.sg.length
            front_safety = our_progress_on_lane + front_bumper_dist + 3 * self.sg.length

            # get the current corner points of the car geometry
            corner_points_of_car = list(sim_obs.players[car].occupancy.exterior.coords)[-2:]
            car_close = False
            corner_points_of_car.append((sim_obs.players[car].state.x, sim_obs.players[car].state.y))
            for point in corner_points_of_car:
                # If the another point of the car has already been identified to be close, skip this point
                if car_close:
                    continue
                sp_point = Point(point)
                point_dist_on_goal = self.goal_line.project(sp_point)

                # If the cornerpoint of the car is in the safety buffer, add it to the cars close list
                # (Do not allow merge)
                if point_dist_on_goal < front_safety and point_dist_on_goal > back_safety:
                    car_name_close.append(car)
                    car_close = True

        if len(car_name_close) >= 3:
            return 3
        return 1

    def get_commands_sub1(self, sim_obs: SimObservations) -> VehicleCommands:
        """This method is called by the simulator every dt_commands seconds (0.1s by default).
        Do not modify the signature of this method.

        For instance, this is how you can get your current state from the observations:
        my_current_state: VehicleState = sim_obs.players[self.name].state
        :param sim_obs:
        :return:
        """

        x2 = sim_obs.players["Ego"].state.x
        y2 = sim_obs.players["Ego"].state.y

        current_point = Point(x2, y2)

        self.car_near = self.find_cars_near_us_on_goal_lane1(sim_obs, current_point)
        self.allow_merge = False
        if not self.car_near:
            self.allow_merge = True

        if self.allow_merge or self.merge_complete:
            # goal_lan_id = self.lanlet_network.find_lanelet_by_position([self.goal.goal_polygon.centroid.bounds[0:2]])
            x0, y0 = self.goal.ref_lane.control_points[0].q.p
            x1, y1 = self.goal.goal_polygon.centroid.bounds[0:2]

            starting_point = (x0, y0)
            end_point = (x1, y1)

            progress_on_lane = self.goal_line.project(current_point)
            projected_point = self.goal_line.interpolate(self.goal_line.project(current_point))
            current_goal_lane_id = self.lanlet_network.find_lanelet_by_position([projected_point.coords.xy])

            self.vx_des = self.des_vel_of_lane1(sim_obs, self.goal_line, current_point)

            distance_to_lane = current_point.distance(self.goal_line)

            if distance_to_lane < 0.5:
                self.merge_complete = True

            cross_prod = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)

            # If the cross product is positive, the point is on one side, negative on the other
            if cross_prod > 0:
                distance_to_lane = distance_to_lane * (-1)  # Point is on one side (left)
            elif cross_prod < 0:
                distance_to_lane = distance_to_lane  # Point is on the other side (right)
            else:
                distance_to_lane = 0

            # If we do not have any info on the last states, the PID controller will not work
            if self.last_error is None or self.last_deriv is None:
                if self.last_error is not None:
                    self.last_deriv = (distance_to_lane - self.last_error) / 0.1
                else:
                    self.last_error = distance_to_lane
                self.ddelta = 0
            else:
                diff = (distance_to_lane - self.last_error) / 0.1
                scnddiff = (diff - self.last_deriv) / (0.1)
                fast_merge = False
                if distance_to_lane < 1.5:

                    fast_merge = True

                if fast_merge:

                    kd = 0.3
                    kp = 1
                    ki = 0.7
                else:
                    kd = 0.2
                    kp = 0.3
                    ki = 0.1
                acce = ki * distance_to_lane + kp * diff + kd * scnddiff

                self.last_error = distance_to_lane
                self.last_deriv = diff
                # print(f"MERGED \ndistance: {distance_to_lane}\n")

                self.ddelta = acce
                # print(f"scnddiff:{scnddiff}, error:{diff}, last_error {self.last_deriv}\n")
                # print(f"diff:{diff}, error:{distance_to_lane} last_error {self.last_error}\n")
                # print(f"ddelta: {self.ddelta}, int: {distance_to_lane}, prop: {diff}, diff: {scnddiff}")
            """if sim_obs.players["Ego"].state.vx > self.speed_limit:
                #print(f"Too fast!! Speed: {sim_obs.players['Ego'].state.vx}, allowed: {self.speed_limit}")
            if sim_obs.players["Ego"].state.vx < self.speed_min:
                #print(f"Too slow!! Speed: {sim_obs.players['Ego'].state.vx}, allowed: {self.speed_min}")

            if sim_obs.players["Ego"].state.vx >= self.speed_limit:
                return VehicleCommands(acc=-1, ddelta=acce)

            elif sim_obs.players["Ego"].state.vx >= self.speed_limit - 0.5:
                return VehicleCommands(acc=0, ddelta=acce)

            elif sim_obs.players["Ego"].state.vx <= self.speed_min + 0.5:
                return VehicleCommands(acc=5, ddelta=acce)

            else:
                return VehicleCommands(acc=1, ddelta=acce)"""
        else:
            # goal_lan_id = self.lanlet_network.find_lanelet_by_position([self.goal.goal_polygon.centroid.bounds[0:2]])
            tere = 1
            current_lane_id = self.lanlet_network.find_lanelet_by_position([current_point.coords.xy])[0][0]
            current_lane = self.lanlet_network.find_lanelet_by_id(current_lane_id)

            x0, y0 = current_lane.center_vertices[0]
            x1, y1 = current_lane.center_vertices[-1]

            starting_point = (x0, y0)
            end_point = (x1, y1)
            current_lanestring = LineString([starting_point, end_point])
            current_line = extend_linestring(current_lanestring)

            progress_on_lane = current_line.project(current_point)
            projected_point = current_line.interpolate(current_line.project(current_point))
            current_goal_lane_id = self.lanlet_network.find_lanelet_by_position([projected_point.coords.xy])

            self.vx_des = self.des_vel_of_lane1(sim_obs, current_line, current_point)

            distance_to_lane = current_point.distance(current_line)

            cross_prod = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)

            # If the cross product is positive, the point is on one side, negative on the other
            if cross_prod > 0:
                distance_to_lane = distance_to_lane * (-1)  # Point is on one side (left)
            elif cross_prod < 0:
                distance_to_lane = distance_to_lane  # Point is on the other side (right)
            else:
                distance_to_lane = 0

            # If we do not have any info on the last states, the PID controller will not work
            if self.last_error is None or self.last_deriv is None:
                if self.last_error is not None:
                    self.last_deriv = (distance_to_lane - self.last_error) / 0.1
                else:
                    self.last_error = distance_to_lane

                self.ddelta = 0
            else:

                diff = (distance_to_lane - self.last_error) / 0.1
                scnddiff = (diff - self.last_deriv) / (0.1)

                fast_merge = True

                if fast_merge:
                    kd = 0.3
                    kp = 1
                    ki = 0.7
                else:
                    kd = 0.2
                    kp = 0.3
                    ki = 0.1
                acce = ki * distance_to_lane + kp * diff + kd * scnddiff

                self.last_error = distance_to_lane
                self.last_deriv = diff
                if sim_obs.players["Ego"].state.vx < 1:

                    self.ddelta = 0.3 * (-sim_obs.players["Ego"].state.delta) / 0.1
                    # print("INTERFERENCE BECAUSE TOO SLOW")
                else:
                    self.ddelta = acce
                # print(f"NOT MERGED \ndistance: {distance_to_lane}\n")

            """if sim_obs.players["Ego"].state.vx > 0.001:
                return VehicleCommands(acc=-0.5, ddelta=acce)
            else:
                return VehicleCommands(acc=0, ddelta=acce)"""
        # follow the vx of the car in front (unless it is larger and we can not merge, then we slow down)

        own_vx = sim_obs.players["Ego"].state.vx
        # If we cannot merge yet, and the car infront of us is faster than us, we can slow down anyway
        # If we cannot merge yet, and the car infront uf us is slower, we want to reduce the speed further
        if not self.allow_merge:

            if self.vx_des > 0.6:
                self.vx_des -= 0.5

        # cut the velocity at 20, because we do not want to get punished (PID can overshoot)
        self.vx_des = min(self.vx_des, 20)
        vx_error = self.vx_des - own_vx
        vx_diff = 0
        if self.last_vx_error is None:

            self.last_vx_error = vx_error
            self.dvx = 0
        else:

            vx_diff = (vx_error - self.last_vx_error) / 0.1
            fast_control = True

            if fast_control:
                kd = 0.4
                kp = 1
                ki = 0.3
            else:
                kd = 0.2
                kp = 0.3
                ki = 0.1

            acce = ki * self.vx_integrator + kp * vx_error + kd * vx_diff

            self.last_vx_error = vx_error
            self.vx_integrator += vx_error * 0.1
            self.dvx = acce

        # print(
        #    f"sent: \ndvx:{self.dvx} current: {own_vx},\nddelta:{self.ddelta} current: {sim_obs.players['Ego'].state.delta}\n\n"
        # )
        # cap own speed at 0.3, do not go negative
        if own_vx < 0.3 and self.dvx < 0 and not self.allow_merge:
            self.dvx = 0
            self.vx_integrator = 0
            self.last_error = vx_error
            # print("CHANGED TO")
            # print(f"vx_desired: {self.vx_des}, int: {self.vx_integrator}, prop: {vx_error}, diff: {vx_diff}")
            # print(
            #    f"sent: \ndvx:{self.dvx} current: {own_vx},\nddelta:{self.ddelta} current: {sim_obs.players['Ego'].state.delta}\n\n"
            # )

        return VehicleCommands(self.dvx, self.ddelta)

    def find_cars_near_us_on_goal_lane1(self, observ: SimObservations, current_point: Point) -> List[PlayerName]:
        """Goal is to find the car names (if any) that are on the goal lane and at similar progress on lane."""
        our_progress_on_lane = self.goal_line.project(current_point)
        projected_point = self.goal_line.interpolate(self.goal_line.project(current_point))
        current_goal_lane_id = self.lanlet_network.find_lanelet_by_position([projected_point.coords.xy])

        car_name_close = []
        for id, car in enumerate(observ.players):
            if car == "Ego":
                continue
            current_point_car = Point(observ.players[car].state.x, observ.players[car].state.y)
            current_lane_id_car = self.lanlet_network.find_lanelet_by_position([current_point_car.coords.xy])
            if current_goal_lane_id[0] not in current_lane_id_car:
                continue

            progress_car = self.goal_line.project(current_point_car)
            if progress_car - our_progress_on_lane > 6:
                continue
            elif progress_car - our_progress_on_lane < -2:
                continue

            car_name_close.append(car)
        return car_name_close

    def des_vel_of_lane1(self, observ: SimObservations, current_line: LineString, current_point: Point) -> float:
        """Get the desired velocity for the current lane."""

        our_progress_on_lane = current_line.project(current_point)
        projected_point = current_line.interpolate(current_line.project(current_point))
        current_goal_lane_id = self.lanlet_network.find_lanelet_by_position([projected_point.coords.xy])

        cars_on_lane: Mapping[str, float] = {}
        cars_on_lane["Ego"] = our_progress_on_lane
        for id, car in enumerate(observ.players):
            if car == "Ego":
                continue
            current_point_car = Point(observ.players[car].state.x, observ.players[car].state.y)
            current_lane_id_car = self.lanlet_network.find_lanelet_by_position([current_point_car.coords.xy])
            if current_goal_lane_id[0] not in current_lane_id_car:
                continue

            progress = current_line.project(current_point_car)

            cars_on_lane[car] = progress

        # Sort the mapping by the float values
        sorted_mapping = sorted(cars_on_lane.items(), key=lambda item: item[1])  # List of (str, float) tuples

        # Find the position of "Ego"
        index = next(i for i, (key, _) in enumerate(sorted_mapping) if key == "Ego")

        # Get the entries 1 before and 1 after
        entry_before = sorted_mapping[index - 1] if index > 0 else None
        entry_after = sorted_mapping[index + 1] if index < len(sorted_mapping) - 1 else None

        if self.car_near:
            vx_on_goal = -1000

            for id, car_on_goal in enumerate(self.car_near):
                vx_on_goal_id = observ.players[car_on_goal].state.vx
                if vx_on_goal == -1000 or abs(vx_on_goal - vx_on_goal_id) > 3:
                    vx_on_goal = vx_on_goal_id
            if entry_after is None:
                if self.allow_merge:
                    # If we are allowed to merge and no vehicles ahead: Select a rather fast vx to clear up traffic behind
                    if entry_before is not None:
                        return observ.players[entry_before[0]].state.vx
                    return 20
                return vx_on_goal - 0.5

            vx_car_in_front = observ.players[entry_after[0]].state.vx

            # always follow the lower speed to insure collision free run
            if vx_car_in_front > vx_on_goal:
                return vx_on_goal

            return vx_car_in_front
        else:
            if entry_after is None:
                if self.allow_merge:
                    # If we are allowed to merge and no vehicles ahead: Select a rather fast vx to clear up traffic behind
                    return 20
                return observ.players["Ego"].state.vx

            vx_car_in_front = observ.players[entry_after[0]].state.vx

            # if entry_after[1] - sorted_mapping[index][1] > 3 * observ.players["Ego"].state.vx and vx_car_in_front < :
            #    return observ.players["Ego"].state.vx
            return vx_car_in_front

    def get_commands_sub3(self, sim_obs: SimObservations) -> VehicleCommands:
        """This method is called by the simulator every dt_commands seconds (0.1s by default).
        Do not modify the signature of this method.

        For instance, this is how you can get your current state from the observations:
        my_current_state: VehicleState = sim_obs.players[self.name].state
        :param sim_obs:
        :return:
        """

        x2 = sim_obs.players["Ego"].state.x
        y2 = sim_obs.players["Ego"].state.y

        current_point = Point(x2, y2)

        self.car_near = self.find_cars_near_us_on_goal_lane3(sim_obs, current_point)
        self.allow_merge = False
        if not self.car_near:
            self.allow_merge = True

        if self.allow_merge or self.merge_complete:
            # If this is the first timestamp where we are allowing a merge, reset the delta integrator
            # (in order not to use the error to the wrong lan)
            if self.first_merge:
                self.first_merge = False
                self.last_error = None
                self.last_deriv = None
            # goal_lan_id = self.lanlet_network.find_lanelet_by_position([self.goal.goal_polygon.centroid.bounds[0:2]])
            x0, y0 = self.goal.ref_lane.control_points[0].q.p
            x1, y1 = self.goal.goal_polygon.centroid.bounds[0:2]

            self.vx_des = self.des_vel_of_lane3(sim_obs, self.goal_line, current_point)

            distance_to_lane = current_point.distance(self.goal_line)

            if distance_to_lane < 0.5:
                self.merge_complete = True

            cross_prod = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)

            # If the cross product is positive, the point is on one side, negative on the other
            if cross_prod > 0:
                distance_to_lane = distance_to_lane * (-1)  # Point is on one side (left)
            elif cross_prod < 0:
                distance_to_lane = distance_to_lane  # Point is on the other side (right)
            else:
                distance_to_lane = 0

            # If we do not have any info on the last states, the PID controller will not work
            if self.last_error is None or self.last_deriv is None:
                if self.last_error is not None:
                    self.last_deriv = (distance_to_lane - self.last_error) / 0.1
                else:
                    self.last_error = distance_to_lane
                self.ddelta = 0
            else:
                diff = (distance_to_lane - self.last_error) / 0.1
                scnddiff = (diff - self.last_deriv) / (0.1)
                fast_merge = False
                if distance_to_lane < 1.5:

                    fast_merge = True

                if fast_merge:

                    kd = 0.3
                    kp = 1
                    ki = 0.7
                else:
                    kd = 0.2
                    kp = 0.3
                    ki = 0.1

                acce = ki * distance_to_lane + kp * diff + kd * scnddiff

                self.last_error = distance_to_lane
                self.last_deriv = diff
                # print(f"MERGED \ndistance: {distance_to_lane}\n")

                self.ddelta = acce
                # print(f"scnddiff:{scnddiff}, error:{diff}, last_error {self.last_deriv}\n")
                # print(f"diff:{diff}, error:{distance_to_lane} last_error {self.last_error}\n")
                # print(f"ddelta: {self.ddelta}, int: {distance_to_lane}, prop: {diff}, diff: {scnddiff}")
        else:
            if not self.first_merge:

                self.first_merge = True
                self.last_error = None
                self.last_deriv = None

            # goal_lan_id = self.lanlet_network.find_lanelet_by_position([self.goal.goal_polygon.centroid.bounds[0:2]])
            x0, y0 = self.goal.ref_lane.control_points[0].q.p
            x1, y1 = self.goal.goal_polygon.centroid.bounds[0:2]

            half_car_width = self.sg.w_half
            half_lane_width = self.goal.ref_lane.control_points[0].r
            # don't try to go back to center, stay on the edge

            # check whether the goal lane is on the left or right to the current lane
            cross_prod = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)

            # If the cross product is positive, the point is on one side, negative on the other
            if cross_prod > 0:  # Point is on one side (left)
                edge_goal = self.goal_line.parallel_offset(half_lane_width + half_car_width, side="left")
                distance_to_lane = current_point.distance(edge_goal)
            elif cross_prod <= 0:  # Point is on the other side (right)
                edge_goal = self.goal_line.parallel_offset(half_lane_width + half_car_width, side="right")
                distance_to_lane = current_point.distance(edge_goal)

            # take a random point from the edge of the lane to do cross product with the current point
            random_point = edge_goal.interpolate(random.uniform(0, 1), normalized=True)
            cross_prod = (x1 - x0) * (random_point.y - y0) - (y1 - y0) * (random_point.x - x0)
            if cross_prod > 0:  # Point is on one side (left)
                distance_to_lane = distance_to_lane * (-1)

            # If we do not have any info on the last states, the PID controller will not work
            if self.last_error is None or self.last_deriv is None:
                if self.last_error is not None:
                    self.last_deriv = (distance_to_lane - self.last_error) / 0.1
                else:
                    self.last_error = distance_to_lane

                self.ddelta = 0
            else:

                diff = (distance_to_lane - self.last_error) / 0.1
                scnddiff = (diff - self.last_deriv) / (0.1)

                fast_merge = True

                if fast_merge:
                    kd = 0.3
                    kp = 1
                    ki = 0.7
                else:
                    kd = 0.2
                    kp = 0.3
                    ki = 0.1
                acce = ki * distance_to_lane + kp * diff + kd * scnddiff

                self.last_error = distance_to_lane
                self.last_deriv = diff
                if sim_obs.players["Ego"].state.vx < 1:
                    # when own velocity is really slow (we are in a traffic queue),
                    # control the ddelta to turn the tires to 0 degrees
                    self.ddelta = 0.3 * (-sim_obs.players["Ego"].state.delta) / 0.1
                    # print("INTERFERENCE BECAUSE TOO SLOW")
                else:
                    self.ddelta = acce
                # print(f"NOT MERGED \ndistance: {distance_to_lane}\n")

        # follow the vx of the car in front (unless it is larger and we can not merge, then we slow down)

        own_vx = sim_obs.players["Ego"].state.vx
        # If we cannot merge yet, and the car infront of us is faster than us, we can slow down anyway
        # If we cannot merge yet, and the car infront uf us is slower, we want to reduce the speed further
        if not self.allow_merge:
            if not self.vx_des:
                self.vx_des = self.speed_min
            elif self.vx_des > 0.6:
                self.vx_des -= 0.5

        # If the vehicle that the vx_ref is taken from changes, reset the PID
        if self.reset_vx_pid:
            # print(f"RESET THE VX PID\n new: {self.last_speed_reference}")
            self.reset_vx_pid = False
            self.vx_integrator = 0
            self.last_vx_error = None
        # cut the velocity at 15, because we do not want to get punished (PID can overshoot)
        self.vx_des = min(self.vx_des, 15)
        vx_error = self.vx_des - own_vx
        vx_diff = 0
        if self.last_vx_error is None:

            self.last_vx_error = vx_error
            self.dvx = 0
        else:

            self.vx_integrator += vx_error * 0.1
            vx_diff = (vx_error - self.last_vx_error) / 0.1
            fast_control = True

            if fast_control:
                kd = 0.4
                kp = 1
                ki = 0.3
            else:
                kd = 0.2
                kp = 0.3
                ki = 0.1

            acce = ki * self.vx_integrator + kp * vx_error + kd * vx_diff

            self.last_vx_error = vx_error
            self.dvx = acce

        # cap own speed at 0.3, do not go negative
        if own_vx < 0.3 and self.dvx < 0 and not self.allow_merge:
            self.dvx = 0
            self.vx_integrator = 0
            self.last_vx_error = vx_error
            # print("CHANGED TO")
            # print(f"vx_desired: {self.vx_des}, int: {self.vx_integrator}, prop: {vx_error}, diff: {vx_diff}")
            # print(
            #    f"sent: \ndvx:{self.dvx} current: {own_vx},\nddelta:{self.ddelta} current: {sim_obs.players['Ego'].state.delta}\n\n"
            # )
        # Solve Integrator windup issues
        if (
            self.dvx < 0
            and (self.vx_des - own_vx > 0.1 or (self.vx_des - own_vx > -0.1 and self.vx_integrator < -1 and own_vx < 5))
            and self.allow_merge
        ):
            # print(f"INTEGRATOR: {self.vx_integrator}! \nARRIVED AT NEGAITVE VX INPUT WHILE CLOSE TO VX DES")
            self.vx_integrator = 0
            self.last_vx_error = vx_error
            self.dvx = 0

        if own_vx - self.vx_des > 0.1 and self.dvx > 0:
            self.vx_integrator = 0
            self.last_vx_error = vx_error
            self.dvx = -(own_vx - self.vx_des) / 0.5

        # print(
        #     f"sent: \nvx_des:{self.vx_des} dvx:{self.dvx} current: {own_vx},\nddelta:{self.ddelta} current: {sim_obs.players['Ego'].state.delta}\n\n"
        # )
        return VehicleCommands(self.dvx, self.ddelta)

    def find_cars_near_us_on_goal_lane3(self, observ: SimObservations, current_point: Point) -> List[PlayerName]:
        """Goal is to find the car names (if any) that are on the goal lane and at similar progress on lane."""
        our_progress_on_lane = self.goal_line.project(current_point)
        projected_point = self.goal_line.interpolate(self.goal_line.project(current_point))
        current_goal_lane_id = self.lanlet_network.find_lanelet_by_position([projected_point.coords.xy])
        rear_bumper_dist = self.sg.bumpers_length[1] + self.sg.lr
        front_bumper_dist = self.sg.bumpers_length[0] + self.sg.lf

        car_name_close = []

        for id, car in enumerate(observ.players):
            if car == "Ego":
                continue
            current_point_car = Point(observ.players[car].state.x, observ.players[car].state.y)
            distance_to_lane = current_point_car.distance(self.goal_line)
            # if distance smaller than half of lane width, the car is on the lane
            if distance_to_lane > self.goal.ref_lane.control_points[0].r:
                continue

            # create buffer region where no cars are allowed to be in in order to merge
            if observ.players["Ego"].state.vx < 2:
                if observ.players[car].state.vx < observ.players["Ego"].state.vx:
                    back_safety = our_progress_on_lane
                    front_safety = our_progress_on_lane + front_bumper_dist + self.sg.length / 2
                else:
                    back_safety = our_progress_on_lane - rear_bumper_dist / 2
                    front_safety = our_progress_on_lane + front_bumper_dist

            else:
                back_safety = our_progress_on_lane - rear_bumper_dist
                front_safety = our_progress_on_lane + front_bumper_dist + self.sg.length / 3

            # get the current corner points of the car geometry
            corner_points_of_car = list(observ.players[car].occupancy.exterior.coords)[-2:]
            car_close = False
            corner_points_of_car.append((observ.players[car].state.x, observ.players[car].state.y))
            for point in corner_points_of_car:
                # If the another point of the car has already been identified to be close, skip this point
                if car_close:
                    continue
                sp_point = Point(point)
                point_dist_on_goal = self.goal_line.project(sp_point)

                # If the cornerpoint of the car is in the safety buffer, add it to the cars close list
                # (Do not allow merge)
                if point_dist_on_goal < front_safety and point_dist_on_goal > back_safety:
                    car_name_close.append(car)
                    car_close = True

        return car_name_close

    def des_vel_of_lane3(self, observ: SimObservations, current_line: LineString, current_point: Point) -> float:
        """Get the desired velocity for the current lane."""

        our_progress_on_lane = current_line.project(current_point)
        projected_point = current_line.interpolate(current_line.project(current_point))

        cars_on_lane: Mapping[str, float] = {}
        cars_on_lane["Ego"] = our_progress_on_lane
        for id, car in enumerate(observ.players):
            if car == "Ego":
                continue
            current_point_car = Point(observ.players[car].state.x, observ.players[car].state.y)
            distance_to_lane = current_point_car.distance(current_line)

            if distance_to_lane > 2:
                continue

            progress = current_line.project(current_point_car)

            cars_on_lane[car] = progress

        # Sort the mapping by the float values
        sorted_mapping = sorted(cars_on_lane.items(), key=lambda item: item[1])  # List of (str, float) tuples

        # Find the position of "Ego"
        index = next(i for i, (key, _) in enumerate(sorted_mapping) if key == "Ego")

        # Get the entries 1 before (behind us) and 1 after (in front of us)
        entry_before = sorted_mapping[index - 1] if index > 0 else None
        entry_after = sorted_mapping[index + 1] if index < len(sorted_mapping) - 1 else None

        last_car_for_vx_ref = self.last_speed_reference
        # print(f"last car for reference{last_car_for_vx_ref}")
        slowest_car: str | None = None
        # If there are cars near (we are not allowed to merge)
        if self.car_near:
            vx_on_goal = -1000
            # Check the speed for each car blocking us on the goal and find the slowest one
            for id, car_on_goal in enumerate(self.car_near):
                vx_on_goal_id = observ.players[car_on_goal].state.vx
                # If this is the first car, or the current vx is slower than the previous, do not go below 0!
                if (vx_on_goal == -1000 or vx_on_goal - vx_on_goal_id > 0) and vx_on_goal_id > 0:
                    vx_on_goal = vx_on_goal_id
                    slowest_car = car_on_goal
            # If there is no car in front of us
            if entry_after is None:

                if self.allow_merge or self.merge_complete:
                    # If we are allowed to merge and no vehicles ahead: Select a rather fast vx to clear up traffic behind
                    if entry_before is not None:
                        self.last_speed_reference = entry_before[0]
                        self.reset_vx_pid = self.last_speed_reference != last_car_for_vx_ref
                        # If the one behind us is faster than us, copy its speed
                        return max(observ.players[entry_before[0]].state.vx, 15)

                    # If the lane is completely empty, choose 15 as a fair speed to complete the rest of the lane
                    self.last_speed_reference = None
                    self.reset_vx_pid = self.last_speed_reference != last_car_for_vx_ref
                    return 15
                # If we are not allowed to merge, slow down by 0.5 m/s compared to the vehicle blocking us,
                # Then we let the car pass and merge in afterwards
                self.last_speed_reference = slowest_car
                self.reset_vx_pid = self.last_speed_reference != last_car_for_vx_ref
                return vx_on_goal - 0.5

            # TODO Change this speed to be the speed of the vehicle acutally in front uf us on the nonmerged lane
            vx_car_in_front = observ.players[entry_after[0]].state.vx

            # always follow the lower speed to insure collision free run
            if vx_car_in_front > vx_on_goal:
                self.last_speed_reference = slowest_car
                self.reset_vx_pid = self.last_speed_reference != last_car_for_vx_ref
                if vx_on_goal > 5:
                    return vx_on_goal * 0.8
                return vx_on_goal * 0.9
            self.last_speed_reference = entry_after[0]
            self.reset_vx_pid = self.last_speed_reference != last_car_for_vx_ref
            if self.merge_complete:
                return vx_car_in_front
            return vx_car_in_front * 0.8
        # If we are allowing a merge, follow the vx of the car in front
        else:

            # If there is no car in front, select 15 m/s as reasonable speed to continue driving
            if entry_after is None:

                # If we are allowed to merge and no vehicles ahead: Select a rather fast vx to clear up traffic behind
                self.last_speed_reference = None
                self.reset_vx_pid = self.last_speed_reference != last_car_for_vx_ref
                # print(f"NO CAR IN FRONT MERGE FAST")
                return 15

            self.distance_to_front = shapely.distance(
                observ.players[entry_after[0]].occupancy, observ.players["Ego"].occupancy
            )
            # if self.distance_to_front < 2:
            #     print(f"BAAAAAAAAAAAAD DIST {self.distance_to_front}")

            vx_car_in_front = observ.players[entry_after[0]].state.vx

            self.last_speed_reference = entry_after[0]
            self.reset_vx_pid = self.last_speed_reference != last_car_for_vx_ref
            if self.merge_complete:
                # print(f"MERGE COMPLE AND NOW FOLLOW OTHER CAR {vx_car_in_front}, car:{last_car_for_vx_ref}\n")
                return vx_car_in_front

            # print(
            #     f"MERGE NOT COMPLE AND NOW FOLLOW OTHER CAR SLOWLY {vx_car_in_front*0.8}, car:{last_car_for_vx_ref}\n"
            # )

            return vx_car_in_front * 0.8


def extend_linestring(line, factor=1e6):
    """
    Extend a LineString into an "infinite" line by elongating it in both directions.

    Parameters:
    line -- A Shapely LineString object.
    factor -- A large number for extending the line.

    Returns:
    A new extended LineString approximating an infinite line.
    """
    # Get the start and end points of the line
    x1, y1 = line.coords[0]
    x2, y2 = line.coords[-1]

    # Direction vector of the line
    dx = x2 - x1
    dy = y2 - y1

    # Extend the start and end points
    x1_ext = x1 - factor * dx
    y1_ext = y1 - factor * dy
    x2_ext = x2 + factor * dx
    y2_ext = y2 + factor * dy

    # Create a new extended LineString
    extended_line = LineString([(x1_ext, y1_ext), (x2_ext, y2_ext)])
    return extended_line
