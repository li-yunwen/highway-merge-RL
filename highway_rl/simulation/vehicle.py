"""Geometry and limits of the CommonRoad car used for the experiments."""

from pathlib import Path
from xml.etree import ElementTree


def _car_dimensions():
    source = Path(__file__).with_name("data") / "ZAM_Zip-1_64_T-1.xml"
    car = ElementTree.parse(source).find("dynamicObstacle")
    if car is None or car.findtext("type") != "car":
        raise ValueError(f"Expected the first vehicle in {source} to be a car")
    rectangle = car.find("shape/rectangle")
    return float(rectangle.findtext("length")), float(rectangle.findtext("width"))


# dg-commons 54d1645c, infer_model_from_cr_dyn_obstacle and VehicleGeometry.outline.
# The XML rectangle sets the axle spacing and track. The footprint includes tyres
# and bumpers, with the centre of gravity midway between the axles.
_length, _width = _car_dimensions()
WHEELBASE = 0.7 * _length
AXLE_DISTANCE = WHEELBASE / 2
REAR = -AXLE_DISTANCE - 2 * 0.3
FRONT = AXLE_DISTANCE + AXLE_DISTANCE / 2
WIDTH = 0.95 * _width / 2 + 0.1  # Half-width in metres.

# VehicleParameters.default_car(), with forward motion only in the simulator.
VMAX = 130 / 3.6
ACC_LIMITS = (-8, 5)
MAX_STEERING_ANGLE = 1.0
MAX_STEERING_RATE = 0.5
