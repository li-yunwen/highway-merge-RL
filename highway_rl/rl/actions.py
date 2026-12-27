"""Lateral requests paired with braking, holding speed or accelerating."""

from shapely.geometry import LineString

from highway_rl.baselines.pd import PDTracker
from highway_rl.simulation.dynamics import Vehicle


class IncrementalTracker(PDTracker):
    """Move the PD reference one half-meter at a time between lane centers."""

    @property
    def offset(self):
        return self.source.coords[0][1] - self.route.coords[0][1]

    def request(self, state, lateral):
        if state.x < self.opening_x or lateral == 0:
            return
        x0, source_y = self.source.coords[0]
        x1, target_y = self.target.coords[-1]
        y = self.route.coords[0][1] + (-0.5 if lateral == 1 else 0.5)
        y = min(source_y, max(target_y, y))
        self.route = LineString([(x0, y), (x1, y)])


def apply_action(tracker: IncrementalTracker, vehicle: Vehicle, action: int) -> float:
    """Check the lane request once, then hold the acceleration request until the next decision."""
    change, longitudinal = divmod(int(action), 3)
    tracker.request(vehicle.state, change)
    return (-2.0, 0.0, 2.0)[longitudinal]
