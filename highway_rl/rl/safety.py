"""Short-horizon clearance cost for straight, parallel lanes."""

from math import cos, sin, tan

from highway_rl.simulation.observation import Observation


def clearance_risk(seen: Observation) -> float:
    """Worst simultaneous lateral and longitudinal shortfall, scaled to [0, 1]."""
    ego = seen.vehicle
    s = ego.state
    rear, _, front, half_width = ego.bounds
    center = (rear + front) / 2
    half_length = (front - rear) / 2
    c, sn = cos(s.psi), sin(s.psi)
    # Translate the bicycle's longitudinal speed to body-center world velocity.
    yaw_rate = s.vx * tan(s.delta) / ego.geometry.wheelbase
    lateral = (ego.geometry.lr + center) * yaw_rate
    vx, vy = s.vx * c - lateral * sn, s.vx * sn + lateral * c
    risk = 0.
    for other in seen.neighbors:
        dx = other.position[0] - s.x - center * c
        dy = other.position[1] - s.y - center * sn
        ox, oy = other.velocity
        # Axis-aligned half extents of the two rotated bodies, held fixed in the forecast.
        oc, os = abs(cos(other.heading)), abs(sin(other.heading))
        length = half_length * abs(c) + half_width * abs(sn) + (other.length * oc + other.width * os) / 2
        width = half_width * abs(c) + half_length * abs(sn) + (other.width * oc + other.length * os) / 2
        for i in range(9):
            t = i * 0.25
            side_gap = abs(dy + (oy - vy) * t) - width
            if side_gap >= 0.5:
                continue
            separation = dx + (ox - vx) * t
            bumper_gap = max(0., abs(separation) - length)
            desired = 2. + 0.8 * max(0., vx if separation >= 0 else ox)
            proximity = 1 - max(0., side_gap) / 0.5
            shortfall = max(0., 1 - bumper_gap / desired)
            risk = max(risk, proximity * shortfall / (1 + t))
    return risk
