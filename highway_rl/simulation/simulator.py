"""Batched PyTorch highway simulator for training and evaluation."""

from math import sqrt

import torch
from torch import where

from highway_rl.simulation import SLOTS, traffic_distributions as dist
from highway_rl.simulation.dynamics import integrate
from highway_rl.simulation.geometry import FRONT, LENGTH, OFFSET, REAR, WIDTH, contact
from highway_rl.simulation.vehicle import ACC_LIMITS, VMAX

# At most 70 initial cars per lane with a minimum spacing of 14.3 m.
INITIAL = 70
LIMIT = 200  # Simulation ticks per episode at 10 Hz.


class TensorHighway:
    def __init__(self, n, device="cuda", scenario=None, *, dtype=torch.float64):
        self.n = n
        self.kw = {"device": device, "dtype": dtype}
        self.scenario = scenario
        self.slot = torch.arange(SLOTS, device=device)
        self.ty = torch.tensor([0.0, 3.5], **self.kw)[None, :, None]
        self.corners = torch.tensor(
            [[REAR, FRONT, FRONT, REAR], [-WIDTH, -WIDTH, WIDTH, WIDTH]], **self.kw
        )
        self.ego = torch.zeros(5, n, **self.kw)
        self.status = torch.zeros(n, device=device, dtype=torch.long)
        self.time, self.entry, self.traffic_x, self.old_x, self.old_y = torch.zeros(
            5, n, **self.kw
        ).unbind()
        self.tick = torch.zeros_like(self.status)
        self.spacing = torch.zeros(n, 2, 1, **self.kw)
        self.count = torch.zeros(n, 2, 1, dtype=torch.long, device=device)
        (
            self.x,
            self.v,
            self.desired,
            self.headway,
            self.gap,
            self.start,
            self.stop,
            self.brake,
            self.last_x,
        ) = torch.zeros(9, n, 2, SLOTS, **self.kw).unbind()
        self.reset(self.status == 0)

    def _draw(self, size):
        # Gap multiplier, desired and initial speeds, headway, brake delay/duration/intensity.
        a, b, c, d, e, f, g, h, i = torch.rand(9, self.n, 2, size, **self.kw).unbind()
        speed = where(b < dist.SLOW_PROBABILITY, dist.SLOW_SPEED.scale(c), dist.REGULAR_SPEED.scale(c))
        start = dist.MIN_BRAKE_DELAY
        delay = where(f < dist.BRAKE_PROBABILITY,
                      start + g * (self.brake_horizon[:, None, None] - start), dist.NO_BRAKE_DELAY)
        return (
            dist.GAP_FACTOR.scale(a) * self.spacing,
            speed,
            speed * dist.INITIAL_SPEED_FACTOR.scale(d),
            dist.HEADWAY.scale(e),
            delay,
            dist.BRAKE_DURATION.scale(h),
            dist.BRAKE_DECELERATION.scale(i),
        )

    @property
    def brake_horizon(self):
        return dist.brake_horizon(self.traffic_x + dist.TRAFFIC_END_OFFSET, torch.ceil)

    def reset(self, mask):
        if self.scenario is None:
            u = torch.rand(5, self.n, **self.kw)
            entry = dist.RAMP_LENGTH.scale(u[0])
            traffic_x = dist.TRAFFIC_OFFSET.scale(u[1], offset=entry)
            speed = dist.EGO_SPEED.scale(u[2])
            spacing = dist.BASE_SPACING.scale(u[3:].T)
        else:
            config, tape = self.scenario
            entry, traffic_x, speed = config[:, :3].T
            spacing = config[:, 3:]
        self.entry.copy_(where(mask, entry, self.entry))
        self.traffic_x.copy_(where(mask, traffic_x, self.traffic_x))
        self.spacing.copy_(where(mask[:, None, None], spacing[:, :, None], self.spacing))
        for field in (self.time, self.tick, self.status, self.old_x):
            field.masked_fill_(mask, 0)
        self.old_y.masked_fill_(mask, -3.5)
        self.ego.masked_fill_(mask[None, :], 0.0)
        self.ego[1].masked_fill_(mask, -3.5)
        self.ego[3].copy_(where(mask, speed, self.ego[3]))
        draws = self._draw(INITIAL) if self.scenario is None else tape[:, :, :, :INITIAL]
        self._set_queues(mask[:, None, None], draws)

    def _set_queues(self, m, draws):
        gap, v0, v, head, delay, duration, force = draws
        # Keep the same downstream origin as the recorded scalar traffic queues.
        start = self.traffic_x + (dist.TRAFFIC_END_OFFSET + dist.QUEUE_BUFFER)
        x = start[:, None, None] - (gap.cumsum(2) - gap)
        self.count.copy_(where(m, (x >= dist.INFLOW_X).sum(2, keepdim=True), self.count))
        for dst, src in zip(self._fields(), (x, v, v0, head, gap, delay, delay + duration, force, x)):
            dst[:, :, :INITIAL].copy_(where(m, src, dst[:, :, :INITIAL]))

    def _fields(self):
        return (
            self.x,
            self.v,
            self.desired,
            self.headway,
            self.gap,
            self.start,
            self.stop,
            self.brake,
            self.last_x,
        )

    def _inflow(self, live):
        tail = (self.count - 1).clamp_min(0)
        add = live[:, None, None] & (self.count > 0) & (
            self.x.gather(2, tail) >= dist.INFLOW_X + self.gap.gather(2, tail)
        )
        if self.scenario is None:
            gap, v0, v, head, delay, duration, force = self._draw(1)
        else:
            gap, v0, v, head, delay, duration, force = [
                a.gather(2, self.count) for a in self.scenario[1]
            ]
        start = self.time[:, None, None] + delay
        x = torch.full_like(v, dist.INFLOW_X)
        for dst, src in zip(self._fields(), (x, v, v0, head, gap, start, start + duration, force, x)):
            dst.scatter_(2, self.count, where(add, src, dst.gather(2, self.count)))
        self.count.add_(add)

    def _traffic(self, live):
        self._inflow(live)
        active = self.slot < self.count
        x, y, psi, speed, _ = self.ego[:, :, None, None]
        c, s = psi.cos(), psi.sin()
        ex = x + OFFSET * c
        rear = ex - (LENGTH * c.abs() + 2 * WIDTH * s.abs()) / 2
        reach = 1.75 + WIDTH * c.abs() + LENGTH * s.abs() / 2

        def penalty(vlead, gap):
            desired = 2 + (self.v * self.headway + self.v * (self.v - vlead) / (2 * sqrt(6))).clamp_min(
                0
            )
            return (desired / gap.clamp_min(0.1)).square()

        dx = self.x.roll(1, 2) + OFFSET - self.x
        lead = where(
            (self.slot > 0) & (dx <= 60), penalty(self.v.roll(1, 2), dx - LENGTH / 2 - FRONT), 0.0
        )
        ego = where(
            (ex > self.x) & (ex - self.x <= 60) & ((y + OFFSET * s - self.ty).abs() < reach),
            penalty(speed * c, rear - self.x - FRONT),
            0.0,
        )
        a = (2 * (1 - (self.v / self.desired.clamp_min(1)).pow(4) - torch.maximum(lead, ego))).clamp(
            *ACC_LIMITS
        )
        t = self.time[:, None, None]
        a = where((self.start <= t) & (t < self.stop), torch.minimum(a, -self.brake), a)
        v = (self.v + 0.1 * a).clamp(0, VMAX)
        duration = where(a != 0, (v - self.v) / a, 0.1)
        use = live[:, None, None] & active
        self.last_x.copy_(where(use, self.x, self.last_x))
        self.x.add_(where(use, 0.1 * v + (self.v - v) * duration / 2, 0.0))
        self.v.copy_(where(use, v, self.v))
        return active

    def traffic(self):
        dx = self.x + OFFSET - self.ego[0, :, None, None]
        seen = (self.slot < self.count) & (
            dx.square() + (self.ty - self.ego[1, :, None, None]).square() <= 3600
        )
        old = (self.last_x + OFFSET - self.old_x[:, None, None]).square() + (
            self.ty - self.old_y[:, None, None]
        ).square() <= 3600
        speed = where(old & (self.tick[:, None, None] > 0), (self.x - self.last_x) * 10, self.v)
        return dx, speed, seen

    def ego_features(self):
        """Common observation prefix, with heading and steering reflected."""
        x, y, psi, speed, delta = self.ego
        remaining = ((self.entry - 20 - x) / 100).clamp_max(1)
        return speed / 15, -psi, -delta, y / 3.5, remaining

    def with_traffic(self, own, both_lanes):
        _, y, p, v, d = self.ego
        z = torch.zeros_like(v)
        dx, speed, seen = self.traffic()
        lat = v * d.tan() / 2
        vx = v * p.cos() - lat * p.sin()
        vy = v * p.sin() + lat * p.cos()
        rows = [own]
        for lane in ((1, 0) if both_lanes else (0,)):
            offset = dx[:, lane]
            for side in (offset >= 0, offset < 0):
                dist, i = where(seen[:, lane] & side, offset.abs(), 1e6).min(1)
                row = torch.stack(
                    (
                        z + 1,
                        offset.gather(1, i[:, None]).flatten() / 60,
                        y / 3.5 - lane,
                        (speed[:, lane].gather(1, i[:, None]).flatten() - vx) / 10,
                        vy / 10,
                        p,
                        z + LENGTH / 5,
                        z + WIDTH,
                    ),
                    1,
                )
                rows.append(where((dist < 1e6)[:, None], row, 0.0))
        return torch.cat(rows, 1).float()

    def physics(self, a, rate):
        """One physical tick with direct world-frame actuator commands."""
        live = self.status == 0
        active = self._traffic(live)
        self.old_x.copy_(where(live, self.ego[0], self.old_x))
        self.old_y.copy_(where(live, self.ego[1], self.old_y))
        self.ego.copy_(where(live[None], torch.stack(integrate(self.ego, a, rate)), self.ego))
        self.time.add_(live.double() * 0.1)
        self.tick.add_(live)
        hit = contact(self.ego, self.x, self.ty, active)
        return live, hit
