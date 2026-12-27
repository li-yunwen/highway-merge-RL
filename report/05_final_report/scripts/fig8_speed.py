"""Matched speed traces from the dense-only 60M goal-conditioned policy, seed 0.

From Highway, use .venv/bin/python -B report/05_final_report/scripts/fig8_speed.py
to replay road 1624. Add --search to repeat selection over roads 1000--1999.
"""
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from highway_rl.rl.goal_conditioned.analysis.empty_road.interventions import ConstantSpeed, Empty, action
from highway_rl.rl.goal_conditioned.config import CHUNK, START_Y, STATUS
from highway_rl.rl.goal_conditioned.replay import actor
from highway_rl.simulation.geometry import OFFSET
from highway_rl.simulation.evaluation_sampling import road
from highway_rl.simulation.simulator import LIMIT

SEED = 1624
X, Y, PSI, V, DELTA, RESULT, SEEN, OTHER_X, ACC, RATE = range(10)


@torch.inference_mode()
def replay(base):
    """Keep the original held-out batch, goals, actor, and 0.1 s simulator."""
    cfg, tape = [torch.from_numpy(np.asarray(x)).repeat_interleave(8, 0)
                 for x in zip(*(road(i) for i in range(base, base + CHUNK)))]
    distances = np.random.default_rng(80000 + base).uniform(80, 150, CHUNK)
    tasks = torch.tensor([[y, g, d] for d in distances for y in START_Y for g in (0., 3.5)],
                         dtype=torch.double)
    left_right = slice(6, None, 8)
    model = actor(60)
    data = np.full((CHUNK, 3, LIMIT + 1, 10), np.nan)
    for case, offset in enumerate((0, 50, -50)):
        torch.manual_seed(90000 + base)
        cls = ConstantSpeed if offset else Empty
        env = cls(len(cfg), 'cpu', (cfg, tape.transpose(0, 1)), tasks)
        env.count.zero_()
        if offset:
            env.count[:, 0] = 1
            env.x[:, 0, 0] = env.last_x[:, 0, 0] = offset - OFFSET
            env.v[:, 0, 0] = env.ego[3]
        initial = torch.cat((env.ego, env.entry[None], env.goal_x[None], env.goal_y[None]))
        if case == 0:
            reference = initial
        else:
            assert torch.equal(initial, reference)
        assert (env.ego[1, left_right] == 3.5).all()
        assert not env.goal_y[left_right].any()
        # Row t contains the state, observation and action issued at t, before integration.
        for t in range(LIMIT + 1):
            obs = env.observe()
            acc, steering = action(model, obs)
            visible = obs[:, 7::8].sum(1)
            if not t:
                assert (visible == int(bool(offset))).all()
                if offset:
                    assert obs[:, 23 if offset > 0 else 31].all()
            frame = data[:, case, t]
            frame[:, :5] = env.ego[:, left_right].T.numpy()
            frame[:, RESULT] = env.status[left_right].numpy()
            frame[:, SEEN] = visible[left_right].numpy()
            if offset:
                frame[:, OTHER_X] = (env.x[left_right, 0, 0] + OFFSET).numpy()
            frame[:, ACC] = acc[left_right].numpy()
            frame[:, RATE] = steering[left_right].numpy()
            if t == LIMIT or env.status.all():
                break
            env.advance(acc.double(), steering.double())
        assert env.status.all()
    return [(base + i, goal, [p[:np.flatnonzero(p[:, RESULT])[0] + 1] for p in paths])
            for i, (goal, paths) in enumerate(zip(distances, data))]


def matched(traces):
    empty, ahead, behind = traces
    if [STATUS[int(p[-1, RESULT])] for p in traces] != ['timeout', 'timeout', 'success']:
        return False
    if empty[-1, V] != 0 or ahead[-1, V] != 0 or not behind[:, SEEN].all():
        return False
    hidden = np.flatnonzero(ahead[:, SEEN] == 0)
    if not len(hidden):
        return False
    k = hidden[0]
    # Braking must increase by at least 1 m/s² at the first unseen decision.
    return (0 < k < len(ahead)-1 and ahead[k, V] > 0 and ahead[k, ACC] < 0
            and ahead[k-1, ACC] - ahead[k, ACC] >= 1)


def score(traces, reference):
    """Equally weight the three speed MSEs over their shared time intervals."""
    errors = []
    for p, q in zip(traces, reference):
        n = min(len(p), len(q))
        errors.append(np.square(p[:n, V] - q[:n, V]).mean())
    return np.sqrt(np.mean(errors))


def select():
    reference = replay(810)[813 % CHUNK][2]
    candidates = []
    with Pool(5) as pool:
        for batch in pool.imap(replay, range(1000, 2000, CHUNK)):
            for seed, goal, traces in batch:
                if matched(traces):
                    candidates.append((score(traces, reference), seed))
    error, seed = min(candidates)
    print(f'{len(candidates)} matches, closest road {seed}, speed RMSE {error:.4f} m/s')
    return seed


def write_csv(dest, seed, goal, traces):
    with (dest / f'road{seed}.csv').open('w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['road', 'condition', 'goal_x_m', 'goal_y_m', 'time_s', 'x_m', 'y_m',
                      'heading_rad', 'speed_m_s', 'steering_rad', 'other_x_m', 'other_y_m',
                      'range_m', 'visible', 'acceleration_m_s2', 'steering_rate_rad_s', 'status'])
        for name, p in zip(('empty', 'ahead', 'behind'), traces):
            for tick, row in enumerate(p):
                other = ('', '', '')
                if name != 'empty':
                    distance = np.hypot(row[OTHER_X] - row[X], row[Y])
                    other = (row[OTHER_X], 0, distance)
                cmd = (row[ACC], row[RATE]) if not row[RESULT] else ('', '')
                out.writerow([seed, name, goal, 0, tick / 10, *row[:5], *other,
                              int(row[SEEN]), *cmd, STATUS[int(row[RESULT])]])


def draw(traces, dest):
    from figure_style import page, plt

    # Preserve the reference's aspect ratio and 8 pt labels at IEEE column width.
    width, height = 1080, 437
    ink, gray, rust, blue = '#101214', '#414951', '#ad4b1b', '#1e5b97'
    fig = page(252, 252 * height / width)
    ax = fig.add_axes([111 / width, 92 / height, 928 / width, 281 / height])
    ax.set(xlim=(0, 20), ylim=(-0.47, 10.5), xticks=range(0, 21, 5), yticks=range(0, 11, 2))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#c8cfd5', lw=.32)
    for side in ('left', 'bottom'):
        ax.spines[side].set(color=ink, linewidth=.48)
    ax.tick_params(colors=ink, width=.48, length=2, pad=1.25)
    ax.set_xlabel('Time (s)', fontsize=8.8, color=ink, labelpad=2.1)
    ax.set_ylabel('Ego speed (m/s)', fontsize=8.8, color=ink, labelpad=5.2)

    styles = [(gray, (0, (2.6, 1.55))), (rust, (0, (4.45, 1.7))), (blue, '-')]
    labels = ['Empty road', 'Car 50 m ahead', 'Car 50 m behind']
    handles = []
    for path, label, (color, ls), z in zip(traces, labels, styles, (3, 4, 2)):
        line, = ax.plot(np.arange(len(path)) / 10, path[:, V], color=color, ls=ls,
                        lw=1.18, label=label, zorder=z, solid_capstyle='butt')
        handles.append(line)
    fig.legend(handles=handles, ncol=3, frameon=False, mode='expand', loc='upper left',
               bbox_to_anchor=(116 / width, .979, 947 / width, 0), borderaxespad=0,
               borderpad=0, handlelength=1.7, handletextpad=.39, labelcolor=ink, fontsize=8.2)

    empty, ahead, behind = traces
    stop0, stop1 = (np.flatnonzero(p[:, V] == 0)[0] for p in traces[:2])
    lost = np.flatnonzero(ahead[:, SEEN] == 0)[0]
    event = lost / 10, ahead[lost, V]
    goal = (len(behind)-1) / 10, behind[-1, V]
    for k, color in ((stop0, gray), (stop1, rust)):
        ax.plot(k / 10, 0, marker='s', ms=2.75, mew=0, color=color, zorder=5)
    for point, color in ((event, rust), (goal, blue)):
        ax.plot(*point, marker='o', ms=3.9, mew=.5, mec='white', color=color, zorder=5)

    ax.plot([stop0 / 10, 5.68, 5.4], [0, 1.06, 1.06], color=gray, lw=.49)
    ax.text(.33, 1.18, f'Stops after {empty[stop0, X]:.0f} m', va='center', color=gray)
    ax.plot([event[0], 8.97, 9.52], [event[1], 5.18, 5.18], color=rust, lw=.53)
    ax.text(9.68, 5.19, f'Front car leaves range at {event[0]:.1f} s', va='center', color=rust)
    white = dict(facecolor='white', edgecolor='none', pad=.25)
    ax.text(goal[0]+.36, goal[1], 'Goal reached', va='center', color=blue, bbox=white)
    ax.text(goal[0]+.36, goal[1]-1.42, f'at {goal[0]:.1f} s', va='center', color=blue, bbox=white)
    ax.plot([20, 20], [0, 1.65], color=gray, ls=(0, (3, 3)), lw=.48, clip_on=False)
    ax.text(19.65, 1.18, 'Both time out', ha='right', va='center', color=gray)

    fig.savefig(dest / 'Fig8_speed.pdf', metadata={'CreationDate': None})
    fig.savefig(dest / 'Fig8_speed.png', dpi=np.nextafter(width / fig.get_figwidth(), np.inf))
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=HERE.parent / 'build' / 'figures')
    parser.add_argument('--search', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    seed = select() if args.search else SEED
    _, goal, traces = replay(seed // CHUNK * CHUNK)[seed % CHUNK]
    assert matched(traces)
    for offset, path in zip((50, -50), traces[1:]):
        np.testing.assert_allclose(path[:, OTHER_X], offset + path[0, V] * np.arange(len(path)) / 10)
        distance = np.hypot(path[:, OTHER_X] - path[:, X], path[:, Y])
        np.testing.assert_array_equal(distance <= 60, path[:, SEEN])
    assert traces[2][-2, X] < goal <= traces[2][-1, X]
    args.out_dir.mkdir(exist_ok=True, parents=True)
    write_csv(args.out_dir, seed, goal, traces)
    draw(traces, args.out_dir)
