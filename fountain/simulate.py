"""Roll one steel ball down one track in MuJoCo. Units: mm, g, s.

Included: running rails, guide rails and the gate of the lift, of all tracks.
Not included: the grown supports, the screw, and the bounce of the ball (contacts are fully damped).
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from fountain.rods import defs

BALL_RADIUS = 2.99      # measured: 5.98 mm
STEEL = 7.85e-3         # g/mm^3
FRICTIONS = (0.1, 0.2, 0.3, 0.45)
RESERVE_FRICTION = 0.3  # upper end of what steel on PETG should reach
END_POINTS = 2
OFF_DIST = 2.8          # mm; a ball resting on top of a single rail is about 3.6 mm away from the path
GUIDED_DIST = 4.5       # mm; between the guide rails the ball may lift off, they lead it back
GUIDED_POINTS = defs.END_RAIL_PTS - defs.END_RAIL_TRANSITION


@dataclass
class Result:
    status: str         # 'ok', 'off' (left the track), 'stuck', 'timeout'
    point: int          # last path point reached
    time: float
    log: np.ndarray     # columns: time, point, distance to path, speed, x, y, z
    states: list = field(default_factory=list)   # (point, qpos, qvel) for every row of the log

    @property
    def ok(self):
        return self.status == 'ok'


def _to_lift(end, height, first):
    """Points every 2 mm from the end of a track towards the lift axis, first given as distance from the axis."""
    inward = defs.SCREW_POS[:2] - end[:2]
    reach = np.hypot(*inward)
    dist = np.arange(2.0, reach - first + 1e-9, 2.0)
    slope = (height - end[2])/(reach - defs.SCREW_RAD - 2*defs.TRACK_RAD)
    return np.array([*(end[:2, None] + np.outer(inward/reach, dist)), end[2] + slope*dist])


def with_entry(path):
    """A track and its way through the gate into the shaft."""
    return np.concatenate([path, _to_lift(path[:, -1], 0.0, defs.SCREW_RAD)], axis=1)


def with_lift(path):
    """The whole way of a ball: out of the loop at the top, down the track, through the gate into the shaft."""
    top = _to_lift(path[:, 0], defs.SIZE_Z, defs.SCREW_RAD + 4)[:, ::-1]
    return np.concatenate([top, with_entry(path)], axis=1)


def off_limit(path, point):
    return GUIDED_DIST if point >= path.shape[1] - GUIDED_POINTS else OFF_DIST


def near(rods, path, dist=9.0):
    return [r for r in rods
            if np.linalg.norm(path.T - (np.array(r.a) + np.array(r.b))/2, axis=1).min() < dist]


def build(rods, friction=0.2, rolling=0.005, jitter=0.0, thicker=0.0, seed=0, dt=1e-4, balls=1):
    """thicker: mm added to the diameter of every rod, jitter: random shift of rod ends in mm."""
    rng, moved = np.random.default_rng(seed), {}

    def shift(p):       # same offset for rods that share a point
        key = tuple(np.round(p, 4))
        if key not in moved:
            moved[key] = rng.normal(0, jitter, 3) if jitter else np.zeros(3)
        return np.array(p) + moved[key]

    spec = mujoco.MjSpec()
    spec.option.timestep = dt
    spec.option.gravity = [0, 0, -9810]
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    contact = dict(condim=6, friction=[friction, 0.001, rolling], solref=[6e-4, 1.0])
    for r in rods:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*shift(r.a), *shift(r.b)],
                                size=[r.radius + thicker/2, 0, 0], contype=2, conaffinity=1, **contact)
    for n in range(balls):
        ball = spec.worldbody.add_body(name=f'ball_{n}')
        ball.add_freejoint()
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS, 0, 0], density=STEEL,
                      contype=1, conaffinity=3, **contact)
    return spec.compile()


def place(model, data, n, point):
    """Put ball n above a path point, just high enough to touch nothing."""
    data.qpos[7*n:7*n+3] = point
    data.qpos[7*n+3] = 1
    for _ in range(100):
        mujoco.mj_forward(model, data)
        if not any(c.dist < 0 for c in data.contact):
            return
        data.qpos[7*n+2] += 0.05
    raise ValueError(f'no free start position near {np.round(point, 1)}')


def run(model, path, start=6, speed=0.0, state=None, factor=1.0, until=None, tmax=20.0, stuck_after=1.0):
    """Roll from a path point, or from a state of an earlier run with velocity and spin times factor."""
    data = mujoco.MjData(model)
    if state is None:
        place(model, data, 0, path[:, start])
        tangent = path[:, start+1] - path[:, start]
        data.qvel[:3] = speed*tangent/np.linalg.norm(tangent)
    else:
        start = state[0]
        data.qpos[:], data.qvel[:] = state[1], factor*state[2]
    last = path.shape[1] - END_POINTS if until is None else min(until, path.shape[1] - END_POINTS)
    best, best_time, log, states, status = start, 0.0, [], [], 'timeout'
    while data.time < tmax:
        mujoco.mj_step(model, data, 50)
        pos = data.qpos[:3].copy()
        lo = max(0, best - 10)
        dist = np.linalg.norm(path[:, lo:best+40].T - pos, axis=1)
        point = lo + int(dist.argmin())
        log.append((data.time, point, dist.min(), np.linalg.norm(data.qvel[:3]), *pos))
        states.append((point, data.qpos.copy(), data.qvel.copy()))
        if point > best:
            best, best_time = point, data.time
        if best >= last:
            status = 'ok'
        elif dist.min() > off_limit(path, point):
            status = 'off'
        elif data.time - best_time > stuck_after:
            status = 'stuck'
        else:
            continue
        break
    return Result(status, best, data.time, np.array(log), states)


def speed_reserve(model, path, nominal, factor=1.2, every=15, length=100):
    """Restart along a good run with velocity and spin times factor. Returns the failing start points."""
    failed, following = [], 0
    for state in nominal.states:
        if state[0] >= following and state[0] < path.shape[1] - END_POINTS - 1:
            following = state[0] + every
            if not run(model, path, state=state, factor=factor, until=state[0] + length).ok:
                failed.append(state[0])
    return failed


def run_train(rods, path, balls=3, gap=14, friction=0.2, tmax=20.0):
    """Release several balls close behind each other. True if all of them arrive."""
    model = build(rods, friction=friction, balls=balls)
    data = mujoco.MjData(model)
    best = [gap*n for n in range(balls)]
    for n in range(balls):              # park all balls first, so that they do not touch each other
        data.qpos[7*n:7*n+4] = [1e4 + 100*n, 0, 0, 1]
    for n, start in enumerate(best):
        place(model, data, n, path[:, start])
    last, done = path.shape[1] - END_POINTS, [False]*balls
    while data.time < tmax and not all(done):
        mujoco.mj_step(model, data, 50)
        for n in range(balls):
            if done[n]:
                continue
            lo = max(0, best[n] - 10)
            dist = np.linalg.norm(path[:, lo:best[n]+40].T - data.qpos[7*n:7*n+3], axis=1)
            best[n] = max(best[n], lo + int(dist.argmin()))
            if best[n] >= last:         # arrived: park it far away
                done[n] = True
                data.qpos[7*n:7*n+3] = [1e4 + 100*n, 0, 0]
                data.qvel[6*n:6*n+6] = 0
            elif dist.min() > off_limit(path, best[n]):
                return False
    return all(done)


FROM_SCREW = dict(start=0, speed=50.0)     # the screw pushes the ball gently out of the loop


def check_track(rods, path):
    """All tests for one track, path from with_lift(). An empty list means the track passed."""
    rods, faults = near(rods, path), []

    def test(name, start=None, **settings):
        res = run(build(rods, **settings), path, **(start or FROM_SCREW))
        if not res.ok:
            faults.append(f'{name}: {res.status} at point {res.point}, z={path[2, res.point]:.0f}')
        return res

    rises = np.where(np.diff(path[2]) > 0)[0]
    if len(rises):
        faults.append(f'rises at points {rises.tolist()}')
    for mu in FRICTIONS:
        res = test(f'friction {mu}', friction=mu)
        if res.ok and mu == RESERVE_FRICTION:
            lost = speed_reserve(build(rods, friction=mu), path, res)
            if lost:
                faults.append(f'friction {mu}, +20 % speed: lost after points {lost}')
    if faults:
        return faults
    test('rods 0.3 mm too thick', thicker=0.3)
    test('ten times the rolling resistance', rolling=0.05)
    test('start with 200 mm/s', start=dict(start=0, speed=200.0))
    for seed in range(5):
        test(f'print error 0.1 mm, seed {seed}', jitter=0.1, seed=seed)
    if not run_train(rods, path):
        faults.append('three balls in a row: at least one does not arrive')
    return faults


def hard_losses(rods, path):
    """Not a knock-out, but good for ranking: starts lost at +20 % speed with the highest friction."""
    model = build(near(rods, path), friction=FRICTIONS[-1])
    nominal = run(model, path, **FROM_SCREW)
    return len(speed_reserve(model, path, nominal)) if nominal.ok else -1
