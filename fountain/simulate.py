"""Roll one steel ball down one track in MuJoCo. Units: mm, g, s."""
from dataclasses import dataclass

import mujoco
import numpy as np

BALL_RADIUS = 2.99      # measured: 5.98 mm
STEEL = 7.85e-3         # g/mm^3
FRICTIONS = (0.1, 0.2, 0.3, 0.45)
END_POINTS = 9          # the last points belong to the lift entry
MAX_RISE = 0.1          # mm between neighbouring points, less than one print layer


@dataclass
class Result:
    status: str         # 'ok', 'off' (left the track), 'stuck', 'timeout'
    point: int          # last path point reached
    time: float
    log: np.ndarray     # columns: time, point, distance to path, speed, x, y, z

    @property
    def ok(self):
        return self.status == 'ok'


def near(rods, path, dist=9.0):
    return [r for r in rods
            if np.linalg.norm(path.T - (np.array(r.a) + np.array(r.b))/2, axis=1).min() < dist]


def build(rods, friction=0.2, rolling=0.005, jitter=0.0, seed=0, dt=1e-4, balls=1):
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
                                size=[r.radius, 0, 0], contype=2, conaffinity=1, **contact)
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


def run(model, path, start=6, speed=0.0, tmax=20.0, off_dist=4.0, stuck_after=1.0):
    data = mujoco.MjData(model)
    place(model, data, 0, path[:, start])
    tangent = path[:, start+1] - path[:, start]
    data.qvel[:3] = speed*tangent/np.linalg.norm(tangent)
    last = path.shape[1] - END_POINTS
    best, best_time, log, status = start, 0.0, [], 'timeout'
    while data.time < tmax:
        mujoco.mj_step(model, data, 50)
        pos = data.qpos[:3].copy()
        lo = max(0, best - 10)
        dist = np.linalg.norm(path[:, lo:best+40].T - pos, axis=1)
        point = lo + int(dist.argmin())
        log.append((data.time, point, dist.min(), np.linalg.norm(data.qvel[:3]), *pos))
        if point > best:
            best, best_time = point, data.time
        if best >= last:
            status = 'ok'
        elif dist.min() > off_dist:
            status = 'off'
        elif data.time - best_time > stuck_after:
            status = 'stuck'
        else:
            continue
        break
    return Result(status, best, data.time, np.array(log))


def speed_reserve(model, path, nominal, factor=1.2, every=40):
    """Restart along the track with factor times the nominal speed. Returns the failing start points."""
    failed = []
    for start in range(12, path.shape[1] - 30, every):
        rows = nominal.log[nominal.log[:, 1] >= start]
        if len(rows) and not run(model, path, start=start, speed=factor*rows[0, 3], tmax=12).ok:
            failed.append(start)
    return failed


def run_train(rods, path, balls=3, gap=14, friction=0.2, tmax=20.0, off_dist=4.0):
    """Release several balls close behind each other. True if all of them arrive."""
    model = build(rods, friction=friction, balls=balls)
    data = mujoco.MjData(model)
    best = [6 + gap*n for n in range(balls)]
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
            elif dist.min() > off_dist:
                return False
    return all(done)


def check_track(rods, path):
    """All tests for one track. An empty list means the track passed."""
    rods, faults = near(rods, path), []
    rises = np.where(np.diff(path[2]) > MAX_RISE)[0]
    if len(rises):
        faults.append(f'rises at points {rises.tolist()}')
    for mu in FRICTIONS:
        model = build(rods, friction=mu)
        res = run(model, path)
        if not res.ok:
            faults.append(f'friction {mu}: {res.status} at point {res.point}, z={path[2, res.point]:.0f}')
        elif mu in (FRICTIONS[1], FRICTIONS[-1]):
            faults += [f'friction {mu}, +20 % speed: fails from point {p}' for p in speed_reserve(model, path, res)]
    if faults:
        return faults
    for seed in range(5):
        res = run(build(rods, jitter=0.1, seed=seed), path)
        if not res.ok:
            faults.append(f'print error 0.1 mm, seed {seed}: {res.status} at point {res.point}')
    if not run_train(rods, path):
        faults.append('three balls in a row: at least one does not arrive')
    return faults
