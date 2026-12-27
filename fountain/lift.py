"""Let the turning screw carry one ball from the gate up the shaft. Units: mm, g, s, so forces are in 1e-6 N.

The screw turns about a fixed axis. In reality it is only held by the balls and can move a little.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from fountain import simulate
from fountain.rods import defs, screw_rods

SPEED = 2*np.pi*17500/12800     # rad/s, top speed of the Arduino sketch: step rate / (200 steps * 64 microsteps)


@dataclass
class Ride:
    status: str     # 'up', 'waits' (does not get any higher), 'fell'
    height: float   # highest position of the ball, mm
    time: float
    force: float    # largest contact force in newton

    @property
    def ok(self):
        return self.status == 'up'


@dataclass
class Trip:
    climbs: list    # how often each ball was carried from the gate to the exit
    lost: int       # balls that left track and lift
    force: float    # largest contact force in newton
    log: np.ndarray # positions, frames x balls x 3
    fps: int


def build(path, rod_list, track=0, friction=0.2, thicker=0.0, dt=1e-4, balls=1, complete=False, raised=-defs.SCREW_SINK):
    """raised: height of the screw compared to the drawing, mm. complete: the whole track (and everything near it) instead of only its two ends."""
    whole = simulate.with_lift(path)
    if complete:
        rails = [r for r in simulate.near(rod_list, whole) if not (r.kind == 'lift' and r.track == track)]
    else:
        rails = [r for r in simulate.near(rod_list, whole[:, -40:]) + simulate.near(rod_list, whole[:, :40]) if r.kind == 'rail']
    spec = mujoco.MjSpec()
    spec.option.timestep = dt
    spec.option.gravity = [0, 0, -9810]
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    contact = dict(condim=6, friction=[friction, 0.001, 0.005], solref=[6e-4, 1.0])
    solid = dict(contype=2, conaffinity=1, **contact)
    capsule, cylinder = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER
    for r in [r for r in rod_list if r.kind == 'lift' and r.track == track] + rails:
        spec.worldbody.add_geom(type=capsule, fromto=[*r.a, *r.b], size=[r.radius + thicker/2, 0, 0], **solid)
    screw = spec.worldbody.add_body(name='screw', pos=[*defs.SCREW_POS[:2], raised], gravcomp=1)
    screw.add_joint(type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
    for r in screw_rods():
        screw.add_geom(type=capsule, fromto=[*r.a, *r.b], size=[r.radius + thicker/2, 0, 0], density=1.2e-3, **solid)
    core = defs.SCREW_RAD - defs.MARBLE_RAD - defs.SCREW_CORE_PLAY + thicker/2
    screw.add_geom(type=cylinder, fromto=[0, 0, 0, 0, 0, defs.SIZE_Z + defs.MARBLE_RAD + defs.BASE_OF_MODEL],
                   size=[core, 0, 0], density=1.2e-3, **solid)
    for n in range(balls):
        ball = spec.worldbody.add_body(name=f'ball_{n}')
        ball.add_freejoint()
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[simulate.BALL_RADIUS, 0, 0], density=simulate.STEEL,
                      contype=1, conaffinity=3, **contact)
    return spec.compile(), whole


def ride(path, rod_list, track=0, phase=0.0, goal=None, tmax=16.0, **settings):
    """goal: height at which to stop, default is the exit onto the track at the top."""
    model, whole = build(path, rod_list, track, **settings)
    data = mujoco.MjData(model)
    data.qpos[0], data.qpos[4] = phase, 1
    data.qpos[1:4] = whole[:, -22]
    for _ in range(100):
        mujoco.mj_forward(model, data)
        if not any(c.dist < 0 for c in data.contact):
            break
        data.qpos[3] += 0.05
    height, since, force, one = 0.0, 0.0, 0.0, np.zeros(6)
    status = 'waits'
    while data.time < tmax and data.time - since < 4:
        data.qvel[0] = -SPEED
        mujoco.mj_step(model, data, 10)
        for c in range(data.ncon):
            mujoco.mj_contactForce(model, data, c, one)
            force = max(force, abs(one[0])*1e-6)
        z, out = data.qpos[3], np.hypot(*(data.qpos[1:3] - defs.SCREW_POS[:2]))
        if z > height + 0.5:
            height, since = z, data.time
        if (goal is not None and z > goal) or (z > defs.SIZE_Z - 12 and out > defs.SCREW_RAD + 9):
            status = 'up'
            break
        if z < -14:
            status = 'fell'
            break
    return Ride(status, round(float(height), 1), round(data.time, 2), round(float(force), 2))


def circulate(path, rod_list, track=0, balls=5, seconds=40.0, fps=60, release=0.6, **settings):
    """The complete cycle: several balls on one track, all of them carried up by the turning screw again and again.

    The balls start in the loop, one every release seconds. In log a waiting ball is shown at its start.
    """
    model, whole = build(path, rod_list, track, balls=balls, complete=True, **settings)
    data = mujoco.MjData(model)
    top, tangent = whole[:, 0], whole[:, 1] - whole[:, 0]
    waiting = list(range(balls))

    def park():                         # far away from everything and from each other
        for n in waiting:
            data.qpos[1+7*n:8+7*n] = [1e4 + 100*n, 0, 0, 1, 0, 0, 0]
            data.qvel[1+6*n:7+6*n] = 0

    def enter(n):
        data.qpos[1+7*n:4+7*n] = top
        data.qvel[1+6*n:4+6*n] = simulate.FROM_SCREW['speed']*tangent/np.linalg.norm(tangent)
        ball = model.ngeom - balls + n
        for _ in range(100):
            mujoco.mj_forward(model, data)
            if not any(c.dist < 0 for c in data.contact if ball in (c.geom1, c.geom2)):    # the others may touch the rails
                break
            data.qpos[3+7*n] += 0.05

    low, high = 15.0, defs.SIZE_Z - 12
    ready, climbs, lost, force, one, frames = [False]*balls, [0]*balls, set(), 0.0, np.zeros(6), []
    steps = round(1/fps/model.opt.timestep/10)
    while data.time < seconds:
        park()
        if waiting and data.time >= release*(balls - len(waiting)):
            others = data.qpos[1:].reshape(balls, 7)[:, :3]
            if np.linalg.norm(others - top, axis=1).min() > 4*simulate.BALL_RADIUS:
                enter(waiting.pop(0))
        for _ in range(steps):
            data.qvel[0] = -SPEED
            mujoco.mj_step(model, data, 10)
            for c in range(data.ncon):
                mujoco.mj_contactForce(model, data, c, one)
                force = max(force, abs(one[0])*1e-6)
        pos = data.qpos[1:].reshape(balls, 7)[:, :3].copy()
        pos[waiting] = top
        frames.append(pos)
        out = np.hypot(*(pos[:, :2] - defs.SCREW_POS[:2]).T)
        for n in range(balls):
            if n in lost or n in waiting:
                continue
            if out[n] < defs.SCREW_RAD + 3 and pos[n, 2] < low:
                ready[n] = True
            elif ready[n] and out[n] > defs.SCREW_RAD + 9 and pos[n, 2] > high:
                ready[n], climbs[n] = False, climbs[n] + 1
            near = np.linalg.norm(whole.T - pos[n], axis=1).min()
            if near > simulate.GUIDED_DIST + 1 and out[n] > defs.SCREW_RAD + 6:
                lost.add(n)
    return Trip(climbs, len(lost), round(float(force), 2), np.array(frames), fps)
