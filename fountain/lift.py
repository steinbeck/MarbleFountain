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


def build(path, rod_list, track=0, friction=0.2, thicker=0.0, dt=1e-4):
    whole = simulate.with_lift(path)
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
    screw = spec.worldbody.add_body(name='screw', pos=[*defs.SCREW_POS[:2], 0], gravcomp=1)
    screw.add_joint(type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
    for r in screw_rods():
        screw.add_geom(type=capsule, fromto=[*r.a, *r.b], size=[r.radius + thicker/2, 0, 0], density=1.2e-3, **solid)
    core = defs.SCREW_RAD - defs.MARBLE_RAD - defs.SCREW_PLAY + thicker/2
    screw.add_geom(type=cylinder, fromto=[0, 0, 0, 0, 0, defs.SIZE_Z + defs.MARBLE_RAD + defs.BASE_OF_MODEL],
                   size=[core, 0, 0], density=1.2e-3, **solid)
    ball = spec.worldbody.add_body(name='ball')
    ball.add_freejoint()
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[simulate.BALL_RADIUS, 0, 0], density=simulate.STEEL,
                  contype=1, conaffinity=2, **contact)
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
