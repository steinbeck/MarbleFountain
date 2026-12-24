import numpy as np
import shared


def test_curvature_of_a_circle_works_with_current_numpy():
    a = np.linspace(0, np.pi, 40)
    path = np.array([30*np.cos(a), 30*np.sin(a), 0*a])
    radii = shared.approximatePathCurvatureXY(path)[0]
    assert np.allclose(np.abs(radii), 30, rtol=0.02)


def test_tilt_does_not_depend_on_rounding_noise():
    k = np.arange(80)
    path = np.array([100 + 5*k, 40 + 0.0*k, 200 - 0.8*k])
    path[1, 12:] += 15*(1 - np.cos((k[12:] - 12)/8))
    noise = np.random.default_rng(1).normal(0, 1e-13, path.shape)
    a, b = shared.calculatePathRotations(path), shared.calculatePathRotations(path + noise)
    assert np.allclose(a, b, atol=1e-6)


def test_screw_can_be_generated_with_current_numpy():
    from fountain.rods import gen
    assert 'hull' in gen.generateCenterScrewRotatingPart().as_scad()


def test_mini_model_is_small_and_the_normal_one_is_not():
    import os
    import subprocess
    import sys
    code = 'import defs; print(defs.SIZE_Z, defs.SCREW_POS[0])'
    env = {k: v for k, v in os.environ.items() if k != 'MARBLE_MODEL'}
    out = [subprocess.run([sys.executable, '-c', code], env={**env, **extra}, capture_output=True, text=True).stdout.split()
           for extra in ({}, {'MARBLE_MODEL': 'mini'})]
    assert out == [['290', '150.0'], ['100', '75.0']]
