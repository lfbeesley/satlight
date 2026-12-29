"""EmbreeRenderer against closed-form truth, then against the Blender Renderer.

    python verify_embree.py            analytic gates only, never imports bpy
    python verify_embree.py blender    compares with satlight's Renderer instead
"""
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, 'tests')]
BLENDER = 'blender' in sys.argv
if BLENDER:
    from satlight.raytracer import Renderer
import embree_render as er                                          # noqa: E402
from satlight.geometry import ViewGeometry                          # noqa: E402
import test_render as T                                             # noqa: E402


def unit(*a):
    return np.array(a, float) / np.linalg.norm(a)


def total(path, sun, obs, res, spp, seed=0, **kw):
    r = er.EmbreeRenderer(path, ViewGeometry(sun, obs, T.D_KM), resolution=(res, res),
                          samples_per_pixel=spp, bounce_seed=seed,
                          brdf=('lambertian', {'albedo': T.RHO}), **kw)
    return r.render().sum()


def analytic():
    tmp = tempfile.mkdtemp()
    plate, sph, wall = (os.path.join(tmp, n) for n in ('p.obj', 's.obj', 'w.obj'))
    A = T._plate(plate); R = T._icosphere(sph); T._plate_and_wall(wall)
    print('ANALYTIC GATES, error in %   (rms over the angles listed)')
    print(f'{"":34s}{"128 px":>9s}{"128 px":>9s}{"128 px":>9s}')
    print(f'{"":34s}{"1 ray":>9s}{"16 rays":>9s}{"64 rays":>9s}')
    ang = np.radians([0, 20, 40, 60, 80])
    obs = unit(.3, .2, 1)
    row = [100 * np.sqrt(np.mean([(total(plate, np.array([np.sin(a), 0, np.cos(a)]), obs, 128, s)
            / T._plate_truth(A, np.cos(a), obs[2]) - 1) ** 2 for a in ang])) for s in (1, 16, 64)]
    print(f'{"flat plate, incidence 0-80 deg":34s}' + ''.join(f'{x:9.3f}' for x in row))
    ph = np.radians([0, 30, 60, 90, 120])
    row = [100 * np.sqrt(np.mean([(total(sph, np.array([np.sin(a), 0, np.cos(a)]), unit(0, 0, 1), 128, s)
            / T._sphere_truth(R, a) - 1) ** 2 for a in ph])) for s in (1, 16, 64)]
    print(f'{"Lambertian sphere, phase 0-120":34s}' + ''.join(f'{x:9.3f}' for x in row))
    row = [100 * (total(wall, unit(1, 0, 1), unit(0, 0, 1), 128, s)
           / total(wall, unit(1, 0, 1), unit(0, 0, 1), 128, s, add_shadows=False) / .75 - 1)
           for s in (1, 16, 64)]
    print(f'{"self-shadowed plate (0.75 exact)":34s}' + ''.join(f'{x:9.3f}' for x in row))
    print('bpy imported:', 'bpy' in sys.modules)


def blender(part=None):
    star = os.path.join(REPO, 'models/Starlink/starlinkDownscaled.obj')
    ai1 = os.path.join(REPO, 'models/reference/spacex_ai1.obj')
    i1r = os.path.join(REPO, 'models/Intelsat 1R/Intelsat 1R.obj')
    glossy = (er.B.abg, dict(A=1e-3, B=1e-3, g=2.5))
    geoms = [(unit(.5, .3, .6), unit(.2, -.4, -.8)), (unit(-.7, .2, .1), unit(-.3, .5, -.7)),
             (unit(.1, -.8, .3), unit(.6, -.5, -.4))]
    cases = [
        ('Starlink, flat, Lambertian', star, dict()),
        ('Starlink, flat, ABg', star, dict(brdf=glossy)),
        ('Starlink, smooth normals, Phong', star, dict(brdf='phong', smooth_normals=True)),
        ('Intelsat 1R, smooth, Cook-Torrance', i1r, dict(brdf='cook_torrance', smooth_normals=True)),
        ('AI1, Oren-Nayar', ai1, dict(brdf='oren_nayar')),
        ('Starlink + earthshine', star, dict(add_earthshine=True)),
        ('AI1, 2 bounces', ai1, dict(n_bounce=2, bounce_samples=16)),
        ('Starlink, 2 bounces + earthshine', star, dict(n_bounce=2, add_earthshine=True)),
    ]
    print(f'\nBLENDER vs EMBREE, 400 x 400 px, 1 ray per pixel, 3 geometries')
    print(f'{"":36s}{"Blender":>9s}{"Embree":>9s}{"ratio":>7s}{"worst dm":>10s}{"pixels":>9s}')
    print(f'{"":36s}{"ms":>9s}{"ms":>9s}{"":>7s}{"mag":>10s}{"differ":>9s}')
    for label, path, kw in cases:
        g = [ViewGeometry(s, o, 600., altitude_km=550.) for s, o in geoms]
        a = Renderer(path, geometry=g[0], resolution=(400, 400), **kw)
        a.initialise_scene()
        b = er.EmbreeRenderer(path, g[0], resolution=(400, 400), **kw)
        b.render()
        ta = tb = 0; dm = []; diff = []
        for i, gi in enumerate(g):
            att = (.3 * i, -.2 * i, .5 * i)
            a.set_attitude(att); a.update(gi)
            t = time.perf_counter(); x = a.render().copy(); ta += time.perf_counter() - t
            t = time.perf_counter(); b.set_attitude(att); b.update(gi); y = b.render()
            tb += time.perf_counter() - t
            if x.sum() > 0 and y.sum() > 0:
                dm.append(-2.5 * np.log10(y.sum() / x.sum()))
            elif x.sum() != y.sum():
                dm.append(np.inf)
            diff.append(np.mean(np.abs(x - y)[(x > 0) | (y > 0)]
                                > 1e-3 * max(x.max(), 1e-99)) if x.any() or y.any() else 0)
        w = max(dm, key=abs) if dm else float('nan')
        print(f'{label:36s}{ta/3*1e3:9.0f}{tb/3*1e3:9.1f}{ta/tb:6.0f}x{w:+10.4f}{100*max(diff):8.2f}%',
              flush=True)


if BLENDER:
    blender()
else:
    analytic()
