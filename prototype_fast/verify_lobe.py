"""Is lobe sampling unbiased, and how much noise does it remove?

1. One point on a glossy floor facing a sunlit Lambertian wall: the Monte Carlo
   estimate against direct quadrature of the reflection integral.
2. Whole frames: mean and scatter over seeds, cosine against lobe sampling.
"""
import os, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, 'tests')]
import embree_render as er
import test_render as T
from satlight.geometry import ViewGeometry
unit = lambda *a: np.array(a, float) / np.linalg.norm(a)


def custom(n, l, v, w=0.0035, spec=0.8, dif=0.02):
    """Scalar user BRDF: 0.2 deg Gaussian mirror lobe on a dark diffuse floor."""
    c = float(n @ l)
    if c <= 0: return 0.0
    d = (v - (n @ v) * n) + (l - c * n)
    return (spec / (2*np.pi*w*w) * np.exp(-(d @ d) / (2*w*w)) + dif/np.pi) * c


MATS = [('Lambertian', er.B.lambertian, dict(albedo=.4)),
        ('Phong, n = 32', er.B.phong, {}),
        ('Phong, n = 2000', er.B.phong, dict(shininess=2000)),
        ('Blinn-Phong, n = 500', er.B.blinn_phong, dict(shininess=500)),
        ('Cook-Torrance, rough 0.2', er.B.cook_torrance, dict(roughness=.2, albedo=.8, metallic=.9)),
        ('ABg, B = 1e-5', er.B.abg, dict(A=1e-4, B=1e-5, g=2.2)),
        ('Custom 0.2 deg mirror', custom, {})]


def point():
    path = os.path.join(tempfile.mkdtemp(), 'w.obj')
    # floor z=0, and a wall at x=1, 0<z<2, whose lit side faces the floor (-X)
    v = [(-1,-1,0),(.99,-1,0),(.99,1,0),(-1,1,0),(1,-2,0),(1,-2,2),(1,2,2),(1,2,0)]
    T._write_obj(path, v[:4], [(0,1,2,3)], 'floor')
    with open(path, 'a') as fh:
        fh.write('o wall\n')
        for X, Y, Z in v[4:]: fh.write(f'v {X} {Z} {-Y}\n')
        fh.write('f 5 6 7 8\n')
    sun, view = unit(-1, .2, .5), unit(-1, .1, .8)
    print('ONE POINT, error against quadrature, and noise per sample (rms/mean)')
    print(f'{"floor material":28s}{"cosine":>20s}{"lobe":>20s}{"fewer rays":>12s}')
    for name, f, kw in MATS:
        res = []
        for mode in ('cosine', 'brdf'):
            r = er.EmbreeRenderer(path, ViewGeometry(sun, view, 600.), n_bounce=2, bounce_samples=1,
                    brdf={'floor': (f, kw), 'wall': ('lambertian', {'albedo': .5})}, bounce_sampling=mode)
            r.render()
            N = 40_000 if f is custom else 400_000
            tri = np.zeros(N, int)
            n = r._fn[tri]; loc = np.tile(r._p0[0] + .4*r._e1[0] + .4*r._e2[0], (N, 1))
            x = r._indirect(tri, loc, n, view, 1, np.random.default_rng(5))
            res.append((x.mean(), x.std() / N**.5, x.std() / x.mean()))
        # quadrature: polar midpoint grid on the projected disc about the mirror direction
        e = np.r_[0, np.geomspace(1e-6, 2, 500 if f is custom else 1200)]
        ph = 2*np.pi*(np.arange(240)+.5)/240
        d = np.sqrt((e[1:]**2 + e[:-1]**2)/2)
        b = np.c_[(-view[0] + np.outer(d, np.cos(ph))).ravel(), (-view[1] + np.outer(d, np.sin(ph))).ravel()]
        a = np.repeat(np.pi*np.diff(e**2)/240, 240); ok = (b**2).sum(1) < 1 - 1e-12
        l = np.c_[b, np.sqrt(np.maximum(1-(b**2).sum(1), 0))][ok]
        o = loc[:1] + [[0, 0, 1e-5]]
        t2, _, _ = r.tracer.closest(np.repeat(o, len(l), 0), l)
        hit = r.tri_obj[t2] * (t2 >= 0) == 1
        lw = .5/np.pi * 1361 * max(sun @ [-1, 0, 0], 0)
        l = l[hit]
        q = (r._eval(np.zeros(len(l), int), np.tile([0., 0, 1], (len(l), 1)), l, view) / l[:, 2] * a[ok][hit]).sum() * lw
        c = [f'{100*(m/q-1):+6.2f}+-{100*s/q:4.2f}% {z:6.2f}' for m, s, z in res]
        print(f'{name:28s}{c[0]:>20s}{c[1]:>20s}{(res[0][2]/res[1][2])**2:11.1f}x', flush=True)


def glint():
    """Diffuse floor lit by the Sun's glint off a glossy wall: the far end."""
    path = os.path.join(tempfile.mkdtemp(), 'g.obj')
    v = [(-1,-1,0),(.99,-1,0),(.99,1,0),(-1,1,0),(1,-2,0),(1,-2,2),(1,2,2),(1,2,0)]
    T._write_obj(path, v[:4], [(0,1,2,3)], 'floor')
    with open(path, 'a') as fh:
        fh.write('o wall\n')
        for X, Y, Z in v[4:]: fh.write(f'v {X} {Z} {-Y}\n')
        fh.write('f 5 6 7 8\n')
    sun, view = unit(-1, .2, .5), unit(-1, .1, .8)
    print('\nSUN GLINT FROM A GLOSSY WALL ONTO A LAMBERTIAN FLOOR, same columns')
    print(f'{"wall material":28s}{"cosine":>20s}{"lobe":>20s}{"fewer rays":>12s}')
    for name, f, kw in MATS[1:]:
        res = []
        for mode in ('cosine', 'brdf'):
            r = er.EmbreeRenderer(path, ViewGeometry(sun, view, 600.), n_bounce=2, bounce_samples=1,
                    brdf={'wall': (f, kw), 'floor': ('lambertian', {'albedo': .5})}, bounce_sampling=mode)
            r.render()
            N = 40_000 if f is custom else 400_000
            tri = np.zeros(N, int); n = r._fn[tri]
            loc = np.tile(r._p0[0] + .4*r._e1[0] + .4*r._e2[0], (N, 1))
            x = r._indirect(tri, loc, n, view, 1, np.random.default_rng(6))
            res.append((x.mean(), x.std() / N**.5, x.std() / x.mean()))
        e = np.r_[0, np.geomspace(1e-6, 2, 500 if f is custom else 1200)]
        ph = 2*np.pi*(np.arange(240)+.5)/240; d = np.sqrt((e[1:]**2 + e[:-1]**2)/2)
        by = (-sun[1] + np.outer(d, np.cos(ph))).ravel(); bz = (-sun[2] + np.outer(d, np.sin(ph))).ravel()
        a = np.repeat(np.pi*np.diff(e**2)/240, 240); c2 = 1 - by**2 - bz**2
        ok = (c2 > 1e-12) & (bz < 0)                       # leaves the wall downwards
        back = np.c_[-np.sqrt(c2[ok]), by[ok], bz[ok]]; a = a[ok]
        t2, _, _ = r.tracer.closest(np.repeat(loc[:1] + [[0, 0, 1e-5]], len(back), 0), -back)
        hit = r.tri_obj[t2] * (t2 >= 0) == 1
        back, a = back[hit], a[hit]
        L = r._eval(np.ones(len(back), int), np.tile([-1., 0, 0], (len(back), 1)),
                    np.broadcast_to(sun, back.shape), back) * 1361
        q = (.5/np.pi * L * -back[:, 2] * a / -back[:, 0]).sum()
        c = [f'{100*(m/q-1):+6.2f}+-{100*s/q:4.2f}% {z:6.2f}' for m, s, z in res]
        print(f'{name:28s}{c[0]:>20s}{c[1]:>20s}{(res[0][2]/res[1][2])**2:11.1f}x', flush=True)


def frames():
    print('\nWHOLE FRAMES, 200 px, 4 rays/pixel, 8 bounce samples, 24 seeds. Two-bounce light only')
    print(f'{"":36s}{"mean, lobe/cosine":>20s}{"scatter cosine":>16s}{"lobe":>8s}{"ms":>7s}{"ms":>6s}')
    g = {'Starlink': (os.path.join(REPO, 'models/Starlink/starlinkDownscaled.obj'), unit(.1,-.8,.3), unit(.6,-.5,-.4)),
         'AI1': (os.path.join(REPO, 'models/reference/spacex_ai1.obj'), unit(.5,.3,.6), unit(.2,-.4,.8))}
    for sat, (path, sun, obs) in g.items():
        for name, f, kw in MATS[:4] + MATS[5:6]:
            out = []
            for mode in ('cosine', 'brdf'):
                k = dict(resolution=(200, 200), samples_per_pixel=4, brdf=(f, kw))
                x = []; t = 0
                r = er.EmbreeRenderer(path, ViewGeometry(sun, obs, 600.), n_bounce=2, bounce_sampling=mode, **k)
                d = er.EmbreeRenderer(path, ViewGeometry(sun, obs, 600.), **k)
                r.render()
                for seed in range(24):
                    r.seed = d.seed = seed
                    q = time.perf_counter(); y = r.render().sum(); t += time.perf_counter() - q
                    x.append(y - d.render().sum())
                x = np.array(x); out.append((x.mean(), x.std(ddof=1), t/24*1e3))
            (m0, s0, t0), (m1, s1, t1) = out
            if m0 <= 0: print(f'{sat+", "+name:36s}  no two-bounce light'); continue
            err = np.hypot(s0/m0, s1/m1)/24**.5
            print(f'{sat+", "+name:36s}{m1/m0:11.4f}+-{err:6.4f}{100*s0/m0:14.2f}%{100*s1/m1:8.2f}%{t0:7.0f}{t1:6.0f}', flush=True)


if __name__ == '__main__':
    if 'frames' in sys.argv:
        frames()
    else:
        point()
        glint()
