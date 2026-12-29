"""Ideal mirrors against exact answers, and user samplers against quadrature."""
import os, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, 'tests')]
import embree_render as er
from satlight.geometry import ViewGeometry
unit = lambda *a: np.array(a, float) / np.linalg.norm(a)
E, RHO, ALB, D = 1361.0, 0.85, 0.5, 600.0
FLOOR = [(-1,-1,0),(.99,-1,0),(.99,1,0),(-1,1,0)]
WALL = [(1,-2,0),(1,-2,2),(1,2,2),(1,2,0)]                  # lit side faces -X
BAD = []


def scene(**parts):
    path = os.path.join(tempfile.mkdtemp(), 'x.obj')
    with open(path, 'w') as fh:
        k = 1
        for name, v in parts.items():
            fh.write(f'o {name}\n')
            for X, Y, Z in v: fh.write(f'v {X} {Z} {-Y}\n')
            fh.write('f ' + ' '.join(str(k + i) for i in range(len(v))) + '\n'); k += len(v)
    return path


def show(label, got, want, tol):
    got, want = float(got), float(want)
    ok = abs(got - want) <= tol * max(abs(want), 1e-300) if want else got == 0
    if not ok: BAD.append(label)
    print(f'{label:58s}{got:13.6g}{want:13.6g}   {"ok" if ok else "FAIL"}', flush=True)


def point(r, N=1, seed=0):
    """Two-bounce radiance from one floor point toward the observer."""
    r.render()
    tri = np.zeros(N, int); n = r._fn[tri]
    loc = np.tile(r._p0[0] + .4*r._e1[0] + .4*r._e2[0], (N, 1))
    return r._indirect(tri, loc, n, -r._camera()[3] @ r._A, 1, np.random.default_rng(seed))


mir, lam = ('mirror', dict(reflectance=RHO)), ('lambertian', dict(albedo=ALB))
print(f'{"MIRRORS":58s}{"rendered":>13s}{"exact":>13s}')
sun = unit(-.4, .2, .8); obs = sun * [-1, -1, 1]             # mirror direction off +Z
f = scene(floor=FLOOR)
R = lambda path, s, o, **k: er.EmbreeRenderer(path, ViewGeometry(s, o, D, altitude_km=550.),
                                               resolution=(200, 200), samples_per_pixel=16, **k)
glint = RHO * E / er.SUN_OMEGA * 3.98 * obs[2] / (D*1e3)**2
show('flat mirror showing the Sun, total flux, W/m^2', R(f, sun, obs, brdf=mir).render().sum(), glint, 1e-3)
att = (.5, -.3, .9); r = R(f, sun, obs, brdf=mir); r.set_attitude(att); A = r._A
r.update(ViewGeometry(A @ sun, A @ obs, D)); show('  same, body turned with Sun and observer', r.render().sum(), glint, 1e-3)
off = lambda deg: unit(*(obs + np.tan(np.radians(deg)) * unit(*np.cross(obs, [0, 0, 1]))))
show('  0.25 deg off the mirror direction', R(f, sun, off(.25), brdf=mir).render().sum(), glint * off(.25)[2]/obs[2], 1e-3)
show('  0.28 deg off: outside the solar disc', R(f, sun, off(.28), brdf=mir).render().sum(), 0, 0)
s2, o2 = unit(.3, 0, 1), unit(.2, .1, -1)
r = R(scene(floor=FLOOR[::-1]), s2, o2, brdf=mir, add_earthshine=True)
rr, h = o2 * [-1, -1, 1], er.R_EARTH_MEAN_KM + 550
b = h * rr[2]; x = np.array([0, 0, h]) + (-b - np.sqrt(b*b - h*h + er.R_EARTH_MEAN_KM**2)) * rr
show('nadir mirror showing the Earth, W/m^2', r.render().sum(),
     RHO * .3 * E / np.pi * unit(*x) @ s2 * 3.98 * abs(o2[2]) / (D*1e3)**2, 1e-3)
fw = scene(floor=FLOOR, wall=WALL); s3, o3 = unit(-1, .2, .5), unit(-1, .1, .8)
show('Lambertian floor lit by a mirror wall, W/m^2/sr',
     point(R(fw, s3, o3, n_bounce=2, brdf={'wall': mir, 'floor': lam}), 1000).mean(), RHO * E * s3[2] * ALB/np.pi, 1e-9)
show('Lambertian wall seen in a mirror floor',
     point(R(fw, s3, o3, n_bounce=2, brdf={'wall': lam, 'floor': mir}))[0], RHO * E * -s3[0] * ALB/np.pi, 1e-9)
show('Sun seen through two mirrors',
     point(R(fw, s3, s3 * [1, -1, 1], n_bounce=2, brdf=mir))[0], RHO**2 * E / er.SUN_OMEGA, 1e-9)
show('  mirror wall with the Sun blocked',
     point(R(
             scene(floor=FLOOR, wall=WALL, shade=[(-2,-9,-9),(-2,9,-9),(-2,9,9),(-2,-9,9)]),
             s3, o3, n_bounce=2, brdf={'wall': mir, 'floor': lam, 'shade': ('lambertian', dict(albedo=0.))}), 1000).mean(), 0, 0)
N = 200_000
def lobe(w):
    def g(n, l, v):
        c = np.maximum((n*l).sum(-1), 0); d = (v - (n*v).sum(-1)[:, None]*n) + (l - c[:, None]*n)
        return RHO/(2*np.pi*w*w) * np.exp(-(d*d).sum(-1)/(2*w*w)) * c
    er.register_array_brdf(g, g); return (g, {}, 'lobe')
x = point(R(fw, s3, o3, n_bounce=2, bounce_samples=1, brdf={'wall': lobe(.001), 'floor': lam}), N)
show('Floor lit by a 0.06 deg lobe: must approach the mirror', x.mean(), RHO * E * s3[2] * ALB/np.pi, .01)

print('\nSAMPLERS: anisotropic Ashikhmin-Shirley floor, nu = 2000, nv = 20')
kw = dict(nu=2000., nv=20., specular=.6, albedo=.1, tangent=(1., 1., 0.))
own = er.AshikhminShirleySampler(2000, 20, (1, 1, 0))
rng = np.random.default_rng(3); n = rng.normal(size=(500, 3)); l = rng.normal(size=(500, 3)); v = rng.normal(size=(500, 3))
n, l, v = map(er._unit, (n, l, v))
for k in (kw, dict(nu=50., nv=50.), dict(nu=9., nv=90.)):
    show('array form = satlight.brdf, worst difference', np.abs(er._ashikhmin_shirley(n, l, v, **k) - [
        er.B.ashikhmin_shirley(*q, **k) for q in zip(n, l, v)]).max() < 1e-10, True, 0)
g = 1500; xy = (np.arange(g) + .5)/g*2 - 1; X, Y = [q.ravel() for q in np.meshgrid(xy, xy)]
ok = X*X + Y*Y < 1; l = np.c_[X, Y, np.sqrt(np.maximum(1 - X*X - Y*Y, 0))][ok]
for how, name in (('cosine', 'cosine'), ('lobe', 'measured lobe'), (own, 'own sampler')):
    r = R(fw, s3, o3, n_bounce=2, bounce_samples=1, brdf={'wall': lam, 'floor': ('ashikhmin_shirley', kw, how)})
    x = point(r, N)
    if how == 'cosine':
        t2 = r.tracer.closest(np.tile(r._p0[0] + .4*r._e1[0] + .4*r._e2[0] + [0, 0, 1e-5], (len(l), 1)), l)[0]
        k = l[(t2 >= 0) & (r.tri_obj[t2] == 1)]
        want = (er._ashikhmin_shirley(np.tile([0., 0, 1], (len(k), 1)), k, np.broadcast_to(o3, k.shape), **kw)
                / k[:, 2]).sum() * (2/g)**2 * ALB/np.pi * E * -s3[0]
    z = x.std()/N**.5
    show(f'{name}: noise per sample {x.std()/x.mean():.2f}, error {(x.mean()-want)/z:+.1f} sigma', x.mean(), want, 5*z/want)
P = lambda **k: type('P', (), dict(dict(sample=own.sample, pdf=own.pdf), **{a: staticmethod(b) for a, b in k.items()}))()
wrong = {'pdf 3% too large': P(pdf=lambda n, w, o: 1.03*own.pdf(n, w, o)),
         'pdf for nu = 1700': P(pdf=er.AshikhminShirleySampler(1700, 20, (1, 1, 0)).pdf),
         'pdf with the wrong tangent': P(pdf=er.AshikhminShirleySampler(2000, 20, (1, 0, 0)).pdf),
         'pdf missing the 1/4(h.o) Jacobian': P(pdf=lambda n, w, o: own.pdf(n, w, o) * 4 * (er._half(w, o)[0]*o).sum(1)),
         'pdf per projected solid angle': P(pdf=lambda n, w, o: own.pdf(n, w, o) / (n*w).sum(1))}
for name, bad in wrong.items():
    try:
        R(fw, s3, o3, n_bounce=2, brdf={'wall': lam, 'floor': ('ashikhmin_shirley', kw, bad)}); caught = False
    except ValueError: caught = True
    show(f'refused: {name}', caught, True, 0)
print('\nALL OK' if not BAD else f'\nFAILED: {BAD}')
sys.exit(bool(BAD))
