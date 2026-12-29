"""EmbreeRenderer: satlight's forward model without Blender.

Same physics as satlight.raytracer.Renderer (same camera, BRDF contract, shadow
test, earthshine patches and cosine-sampled bounces). bpy is replaced by an OBJ
reader and Intel Embree, called on batches of rays from a pool of threads.

The code is split in two so that the hardware can change without the physics:

  Tracer      answers "which triangle?" and "is it blocked?" for arrays of rays.
              EmbreeTracer runs on the CPU. A CUDA tracer needs only the same
              two methods.
  Renderer    everything radiometric, in float64 numpy.

BRDFs are ordinary satlight BRDFs. On flat-shaded faces the normal, Sun and view
are constant over a triangle, so a BRDF is called once per visible triangle and
any scalar Python function is fast enough. Smooth normals and bounces need one
value per ray: those use the array versions below when there is one and fall back
to a (slow, correct) Python loop when there is not.

Differences from Renderer
  * samples_per_pixel (default 1). 1 reproduces Renderer's pixel grid. Above 1,
    rays are jittered on a k x k stratified grid, so use a square number.
  * bounce_sampling='brdf' (default) aims bounce rays at the BRDF lobe of each
    material that has a narrow one, see LobeSampler, and uses cosine sampling
    for the rest. 'cosine' is what Renderer does, for every material.
  * A BRDF spec may carry a third entry, how to cast that material's bounces:
        (brdf, params)                    decide from the measured lobe
        (brdf, params, 'lobe'|'cosine')   force one or the other
        (brdf, params, sampler)           your own, see check_sampler
  * ('mirror', {'reflectance': 0.9, 'albedo': 0.0}) is an ideal mirror on an
    optional Lambertian floor, followed with exact rays (see mirror).
  * Shading runs in the BODY frame. An anisotropy axis such as the `tangent` of
    ashikhmin_shirley therefore turns with the spacecraft (though not with
    set_transform). In Renderer it stays fixed in LVLH.
  * Objects are moved with set_transform(name, 4x4) instead of through bpy.
  * .stl is not read yet.
"""
import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np

if 'satlight' not in sys.modules:
    # satlight/__init__ imports the Blender renderer. Register the package
    # without running it, so brdf.py and geometry.py load on their own.
    _pkg = types.ModuleType('satlight')
    _pkg.__path__ = [os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'satlight')]
    sys.modules['satlight'] = _pkg

from satlight import brdf as B                                     # noqa: E402
from satlight.geometry import R_EARTH_MEAN_KM                      # noqa: E402

BRDF_REGISTRY = {n: getattr(B, n) for n in (
    'lambertian', 'phong', 'blinn_phong', 'cook_torrance', 'oren_nayar',
    'ashikhmin_shirley', 'abg')}


# ------------------------------------------------------------- array BRDFs
def _dot(a, b):
    return np.einsum('...j,...j->...', a, b)


def _half(l, v):
    h = l + v
    s = np.linalg.norm(h, axis=-1)
    ok = s >= 1e-6
    return h / np.where(ok, s, 1.0)[..., None], ok


def _lambertian(n, l, v, albedo=0.5):
    return albedo / np.pi * np.maximum(_dot(n, l), 0.0)


def _phong(n, l, v, albedo=0.5, specular=0.5, shininess=32):
    c = np.maximum(_dot(n, l), 0.0)
    s = np.maximum(_dot(2 * c[..., None] * n - l, v), 0.0)
    return ((1 - specular) * albedo / np.pi
            + specular * (shininess + 2) / (2 * np.pi) * s ** shininess) * c


def _blinn_phong(n, l, v, albedo=0.5, specular=0.5, shininess=32):
    c = np.maximum(_dot(n, l), 0.0)
    h, ok = _half(l, v)
    s = np.maximum(_dot(n, h), 0.0)
    return ok * ((1 - specular) * albedo / np.pi
                 + specular * (shininess + 8) / (8 * np.pi) * s ** shininess) * c


def _abg(n, l, v, A=1e-3, B=1e-4, g=2.0):
    c = np.maximum(_dot(n, l), 0.0)
    r = 2 * c[..., None] * n - l
    d = (v - _dot(n, v)[..., None] * n) - (r - _dot(n, r)[..., None] * n)
    return A / (B + np.linalg.norm(d, axis=-1) ** g) * c


def _cook_torrance(n, l, v, albedo=0.3, roughness=0.5, metallic=0.1):
    cl, cv = _dot(n, l), _dot(n, v)
    h, ok = _half(l, v)
    ok = ok & (cl > 0) & (cv > 0)
    cl, cv = np.maximum(cl, 1e-6), np.maximum(cv, 1e-6)
    ch = np.maximum(_dot(n, h), 0.0)
    vh = np.maximum(_dot(v, h), 1e-6)
    F0 = 0.04 * (1 - metallic) + albedo * metallic
    F = F0 + (1 - F0) * (1 - vh) ** 5
    a2 = roughness ** 4
    D = a2 / (np.pi * (ch * ch * (a2 - 1) + 1) ** 2)
    k = (roughness + 1) ** 2 / 8
    G = cl / (cl * (1 - k) + k) * cv / (cv * (1 - k) + k)
    return ok * (D * G * F / (4 * cv)
                 + (1 - F) * (1 - metallic) * albedo / np.pi * cl)


def _oren_nayar(n, l, v, albedo=0.5, roughness=0.5):
    cl, cv = _dot(n, l), _dot(n, v)
    ok = (cl > 0) & (cv > 0)
    cl, cv = np.clip(cl, 0, 1), np.clip(cv, 0, 1)
    tl, tv = np.arccos(cl), np.arccos(cv)
    ss = np.sqrt(1 - cl ** 2) * np.sqrt(1 - cv ** 2)
    good = (np.sqrt(1 - cl ** 2) >= 1e-6) & (np.sqrt(1 - cv ** 2) >= 1e-6)
    cphi = np.where(good, _dot(l - cl[..., None] * n, v - cv[..., None] * n)
                    / np.where(good, ss, 1.0), 0.0)
    s2 = roughness ** 2
    a, b = 1 - 0.5 * s2 / (s2 + 0.33), 0.45 * s2 / (s2 + 0.09)
    return ok * albedo / np.pi * cl * (
        a + b * np.clip(cphi, 0, 1) * np.sin(np.maximum(tl, tv))
        * np.tan(np.where(ok, np.minimum(tl, tv), 0.0)))


ARRAY_BRDF = {B.lambertian: _lambertian, B.phong: _phong,
              B.blinn_phong: _blinn_phong, B.abg: _abg,
              B.cook_torrance: _cook_torrance, B.oren_nayar: _oren_nayar}


def _ashikhmin_shirley(n, l, v, tangent=None, albedo=0.3, specular=0.05,
                       nu=100.0, nv=100.0):
    cl, cv = _dot(n, l), _dot(n, v)
    h, ok = _half(l, v)
    ok = ok & (cl > 0) & (cv > 0)
    ch, hl = np.clip(_dot(n, h), 0, 1), np.maximum(_dot(h, l), 1e-6)
    ex = np.full(len(n), float(nu))
    if abs(nu - nv) >= 1e-6:
        t = _tangent(n, tangent)
        s = ch < 1 - 1e-6
        ex = np.where(s, (nu * _dot(h, t) ** 2 + nv * _dot(h, np.cross(n, t)) ** 2)
                      / np.where(s, 1 - ch ** 2, 1.0), nu)
    F = specular + (1 - specular) * (1 - hl) ** 5
    spec = (np.sqrt((nu + 1) * (nv + 1)) / (8 * np.pi) * ch ** ex
            / (hl * np.where(ok, np.maximum(cl, cv), 1.0)) * F)
    dif = (28 * albedo / (23 * np.pi) * (1 - specular)
           * (1 - (1 - cl / 2) ** 5) * (1 - (1 - cv / 2) ** 5))
    return np.where(ok, (dif + spec) * cl, 0.0)


def _tangent(n, tangent=None):
    """Array form of satlight.brdf._orthonormal_tangent."""
    a = (np.where(np.abs(n[:, :1]) < 0.9, [[1., 0., 0.]], [[0., 1., 0.]])
         if tangent is None else np.broadcast_to(np.asarray(tangent, float), n.shape))
    t = a - _dot(a, n)[:, None] * n
    bad = np.linalg.norm(t, axis=1) < 1e-6
    if bad.any():
        t[bad] = [0., 0., 1.] - n[bad, 2:] * n[bad]
    return _unit(t)


SUN_COS = np.sqrt(1 - (695700.0 / 149597870.7) ** 2)     # 0.267 deg radius
SUN_OMEGA = 2 * np.pi * (1 - SUN_COS)


def mirror(normal, light_dir, view_dir, reflectance=0.9, albedo=0.0):
    """Ideal mirror over a Lambertian floor. This returns the FLOOR only.

    A mirror's BRDF is a delta function, which no function can return, so the
    renderer recognises `mirror` and adds the reflection with exact rays:
      * the Sun, as a uniform disc 0.267 deg in radius: the observer sees the
        glint only when the mirror direction falls on the disc;
      * the lit Earth, if earthshine is on;
      * other parts of the spacecraft, when n_bounce > 1;
      * sunlight a flat mirror throws on its neighbours, when n_bounce > 1.
    reflectance + albedo must not exceed 1.
    """
    return B.lambertian(normal, light_dir, view_dir, albedo=albedo)


BRDF_REGISTRY['mirror'] = mirror
ARRAY_BRDF[B.ashikhmin_shirley] = _ashikhmin_shirley
ARRAY_BRDF[mirror] = lambda n, l, v, reflectance=0.9, albedo=0.0: _lambertian(
    n, l, v, albedo)


def register_array_brdf(scalar, array):
    """Tell the renderer that `array` is the (N,3)-array form of `scalar`."""
    ARRAY_BRDF[scalar] = array


# -------------------------------------------------------------------- mesh
def _triangulate(p):
    """Triangles (index triples) of a planar polygon, by ear clipping."""
    m = len(p)
    if m == 3:
        return [(0, 1, 2)]
    nrm = np.cross(p, np.roll(p, -1, 0)).sum(0)                    # Newell
    idx, out = list(range(m)), []
    while len(idx) > 3:
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if np.cross(p[b] - p[a], p[c] - p[b]) @ nrm <= 0:
                continue                                           # reflex
            if any(all(np.cross(p[t] - p[s], p[q] - p[s]) @ nrm >= 0
                       for s, t in ((a, b), (b, c), (c, a)))
                   for q in idx if q not in (a, b, c)):
                continue                                           # not an ear
            out.append((a, b, c))
            idx.pop(k)
            break
        else:                                                      # degenerate
            return out + [(idx[0], idx[i], idx[i + 1])
                          for i in range(1, len(idx) - 1)]
    return out + [tuple(idx)]


def load_obj(path):
    """OBJ -> (verts, tris, tri_obj, tri_poly, names), split on `o` lines.

    Axes follow Blender's importer: file (x, y, z) -> world (x, -z, y).
    """
    v, tris, tri_obj, tri_poly, names = [], [], [], [], []
    cur, n_poly = None, 0
    with open(path) as fh:
        for line in fh:
            w = line.split()
            if not w:
                continue
            if w[0] == 'v':
                x, y, z = map(float, w[1:4])
                v.append((x, -z, y))
            elif w[0] == 'o':
                cur = line[1:].strip()
            elif w[0] == 'f':
                if cur is None:
                    cur = os.path.splitext(os.path.basename(path))[0]
                if cur not in names:
                    names.append(cur)
                i = [int(t.split('/')[0]) for t in w[1:]]
                i = [k - 1 if k > 0 else len(v) + k for k in i]
                for t in _triangulate(np.array([v[k] for k in i])):
                    tris.append([i[t[0]], i[t[1]], i[t[2]]])
                    tri_obj.append(names.index(cur))
                    tri_poly.append(n_poly)
                n_poly += 1
    return (np.array(v, float), np.array(tris, int), np.array(tri_obj),
            np.array(tri_poly), names)


def _unit(a):
    s = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(s > 0, s, 1.0)


def corner_normals(verts, tris, tri_obj, tri_poly, angle_deg):
    """(T,3,3) shading normals, smoothed across edges flatter than angle_deg.

    Angle-weighted face normals, averaged over the faces around a vertex that
    are joined by smooth edges (Blender's "shade smooth by angle").
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    T = len(tris)
    p = verts[tris]
    cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    pn = np.zeros((tri_poly.max() + 1, 3))
    np.add.at(pn, tri_poly, cr)                       # polygon normals
    fn = _unit(pn)[tri_poly]
    ang = np.empty((T, 3))
    for k in range(3):
        a = _unit(p[:, (k + 1) % 3] - p[:, k])
        b = _unit(p[:, (k + 2) % 3] - p[:, k])
        ang[:, k] = np.arccos(np.clip(_dot(a, b), -1, 1))
    # edges, as (object, low vertex, high vertex)
    lo_hi, ca, cb = [], [], []
    for k in range(3):
        a, b = tris[:, k], tris[:, (k + 1) % 3]
        swap = a > b
        i, j = np.arange(T) * 3 + k, np.arange(T) * 3 + (k + 1) % 3
        lo_hi.append(np.c_[tri_obj, np.minimum(a, b), np.maximum(a, b)])
        ca.append(np.where(swap, j, i)); cb.append(np.where(swap, i, j))
    key, ca, cb = np.concatenate(lo_hi), np.concatenate(ca), np.concatenate(cb)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inv.ravel(), kind='stable')
    start = np.r_[0, np.cumsum(cnt)[:-1]][cnt == 2]   # manifold edges only
    e0, e1 = order[start], order[start + 1]
    ok = _dot(fn[ca[e0] // 3], fn[ca[e1] // 3]) >= np.cos(np.radians(angle_deg))
    e0, e1 = e0[ok], e1[ok]
    r, c = np.r_[ca[e0], cb[e0]], np.r_[ca[e1], cb[e1]]
    _, lab = connected_components(
        coo_matrix((np.ones(len(r)), (r, c)), shape=(3 * T, 3 * T)), directed=False)
    acc = np.zeros((lab.max() + 1, 3))
    np.add.at(acc, lab, (fn[:, None] * ang[..., None]).reshape(-1, 3))
    return _unit(acc)[lab].reshape(T, 3, 3)


# ------------------------------------------------------------------ tracer
class EmbreeTracer:
    """Ray queries on a triangle soup. Safe to call from several threads."""

    def __init__(self, tri_xyz):
        from embreex.mesh_construction import TriangleMesh
        from embreex.rtcore_scene import EmbreeScene
        self._scene = EmbreeScene()
        self._mesh = TriangleMesh(self._scene, tri_xyz.astype(np.float32))
        self.closest(np.zeros((1, 3)), np.array([[0., 0., 1.]]))   # build now

    def closest(self, org, dirs):
        """(triangle or -1, u, v) per ray. `dirs` is (N,3) or (1,3)."""
        h = self._scene.run(org.astype(np.float32), dirs.astype(np.float32),
                            output=True)
        return h['primID'], h['u'], h['v']

    def blocked(self, org, dirs):
        return self._scene.run(org.astype(np.float32), dirs.astype(np.float32),
                               query='OCCLUDED') >= 0


# ----------------------------------------------------------- lobe sampling
class LobeSampler:
    """Draws bounce directions from the BRDF lobe, for any isotropic BRDF.

    Everything happens on the unit disc of beta, the direction projected into
    the surface plane, where the reflection integral has no cosine:

        L = int f_r L_in cos(theta) d(omega) = int f_r L_in d^2(beta)

    and cosine-weighted sampling is simply uniform, density 1/pi. The lobe is
    described by its radial profile in d = |beta - beta_0| about the mirror
    direction beta_0, measured by calling the BRDF on a grid of view angles. A
    direction is drawn from the lobe with probability p_lobe and from the cosine
    distribution otherwise, and is divided by the density of the MIXTURE

        q(beta) = (1 - p_lobe) / pi + p_lobe g(d).

    Light can also be concentrated at the far end of the path: a glossy panel
    throws a Sun glint onto its neighbours. So when the point can see the Sun's
    mirror image in a large flat face, a share P_SUN of the samples is aimed at
    that image, spread by the lobe of the reflecting face, and its density is
    added to q in the same way.

    The profiles therefore only affect noise. A poor one (anisotropic, or an
    off-specular peak) cannot bias the answer, because q > 0 everywhere.
    """
    N_VIEW, P_MAX, P_SUN, MAX_FACES, D_SHARP = 16, 0.9, 0.4, 16, 0.15

    def __init__(self, evaluate, how):
        n_mat = len(how)
        self.edges = np.r_[0.0, np.geomspace(1e-5, 2.0, 160)]
        e2 = self.edges ** 2
        area = np.pi * np.diff(e2)
        d = np.sqrt(0.5 * (e2[1:] + e2[:-1]))
        ph = 2 * np.pi * (np.arange(32) + 0.5) / 32
        n = np.tile([0., 0., 1.], (d.size * ph.size, 1))
        self.p = np.zeros((n_mat, self.N_VIEW))
        mass = np.zeros((n_mat, self.N_VIEW, d.size))
        for k in range(self.N_VIEW):
            cv = (k + 0.5) / self.N_VIEW
            sv = np.sqrt(1 - cv * cv)
            x = (-sv + np.outer(d, np.cos(ph))).ravel()
            y = np.outer(d, np.sin(ph)).ravel()
            r2 = x * x + y * y
            ok = r2 < 1 - 0.02 ** 2                    # leave out grazing light
            l = np.c_[x, y, np.sqrt(np.maximum(1 - r2, 0))][ok]
            w = np.repeat(area / ph.size, ph.size)
            for m in range(n_mat):
                f = np.zeros(x.size)
                f[ok] = evaluate(m, n[ok], l, np.array([sv, 0., cv])) / l[:, 2]
                order = np.argsort(f[ok])              # diffuse floor = median
                cum = np.cumsum(w[ok][order])
                floor = f[ok][order][np.searchsorted(cum, 0.5 * cum[-1])]
                lobe = (np.maximum(f - floor, 0) * ok).reshape(d.size, -1).mean(1) * area
                tot = lobe.sum()
                frac = tot / (tot + np.pi * floor) if tot > 0 else 0.0
                if frac > 0.02:
                    self.p[m, k] = min(frac, self.P_MAX)
                    mass[m, k] = lobe / tot
        self.dens = (mass / area).reshape(-1, d.size)            # g(d), per bin
        cdf = np.cumsum(mass, -1).reshape(-1, d.size)
        cdf /= np.where(cdf[:, -1:] > 0, cdf[:, -1:], 1.0)
        cdf[:, -1] = 1.0
        # Broad lobes are cheaper to sample with more cosine rays. Judged near
        # normal view: at grazing view the horizon cuts every lobe short.
        half = self.edges[1 + np.argmax(cdf >= 0.5, axis=1)]
        half = half.reshape(n_mat, -1)[:, -1:]
        self.sharp = (half < self.D_SHARP) & (self.p > 0)
        self.p_measured = self.p.copy()
        self.custom = {}
        for m, h in enumerate(how):
            if h == 'cosine':
                self.sharp[m] = False
            if h == 'cosine':
                self.p[m] = 0.0
            elif h == 'auto':
                self.p[m, ~self.sharp[m]] = 0.0
            elif h != 'lobe':
                self.p[m] = 0.0
                self.custom[m] = h
        # rows stacked as row + cdf, so one searchsorted serves every material
        self.cdf = (cdf + np.arange(len(cdf))[:, None]).ravel()

    def _radius(self, row, rng):
        """Lobe radius d for each table row, and the bin count."""
        nb = len(self.edges) - 1
        j = np.clip(np.searchsorted(self.cdf, row + rng.random(len(row)), 'right')
                    - row * nb, 0, nb - 1)
        lo, hi = self.edges[j] ** 2, self.edges[j + 1] ** 2
        return np.sqrt(lo + rng.random(len(row)) * (hi - lo))

    def _density(self, row, dist):
        j = np.searchsorted(self.edges, dist, 'right') - 1
        return self.dens[row, np.clip(j, 0, len(self.edges) - 2)]

    def sun_images(self, sun, tri_obj, p0, e1, e2, normals):
        """The flat, glossy, sunlit faces that can throw a glint, largest first."""
        c = normals @ sun
        k = np.clip((c * self.N_VIEW).astype(int), 0, self.N_VIEW - 1)
        area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        power = area * c * self.p_measured[tri_obj, k]
        sel = np.nonzero((c > 0) & self.sharp[tri_obj, k] & (area > 0))[0]
        img, _ = flat_faces(sun, sel, power, self.MAX_FACES, 0.02,
                            tri_obj, p0, e1, e2, normals)
        for g in img:
            g['row'] = g['obj'] * self.N_VIEW + min(int(g['cs'] * self.N_VIEW),
                                                    self.N_VIEW - 1)
        return img

    def sample(self, mat, n, loc, out, t, b, img, rng):
        """(directions, cos(theta), 1/q). cos <= 0 marks a direction to discard."""
        N = len(mat)
        u, ph = rng.random((2, N))
        ph *= 2 * np.pi
        cph, sph = np.cos(ph)[:, None], np.sin(ph)[:, None]
        r = np.sqrt(u)[:, None]
        cos = np.sqrt(1 - u)
        w = r * cph * t + r * sph * b + cos[:, None] * n
        q = np.full(N, 1 / np.pi)

        # rays on glossy surfaces: some go into the lobe instead
        k = np.clip((_dot(n, out) * self.N_VIEW).astype(int), 0, self.N_VIEW - 1)
        row = mat * self.N_VIEW + k
        p = self.p[mat, k]
        A = np.nonzero(p > 0)[0]
        if A.size:
            beta0 = _dot(n[A], out[A])[:, None] * n[A] - out[A]
            c = np.nonzero(rng.random(A.size) < p[A])[0]
            i = A[c]
            r = self._radius(row[i], rng)[:, None]
            beta = beta0[c] + r * (cph[i] * t[i] + sph[i] * b[i])
            cos[i] = np.sqrt(np.maximum(1 - _dot(beta, beta), 0.0))
            w[i] = beta + cos[i, None] * n[i]
        C = [(h, np.nonzero(mat == m)[0]) for m, h in self.custom.items()]
        for h, i in C:
            i = i[rng.random(i.size) < self.P_MAX]
            if i.size:
                w[i] = h.sample(n[i], out[i], rng)
                cos[i] = _dot(n[i], w[i])

        # points that can see the Sun mirrored in a face: aim some rays there
        on, cnt = [], np.zeros(N, int)
        for g in img:
            h = (loc - g['cen']) @ g['m']
            i = np.nonzero((h > 0) & (n @ g['aim'] > 0))[0]
            x = loc[i] - g['cen'] + (h[i] / g['cs'])[:, None] * g['aim']
            i = i[_dot(x, x) < (1.5 * g['rad']) ** 2]
            on.append(i)
            cnt[i] += 1
        ps = np.where(cnt > 0, self.P_SUN, 0.0)
        if cnt.any():
            pick = np.where(rng.random(N) < ps, (rng.random(N) * cnt).astype(int), -1)
            seen = np.zeros(N, int)
            for g, i in zip(img, on):
                j = i[pick[i] == seen[i]]
                seen[i] += 1
                if j.size:
                    r = self._radius(np.full(j.size, g['row']), rng)[:, None]
                    bq = g['beta0'] + r * (cph[j] * g['t'] + sph[j] * g['b'])
                    c2 = 1 - _dot(bq, bq)
                    w[j] = -(bq + np.sqrt(np.maximum(c2, 0))[:, None] * g['m'])
                    cos[j] = np.where(c2 > 0, _dot(n[j], w[j]), 0.0)

        # density of the whole mixture at the directions chosen
        if A.size:
            beta = w[A] - _dot(n[A], w[A])[:, None] * n[A]
            q[A] = (1 - p[A]) / np.pi + p[A] * self._density(
                row[A], np.linalg.norm(beta - beta0, axis=1))
        for h, i in C:
            i = i[cos[i] > 0]
            if i.size:
                q[i] = ((1 - self.P_MAX) / np.pi
                        + self.P_MAX * h.pdf(n[i], w[i], out[i]) / cos[i])
        if cnt.any():
            D = np.zeros(N)
            for g, i in zip(img, on):
                i = i[cos[i] > 0]
                cq = -(w[i] @ g['m'])
                bq = -w[i] - cq[:, None] * g['m']
                D[i] += np.maximum(cq, 0) * self._density(
                    g['row'], np.linalg.norm(bq - g['beta0'], axis=1))
            q = (1 - ps) * q + ps * D / np.maximum(
                cnt * np.where(cos > 0, cos, 1.0), 1e-300)
        return w, cos, 1 / q


def flat_faces(sun, sel, power, limit, least, tri_obj, p0, e1, e2, normals):
    """Group triangles `sel` into coplanar faces and find the Sun's image in each.

    Returns the `limit` most powerful faces, leaving out any with less than the
    fraction `least` of the power of the strongest, and the face number of every
    triangle (-1 if it is in none of them).
    """
    face = np.full(len(tri_obj), -1)
    if not sel.size:
        return [], face
    size = np.abs(p0).max() + 1e-300
    key = np.c_[tri_obj[sel], np.round(normals[sel], 4),
                np.round(_dot(normals[sel], p0[sel]) / size, 4)]
    inv = np.unique(key, axis=0, return_inverse=True)[1].ravel()
    out = []
    total = np.bincount(inv, power[sel])
    for i in np.argsort(-total)[:limit]:
        if total[i] < least * total.max():
            break
        q = sel[inv == i]
        face[q] = len(out)
        pts = np.concatenate([p0[q], p0[q] + e1[q], p0[q] + e2[q]])
        cen, m = 0.5 * (pts.min(0) + pts.max(0)), normals[q[0]]
        cs = float(m @ sun)
        t = _tangent(m[None])[0]
        out.append(dict(m=m, cen=cen, rad=np.linalg.norm(pts - cen, axis=1).max(),
                        obj=int(tri_obj[q[0]]), cs=cs, aim=sun - 2 * cs * m,
                        beta0=cs * m - sun, t=t, b=np.cross(m, t)))
    return out, face


class AshikhminShirleySampler:
    """Sampler for ashikhmin_shirley with nu != nv. Same nu, nv and tangent."""

    def __init__(self, nu, nv, tangent=None):
        self.nu, self.nv, self.tangent = float(nu), float(nv), tangent

    def sample(self, n, out, rng):
        t = _tangent(n, self.tangent)
        u, v = rng.random((2, len(n)))
        a = 2 * np.pi * u                              # azimuth of the half vector
        ph = np.arctan2(np.sqrt(self.nu + 1) * np.sin(a), np.sqrt(self.nv + 1) * np.cos(a))
        ex = self.nu * np.cos(ph) ** 2 + self.nv * np.sin(ph) ** 2
        c = (1 - v) ** (1 / (ex + 1))
        s = np.sqrt(1 - c * c)
        h = ((s * np.cos(ph))[:, None] * t + (s * np.sin(ph))[:, None] * np.cross(n, t)
             + c[:, None] * n)
        return 2 * _dot(h, out)[:, None] * h - out

    def pdf(self, n, w, out):
        h, ok = _half(w, out)
        t = _tangent(n, self.tangent)
        c = np.clip(_dot(n, h), 0, 1)
        s2 = np.maximum(1 - c * c, 1e-300)
        ex = (self.nu * _dot(h, t) ** 2 + self.nv * _dot(h, np.cross(n, t)) ** 2) / s2
        return ok * (np.sqrt((self.nu + 1) * (self.nv + 1)) / (2 * np.pi) * c ** ex
                     / (4 * np.maximum(_dot(h, out), 1e-9)))


def check_sampler(sampler, lobes, mat, name='', n_draw=100_000):
    """Raise unless sampler.sample and sampler.pdf describe the same thing.

    A sampler is any object with, for (N,3) arrays of unit vectors,
        sample(n, out, rng) -> (N,3) directions; below the surface = discarded
        pdf(n, w, out)      -> (N,) probability density per steradian at w
    where n is the normal and out points to where the light is going.

    A mismatch would bias the brightness with nothing to show for it. With s the
    true density of `sample`, p the claimed one and q that of the built-in
    sampler, s = p if and only if, for every test function g,
        mean of g q/(p+q) over the sampler's draws
            = mean of g p/(p+q) over the built-in draws.
    Both averages are of numbers between 0 and 1, so sharp lobes are no problem.
    g picks out rings and sectors about the mirror direction. Errors of about 1%
    in the density are caught.
    """
    rng = np.random.default_rng(0)
    n = np.tile([0., 0., 1.], (n_draw, 1))
    t, b = np.tile([1., 0., 0.], (n_draw, 1)), np.tile([0., 1., 0.], (n_draw, 1))
    for th, az in ((5, 40), (35, 200), (65, 100)):
        th, az = np.radians(th), np.radians(az)
        o = np.array([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)])
        out = np.tile(o, (n_draw, 1))
        m = np.full(n_draw, mat)
        both = []
        for own in (True, False):
            if own:
                w = np.asarray(sampler.sample(n, out, rng), float)
                if w.shape != n.shape or not np.allclose(np.linalg.norm(w, axis=1), 1, atol=1e-6):
                    raise ValueError(f'{name}: sample() must return (N,3) unit vectors')
            else:
                w = lobes.sample(m, n, np.zeros_like(n), out, t, b, [], rng)[0]
            up = w[:, 2] > 1e-6
            p, q = np.zeros(n_draw), np.zeros(n_draw)
            p[up] = sampler.pdf(n[up], w[up], out[up])
            if not np.all(np.isfinite(p)) or p.min() < 0:
                raise ValueError(f'{name}: pdf() returned a negative or non-finite value')
            k = min(int(o[2] * lobes.N_VIEW), lobes.N_VIEW - 1)
            pl = lobes.p[mat, k]
            d = w[:, :2] + o[:2]
            rad = np.linalg.norm(d, axis=1)
            q = w[:, 2] * ((1 - pl) / np.pi + pl * lobes._density(
                np.full(n_draw, mat * lobes.N_VIEW + k), rad))
            f = np.where(up, (q if own else p) / np.where(up, p + q, 1.0), 0.0)
            both.append((f, rad, np.arctan2(d[:, 1], d[:, 0])))
        mid = np.quantile(np.concatenate([both[0][1], both[1][1]]), [0, .2, .4, .6, .8, 1])
        tests = [lambda r, a: np.ones(len(r), bool)]
        tests += [lambda r, a, i=i: (r >= mid[i]) & (r <= mid[i + 1]) for i in range(5)]
        tests += [lambda r, a, i=i: np.floor((a + np.pi) / (np.pi / 4)).astype(int) % 8 == i
                  for i in range(8)]
        for g in tests:
            x, y = [f * g(r, a) for f, r, a in both]
            err = np.sqrt((x.var() + y.var()) / n_draw)
            if abs(x.mean() - y.mean()) > max(5 * err, 1e-4):
                raise ValueError(
                    f'{name}: sample() and pdf() disagree (view {np.degrees(th):.0f} deg '
                    f'from the normal: {x.mean():.4f} against {y.mean():.4f} +- {err:.4f}). '
                    f'Using this sampler would give wrong brightnesses.')


# ---------------------------------------------------------------- renderer
class EmbreeRenderer:
    def __init__(self, obj_path, geometry, *, resolution=(500, 500),
                 samples_per_pixel=1, solar_constant=1361.0, brdf='lambertian',
                 add_shadows=True, smooth_normals=False, smooth_angle_deg=30.0,
                 add_earthshine=False, earth_albedo=0.3, earthshine_n_rings=4,
                 earthshine_shadows=None, n_bounce=1, bounce_samples=8,
                 bounce_seed=0, bounce_sampling='brdf', ortho_margin=1.06, apply_observability=True,
                 n_threads=None, tracer=EmbreeTracer):
        self.resolution_x, self.resolution_y = resolution
        self.aspect_ratio = self.resolution_x / self.resolution_y
        k = int(round(samples_per_pixel ** 0.5))
        if k * k != samples_per_pixel:
            raise ValueError('samples_per_pixel must be a square number '
                             f'(1, 4, 16, 64, ...), got {samples_per_pixel}')
        self._k = k
        self.solar_constant = solar_constant
        self.add_shadows = add_shadows
        self.smooth_normals = smooth_normals
        self.add_earthshine = add_earthshine
        self.earth_albedo = earth_albedo
        self.earthshine_n_rings = earthshine_n_rings
        self.earthshine_shadows = (add_shadows if earthshine_shadows is None
                                   else earthshine_shadows)
        self.n_bounce, self.bounce_samples = int(n_bounce), int(bounce_samples)
        self.seed = int(bounce_seed)
        self.ortho_margin = ortho_margin
        self.apply_observability = apply_observability
        self.n_threads = n_threads or os.cpu_count() or 1
        self._tracer_cls = tracer

        verts, tris, self.tri_obj, tri_poly, self.names = load_obj(obj_path)
        used = np.unique(tris)
        verts = verts - 0.5 * (verts[used].min(0) + verts[used].max(0))
        self._rest = verts[tris]                       # (T,3,3), as imported
        self._rest_n = (corner_normals(verts, tris, self.tri_obj, tri_poly,
                                       smooth_angle_deg) if smooth_normals else None)
        self._boxes = []
        for i in range(len(self.names)):
            q = self._rest[self.tri_obj == i].reshape(-1, 3)
            lo, hi = q.min(0), q.max(0)
            self._boxes.append(np.array([[(lo, hi)[a][0], (lo, hi)[b][1], (lo, hi)[c][2]]
                                         for a in (0, 1) for b in (0, 1) for c in (0, 1)]))
        spec_map = brdf if isinstance(brdf, dict) else {'default': brdf}
        self._brdf = [self._lookup(spec_map, n) for n in self.names]
        if bounce_sampling not in ('brdf', 'cosine'):
            raise ValueError("bounce_sampling must be 'brdf' or 'cosine'")
        self._mirror = np.array([kw.get('reflectance', 0.9) if f is mirror else 0.0
                                 for f, kw, _ in self._brdf])
        for (f, kw, _), rho, n in zip(self._brdf, self._mirror, self.names):
            if f is mirror and not 0 <= rho <= 1 - kw.get('albedo', 0.0):
                raise ValueError(f'{n}: mirror reflectance + albedo must be in [0, 1]')
        self._lobes = None
        if self.n_bounce > 1 and bounce_sampling == 'brdf':
            how = [h for _, _, h in self._brdf]
            ev = (lambda m, n, l, v: self._eval(np.full(len(n), m), n, l, v))
            self._lobes = LobeSampler(ev, how)
            if self._lobes.custom:
                ref = LobeSampler(ev, ['lobe'] * len(how))      # trusted sampler
                done = set()
                for m, h in self._lobes.custom.items():
                    if id(h) not in done:
                        check_sampler(h, ref, m, self.names[m])
                    done.add(id(h))
        self._M = {n: np.eye(4) for n in self.names}
        self._A = np.eye(3)                            # body -> LVLH
        self._stale = True
        self.update(geometry)

    # ----------------------------------------------------------- materials
    @staticmethod
    def _lookup(spec_map, name):
        spec = next((s for k, s in spec_map.items()
                     if k != 'default' and k.lower() in name.lower()),
                    spec_map.get('default', 'lambertian'))
        f, kw, how = (tuple(spec) + ({}, 'auto')[len(spec) - 1:]
                      if isinstance(spec, tuple) else (spec, {}, 'auto'))
        if isinstance(how, str) and how not in ('auto', 'lobe', 'cosine'):
            raise ValueError(f"{name}: unknown bounce sampling {how!r}; use 'auto', "
                             f"'lobe', 'cosine' or a sampler object")
        return (BRDF_REGISTRY[f] if isinstance(f, str) else f), kw, how

    def _eval(self, obj, n, l, v):
        """BRDF value per row; l and v may be one direction or one per row."""
        l, v = np.broadcast_to(l, n.shape), np.broadcast_to(v, n.shape)
        out = np.zeros(len(n))
        for o in np.unique(obj):
            s = np.nonzero(obj == o)[0]
            f, kw, _ = self._brdf[o]
            g = ARRAY_BRDF.get(f)
            out[s] = (g(n[s], l[s], v[s], **kw) if g is not None else
                      [f(a, b, c, **kw) for a, b, c in zip(n[s], l[s], v[s])])
        return out

    def _table(self, src, l, tri):
        """Per-triangle BRDF values toward the observer for light number `src`.

        Flat shading only. Filled on demand, so a triangle no ray reaches is
        never evaluated. Two threads may fill the same entry with the same
        number, which is harmless.
        """
        tab, done = self._tab[src], self._done[src]
        need = np.zeros(len(tab), bool)
        need[tri] = True
        need = np.nonzero(need & ~done)[0]
        if need.size:
            tab[need] = self._eval(self.tri_obj[need], self._fn[need], l, self._view)
            done[need] = True
        return tab

    # ---------------------------------------------------------------- pose
    def set_transform(self, name, matrix):
        """Move one object (4x4) in the body frame, e.g. to turn a solar array.

        World pose = attitude @ matrix @ imported pose. Rebuilds the ray tree.
        """
        self._M[name] = np.asarray(matrix, float).reshape(4, 4)
        self._stale = True

    def set_attitude(self, euler_xyz=(0., 0., 0.)):
        """Whole-body attitude, radians, same convention as Renderer (XYZ).

        Free: the rays are turned into the body frame, not the body in space.
        """
        (cx, cy, cz), (sx, sy, sz) = np.cos(euler_xyz), np.sin(euler_xyz)
        self._A = (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
                   @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
                   @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))
        return self

    def _rebuild(self):
        M = np.array([self._M[n] for n in self.names])
        R, t = M[self.tri_obj, :3, :3], M[self.tri_obj, :3, 3]
        p = np.einsum('tij,tkj->tki', R, self._rest) + t[:, None]
        self._p0, self._e1, self._e2 = p[:, 0], p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        self._fn = _unit(np.cross(self._e1, self._e2))
        if self.smooth_normals:
            Rn = np.linalg.inv(M[:, :3, :3]).transpose(0, 2, 1)[self.tri_obj]
            self._cn = _unit(np.einsum('tij,tkj->tki', Rn, self._rest_n))
        self._corners = np.concatenate([
            b @ m[:3, :3].T + m[:3, 3] for b, m in zip(self._boxes, M)])
        self.tracer = self._tracer_cls(p)
        self._stale = False

    # ------------------------------------------------------------ geometry
    def update(self, geometry):
        self.sun_direction = _unit(np.asarray(geometry.incident_vector_lvlh, float))
        self.observer_direction = _unit(np.asarray(geometry.outgoing_vector_lvlh, float))
        if self.sun_direction.shape != (3,) or self.observer_direction.shape != (3,):
            raise ValueError('one epoch at a time')
        self.distance_to_observer = float(geometry.prop_distance) * 1e3       # m
        fn = getattr(geometry, 'observable_fraction', None)
        self.observable_fraction = (float(np.squeeze(fn()))
                                    if self.apply_observability and fn else 1.0)
        if self.add_earthshine:
            self._earthshine(geometry)

    def _earthshine(self, geometry):
        """Lit Earth patches as directional sources; see Renderer._earth_cap."""
        alt = getattr(geometry, 'altitude_km', None)
        if alt is None:
            alt = np.linalg.norm(geometry.positions['satellite']) - R_EARTH_MEAN_KM
        r, R = R_EARTH_MEAN_KM + float(alt), R_EARTH_MEAN_KM
        edges = np.linspace(1.0, np.sqrt(1 - (R / r) ** 2), self.earthshine_n_rings + 1)
        self._sat_radius = r
        dirs, om = [], []
        for c0, c1 in zip(edges[:-1], edges[1:]):
            c = 0.5 * (c0 + c1)
            s = np.sqrt(1 - c * c)
            m = min(max(1, int(round(2 * np.pi * s / (c0 - c1)))), 24)
            ph = 2 * np.pi * (np.arange(m) + 0.5) / m
            dirs.append(np.c_[s * np.cos(ph), s * np.sin(ph), np.full(m, -c)])
            om.append(np.full(m, 2 * np.pi * (c0 - c1) / m))
        d, om = np.concatenate(dirs), np.concatenate(om)
        b = r * d[:, 2]
        t = -b - np.sqrt(b * b - r * r + R * R)
        nrm = _unit(np.array([0, 0, r]) + t[:, None] * d)
        E = (self.earth_albedo * self.solar_constant / np.pi * om
             * np.clip(nrm @ self.sun_direction, 0, None))
        self.earthshine_dirs, self.earthshine_patch_irradiance = d[E > 0], E[E > 0]

    def _camera(self):
        c = self._corners @ self._A.T
        tgt = 0.5 * (c.min(0) + c.max(0))
        f = -self.observer_direction
        ref = np.eye(3)[np.argmin(np.abs(f))]
        right = _unit(np.cross(f, ref))
        up = np.cross(right, f)
        d = c - tgt
        x, y = d @ right, d @ up
        self.ortho_scale = 2 * self.ortho_margin * max(
            np.abs(x).max(), np.abs(y).max() * self.aspect_ratio)
        self.pixel_area = (self.ortho_scale / self.resolution_x
                           * self.ortho_scale / self.aspect_ratio / self.resolution_y)
        cam = tgt - f * max(2 * np.abs(d @ f).max(), 1.0)
        px = (x / self.ortho_scale + 0.5) * self.resolution_x
        py = (0.5 - y * self.aspect_ratio / self.ortho_scale) * self.resolution_y
        box = (max(int(px.min()) - 2, 0), min(int(px.max()) + 2, self.resolution_x),
               max(int(py.min()) - 2, 0), min(int(py.max()) + 2, self.resolution_y))
        return cam, right, up, f, box

    # ------------------------------------------------------------- shading
    def _hit(self, tri, u, v):
        """World position and shading normal of hits, in float64."""
        u, v = u.astype(float), v.astype(float)
        loc = self._p0[tri] + u[:, None] * self._e1[tri] + v[:, None] * self._e2[tri]
        n = self._fn[tri]
        if self.smooth_normals:
            c = self._cn[tri]
            s = _unit((1 - u - v)[:, None] * c[:, 0] + u[:, None] * c[:, 1]
                      + v[:, None] * c[:, 2])
            n = np.where((_dot(s, n) < 0)[:, None], -s, s)
        return loc, n

    def _direct(self, tri, loc, n, out, by_mirror=True):
        """Radiance leaving each point, from Sun and earthshine, shadows included.

        out: (N,3) directions, or None for the observer. For the observer, flat
        faces are shaded from the per-triangle table and `loc`, `n` are only
        worked out for rays that need a shadow test.
        by_mirror: False when the point was found by a random ray, in which case
        the Sun's glint off the faces handled by _mirrored_sun is left out here.
        """
        flat = out is None and not self.smooth_normals
        eps = self.ortho_scale * 1e-5
        L = np.zeros(len(tri))
        org = None
        for i, (d, E, shadows) in enumerate(self._sources):
            if flat:
                val = self._table(i, d, tri)[tri]
                s = np.nonzero(val > 0)[0]
            else:
                s = np.nonzero(n @ d > 0)[0]
            if shadows and s.size:
                if org is None:
                    if callable(loc):
                        loc, n = loc()
                    org = (loc + n * eps).astype(np.float32)
                s = s[~self.tracer.blocked(org[s], d[None])]
            if s.size:
                L[s] += E * (val[s] if flat else self._eval(
                    self.tri_obj[tri[s]], n[s], d,
                    self._view if out is None else out[s]))

        rho = self._mirror[self.tri_obj[tri]]
        s = np.nonzero(rho > 0)[0]
        if s.size:                                     # what the mirrors show
            if callable(loc):
                loc, n = loc()
            o = np.broadcast_to(self._view if out is None else out, n.shape)[s]
            r = 2 * _dot(n[s], o)[:, None] * n[s] - o
            glow = np.where(r @ self._sources[0][0] > SUN_COS,
                            self.solar_constant / SUN_OMEGA, 0.0)
            if not by_mirror:
                glow[self._mirror_face[tri[s]] >= 0] = 0.0
            if self.add_earthshine:
                glow += self._earth_radiance(r)
            k = np.nonzero(glow > 0)[0]
            if k.size and self.add_shadows:
                k = k[~self.tracer.blocked(loc[s[k]] + n[s[k]] * eps, r[k])]
            L[s[k]] += rho[s[k]] * glow[k]
        return L

    def _earth_radiance(self, r):
        """Radiance of the lit Lambertian Earth seen along body-frame rays."""
        d, h = r @ self._A.T, self._sat_radius          # LVLH, Earth along -Z
        b = h * d[:, 2]
        disc = b * b - h * h + R_EARTH_MEAN_KM ** 2
        s = np.nonzero((disc > 0) & (b < 0))[0]
        out = np.zeros(len(r))
        x = [0, 0, h] + (-b[s] - np.sqrt(disc[s]))[:, None] * d[s]
        out[s] = (self.earth_albedo * self.solar_constant / np.pi
                  * np.clip(_unit(x) @ self.sun_direction, 0, None))
        return out

    def _mirrored_sun(self, tri, org, n, out):
        """Sunlight thrown on each point by flat mirrors: one exact ray each."""
        L = np.zeros(len(tri))
        sun = self._sources[0][0]
        for g, f in enumerate(self._mirrors):
            s = np.nonzero(((org - f['cen']) @ f['m'] > 0) & (n @ f['aim'] > 0))[0]
            if not s.size:
                continue
            t2, u, v = self.tracer.closest(org[s], f['aim'][None])
            k = np.nonzero((t2 >= 0) & (self._mirror_face[t2] == g))[0]
            s = s[k]
            if s.size and self.add_shadows:
                p = self._hit(t2[k], u[k], v[k])[0] + f['m'] * (self.ortho_scale * 1e-5)
                s = s[~self.tracer.blocked(p, sun[None])]
            if s.size:
                L[s] += (self.solar_constant * self._mirror[f['obj']]
                         * self._eval(self.tri_obj[tri[s]], n[s], f['aim'], out[s]))
        return L

    def _radiance_from(self, t2, u, v, w, depth, rng, by_mirror):
        """Radiance arriving along -w from the surfaces hit by rays w."""
        loc2, n2 = self._hit(t2, u, v)
        back = -w
        n2 = np.where((_dot(n2, back) <= 0)[:, None], -n2, n2)
        Li = self._direct(t2, loc2, n2, back, by_mirror)
        if depth + 1 < self.n_bounce:
            Li += self._indirect(t2, loc2, n2, back, depth + 1, rng)
        return Li

    def _indirect(self, tri, loc, n, out, depth, rng):
        """Radiance toward `out` via at least one other surface (Monte Carlo)."""
        N = self.bounce_samples
        out = np.broadcast_to(out, n.shape)
        a = np.where(np.abs(n[:, :1]) < 0.9, [[1., 0., 0.]], [[0., 1., 0.]])
        t = _unit(np.cross(n, a))
        b = np.cross(n, t)
        org = loc + n * (self.ortho_scale * 1e-5)
        exact = self._mirrored_sun(tri, org, n, out) if self._mirrors else 0.0
        rho = self._mirror[self.tri_obj[tri]]
        s = np.nonzero(rho > 0)[0]
        if s.size:                                     # follow the mirror ray
            w = 2 * _dot(n[s], out[s])[:, None] * n[s] - out[s]
            t2, u, v = self.tracer.closest(org[s], w)
            k = np.nonzero(t2 >= 0)[0]
            if k.size:
                add = np.zeros(len(tri))
                add[s[k]] = rho[s[k]] * self._radiance_from(
                    t2[k], u[k], v[k], w[k], depth, rng, True)
                exact = exact + add
        L = np.zeros(len(tri))
        for _ in range(N):
            if self._lobes is not None:
                w, cos, wt = self._lobes.sample(
                    self.tri_obj[tri], n, loc, out, t, b, self._images, rng)
            else:
                u1, ph = rng.random((2, len(tri)))
                ph *= 2 * np.pi
                r, cos = np.sqrt(u1), np.sqrt(1 - u1)
                w = ((r * np.cos(ph))[:, None] * t + (r * np.sin(ph))[:, None] * b
                     + cos[:, None] * n)
                wt = np.full(len(tri), np.pi)
            t2, u, v = self.tracer.closest(org, w)
            s = np.nonzero((t2 >= 0) & (cos > 1e-6))[0]
            if not s.size:
                continue
            Li = self._radiance_from(t2[s], u[s], v[s], w[s], depth, rng, False)
            q = np.nonzero(Li > 0)[0]
            s = s[q]
            if s.size:
                f = self._eval(self.tri_obj[tri[s]], n[s], w[s],
                               out[s])
                L[s] += f / cos[s] * wt[s] * Li[q]
        return L / N + exact

    def render(self):
        """Irradiance at the observer per pixel, W/m^2."""
        nx, ny, k = self.resolution_x, self.resolution_y, self._k
        self.image = np.zeros((ny, nx))
        self.hit_count = self.ray_count = 0
        if self.observable_fraction == 0.0:
            return self.image
        if self._stale:
            self._rebuild()
        cam, right, up, f, (x0, x1, y0, y1) = self._camera()
        cam, right, up, f = (q @ self._A for q in (cam, right, up, f))  # -> body
        self._view = view = -f
        self._sources = [(self.sun_direction @ self._A, self.solar_constant,
                          self.add_shadows)]
        if self.add_earthshine:
            self._sources += [(d @ self._A, e, self.earthshine_shadows) for d, e in
                              zip(self.earthshine_dirs, self.earthshine_patch_irradiance)]
        facing = self._fn @ view > 0
        sun = self._sources[0][0]
        geo = (self.tri_obj, self._p0, self._e1, self._e2, self._fn)
        self._images = (self._lobes.sun_images(sun, *geo)
                        if self._lobes is not None else [])
        cs = self._fn @ sun
        ok = (cs > 0) & (self._mirror[self.tri_obj] > 0)
        if self.smooth_normals:                        # curved: no single image
            ok &= (np.abs(self._cn - self._fn[:, None]) < 1e-6).all((1, 2))
        self._mirrors, self._mirror_face = flat_faces(
            sun, np.nonzero(ok)[0], cs * np.linalg.norm(
                np.cross(self._e1, self._e2), axis=1), 64, 0.0, *geo)
        if not self.smooth_normals:
            self._tab = np.zeros((len(self._sources), len(self._fn)))
            self._done = np.zeros(self._tab.shape, bool)
        ix, iy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        ix, iy = ix.ravel(), iy.ravel()
        k2 = k * k
        per = max(1, 32768 // k2)                      # pixels per chunk
        chunks = [slice(i, i + per) for i in range(0, ix.size, per)]
        gy, gx = [g.ravel() for g in np.mgrid[0:k, 0:k]]
        sa = self.ortho_scale / nx
        sb = self.ortho_scale / self.aspect_ratio / ny
        corner = cam - 0.5 * nx * sa * right + 0.5 * ny * sb * up

        def work(job):
            i, sl = job
            rng = np.random.default_rng([self.seed, i])  # independent of threads
            px, py = ix[sl], iy[sl]
            if k > 1:
                j = rng.random((2, px.size, k2), dtype=np.float32)
                sx = (px[:, None] + (gx + j[0]) / k).ravel()
                sy = (py[:, None] + (gy + j[1]) / k).ravel()
            else:
                sx, sy = px, py
            org = np.empty((sx.size, 3), np.float32)
            for c in range(3):
                org[:, c] = corner[c] + sx * (sa * right[c]) - sy * (sb * up[c])
            tri, u, v = self.tracer.closest(org, f[None])
            h = np.nonzero(tri >= 0)[0]
            nhit = h.size
            if self.smooth_normals:
                loc, n = self._hit(tri[h], u[h], v[h])
                s = n @ view > 0                         # back faces are black
                h, loc, n = h[s], loc[s], n[s]
                tri = tri[h]
            else:
                h = h[facing[tri[h]]]
                tri = tri[h]
                n, loc = None, lambda: self._hit(tri, u[h], v[h])
            L = np.zeros(h.size)
            if h.size:
                if self.n_bounce > 1 and callable(loc):
                    loc, n = loc()
                L = self._direct(tri, loc, n, None)
                if self.n_bounce > 1:
                    L += self._indirect(tri, loc, n, view, 1, rng)
            return px, py, np.bincount(h // k2, L, px.size), nhit, sx.size

        with ThreadPoolExecutor(self.n_threads) as pool:
            for px, py, L, nhit, nray in pool.map(work, enumerate(chunks)):
                self.image[py, px] = L
                self.hit_count += nhit
                self.ray_count += nray
        self.image *= (self.pixel_area / self.distance_to_observer ** 2 / k ** 2
                       * self.observable_fraction)
        edge = max(self.image[0].max(), self.image[-1].max(),
                   self.image[:, 0].max(), self.image[:, -1].max())
        if edge > 1e-6:
            print('  WARNING: illuminated pixels at the frame edge')
        return self.image
