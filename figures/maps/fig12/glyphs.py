"""Software-GL (Mesa llvmpipe, EGL surfaceless) FURY/VTK helpers for fODF glyphs, sticks and streamlines.

Import this module before fury: it forces the Mesa EGL vendor so the NVIDIA GPU is never touched.
Glyphs are meshes built here (sphere vertices scaled by the non-negative SF), so every surface is a real SH evaluation.
SH convention: MRtrix3 tournier07 (dipy basis_type="tournier07", legacy=False), scanner frame.
"""
from __future__ import annotations

import os

os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.pop("DISPLAY", None)

import numpy as np  # noqa: E402
import vtk  # noqa: E402
from dipy.data import get_sphere  # noqa: E402
from dipy.reconst.shm import sh_to_sf  # noqa: E402
from fury import actor, utils, window  # noqa: E402
from vtk.util.numpy_support import vtk_to_numpy  # noqa: E402

_SPH = None


def sphere(sub: int = 1):
    global _SPH
    if _SPH is None or _SPH[0] != sub:
        s = get_sphere(name="repulsion724")
        s = s.subdivide(n=sub) if sub else s
        _SPH = (sub, s)
    return _SPH[1]


def sf(sh: np.ndarray, sph) -> np.ndarray:
    return sh_to_sf(np.atleast_2d(sh), sph, sh_order_max=8, basis_type="tournier07", legacy=False)


NEUTRAL = (0.80, 0.79, 0.76)
FALSE_RGB = (0.84, 0.37, 0.0)    # Okabe-Ito vermilion


def glyph_mesh(sh, centres, scale, sph=None, color=None, clip=True, fixels=None, false=None, tint_deg=30.0, rmax=None, keep_dirs=None, keep_deg=32.0):
    """Union mesh of fODF glyphs. color "dec" -> |direction| RGB; None -> NEUTRAL; else one RGB in [0,1].
    fixels (V, F, 3) / false (V, F) bool: surface points whose closest fixel (sign-invariant) is a false fixel and lies
    within tint_deg are drawn in FALSE_RGB, so the spurious lobe itself is marked."""
    sph = sph or sphere()
    V = sph.vertices
    F = sph.faces.astype(np.int64)                                     # dipy stores uint16: offsets would overflow
    amp = sf(sh, sph)
    if clip:
        amp = np.maximum(amp, 0)
    verts, faces, cols = [], [], []
    dec = np.abs(V)
    dec = dec / dec.max(1, keepdims=True)
    for n, (c, a) in enumerate(zip(np.atleast_2d(centres), amp)):
        r = scale * a
        if keep_dirs is not None:                                         # show only the lobe(s) around keep_dirs[n]
            kd = np.atleast_2d(keep_dirs[n])
            r = r * (np.abs(V @ kd.T).max(1) > np.cos(np.deg2rad(keep_deg)))
        if rmax is not None and r.max() > rmax:
            r = r * (rmax / r.max())
        verts.append(c + r[:, None] * V)
        faces.append(F + n * len(V))
        if isinstance(color, str):
            col = dec.copy()
        else:
            col = np.tile(np.asarray(NEUTRAL if color is None else color, float), (len(V), 1))
        if fixels is not None and false is not None and false[n].any():
            d = fixels[n]
            ok = np.linalg.norm(d, axis=1) > 0
            dn = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            cs = np.abs(V @ dn.T)
            cs[:, ~ok] = -1
            near = cs.argmax(1)
            hit = false[n][near] & (cs.max(1) > np.cos(np.deg2rad(tint_deg)))
            col[hit] = FALSE_RGB
        cols.append(col)
    verts, faces, cols = np.concatenate(verts), np.concatenate(faces), np.concatenate(cols)
    act = utils.get_actor_from_primitive(verts, faces, (cols * 255).astype(np.uint8), backface_culling=False)
    act.GetProperty().SetInterpolationToPhong()
    act.GetProperty().SetSpecular(0.35)
    act.GetProperty().SetSpecularPower(25)
    act.GetProperty().SetAmbient(0.25)
    act.GetProperty().SetDiffuse(0.8)
    return act


def quads(centres, e1, e2, colors, opacity=1.0):
    """Flat-shaded quads (voxel faces) centred at centres spanned by half-edge vectors e1, e2."""
    verts, faces, cols = [], [], []
    for n, (c, col) in enumerate(zip(centres, colors)):
        p = [c - e1 - e2, c + e1 - e2, c + e1 + e2, c - e1 + e2]
        verts += p
        faces += [[4 * n, 4 * n + 1, 4 * n + 2], [4 * n, 4 * n + 2, 4 * n + 3]]
        cols += [col] * 4
    act = utils.get_actor_from_primitive(np.array(verts), np.array(faces), (np.array(cols) * 255).astype(np.uint8),
                                         backface_culling=False)
    act.GetProperty().SetOpacity(opacity)
    act.GetProperty().LightingOff()
    return act


def sticks(starts, ends, color, radius, dashes=1, gap=0.35):
    """Capped cylinders from starts to ends; dashes > 1 splits each into equal dashes separated by gap (fraction)."""
    starts, ends = np.atleast_2d(starts), np.atleast_2d(ends)
    cen, dirs, hs = [], [], []
    for a, b in zip(starts, ends):
        d = b - a
        L = np.linalg.norm(d)
        u = d / L
        seg = L / (dashes + gap * (dashes - 1))
        step = seg * (1 + gap)
        for q in range(dashes):
            c0 = a + u * (q * step + seg / 2)
            cen.append(c0); dirs.append(u); hs.append(seg)
    act = actor.cylinder(np.array(cen), np.array(dirs), np.tile(np.asarray(color, float), (len(cen), 1)),
                         radius=radius, heights=np.array(hs), capped=True, resolution=16)
    act.GetProperty().SetAmbient(0.3)
    return act


def surface(mask, affine, color=(0.55, 0.55, 0.58), opacity=0.12, sigma=1.2):
    """Smooth translucent iso-surface of a binary mask (Gaussian-blurred, marching cubes at 0.5), world coordinates."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    v, f, nrm, _ = marching_cubes(gaussian_filter(mask.astype(np.float32), sigma), 0.5)
    v = v @ affine[:3, :3].T + affine[:3, 3]
    act = utils.get_actor_from_primitive(v, f.astype(np.int64), np.tile((np.array(color) * 255).astype(np.uint8), (len(v), 1)),
                                         backface_culling=False)
    act.GetProperty().SetOpacity(opacity)
    act.GetProperty().SetSpecular(0.2)
    return act


def scene(bg=(1, 1, 1)):
    s = window.Scene()
    s.background(bg)
    return s


def set_camera(s, focal, view_dir, up, parallel_scale, dist=200.0, ortho=True):
    cam = s.GetActiveCamera()
    cam.SetFocalPoint(*focal)
    cam.SetPosition(*(np.asarray(focal) - dist * np.asarray(view_dir) / np.linalg.norm(view_dir)))
    cam.SetViewUp(*up)
    cam.SetParallelProjection(1 if ortho else 0)
    cam.SetParallelScale(parallel_scale)
    s.ResetCameraClippingRange()


def snap(s, path, size, world_pts=None, transparent=False, aa=8):
    """Render offscreen; returns display (x, y_from_top) pixel coordinates of world_pts."""
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetMultiSamples(aa)
    rw.AddRenderer(s)
    rw.SetSize(*size)
    if transparent:
        rw.SetAlphaBitPlanes(1)
        s.SetBackgroundAlpha(0.0)
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGBA() if transparent else w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()
    w2i.Update()
    img = w2i.GetOutput()
    nx, ny, _ = img.GetDimensions()
    arr = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(ny, nx, -1)[::-1]
    from PIL import Image
    Image.fromarray(arr.astype(np.uint8)).save(path)
    pts = None
    if world_pts is not None:
        pts = []
        for p in np.atleast_2d(world_pts):
            s.SetWorldPoint(*p, 1.0)
            s.WorldToDisplay()
            x, y, _ = s.GetDisplayPoint()
            pts.append((x, size[1] - y))
        pts = np.array(pts)
    rw.Finalize()
    return pts
