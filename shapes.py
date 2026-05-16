"""
shapes.py
---------
Predefined coordinate sets for shape-based simulation scenarios.

Each shape function returns an (N, 2) int32 array of (x, y) cell coordinates
that can be used as agent starting positions or goals. Defaults assume the
1000x1000 grid used elsewhere in this project (center 500, 500).

Stochastic shapes (gaussianBlob, randomBox) draw from numpy's global RNG, so
seeding with np.random.seed(...) before calling them gives reproducible output.
"""

import numpy as np


# --------------------------------------------------------------------------- #
#  Internal helpers
# --------------------------------------------------------------------------- #
def _circle(N, center, radius):
    theta = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    cx, cy = center
    xs = cx + radius * np.cos(theta)
    ys = cy + radius * np.sin(theta)
    return np.stack([xs, ys], axis=1).round().astype(np.int32)


def _polygon_perimeter(vertices, N):
    """Distribute N points evenly (by arc length) along a closed polygon."""
    verts = np.asarray(vertices, dtype=np.float64)
    closed = np.vstack([verts, verts[:1]])
    edges = np.diff(closed, axis=0)
    edge_lens = np.sqrt((edges ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(edge_lens)])
    perim = cum[-1]
    s = np.linspace(0.0, perim, N, endpoint=False)
    pts = np.zeros((N, 2))
    for i, si in enumerate(s):
        j = min(int(np.searchsorted(cum, si, side="right") - 1), len(edges) - 1)
        t = (si - cum[j]) / edge_lens[j]
        pts[i] = closed[j] + t * edges[j]
    return pts.round().astype(np.int32)


def _dedupe_trim(pts, N):
    """Drop duplicate cells (preserving order); take the first N."""
    seen = set()
    out = []
    for p in pts:
        key = (int(p[0]), int(p[1]))
        if key in seen:
            continue
        seen.add(key)
        out.append([key[0], key[1]])
        if len(out) == N:
            break
    return np.array(out, dtype=np.int32)


# --------------------------------------------------------------------------- #
#  Circle family
# --------------------------------------------------------------------------- #
def innerCircle(N=50, center=(500, 500), radius=100):
    """N evenly-spaced points on a small (inner) circle."""
    return _circle(N, center, radius)


def outerCircle(N=50, center=(500, 500), radius=450):
    """N evenly-spaced points on a large (outer) circle."""
    return _circle(N, center, radius)


def arc(N=50, center=(500, 500), radius=300, start_angle=0.0, sweep=np.pi):
    """N points on an arc; default is a top semicircle (sweep = pi)."""
    theta = np.linspace(start_angle, start_angle + sweep, N)
    cx, cy = center
    xs = cx + radius * np.cos(theta)
    ys = cy + radius * np.sin(theta)
    return np.stack([xs, ys], axis=1).round().astype(np.int32)


def concentricRings(N=50, center=(500, 500), inner_radius=150, outer_radius=350):
    """Split N across two concentric circles (half on each)."""
    n1 = N // 2
    n2 = N - n1
    return np.vstack([_circle(n1, center, inner_radius),
                      _circle(n2, center, outer_radius)])


# --------------------------------------------------------------------------- #
#  Polygon perimeters
# --------------------------------------------------------------------------- #
def square(N=50, center=(500, 500), side=600):
    """N points on the perimeter of an axis-aligned square."""
    cx, cy = center
    h = side / 2.0
    verts = np.array([[cx - h, cy - h], [cx + h, cy - h],
                      [cx + h, cy + h], [cx - h, cy + h]])
    return _polygon_perimeter(verts, N)


def triangle(N=50, center=(500, 500), radius=350):
    """N points on an equilateral triangle inscribed in `radius`, point-up."""
    cx, cy = center
    base = np.pi / 2.0
    angles = base + np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    verts = np.stack([cx + radius * np.cos(angles),
                      cy + radius * np.sin(angles)], axis=1)
    return _polygon_perimeter(verts, N)


# --------------------------------------------------------------------------- #
#  Lines
# --------------------------------------------------------------------------- #
# def horizontalLine(N=50, center=(500, 10), length=800):
#     """N evenly-spaced points along a horizontal line."""
#     cx, cy = center
#     xs = np.linspace(cx - length / 2.0, cx + length / 2.0, N)
#     ys = np.full(N, cy)
#     return np.stack([xs, ys], axis=1).round().astype(np.int32)


# def verticalLine(N=50, center=(10, 500), length=800):
#     """N evenly-spaced points along a vertical line."""
#     cx, cy = center
#     xs = np.full(N, cx)
#     ys = np.linspace(cy - length / 2.0, cy + length / 2.0, N)
#     return np.stack([xs, ys], axis=1).round().astype(np.int32)


def diagonalLine(N=50, center=(500, 500), length=800):
    """N evenly-spaced points on a 45-degree diagonal (bottom-left to top-right)."""
    cx, cy = center
    half = length / (2.0 * np.sqrt(2.0))
    xs = np.linspace(cx - half, cx + half, N)
    ys = np.linspace(cy - half, cy + half, N)
    return np.stack([xs, ys], axis=1).round().astype(np.int32)


def twoLines(N=50, center=(500, 500), length=800, separation=300):
    """Two parallel horizontal lines, half of N on each. Good for swap tests."""
    cx, cy = center
    n1 = N // 2
    n2 = N - n1
    xs1 = np.linspace(cx - length / 2.0, cx + length / 2.0, n1)
    ys1 = np.full(n1, cy - separation / 2.0)
    xs2 = np.linspace(cx - length / 2.0, cx + length / 2.0, n2)
    ys2 = np.full(n2, cy + separation / 2.0)
    pts = np.vstack([np.stack([xs1, ys1], axis=1),
                     np.stack([xs2, ys2], axis=1)])
    return pts.round().astype(np.int32)


def cross(N=50, center=(500, 500), length=800):
    """Plus / cross — four arms emanating from (but excluding) the center cell."""
    cx, cy = center
    half = length / 2.0
    base = N // 4
    rem = N - 4 * base
    # Arm point counts: right, top, left, bottom
    counts = [base + (1 if i < rem else 0) for i in range(4)]
    arms = [
        np.stack([np.linspace(cx + 1, cx + half, counts[0]),
                  np.full(counts[0], cy)], axis=1),
        np.stack([np.full(counts[1], cx),
                  np.linspace(cy + 1, cy + half, counts[1])], axis=1),
        np.stack([np.linspace(cx - 1, cx - half, counts[2]),
                  np.full(counts[2], cy)], axis=1),
        np.stack([np.full(counts[3], cx),
                  np.linspace(cy - 1, cy - half, counts[3])], axis=1),
    ]
    return np.vstack(arms).round().astype(np.int32)


# --------------------------------------------------------------------------- #
#  Filled / distributed
# --------------------------------------------------------------------------- #
def grid(N=50, center=(500, 500), spacing=80):
    """N points on a regular ceil(sqrt(N)) x ceil(sqrt(N)) lattice (truncated)."""
    side = int(np.ceil(np.sqrt(N)))
    cx, cy = center
    xs = np.arange(side) * spacing
    xs = xs - xs.mean() + cx
    ys = np.arange(side) * spacing
    ys = ys - ys.mean() + cy
    XX, YY = np.meshgrid(xs, ys)
    pts = np.stack([XX.ravel(), YY.ravel()], axis=1)[:N]
    return pts.round().astype(np.int32)


def gaussianBlob(N=50, center=(500, 500), sigma=80, rng=None):
    """N unique cells sampled from an isotropic 2D Gaussian centered at `center`.

    `rng` is an np.random.RandomState (or the np.random module). None means use
    numpy's global RNG; pass a seeded RandomState for reproducible validation.
    """
    rng = rng if rng is not None else np.random
    cx, cy = center
    # Oversample to absorb rare integer collisions before _dedupe_trim takes N.
    candidates = rng.normal(loc=[cx, cy], scale=sigma, size=(3 * N, 2))
    return _dedupe_trim(candidates.round().astype(np.int32), N)


def randomBox(N=50, center=(500, 500), width=600, height=600, rng=None):
    """N unique cells uniform-random inside an axis-aligned box.

    `rng` is an np.random.RandomState (or the np.random module). None means use
    numpy's global RNG; pass a seeded RandomState for reproducible validation.
    """
    rng = rng if rng is not None else np.random
    cx, cy = center
    candidates = np.stack([
        rng.uniform(cx - width / 2.0, cx + width / 2.0, 3 * N),
        rng.uniform(cy - height / 2.0, cy + height / 2.0, 3 * N),
    ], axis=1)
    return _dedupe_trim(candidates.round().astype(np.int32), N)


# --------------------------------------------------------------------------- #
#  Compound
# --------------------------------------------------------------------------- #
def spiral(N=50, center=(500, 500), inner_radius=50, outer_radius=400, turns=2.5):
    """Archimedean spiral from `inner_radius` to `outer_radius` over `turns`."""
    cx, cy = center
    t = np.linspace(0.0, 1.0, N)
    radii = inner_radius + (outer_radius - inner_radius) * t
    theta = 2.0 * np.pi * turns * t
    xs = cx + radii * np.cos(theta)
    ys = cy + radii * np.sin(theta)
    return np.stack([xs, ys], axis=1).round().astype(np.int32)


# --------------------------------------------------------------------------- #
#  Stars (point-up)
# --------------------------------------------------------------------------- #
def _star_vertices(points, center, outer_radius, inner_radius, rotation=np.pi / 2.0):
    """2*points alternating outer/inner vertices of a star polygon."""
    cx, cy = center
    n = 2 * points
    angles = rotation + np.arange(n) * (np.pi / points)
    radii = np.where(np.arange(n) % 2 == 0, outer_radius, inner_radius)
    xs = cx + radii * np.cos(angles)
    ys = cy + radii * np.sin(angles)
    return np.stack([xs, ys], axis=1)


def star5(N=50, center=(500, 500), outer_radius=400, inner_radius=160):
    """5-pointed star perimeter."""
    return _polygon_perimeter(
        _star_vertices(5, center, outer_radius, inner_radius), N
    )


def star6(N=50, center=(500, 500), outer_radius=400, inner_radius=230):
    """6-pointed star perimeter (Star of David proportions)."""
    return _polygon_perimeter(
        _star_vertices(6, center, outer_radius, inner_radius), N
    )


def star8(N=50, center=(500, 500), outer_radius=400, inner_radius=270):
    """8-pointed star perimeter."""
    return _polygon_perimeter(
        _star_vertices(8, center, outer_radius, inner_radius), N
    )
