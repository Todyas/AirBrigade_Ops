"""Shared true-3D pinhole perspective projection, OSM tile stitching, and 3D drawing primitives."""

from __future__ import annotations

import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image, ImageEnhance

EARTH_R = 6378137.0


def lonlat_to_merc(lon: float, lat: float) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) to EPSG:3857 meters."""
    x = math.radians(lon) * EARTH_R
    lat_c = max(-85.0511, min(85.0511, lat))
    y = math.log(math.tan(math.pi / 4.0 + math.radians(lat_c) / 2.0)) * EARTH_R
    return x, y


def merc_to_lonlat(x: float, y: float) -> tuple[float, float]:
    """Convert EPSG:3857 meters (x, y) to WGS84 (lon, lat)."""
    lon = math.degrees(x / EARTH_R)
    lat = math.degrees(2.0 * math.atan(math.exp(y / EARTH_R)) - math.pi / 2.0)
    return lon, lat


def deg2num(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat_deg)
    n = 2.0**zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def num2deg(xtile: int, ytile: int, zoom: int) -> tuple[float, float]:
    n = 2.0**zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n)))
    return math.degrees(lat_rad), lon_deg


def _fetch_single_osm_tile(args: tuple[int, int, int, Path]) -> tuple[int, int, Image.Image | None]:
    z, x, y, cache_dir = args
    cache_path = cache_dir / f"osm_z{z}_{x}_{y}.png"
    if cache_path.exists():
        try:
            return x, y, Image.open(cache_path).convert("RGB")
        except Exception:
            cache_path.unlink(missing_ok=True)

    urls = [
        f"https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "AviahackYakutiaDemoRenderer/1.0 (hackathon visualization)"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = resp.read()
            img = Image.open(BytesIO(data)).convert("RGB")
            cache_dir.mkdir(parents=True, exist_ok=True)
            img.save(cache_path)
            return x, y, img
        except Exception:
            continue
    return x, y, None


def fetch_osm_stitched(
    lon_w: float,
    lon_e: float,
    lat_s: float,
    lat_n: float,
    zoom: int,
    cache_dir: Path,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Fetch, cache, stitch, and gently tone OSM tiles covering the requested lon/lat bbox."""
    tx0, ty0 = deg2num(lat_n, lon_w, zoom)
    tx1, ty1 = deg2num(lat_s, lon_e, zoom)

    tasks = [(zoom, tx, ty, cache_dir) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_fetch_single_osm_tile, tasks))

    nx = tx1 - tx0 + 1
    ny = ty1 - ty0 + 1
    canvas = Image.new("RGB", (nx * 256, ny * 256), (236, 242, 238))
    ok = 0
    for tx, ty, tile in results:
        if tile is not None:
            canvas.paste(tile, ((tx - tx0) * 256, (ty - ty0) * 256))
            ok += 1
    if ok == 0:
        raise RuntimeError("Failed to fetch any OSM/Topo basemap tiles.")

    # Airy contrast & light lift so 3D arcs and markers stand out cleanly
    canvas = ImageEnhance.Contrast(canvas).enhance(1.06)
    arr = np.asarray(canvas, dtype=np.float32)
    arr = arr * 0.91 + 255.0 * 0.09
    toned = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    lat_nw, lon_nw = num2deg(tx0, ty0, zoom)
    lat_se, lon_se = num2deg(tx1 + 1, ty1 + 1, zoom)
    ex_min, ey_max = lonlat_to_merc(lon_nw, lat_nw)
    ex_max, ey_min = lonlat_to_merc(lon_se, lat_se)
    return toned, (ex_min, ex_max, ey_min, ey_max)


def make_heat_cmap() -> LinearSegmentedColormap:
    """Create smooth transparent->yellow->orange->crimson heatmap colormap."""
    cdict = {
        "red": [(0.0, 1.0, 1.0), (0.28, 0.996, 0.996), (0.60, 0.984, 0.984), (1.0, 0.882, 0.882)],
        "green": [(0.0, 0.94, 0.94), (0.28, 0.941, 0.941), (0.60, 0.573, 0.573), (1.0, 0.114, 0.114)],
        "blue": [(0.0, 0.54, 0.54), (0.28, 0.541, 0.541), (0.60, 0.235, 0.235), (1.0, 0.282, 0.282)],
        "alpha": [(0.0, 0.0, 0.0), (0.14, 0.30, 0.30), (0.45, 0.72, 0.72), (0.80, 0.92, 0.92), (1.0, 1.0, 1.0)],
    }
    return LinearSegmentedColormap("yakutia_heat_3d", cdict)


class Camera3D:
    """True pinhole 3D perspective camera anchored on EPSG:3857 ground coordinates."""

    def __init__(
        self,
        lon_c: float,
        lat_c: float,
        cam_dist: float,
        pitch_deg: float,
        bearing_deg: float,
        fov_y_deg: float,
        w_px: int,
        h_px: int,
    ) -> None:
        self.cx, self.cy = lonlat_to_merc(lon_c, lat_c)
        self.cam_dist = float(cam_dist)
        self.w_px = int(w_px)
        self.h_px = int(h_px)

        p = math.radians(pitch_deg)
        b = math.radians(bearing_deg)
        self.cam_pos = np.array(
            [
                -self.cam_dist * math.sin(p) * math.sin(b),
                -self.cam_dist * math.sin(p) * math.cos(b),
                self.cam_dist * math.cos(p),
            ],
            dtype=np.float64,
        )
        self.fwd = -self.cam_pos / np.linalg.norm(self.cam_pos)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.right = np.cross(self.fwd, world_up)
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.fwd)
        self.focal = (0.5 * self.h_px) / math.tan(math.radians(fov_y_deg) * 0.5)

    def project_merc_arrays(
        self, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray | float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized projection of EPSG:3857 arrays (xs, ys, zs) -> screen pixels (u, v)."""
        dx = xs - self.cx - self.cam_pos[0]
        dy = ys - self.cy - self.cam_pos[1]
        dz = np.broadcast_to(np.asarray(zs, dtype=np.float64), dx.shape) - self.cam_pos[2]
        xc = dx * self.right[0] + dy * self.right[1] + dz * self.right[2]
        yc = dx * self.up[0] + dy * self.up[1] + dz * self.up[2]
        zc = np.maximum(1.0, dx * self.fwd[0] + dy * self.fwd[1] + dz * self.fwd[2])
        u = 0.5 * self.w_px + self.focal * (xc / zc)
        v = 0.5 * self.h_px - self.focal * (yc / zc)
        return u, v

    def project_merc(self, x: float, y: float, z: float = 0.0) -> tuple[float, float]:
        d = np.array([x - self.cx, y - self.cy, z], dtype=np.float64) - self.cam_pos
        xc = float(np.dot(d, self.right))
        yc = float(np.dot(d, self.up))
        zc = max(1.0, float(np.dot(d, self.fwd)))
        u = 0.5 * self.w_px + self.focal * (xc / zc)
        v = 0.5 * self.h_px - self.focal * (yc / zc)
        return u, v

    def project(self, lon: float, lat: float, z: float = 0.0) -> tuple[float, float]:
        x, y = lonlat_to_merc(lon, lat)
        return self.project_merc(x, y, z)

    def unproject_ground(self, u: float, v: float) -> tuple[float, float]:
        """Intersect screen ray (u, v) with ground plane Z=0 -> (lon, lat)."""
        ray = ((u - 0.5 * self.w_px) / self.focal) * self.right + (
            (0.5 * self.h_px - v) / self.focal
        ) * self.up + self.fwd
        t = -self.cam_pos[2] / min(-1e-6, float(ray[2]))
        hit = self.cam_pos + t * ray
        return merc_to_lonlat(self.cx + float(hit[0]), self.cy + float(hit[1]))

    def ground_bbox(self, pad_deg: float = 0.20) -> tuple[float, float, float, float]:
        """Return (lon_w, lon_e, lat_s, lat_n) covering all 4 corners of the visible 3D trapezoid."""
        corners = [
            self.unproject_ground(0.0, 0.0),
            self.unproject_ground(float(self.w_px), 0.0),
            self.unproject_ground(float(self.w_px), float(self.h_px)),
            self.unproject_ground(0.0, float(self.h_px)),
        ]
        lons = [c[0] for c in corners]
        lats = [c[1] for c in corners]
        return min(lons) - pad_deg, max(lons) + pad_deg, min(lats) - pad_deg, max(lats) + pad_deg

    def perspective_coeffs(
        self,
        src_w: int,
        src_h: int,
        tile_extent: tuple[float, float, float, float],
    ) -> tuple[float, ...]:
        """Solve exact 8-parameter PIL PERSPECTIVE homography mapping dst (u,v) -> src (sx,sy)."""
        ex_min, ex_max, ey_min, ey_max = tile_extent
        span = self.cam_dist * 0.16
        pts_world = [
            (-span, -span),
            (span, -span),
            (span, span),
            (-span, span),
        ]
        A = []
        B = []
        for wx, wy in pts_world:
            u, v = self.project_merc(self.cx + wx, self.cy + wy, 0.0)
            sx = ((self.cx + wx) - ex_min) / (ex_max - ex_min) * src_w
            sy = (ey_max - (self.cy + wy)) / (ey_max - ey_min) * src_h
            A.append([u, v, 1.0, 0.0, 0.0, 0.0, -sx * u, -sx * v])
            B.append(sx)
            A.append([0.0, 0.0, 0.0, u, v, 1.0, -sy * u, -sy * v])
            B.append(sy)
        sol = np.linalg.solve(np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))
        return tuple(float(c) for c in sol)

    def warp_ground_image(
        self,
        src_img: Image.Image,
        tile_extent: tuple[float, float, float, float],
    ) -> Image.Image:
        """Warp flat Mercator PIL image onto the tilted 3D ground plane."""
        coeffs = self.perspective_coeffs(src_img.width, src_img.height, tile_extent)
        return src_img.transform(
            (self.w_px, self.h_px),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
        )

    def apply_horizon_haze(
        self,
        rgb: np.ndarray,
        frac: float = 0.11,
        max_alpha: float = 0.22,
        tint: tuple[float, float, float] = (238.0, 245.0, 251.0),
    ) -> np.ndarray:
        """Apply soft atmospheric sky-mist along the upper horizon edge for 3D depth."""
        out = rgb.astype(np.float32).copy()
        h = out.shape[0]
        n_rows = max(1, int(round(h * frac)))
        grad = np.linspace(1.0, 0.0, n_rows, dtype=np.float32) ** 1.6
        alpha = (grad * max_alpha)[:, None, None]
        tint_arr = np.asarray(tint, dtype=np.float32)[None, None, :]
        out[:n_rows] = out[:n_rows] * (1.0 - alpha) + tint_arr * alpha
        return np.clip(out, 0, 255).astype(np.uint8)

    def build_warped_heatmap_rgba(
        self,
        inst: Any,
        tile_extent: tuple[float, float, float, float],
        sigma_broad: float = 48_000.0,
        sigma_core: float = 20_000.0,
        grid_w: int = 440,
        grid_h: int = 440,
    ) -> np.ndarray:
        """Compute 2D Mercator KDE heatmap and warp it through exact 3D perspective homography."""
        ex_min, ex_max, ey_min, ey_max = tile_extent
        xs = np.linspace(ex_min, ex_max, grid_w)
        ys = np.linspace(ey_max, ey_min, grid_h)  # origin='upper'
        gx, gy = np.meshgrid(xs, ys)

        pts_x, pts_y, weights = [], [], []
        for o in inst.orders:
            n = inst.nodes[o.node_id]
            mx, my = lonlat_to_merc(n.lon, n.lat)
            pts_x.append(mx)
            pts_y.append(my)
            weights.append(float(o.delivery_kg + o.backhaul_kg))

        px = np.asarray(pts_x)[:, None, None]
        py = np.asarray(pts_y)[:, None, None]
        pw = np.asarray(weights)[:, None, None]
        d2 = (gx[None, :, :] - px) ** 2 + (gy[None, :, :] - py) ** 2
        kde_broad = np.sum(pw * np.exp(-0.5 * d2 / (sigma_broad**2)), axis=0)
        kde_core = np.sum(pw * np.exp(-0.5 * d2 / (sigma_core**2)), axis=0)
        kde = 0.42 * (kde_broad / max(1e-9, kde_broad.max())) + 0.58 * (
            kde_core / max(1e-9, kde_core.max())
        )
        kde /= max(1e-9, kde.max())
        kde = np.power(np.clip(kde, 0.0, 1.0), 0.72)
        kde = np.where(kde < 0.045, 0.0, (kde - 0.045) / 0.955)

        cmap = make_heat_cmap()
        rgba_u8 = np.clip(cmap(kde) * 255.0, 0, 255).astype(np.uint8)
        heat_pil = Image.fromarray(rgba_u8, mode="RGBA")
        warped_pil = self.warp_ground_image(heat_pil, tile_extent)
        return np.asarray(warped_pil, dtype=np.float32)

    def ground_ellipse_uv(
        self, lon: float, lat: float, radius_m: float, n_pts: int = 32, z: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project a horizontal ground circle of radius_m into a 3D perspective ellipse."""
        mx, my = lonlat_to_merc(lon, lat)
        ang = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
        xs = mx + radius_m * np.cos(ang)
        ys = my + radius_m * np.sin(ang)
        return self.project_merc_arrays(xs, ys, z)

    def arc_3d_leg(
        self,
        lon1: float,
        lat1: float,
        lon2: float,
        lat2: float,
        peak_z_m: float | None = None,
        bend: float = 0.0,
        steps: int = 36,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project a 3D parabolic flight leg and its ground shadow into screen (u, v)."""
        x1, y1 = lonlat_to_merc(lon1, lat1)
        x2, y2 = lonlat_to_merc(lon2, lat2)
        dx, dy = x2 - x1, y2 - y1
        dist_m = math.hypot(dx, dy)
        norm = dist_m or 1.0
        mx = 0.5 * (x1 + x2) + (-dy / norm) * norm * bend
        my = 0.5 * (y1 + y2) + (dx / norm) * norm * bend

        t = np.linspace(0.0, 1.0, steps)
        inv = 1.0 - t
        xs = (inv**2) * x1 + 2.0 * inv * t * mx + (t**2) * x2
        ys = (inv**2) * y1 + 2.0 * inv * t * my + (t**2) * y2

        if peak_z_m is None:
            peak_z_m = max(14_000.0, min(64_000.0, 0.25 * dist_m))
        zs = 4.0 * t * inv * peak_z_m

        arc_u, arc_v = self.project_merc_arrays(xs, ys, zs)
        shad_u, shad_v = self.project_merc_arrays(xs, ys, 0.0)
        return arc_u, arc_v, shad_u, shad_v

    def draw_disc_3d(
        self,
        ax: plt.Axes,
        lon: float,
        lat: float,
        radius_m: float,
        mfc: str,
        mec: str = "#FFFFFF",
        mew: float = 1.8,
        alpha: float = 1.0,
        z: float = 0.0,
        zorder: int = 5,
    ) -> None:
        u, v = self.ground_ellipse_uv(lon, lat, radius_m, n_pts=28, z=z)
        poly = Polygon(
            np.column_stack([u, v]),
            closed=True,
            facecolor=mfc,
            edgecolor=mec,
            linewidth=mew,
            alpha=alpha,
            zorder=zorder,
        )
        ax.add_patch(poly)

    def draw_ring_3d(
        self,
        ax: plt.Axes,
        lon: float,
        lat: float,
        radius_m: float,
        color: str,
        lw: float = 2.2,
        alpha: float = 0.85,
        zorder: int = 7,
    ) -> None:
        u, v = self.ground_ellipse_uv(lon, lat, radius_m, n_pts=36, z=0.0)
        ax.plot(
            np.append(u, u[0]),
            np.append(v, v[0]),
            color=color,
            linewidth=lw,
            alpha=alpha,
            zorder=zorder,
        )

    def draw_pillar_3d(
        self,
        ax: plt.Axes,
        lon: float,
        lat: float,
        height_m: float,
        radius_m: float,
        side_left: str,
        side_right: str,
        top_col: str,
        alpha: float = 0.90,
        zorder: int = 5,
    ) -> None:
        """Draw a Deck.gl-style shaded 3D hexagonal/vertical demand column rising above ground."""
        if height_m < 400.0 or alpha < 0.02:
            return
        # Soft ground shadow
        self.draw_disc_3d(
            ax, lon, lat, radius_m * 1.35, mfc="#0F172A", mec="none", mew=0.0, alpha=0.20 * alpha, zorder=zorder - 1
        )
        # 6-sided vertical prism silhouette projected in 3D
        mx, my = lonlat_to_merc(lon, lat)
        angles = np.linspace(0.0, 2.0 * math.pi, 7)[:-1]
        bx = mx + radius_m * np.cos(angles)
        by = my + radius_m * np.sin(angles)
        bu, bv = self.project_merc_arrays(bx, by, 0.0)
        tu, tv = self.project_merc_arrays(bx, by, height_m)

        # Pick left-most, front-most (largest v), and right-most bottom vertices for 2 clean shaded faces
        i_left = int(np.argmin(bu))
        i_right = int(np.argmax(bu))
        i_front = int(np.argmax(bv))

        # Left face: i_left -> i_front
        if i_left != i_front:
            f_left = np.array(
                [[bu[i_left], bv[i_left]], [bu[i_front], bv[i_front]], [tu[i_front], tv[i_front]], [tu[i_left], tv[i_left]]]
            )
            ax.add_patch(Polygon(f_left, closed=True, facecolor=side_left, edgecolor="none", alpha=alpha, zorder=zorder))
        # Right face: i_front -> i_right
        if i_right != i_front:
            f_right = np.array(
                [[bu[i_front], bv[i_front]], [bu[i_right], bv[i_right]], [tu[i_right], tv[i_right]], [tu[i_front], tv[i_front]]]
            )
            ax.add_patch(Polygon(f_right, closed=True, facecolor=side_right, edgecolor="none", alpha=alpha, zorder=zorder))

        # Bright top hexagonal cap
        cap = Polygon(
            np.column_stack([tu, tv]),
            closed=True,
            facecolor=top_col,
            edgecolor="#FFFFFF",
            linewidth=0.75,
            alpha=min(1.0, alpha * 1.05),
            zorder=zorder + 1,
        )
        ax.add_patch(cap)

    def draw_drone_3d(
        self,
        ax: plt.Axes,
        u: float,
        v: float,
        shad_u: float,
        shad_v: float,
        heading_uv: float,
        color: str,
        scale_px: float = 14.5,
        zorder: int = 16,
    ) -> None:
        """Draw an airborne 3D drone chevron at (u, v) with tracking shadow on ground at (shad_u, shad_v)."""
        # Ground drop shadow directly below drone + subtle vertical drop tether
        ax.plot([shad_u, u], [shad_v, v], color="#0F172A", linewidth=0.9, linestyle=":", alpha=0.25, zorder=zorder - 3)
        ax.plot(shad_u, shad_v, marker="o", markersize=9.5, mfc="#0F172A", mec="none", alpha=0.28, zorder=zorder - 2)

        # Airborne halo + crisp rotated chevron in screen pixel space (y-down!)
        ax.plot(u, v, marker="o", markersize=21.0, mfc=color, mec="none", alpha=0.26, zorder=zorder - 1)
        ax.plot(u, v, marker="o", markersize=11.0, mfc="#FFFFFF", mec="none", alpha=0.48, zorder=zorder - 1)

        local_pts = np.array(
            [
                [1.20, 0.0],
                [-0.82, 0.86],
                [-0.38, 0.0],
                [-0.82, -0.86],
            ],
            dtype=np.float64,
        ) * scale_px
        c, s = math.cos(heading_uv), math.sin(heading_uv)
        rot = np.array([[c, -s], [s, c]])
        pts = local_pts @ rot.T
        pts[:, 0] += u
        pts[:, 1] += v
        poly = Polygon(
            pts,
            closed=True,
            facecolor=color,
            edgecolor="#FFFFFF",
            linewidth=2.2,
            zorder=zorder,
        )
        ax.add_patch(poly)
