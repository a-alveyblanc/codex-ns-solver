from __future__ import annotations

from pathlib import Path

import numpy as np

from ns_solver.grudge_navier_stokes import solve_taylor_green_fields


TAU = 2.0 * np.pi


def _hex_color(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _mix(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(c0[i] + (c1[i] - c0[i]) * t)) for i in range(3))


def _colormap(value: float, vmin: float, vmax: float) -> str:
    if vmax <= vmin:
        t = 0.5
    else:
        t = max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))

    stops = [
        (0.00, (17, 25, 44)),
        (0.18, (35, 78, 153)),
        (0.38, (27, 147, 190)),
        (0.55, (91, 202, 177)),
        (0.74, (246, 214, 111)),
        (1.00, (213, 75, 56)),
    ]

    for (ta, ca), (tb, cb) in zip(stops[:-1], stops[1:]):
        if t <= tb:
            local = 0.0 if tb == ta else (t - ta) / (tb - ta)
            return _hex_color(_mix(ca, cb, local))

    return _hex_color(stops[-1][1])


def _periodic_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = a - b
    return (delta + np.pi) % TAU - np.pi


class PeriodicIDWField:
    def __init__(self, x: np.ndarray, y: np.ndarray, pressure: np.ndarray,
                 u: np.ndarray, v: np.ndarray) -> None:
        self.x = x
        self.y = y
        self.pressure = pressure
        self.u = u
        self.v = v

    def sample(self, px: np.ndarray, py: np.ndarray):
        px = np.atleast_1d(px)
        py = np.atleast_1d(py)
        out_p = np.empty_like(px, dtype=float)
        out_u = np.empty_like(px, dtype=float)
        out_v = np.empty_like(px, dtype=float)

        for i, (xq, yq) in enumerate(zip(px, py)):
            dx = _periodic_delta(self.x, xq)
            dy = _periodic_delta(self.y, yq)
            dist2 = dx * dx + dy * dy
            nearest = np.argmin(dist2)
            if dist2[nearest] < 1.0e-14:
                out_p[i] = self.pressure[nearest]
                out_u[i] = self.u[nearest]
                out_v[i] = self.v[nearest]
                continue

            weights = 1.0 / (dist2 + 1.0e-6)
            weights /= np.sum(weights)
            out_p[i] = np.sum(weights * self.pressure)
            out_u[i] = np.sum(weights * self.u)
            out_v[i] = np.sum(weights * self.v)

        return out_p, out_u, out_v


def _domain_to_svg(x: np.ndarray, y: np.ndarray, width: int, height: int, pad: int):
    sx = (width - 2 * pad) / TAU
    sy = (height - 2 * pad) / TAU
    return pad + x * sx, height - pad - y * sy


def _build_streamline(seed_x: float, seed_y: float, field: PeriodicIDWField):
    points = []
    x = seed_x
    y = seed_y
    dt = 0.07

    for _ in range(90):
        _, u0, v0 = field.sample(np.array([x]), np.array([y]))
        speed0 = float(np.hypot(u0[0], v0[0]))
        if speed0 < 1.0e-5:
            break

        xm = (x + 0.5 * dt * u0[0]) % TAU
        ym = (y + 0.5 * dt * v0[0]) % TAU
        _, um, vm = field.sample(np.array([xm]), np.array([ym]))

        x = (x + dt * um[0]) % TAU
        y = (y + dt * vm[0]) % TAU
        points.append((x, y))

    return points


def build_svg() -> str:
    fields = solve_taylor_green_fields(
        nel_1d=12,
        order=2,
        viscosity=0.01,
        dt=0.0015,
        final_time=0.08,
    )

    field = PeriodicIDWField(
        fields.node_x, fields.node_y, fields.pressure, fields.velocity_u, fields.velocity_v
    )

    width = 1280
    height = 860
    pad = 92
    grid_n = 110
    gx = np.linspace(0.0, TAU, grid_n, endpoint=False) + TAU / (2 * grid_n)
    gy = np.linspace(0.0, TAU, grid_n, endpoint=False) + TAU / (2 * grid_n)
    cell_w = (width - 2 * pad) / grid_n
    cell_h = (height - 2 * pad) / grid_n

    samples_x, samples_y = np.meshgrid(gx, gy, indexing="xy")
    sample_p, _, _ = field.sample(samples_x.ravel(), samples_y.ravel())
    pmin = float(np.min(sample_p))
    pmax = float(np.max(sample_p))
    smax = float(np.max(np.hypot(fields.velocity_u, fields.velocity_v)))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<defs>",
        '<linearGradient id="page" x1="0%" y1="0%" x2="100%" y2="100%">',
        '<stop offset="0%" stop-color="#08121d"/>',
        '<stop offset="60%" stop-color="#12273c"/>',
        '<stop offset="100%" stop-color="#1e3649"/>',
        "</linearGradient>",
        '<filter id="softGlow"><feGaussianBlur stdDeviation="8" result="blur"/><feBlend in="SourceGraphic" in2="blur" mode="screen"/></filter>',
        "</defs>",
        f'<rect width="{width}" height="{height}" fill="url(#page)"/>',
        '<circle cx="170" cy="700" r="260" fill="#f0c76f" opacity="0.08"/>',
        '<circle cx="1060" cy="130" r="230" fill="#85ded5" opacity="0.10"/>',
        '<rect x="34" y="34" width="1212" height="792" rx="28" fill="#081018" opacity="0.32" stroke="#edf2e7" stroke-opacity="0.14"/>',
        '<text x="76" y="96" font-family="Georgia, serif" font-size="40" fill="#f7f1de">Taylor-Green Pressure Field</text>',
        '<text x="76" y="128" font-family="Verdana, sans-serif" font-size="18" fill="#b7cad5">Dense DG solve: 12x12 elements, order 2. Background is projection pressure, overlaid with streamlines and velocity vectors.</text>',
        f'<rect x="{pad}" y="{pad}" width="{width - 2 * pad}" height="{height - 2 * pad}" fill="#0a1220" stroke="#f0eadb" stroke-opacity="0.20" stroke-width="1.4"/>',
    ]

    for j, yq in enumerate(gy):
        for i, xq in enumerate(gx):
            idx = j * grid_n + i
            color = _colormap(float(sample_p[idx]), pmin, pmax)
            rx = pad + i * cell_w
            ry = pad + (grid_n - 1 - j) * cell_h
            parts.append(
                f'<rect x="{rx:.2f}" y="{ry:.2f}" width="{cell_w + 0.4:.2f}" height="{cell_h + 0.4:.2f}" fill="{color}" opacity="0.96"/>'
            )

    seed_rows = np.linspace(0.45, TAU - 0.45, 16)
    for seed_y in seed_rows:
        for seed_x in (0.35, TAU / 2 + 0.35):
            streamline = _build_streamline(seed_x, seed_y, field)
            if len(streamline) < 2:
                continue
            svg_points = []
            for xq, yq in streamline:
                sx, sy = _domain_to_svg(np.array([xq]), np.array([yq]), width, height, pad)
                svg_points.append(f"{sx[0]:.2f},{sy[0]:.2f}")
            parts.append(
                f'<polyline points="{" ".join(svg_points)}" fill="none" stroke="#fff6d8" stroke-opacity="0.32" stroke-width="1.45" filter="url(#softGlow)"/>'
            )

    arrow_grid = np.linspace(0.42, TAU - 0.42, 14)
    ax, ay = np.meshgrid(arrow_grid, arrow_grid, indexing="xy")
    _, au, av = field.sample(ax.ravel(), ay.ravel())
    arrow_scale = 26.0 / max(smax, 1.0e-12)
    for xq, yq, uq, vq in zip(ax.ravel(), ay.ravel(), au, av):
        x0, y0 = _domain_to_svg(np.array([xq]), np.array([yq]), width, height, pad)
        x1 = x0[0] + uq * arrow_scale
        y1 = y0[0] - vq * arrow_scale
        parts.append(
            f'<line x1="{x0[0]:.2f}" y1="{y0[0]:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" stroke="#071019" stroke-opacity="0.55" stroke-width="1.15" stroke-linecap="round"/>'
        )

    legend_x = width - 170
    legend_y = 174
    parts.append(f'<text x="{legend_x}" y="{legend_y - 22}" font-family="Verdana, sans-serif" font-size="15" fill="#f3eedf">pressure</text>')
    for i in range(180):
        t = i / 179
        color = _colormap(pmax - (pmax - pmin) * t, pmin, pmax)
        parts.append(
            f'<rect x="{legend_x}" y="{legend_y + i * 2}" width="20" height="2" fill="{color}"/>'
        )
    parts.append(f'<text x="{legend_x + 30}" y="{legend_y + 10}" font-family="Verdana, sans-serif" font-size="12" fill="#d5dde4">{pmax:.2f}</text>')
    parts.append(f'<text x="{legend_x + 30}" y="{legend_y + 362}" font-family="Verdana, sans-serif" font-size="12" fill="#d5dde4">{pmin:.2f}</text>')

    info_y = height - 72
    parts.append(
        f'<text x="76" y="{info_y}" font-family="Verdana, sans-serif" font-size="16" fill="#f4efdf">steps={fields.result.steps}   velocity L2 error={fields.result.velocity_l2_error:.3f}   divergence L2={fields.result.divergence_l2:.2e}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "docs" / "assets"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "taylor-green-pressure-field.svg").write_text(build_svg(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
