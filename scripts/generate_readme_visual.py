from __future__ import annotations

from pathlib import Path

import numpy as np

from ns_solver.grudge_navier_stokes import solve_taylor_green_fields


def _hex_color(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _colormap(value: float, vmin: float, vmax: float) -> str:
    if vmax <= vmin:
        t = 0.5
    else:
        t = max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))

    anchors = [
        (0.00, (14, 24, 38)),
        (0.30, (24, 94, 151)),
        (0.55, (68, 181, 191)),
        (0.78, (245, 199, 93)),
        (1.00, (215, 82, 62)),
    ]

    for (ta, ca), (tb, cb) in zip(anchors[:-1], anchors[1:]):
        if t <= tb:
            local = 0.0 if tb == ta else (t - ta) / (tb - ta)
            return _hex_color(tuple(int(round(_lerp(ca[i], cb[i], local))) for i in range(3)))

    return _hex_color(anchors[-1][1])


def _map_xy(x: np.ndarray, y: np.ndarray, width: int, height: int, pad: int):
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    sx = (width - 2 * pad) / (xmax - xmin)
    sy = (height - 2 * pad) / (ymax - ymin)
    px = pad + (x - xmin) * sx
    py = height - pad - (y - ymin) * sy
    return px, py


def build_svg() -> str:
    fields = solve_taylor_green_fields(final_time=0.05, dt=0.0025, nel_1d=4, order=1)

    width = 980
    height = 720
    pad = 88
    x = fields.node_x
    y = fields.node_y
    u = fields.velocity_u
    v = fields.velocity_v
    pressure = fields.pressure

    px, py = _map_xy(x, y, width, height, pad)
    speed = np.sqrt(u * u + v * v)
    pmin = float(np.min(pressure))
    pmax = float(np.max(pressure))
    smin = float(np.min(speed))
    smax = float(np.max(speed))

    arrow_indices = np.linspace(0, len(x) - 1, min(90, len(x)), dtype=int)
    arrow_scale = 38.0 / max(smax, 1.0e-12)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<defs>",
        '<linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">',
        '<stop offset="0%" stop-color="#f7efe1"/>',
        '<stop offset="100%" stop-color="#d9edf2"/>',
        "</linearGradient>",
        "</defs>",
        f'<rect width="{width}" height="{height}" fill="url(#bg)"/>',
        '<rect x="38" y="38" width="904" height="644" rx="28" fill="#fffaf1" opacity="0.72"/>',
        '<text x="72" y="96" font-family="Georgia, serif" font-size="34" fill="#17212b">Taylor-Green solve at t = 0.05</text>',
        '<text x="72" y="126" font-family="Verdana, sans-serif" font-size="18" fill="#415566">Node color: projection pressure. Arrow direction and length: velocity.</text>',
        f'<rect x="{pad}" y="{pad}" width="{width - 2 * pad}" height="{height - 2 * pad}" fill="#f4efe6" stroke="#cdbfa8" stroke-width="2"/>',
    ]

    for xi, yi, pi, si in zip(px, py, pressure, speed):
        radius = 4.5 + 4.0 * (si - smin) / max(smax - smin, 1.0e-12)
        color = _colormap(float(pi), pmin, pmax)
        parts.append(
            f'<circle cx="{xi:.2f}" cy="{yi:.2f}" r="{radius:.2f}" fill="{color}" fill-opacity="0.86" stroke="#10212d" stroke-opacity="0.18" stroke-width="0.8"/>'
        )

    for idx in arrow_indices:
        x0 = px[idx]
        y0 = py[idx]
        dx = u[idx] * arrow_scale
        dy = -v[idx] * arrow_scale
        x1 = x0 + dx
        y1 = y0 + dy
        parts.append(
            f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" stroke="#10212d" stroke-width="1.5" stroke-linecap="round" opacity="0.78"/>'
        )
        angle = np.arctan2(dy, dx)
        ah = 6.0
        left = (x1 - ah * np.cos(angle - np.pi / 6), y1 - ah * np.sin(angle - np.pi / 6))
        right = (x1 - ah * np.cos(angle + np.pi / 6), y1 - ah * np.sin(angle + np.pi / 6))
        parts.append(
            "<polygon points="
            f'"{x1:.2f},{y1:.2f} {left[0]:.2f},{left[1]:.2f} {right[0]:.2f},{right[1]:.2f}" '
            'fill="#10212d" opacity="0.78"/>'
        )

    legend_x = width - 182
    legend_y = 148
    parts.append(f'<text x="{legend_x}" y="{legend_y - 18}" font-family="Verdana, sans-serif" font-size="15" fill="#17212b">pressure</text>')
    for i in range(120):
        t = i / 119
        color = _colormap(_lerp(pmin, pmax, 1 - t), pmin, pmax)
        parts.append(
            f'<rect x="{legend_x}" y="{legend_y + i * 2}" width="18" height="2" fill="{color}"/>'
        )
    parts.append(f'<text x="{legend_x + 28}" y="{legend_y + 8}" font-family="Verdana, sans-serif" font-size="12" fill="#415566">{pmax:.2f}</text>')
    parts.append(f'<text x="{legend_x + 28}" y="{legend_y + 240}" font-family="Verdana, sans-serif" font-size="12" fill="#415566">{pmin:.2f}</text>')

    info_y = height - 78
    parts.append(f'<text x="72" y="{info_y}" font-family="Verdana, sans-serif" font-size="16" fill="#17212b">steps={fields.result.steps}  velocity L2 error={fields.result.velocity_l2_error:.3f}  divergence L2={fields.result.divergence_l2:.2e}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "docs" / "assets"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "taylor-green-solve.svg").write_text(build_svg(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
