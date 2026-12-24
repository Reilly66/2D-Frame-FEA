"""
Plotting for the 2D frame solver — model, deflected shape, and N/V/M diagrams.

Split out from frame.py so that matplotlib stays entirely off the solver's
import path: `import frame` pulls in numpy only, and the numerical core can be
run and tested headless. That was previously a convention (plotting lived at the
bottom of frame.py as free functions); as a separate module it is structural.

The dependency runs one way. Nothing here imports frame — every function takes a
Model or a Results and reaches through it — so there is no import cycle, and
these can be pointed at any object with the same interface.

    from frame import Model, Section
    from plotting import plot_model, plot_deflected, plot_force_diagram

    results = model.solve()
    plot_force_diagram(results, which="M")

Every figure is drawn on an equal-aspect axis (THEORY.md §11): on a default axis
a frame is stretched and every deflected shape and force diagram on it misleads
you. Each function takes an optional `ax` and returns it, so figures compose.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon


# Palette shared by every figure. Checked for colour-vision-deficiency
# separation against a light ground, and matched to THEORY.md's diagrams.
_INK    = "#131E28"      # members, nodes
_MUTED  = "#5A6874"      # labels, hatching
_RULE   = "#D5DCE3"      # undeformed ghost geometry
_ACCENT = "#1B6FBA"      # deflected shape, V and M diagrams, compression
_OXIDE  = "#B0442F"      # loads, tension


def _fmt(v):
    """Compact number for a diagram label. Thousands separators beat scientific
    notation when you are eyeballing a force against a hand calculation."""
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"


def _label(ax, xy, text, color, offset=(0, 0), **kw):
    """Annotate with a soft background box, so labels stay readable where they
    fall across a member line or a filled diagram."""
    ax.annotate(text, xy, textcoords="offset points", xytext=offset,
                fontsize=7.5, color=color, zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none",
                          alpha=0.72), **kw)


def _extent(nodes):
    """Diagonal size of the model's bounding box — the length all symbol and
    diagram sizes are scaled against, so figures look the same at any scale."""
    span = np.ptp(nodes, axis=0)
    d = float(np.hypot(*span))
    return d if d > 0 else 1.0


def _prepare_axes(ax, title=""):
    """Make (or tidy) an axis with equal aspect and recessive spines.

    set_aspect('equal') is not cosmetic: on a default axis a frame is stretched
    and every deflected shape and force diagram drawn on it misleads you.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 6.0))
    ax.set_aspect("equal", adjustable="datalim")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_RULE)
    ax.tick_params(colors=_MUTED, labelsize=8, length=3)
    if title:
        ax.set_title(title, color=_INK, fontsize=11, loc="left", pad=12)
    return ax


def _draw_support(ax, xy, pattern, ext):
    """Draw the conventional symbol for one node's restraint pattern.

    THEORY.md §8: a support 'type' is only a name for a pattern of constrained
    DOFs, so the symbol is chosen from the booleans rather than from any stored
    type. Symbols assume ground below / to the left; skew supports are outside
    the (N,3) boolean model entirely.
    """
    x, y = float(xy[0]), float(xy[1])
    u, v, th = (bool(pattern[0]), bool(pattern[1]), bool(pattern[2]))
    if not (u or v or th):
        return
    s = 0.05 * ext
    tri = lambda pts: ax.add_patch(Polygon(pts, closed=True, facecolor="none",
                                           edgecolor=_INK, lw=1.4, zorder=3))
    hatch = lambda x0, x1, y0: [
        ax.plot([xk, xk - 0.35 * s], [y0, y0 - 0.45 * s],
                color=_MUTED, lw=0.9, zorder=3)
        for xk in np.linspace(x0, x1, 7)]

    if u and v and th:                                  # fixed / encastre
        ax.plot([x - s, x + s], [y, y], color=_INK, lw=2.0, zorder=3)
        hatch(x - s, x + s, y)
    elif u and v:                                       # pinned
        tri([[x, y], [x - 0.62 * s, y - s], [x + 0.62 * s, y - s]])
        ax.plot([x - 0.95 * s, x + 0.95 * s], [y - s, y - s],
                color=_INK, lw=1.6, zorder=3)
    elif v:                                             # roller, horiz surface
        tri([[x, y], [x - 0.62 * s, y - 0.72 * s], [x + 0.62 * s, y - 0.72 * s]])
        for dx in (-0.34 * s, 0.34 * s):
            ax.add_patch(Circle((x + dx, y - 0.90 * s), 0.17 * s,
                                facecolor="none", edgecolor=_INK, lw=1.2, zorder=3))
        ax.plot([x - 0.95 * s, x + 0.95 * s], [y - 1.08 * s, y - 1.08 * s],
                color=_INK, lw=1.4, zorder=3)
    elif u:                                             # roller, vert surface
        tri([[x, y], [x - 0.72 * s, y - 0.62 * s], [x - 0.72 * s, y + 0.62 * s]])
        for dy in (-0.34 * s, 0.34 * s):
            ax.add_patch(Circle((x - 0.90 * s, y + dy), 0.17 * s,
                                facecolor="none", edgecolor=_INK, lw=1.2, zorder=3))
        ax.plot([x - 1.08 * s, x - 1.08 * s], [y - 0.95 * s, y + 0.95 * s],
                color=_INK, lw=1.4, zorder=3)
    else:                                               # guided, or theta only
        ax.plot([x - 0.7 * s, x + 0.7 * s], [y - 0.5 * s, y - 0.5 * s],
                color=_INK, lw=1.8, zorder=3)
        hatch(x - 0.7 * s, x + 0.7 * s, y - 0.5 * s)


def plot_model(model, ax=None):
    """Draw the undeformed structure: members, nodes, supports, applied loads.

    Theory: THEORY.md §11.

    Worth looking at FIRST, before any results plotting — it is how you catch
    input errors (a mistyped coordinate, a support on the wrong node, a UDL with
    the wrong sign) before they turn into confusing numbers.

    Returns the axis, so figures can be composed.
    """
    ax = _prepare_axes(ax, "Model")
    nodes = model.nodes
    ext = _extent(nodes)
    n_el = len(model.elements)

    for e in range(n_el):                                   # members
        el = model.element(e)
        ax.plot([el.xi, el.xj], [el.yi, el.yj], color=_INK, lw=2.4,
                solid_capstyle="round", zorder=2)
        _label(ax, ((el.xi + el.xj) / 2, (el.yi + el.yj) / 2), f"{e}", _MUTED,
               offset=(-9 * el.s, 9 * el.c), ha="center", va="center")

    ax.plot(nodes[:, 0], nodes[:, 1], "o", ms=5.5, color=_INK, zorder=4)
    for n, (x, y) in enumerate(nodes):                      # node numbers
        _label(ax, (x, y), f"{n}", _INK, offset=(8, 7), weight="bold")

    for n in range(model.n_nodes):                          # supports
        _draw_support(ax, nodes[n], model.supports[n], ext)

    w_max = float(np.abs(model.element_udl).max()) if n_el else 0.0
    for e in range(n_el):                                   # element UDLs
        el = model.element(e)
        if el.w == 0.0:
            continue
        nx, ny = -el.s, el.c                                # local y_bar, global
        h = 0.09 * ext * abs(el.w) / w_max                  # arrow length
        d = np.sign(el.w)                                   # force direction
        t = np.linspace(0.0, 1.0, 7)
        bx, by = el.xi + t * el.L * el.c, el.yi + t * el.L * el.s
        for k in range(len(t)):                             # tail -> member
            ax.annotate("", xy=(bx[k], by[k]),
                        xytext=(bx[k] - d * h * nx, by[k] - d * h * ny),
                        arrowprops=dict(arrowstyle="-|>", color=_OXIDE,
                                        lw=0.9, mutation_scale=8), zorder=3)
        ax.plot(bx - d * h * nx, by - d * h * ny, color=_OXIDE, lw=1.0, zorder=3)
        _label(ax, (bx[3] - d * h * nx, by[3] - d * h * ny),
               f"w = {_fmt(el.w)}", _OXIDE,
               offset=(0, 9 * (1 if d < 0 else -1)), ha="center")

    f_max = float(np.abs(model.nodal_loads[:, :2]).max())    # nodal point loads
    for n, (fx, fy, mz) in enumerate(model.nodal_loads):
        x, y = nodes[n]
        if f_max > 0 and (fx or fy):
            mag = np.hypot(fx, fy)
            ln = 0.18 * ext * mag / f_max
            ux, uy = fx / mag, fy / mag
            ax.annotate("", xy=(x, y), xytext=(x - ln * ux, y - ln * uy),
                        arrowprops=dict(arrowstyle="-|>", color=_OXIDE, lw=2.0,
                                        mutation_scale=13), zorder=5)
            _label(ax, (x - ln * ux, y - ln * uy), _fmt(mag), _OXIDE,
                   offset=(-11 * ux, -11 * uy), ha="center", va="center")
        if mz:
            ax.annotate("", xy=(x + 0.05 * ext, y),
                        xytext=(x, y + 0.055 * ext),
                        arrowprops=dict(arrowstyle="-|>", color=_OXIDE, lw=1.6,
                                        mutation_scale=11,
                                        connectionstyle=f"arc3,rad={0.55 if mz > 0 else -0.55}"),
                        zorder=5)
            _label(ax, (x, y + 0.075 * ext), f"M = {_fmt(mz)}", _OXIDE,
                   ha="center")

    ax.margins(0.16)
    return ax


def plot_deflected(results, scale=None, ax=None):
    """Overlay the deflected shape on the undeformed geometry.

    Theory: THEORY.md §11.

    Undeformed geometry is drawn as a light dashed ghost underneath; the
    deflected shape comes from results.deflected_shape(), which interpolates
    with the Hermite cubics rather than joining displaced nodes with straight
    lines. `scale` defaults to results.auto_scale() and is ALWAYS annotated on
    the figure — an unlabelled magnified plot is a misleading one.
    """
    if scale is None:
        scale = results.auto_scale()
    m = results.model
    ax = _prepare_axes(ax, f"Deflected shape   (displacements × {scale:,.0f})")

    for e in range(len(m.elements)):
        el = m.element(e)
        ax.plot([el.xi, el.xj], [el.yi, el.yj], color=_RULE, lw=1.5,
                ls="--", zorder=1)
        X, Y = results.deflected_shape(e, scale)
        ax.plot(X, Y, color=_ACCENT, lw=2.4, solid_capstyle="round", zorder=3)

    d = results.nodal_displacements()
    ax.plot(m.nodes[:, 0], m.nodes[:, 1], "o", ms=4, color=_RULE, zorder=2)
    ax.plot(m.nodes[:, 0] + scale * d[:, 0], m.nodes[:, 1] + scale * d[:, 1],
            "o", ms=5, color=_ACCENT, zorder=4)

    for n in range(m.n_nodes):
        _draw_support(ax, m.nodes[n], m.supports[n], _extent(m.nodes))

    mag = np.hypot(d[:, 0], d[:, 1])
    n_max = int(np.argmax(mag))
    if mag[n_max] > 0:
        _label(ax, (m.nodes[n_max, 0] + scale * d[n_max, 0],
                    m.nodes[n_max, 1] + scale * d[n_max, 1]),
               f"max |d| = {mag[n_max]:.4g} at node {n_max}", _ACCENT,
               offset=(10, 8))
    ax.margins(0.16)
    return ax


def plot_force_diagram(results, which="M", ax=None, tension_side=True,
                       n_samples=50):
    """Plot an N, V or M diagram along every member.

    Theory: THEORY.md §11, with the sampled values from §9.

    Parameters
    ----------
    which        : "N", "V" or "M".
    tension_side : moments only. True plots M on the tension side, so sagging
                   falls BELOW a horizontal member (civil convention); False
                   plots positive along the member normal (mechanical). Either
                   is fine — the choice is written into the title so the two are
                   never silently mixed.

    Each value is plotted as an offset PERPENDICULAR to its member, with the
    region between member and curve filled. ONE diagram scale is derived from
    the global maximum across all members, so members stay comparable to each
    other — a per-member scale would hide which one is actually worst.

    N is coloured by sign, since tension and compression is the distinction that
    matters for an axial diagram. V and M take a single colour: their sign is
    already carried by which side of the member the curve falls on.
    """
    if which not in ("N", "V", "M"):
        raise ValueError(f"which must be 'N', 'V' or 'M', got {which!r}")
    idx = {"N": 1, "V": 2, "M": 3}[which]
    m = results.model

    sampled = []
    peak = 0.0
    for e in range(len(m.elements)):                       # one pass to find the
        out = results.internal_forces(e, n_samples)        # global peak first
        x, q = out[0], np.atleast_1d(out[idx])
        sampled.append((e, x, q))
        peak = max(peak, float(np.abs(q).max()))

    ext = _extent(m.nodes)
    dscale = 0.20 * ext / peak if peak > 0 else 0.0
    flip = -1.0 if (which == "M" and tension_side) else 1.0
    conv = {"N": "tension positive", "V": "dM/dx",
            "M": "sagging positive, plotted on the tension side" if tension_side
                 else "sagging positive, plotted along +y_bar"}[which]
    label = {"N": "Axial force", "V": "Shear force",
             "M": "Bending moment"}[which]
    ax = _prepare_axes(ax, f"{label}   ({conv});   peak {_fmt(peak)}")

    for e, x, q in sampled:
        el = m.element(e)
        bx, by = el.xi + x * el.c, el.yi + x * el.s        # along the member
        nx, ny = -el.s, el.c                               # unit normal, §11
        cx = bx + flip * q * dscale * nx
        cy = by + flip * q * dscale * ny
        col = (_OXIDE if q.mean() > 0 else _ACCENT) if which == "N" else _ACCENT

        ax.fill(np.concatenate([bx, cx[::-1]]),
                np.concatenate([by, cy[::-1]]),
                color=col, alpha=0.20, lw=0, zorder=2)
        ax.plot(cx, cy, color=col, lw=1.5, zorder=3)
        ax.plot([bx[0], cx[0]], [by[0], cy[0]], color=col, lw=1.0, zorder=3)
        ax.plot([bx[-1], cx[-1]], [by[-1], cy[-1]], color=col, lw=1.0, zorder=3)
        ax.plot([el.xi, el.xj], [el.yi, el.yj], color=_INK, lw=2.2,
                solid_capstyle="round", zorder=4)

        if which == "N":                                   # constant per element
            marks = {len(x) // 2}                          # -> label once, mid
        else:                                              # ends + any interior
            marks = {0, len(x) - 1, int(np.argmax(np.abs(q)))}
        for k in sorted(marks):
            if abs(q[k]) < 1e-9 * max(peak, 1.0):
                continue
            push = 11 * flip * np.sign(q[k])                # away from the member
            _label(ax, (cx[k], cy[k]), _fmt(q[k]), col,
                   offset=(push * nx, push * ny), ha="center", va="center")

    ax.plot(m.nodes[:, 0], m.nodes[:, 1], "o", ms=4.5, color=_INK, zorder=5)
    ax.margins(0.20)
    return ax


def plot_stress_heatmap(results, ax=None, depth_scale=None, n_x=90, n_y=25,
                        unit_scale=1.0, unit_label=""):
    """Heat map of direct stress over every member's depth and length.

    Each member is drawn as a strip of its own cross-section depth, coloured by

        sigma(x, y) = N/A - M(x)*y/I        (tension positive)

    so the neutral axis, the tension and compression faces, and where along the
    span the extreme fibre stress peaks are all visible at once. Requires
    Section.c — see Results.stress_field.

    A DIVERGING colour scale is the right choice here and a sequential one is
    not: stress has a meaningful zero, and which SIDE of it a point falls on
    (tension or compression) is the thing an engineer reads first. The scale is
    therefore symmetric about zero, with a neutral midpoint, so a white band in
    the picture is the neutral axis rather than an artefact of the data range.
    Red is tension, blue compression, matching the axial diagram.

    Parameters
    ----------
    depth_scale : members are usually far longer than they are deep, so the
                  section is drawn exaggerated. Defaults to whatever makes the
                  deepest member about 3.5% of the model's diagonal, and the
                  factor used is written into the title — a stress plot with a
                  silently exaggerated depth is a misleading one.
    unit_scale,
    unit_label  : the solver is unit-agnostic, so stresses come out in whatever
                  the inputs implied — Pa if you used N, m and Pa, which prints
                  as an unreadable nine-digit number. Pass (1e-6, "MPa") to
                  divide through and label the scale.
    """
    m = results.model
    ext = _extent(m.nodes)
    n_el = len(m.elements)

    fields, peak, max_c = [], 0.0, 0.0
    for e in range(n_el):                          # one pass for a shared scale
        x, y, sig = results.stress_field(e, n_x, n_y)
        fields.append((e, x, y, sig))
        peak = max(peak, float(np.abs(sig).max()))
        max_c = max(max_c, float(y.max()))

    if depth_scale is None:
        depth_scale = (0.035 * ext / max_c) if max_c > 0 else 1.0
    lim = peak if peak > 0 else 1.0

    unit = f" {unit_label}" if unit_label else ""
    ax = _prepare_axes(ax, f"Direct stress   (tension positive; depth × "
                           f"{depth_scale:,.0f});   "
                           f"peak {_fmt(peak * unit_scale)}{unit}")
    mesh = None
    for e, x, y, sig in fields:
        el = m.element(e)
        # local (x along member, y through depth) -> global, the same mapping
        # deflected_shape uses: walk along (c, s), offset along the normal.
        X = el.xi + x[None, :] * el.c - depth_scale * y[:, None] * el.s
        Y = el.yi + x[None, :] * el.s + depth_scale * y[:, None] * el.c
        mesh = ax.pcolormesh(X, Y, sig * unit_scale, cmap="RdBu_r",
                             vmin=-lim * unit_scale, vmax=lim * unit_scale,
                             shading="gouraud", zorder=2, rasterized=True)
        ax.plot([el.xi, el.xj], [el.yi, el.yj], color=_INK, lw=0.8,
                alpha=0.35, zorder=3)                       # neutral axis

        val, xk, fibre = results.peak_stress(e)             # worst point
        off = (1 if fibre == "top" else -1) * depth_scale * y.max()
        _label(ax, (el.xi + xk * el.c - off * el.s,
                    el.yi + xk * el.s + off * el.c),
               _fmt(val * unit_scale) + unit, _OXIDE if val > 0 else _ACCENT,
               offset=(-13 * el.s * np.sign(off), 13 * el.c * np.sign(off)),
               ha="center", va="center")

    if mesh is not None:
        cb = ax.figure.colorbar(mesh, ax=ax, fraction=0.035, pad=0.03)
        cb.set_label(f"direct stress{unit}   (tension +)", color=_MUTED,
                     fontsize=8)
        cb.ax.tick_params(colors=_MUTED, labelsize=7)
        cb.outline.set_edgecolor(_RULE)

    ax.plot(m.nodes[:, 0], m.nodes[:, 1], "o", ms=4, color=_INK, zorder=4)
    ax.margins(0.16)
    return ax
