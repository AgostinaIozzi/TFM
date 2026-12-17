"""Export Matplotlib figures as editable gnuplot scripts.

`export_figure(fig, png_path, dpi)` writes, next to `png_path`:
  <name>.dat         every plotted artist as an indexed data block
  <name>_params.gp   editable axis ranges, labels, scales, sizes
  <name>.gp          the script (interactive by default, `-e "png=1"` writes the PNG)

It reads the artists already drawn by the plotting code, so every figure of the
workflow is covered without duplicating the plotting logic.  Figures it cannot
represent (RGB photographs) raise `Unsupported` so the caller can save a PNG.
"""
import io
import os
import re

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter


class Unsupported(Exception):
    pass


def gp_path(path):
    return os.path.abspath(path).replace("\\", "/")


def _plain(text):
    t = str(text)
    t = re.sub(r"\\(?:mathit|mathrm|mathbf|text)\{([^{}]*)\}", r"\1", t)
    t = t.replace("\\ ", " ").replace("\\,", " ").replace("\\mu", "\u00b5").replace("\\%", "%")
    t = re.sub(r"\^\{([^{}]*)\}", r"^\1", t)
    return t.replace("$", "")


def _q(text):
    t = _plain(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{t}"'


def _rgba(color, alpha=None):
    r, g, b, a = mcolors.to_rgba(color)
    return r, g, b, (a if alpha is None else alpha)


def _hex(color, alpha=None):
    r, g, b, a = _rgba(color, alpha)
    rgb = "%02x%02x%02x" % (round(r * 255), round(g * 255), round(b * 255))
    return f'"#{rgb}"' if a >= 0.999 else f'"#{round((1 - a) * 255):02x}{rgb}"'


def _int(rgba):
    r, g, b, a = rgba
    return (round((1 - a) * 255) << 24) | (round(r * 255) << 16) | (round(g * 255) << 8) | round(b * 255)


class _Data:
    """Indexed data blocks (separated by two blank lines)."""

    def __init__(self):
        self.buf = io.StringIO()
        self.n = 0

    def add(self, rows, fmt="%.9g"):
        if self.n:
            self.buf.write("\n\n")
        np.savetxt(self.buf, rows, fmt=fmt)
        self.n += 1
        return self.n - 1

    def add_segments(self, segments):
        if self.n:
            self.buf.write("\n\n")
        for i, seg in enumerate(segments):
            if i:
                self.buf.write("\n")
            np.savetxt(self.buf, seg, fmt="%.9g")
        self.n += 1
        return self.n - 1


_DASH = {"--": 2, ":": 3, "-.": 4}
_POINT = {"o": 7, ".": 7, "s": 5, "^": 9, "v": 11, "D": 13, "d": 13, "x": 2, "+": 1, "*": 3}


def _fixed_ticks(axis, log=False):
    if log:
        return None
    labels = [t.get_text() for t in axis.get_ticklabels()]
    ticks = axis.get_ticklocs()
    if not labels or len(labels) != len(ticks):
        return None

    def numeric(s):
        try:
            float(s.replace("\u2212", "-"))
            return True
        except ValueError:
            return False

    if all(numeric(l) for l in labels):
        return None
    return "(" + ", ".join(f"{_q(l)} {v:.9g}" for l, v in zip(labels, ticks)) + ")"


def _in_data_coords(artist, ax, xy):
    both = artist.get_transform().contains_branch_seperately(ax.transData)
    if all(both):
        return xy
    return (artist.get_transform() + ax.transData.inverted()).transform(xy)


class _Axis:
    def __init__(self, ax, index, data, dpi, legend_artists):
        self.ax, self.index, self.data, self.dpi = ax, index, data, dpi
        self.legend_artists = legend_artists
        self.clauses = []
        self.y2 = []
        self.image = None

    def _title(self, artist, on=True):
        label = artist.get_label() if on else ""
        if id(artist) in self.legend_artists and label and not label.startswith("_"):
            return f"title {_q(label)}"
        return "notitle"

    def px(self, lw):
        return max(0.2, lw * self.dpi / 72.0)

    def add(self, clause, y2=False):
        (self.y2 if y2 else self.clauses).append(clause)

    def collect(self, y2=False):
        ax, d = self.ax, self.data
        for line in ax.lines:
            if not line.get_visible() or not len(line.get_xdata()):
                continue
            xy = _in_data_coords(line, ax, np.column_stack([np.asarray(line.get_xdata(), float),
                                                            np.asarray(line.get_ydata(), float)]))
            ls, marker = line.get_linestyle(), line.get_marker()
            has_line = ls not in ("None", "", " ") and line.get_linewidth() > 0
            has_marker = marker not in (None, "None", "", " ")
            if not (has_line or has_marker):
                continue
            style = "linespoints" if has_line and has_marker else "lines" if has_line else "points"
            idx = d.add(xy)
            c = _hex(line.get_color(), line.get_alpha())
            extra = f" dt {_DASH[ls]}" if ls in _DASH else ""
            if has_line:
                extra += f" lw {self.px(line.get_linewidth()):.2f}*lw_scale"
            if has_marker:
                extra += f" pt {_POINT.get(marker, 7)} ps {max(0.2, line.get_markersize() * self.dpi / 72 / 6):.2f}*ps_scale"
            self.add(f"datafile index {idx} using 1:2 with {style} lc rgb {c}{extra} {self._title(line)}", y2)
        for coll in ax.collections:
            if coll.get_visible():
                self._collection(coll, y2)
        for patch in ax.patches:
            if patch.get_visible():
                self._patches([patch], y2)
        for image in ax.images:
            self._image(image)
        if self.image is None and ax.get_images():
            raise Unsupported("image")

    def _collection(self, coll, y2):
        d = self.data
        if isinstance(coll, LineCollection):
            segs = [np.asarray(s, float) for s in coll.get_segments() if len(s)]
            if not segs:
                return
            colors = coll.get_colors()
            groups = {}
            for i, seg in enumerate(segs):
                groups.setdefault(_hex(colors[i % len(colors)], coll.get_alpha()), []).append(seg)
            lw = self.px(float(np.ravel(coll.get_linewidth())[0]))
            for k, (c, group) in enumerate(groups.items()):
                idx = d.add_segments(group)
                self.add(f"datafile index {idx} using 1:2 with lines lc rgb {c} lw {lw:.2f}*lw_scale "
                         f"{self._title(coll, k == 0)}", y2)
        elif isinstance(coll, PathCollection):
            off = np.asarray(coll.get_offsets(), float)
            if not len(off):
                return
            if hasattr(coll, "update_scalarmappable"):
                coll.update_scalarmappable()
            fc = coll.get_facecolor()
            if not len(fc):
                fc = coll.get_edgecolor()
            fc = np.array([_rgba(c, coll.get_alpha()) for c in fc]) if len(fc) else np.array([[0, 0, 0, 1.0]])
            cols = np.array([_int(fc[i % len(fc)]) for i in range(len(off))]) if len(fc) > 1 else None
            size = float(np.mean(coll.get_sizes())) if len(coll.get_sizes()) else 6.0
            ps = f"ps {max(0.2, np.sqrt(size) * self.dpi / 72 / 6):.2f}*ps_scale"
            if cols is None:
                idx = d.add(off)
                color = f"lc rgb {_hex(fc[0][:3], fc[0][3])}"
                self.add(f"datafile index {idx} using 1:2 with points pt 7 {ps} {color} {self._title(coll)}", y2)
            else:
                idx = d.add(np.column_stack([off, cols]), fmt=["%.9g", "%.9g", "%d"])
                self.add(f"datafile index {idx} using 1:2:3 with points pt 7 {ps} lc rgb variable "
                         f"{self._title(coll)}", y2)
        elif isinstance(coll, PolyCollection):
            fcs = coll.get_facecolor()
            polys = []
            for i, path in enumerate(coll.get_paths()):
                for poly in path.to_polygons(closed_only=False):
                    polys.append((poly, fcs[i % len(fcs)] if len(fcs) else (0, 0, 0, 1)))
            self._polygons(polys, coll, y2, fill=True, alpha=coll.get_alpha())
        else:
            raise Unsupported(type(coll).__name__)

    def _patches(self, patches, y2):
        for patch in patches:
            path = patch.get_path().transformed(patch.get_patch_transform())
            polys = [(poly, patch.get_facecolor()) for poly in path.to_polygons(closed_only=False)]
            if not patch.get_fill():
                for poly, _ in polys:
                    idx = self.data.add(poly)
                    ec = _hex(patch.get_edgecolor(), patch.get_alpha())
                    self.add(f"datafile index {idx} using 1:2 with lines lc rgb {ec} "
                             f"lw {self.px(patch.get_linewidth()):.2f}*lw_scale {self._title(patch)}", y2)
            else:
                self._polygons(polys, patch, y2, fill=True, alpha=patch.get_alpha(),
                               edge=patch.get_edgecolor() if patch.get_linewidth() > 0 else None)

    def _polygons(self, polys, artist, y2, fill, alpha, edge=None):
        if not polys:
            return
        indices = [(self.data.add(p), c) for p, c in polys]
        # Group consecutive polygons that share a color into one `for` clause.
        i = 0
        first = True
        while i < len(indices):
            j = i
            while j + 1 < len(indices) and np.allclose(indices[j + 1][1], indices[i][1]):
                j += 1
            c = _hex(indices[i][1], alpha if alpha is not None else None)
            border = f" border lc rgb {_hex(edge)}" if edge is not None else " border lc rgb " + c
            title = self._title(artist, first)
            rng = f"for [i={indices[i][0]}:{indices[j][0]}] " if j > i else ""
            idx = "i" if j > i else str(indices[i][0])
            self.add(f"{rng}datafile index {idx} using 1:2 with filledcurves closed fs solid 1.0{border} "
                     f"fc rgb {c} {title if (first or j == i) else 'notitle'}", y2)
            first = False
            i = j + 1

    def _image(self, im):
        arr = np.asarray(im.get_array())
        if arr.ndim != 2:
            raise Unsupported("rgb image")
        x0, x1, y0, y1 = im.get_extent()
        ny, nx = arr.shape
        xs = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
        ys = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
        if im.origin == "upper":
            ys = ys[::-1]
        gx, gy = np.meshgrid(xs, ys)
        dx, dy = abs(x1 - x0) / nx / 2, abs(y1 - y0) / ny / 2
        z = np.ma.filled(arr.astype(float), np.nan).ravel()
        keep = np.isfinite(z)
        rows = np.column_stack([gx.ravel(), gy.ravel(), gx.ravel() - dx, gx.ravel() + dx,
                                gy.ravel() - dy, gy.ravel() + dy, z])[keep]
        idx = self.data.add(rows)
        cmap, norm = im.get_cmap(), im.norm
        self.image = (idx, [mcolors.to_hex(cmap(v)) for v in np.linspace(0, 1, 16)],
                      norm.vmin, norm.vmax)
        self.add(f"datafile index {idx} using 1:2:3:4:5:6:7 with boxxyerror fs solid 1.0 noborder "
                 "fc palette notitle")


def _axes_groups(fig):
    axes = [a for a in fig.axes if a.get_label() != "<colorbar>"]
    colorbars = [a for a in fig.axes if a.get_label() == "<colorbar>"]
    groups = []
    for ax in axes:
        box = tuple(np.round(ax.get_position().bounds, 4))
        for g in groups:
            if g["box"] == box and ax.yaxis.get_ticks_position() in ("right",) and ax.get_xlim() == g["main"].get_xlim():
                g["twins"].append(ax)
                break
        else:
            groups.append({"box": box, "main": ax, "twins": []})
    return groups, colorbars


def _range_str(lim):
    return f"'{lim[0]:.9g}'", f"'{lim[1]:.9g}'"


def export_figure(fig, png_path, dpi=130):
    base = os.path.splitext(png_path)[0]
    name = os.path.basename(base)
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    fw, fh = fig.get_size_inches()
    x_off, y_off = min(tight.x0, 0) - 0.25, min(tight.y0, 0) - 0.1
    cw, ch = max(tight.x1, fw) + 0.3 - x_off, max(tight.y1, fh) + 0.1 - y_off

    def screen(x, y):
        return (x * fw - x_off) / cw, (y * fh - y_off) / ch

    groups, colorbars = _axes_groups(fig)
    if not groups:
        raise Unsupported("no axes")
    data = _Data()
    params = [
        "# Edit and save, then press 'r' in the plot window to redraw.",
        "# Ranges are quoted: '*' = automatic, '12.5' = fixed value. Scales: 1 = logarithmic.",
        f"width = {int(round(cw * dpi))}; height = {int(round(ch * dpi))}   # PNG pixels",
        "font_size = 11",
        "lw_scale = 1.0              # multiplies every line width",
        "ps_scale = 1.0              # multiplies every point size",
        "grid = 0                    # 1 = grid",
        "key_pos = 'inside right top'",
    ]
    body = []
    cb_info = None
    for k, g in enumerate(groups, start=1):
        ax = g["main"]
        handles, _ = ax.get_legend_handles_labels()
        legend_ids = set()
        for h in handles:
            h = getattr(h, "patches", [h])[0] if hasattr(h, "patches") else h
            legend_ids.add(id(h))
        view = _Axis(ax, k, data, dpi, legend_ids)
        view.collect()
        has_image = view.image is not None
        twin_views = []
        for tw in g["twins"]:
            handles2, _ = tw.get_legend_handles_labels()
            ids2 = legend_ids | {id(getattr(h, "patches", [h])[0] if hasattr(h, "patches") else h) for h in handles2}
            tv = _Axis(tw, k, data, dpi, ids2)
            tv.collect(y2=True)
            twin_views.append(tv)
        clauses = view.clauses + [c + " axes x1y2" for tv in twin_views for c in tv.clauses]
        if not clauses:
            continue
        p = f"ax{k}_"
        xlog, ylog = ax.get_xscale() == "log", ax.get_yscale() == "log"
        xlo, xhi = _range_str(ax.get_xlim())
        ylo, yhi = _range_str(ax.get_ylim())
        params += [
            f"{p}xmin = {xlo}; {p}xmax = {xhi}",
            f"{p}ymin = {ylo}; {p}ymax = {yhi}",
            f"{p}xlog = {int(xlog)}; {p}ylog = {int(ylog)}",
            f"{p}xlabel = {_q(ax.get_xlabel())}",
            f"{p}ylabel = {_q(ax.get_ylabel())}",
            f"{p}title = {_q(ax.get_title())}",
        ]
        x0, y0, w, h = ax.get_position().bounds
        sx0, sy0 = screen(x0, y0)
        sx1, sy1 = screen(x0 + w, y0 + h)
        lines = ["set border 15; set tics out nomirror",
                 f"set lmargin at screen {sx0:.4f}; set rmargin at screen {sx1:.4f}",
                 f"set bmargin at screen {sy0:.4f}; set tmargin at screen {sy1:.4f}",
                 f"set xlabel {p}xlabel; set ylabel {p}ylabel; set title {p}title",
                 f"if ({p}xlog) {{ set logscale x }} else {{ unset logscale x }}",
                 f"if ({p}ylog) {{ set logscale y }} else {{ unset logscale y }}",
                 f"eval sprintf('set xrange [%s:%s]', {p}xmin, {p}xmax)",
                 f"eval sprintf('set yrange [%s:%s]', {p}ymin, {p}ymax)",
                 "if (grid) { set grid } else { unset grid }"]
        for axis, a, is_log in (("x", ax.xaxis, xlog), ("y", ax.yaxis, ylog)):
            t = _fixed_ticks(a, is_log)
            lines.append(f"set {axis}tics {t}" if t else f"set {axis}tics auto")
        if twin_views:
            tw = twin_views[0].ax
            ylo2, yhi2 = _range_str(tw.get_ylim())
            params += [f"{p}y2min = {ylo2}; {p}y2max = {yhi2}", f"{p}y2log = {int(tw.get_yscale() == 'log')}",
                       f"{p}y2label = {_q(tw.get_ylabel())}"]
            lines += [f"set y2label {p}y2label; set y2tics auto nomirror",
                      f"eval sprintf('set y2range [%s:%s]', {p}y2min, {p}y2max)",
                      f"if ({p}y2log) {{ set logscale y2 }} else {{ unset logscale y2 }}"]
        else:
            lines += ["unset y2label; unset y2tics"]
        has_key = any("notitle" not in c for c in clauses)
        lines.append("set key @key_pos" if has_key else "unset key")
        lines.append("unset label")
        for t in ax.texts:
            if t.get_text():
                tx, ty = _in_data_coords_text(t, ax)
                lines.append(f"set label {_q(t.get_text())} at {tx}, {ty} {_halign(t)} front")
        if has_image:
            _, cols, vmin, vmax = view.image
            pal = ", ".join(f"{i} '{c}'" for i, c in enumerate(cols))
            lines += [f"set palette defined ({pal})", f"set cbrange [{vmin:.9g}:{vmax:.9g}]", "set colorbox"]
            cb_info = colorbars[0].get_ylabel() if colorbars else ""
            lines.append(f"set cblabel {_q(cb_info)}")
        else:
            lines.append("unset colorbox")
        lines.append("plot " + ", \\\n     ".join(clauses))
        lines.append("unset label")
        body.append("\n".join(lines))
    if not body:
        raise Unsupported("nothing to plot")
    dat_path, params_path, script_path = base + ".dat", base + "_params.gp", base + ".gp"
    with open(dat_path, "w", encoding="utf-8") as fh:
        fh.write(data.buf.getvalue() + "\n")
    with open(params_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(params) + "\n")
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(
            f"# {name}\n"
            f"# Interactive: gnuplot -persist \"{gp_path(script_path)}\"\n"
            f"# PNG:         gnuplot -e \"png=1\" \"{gp_path(script_path)}\"\n"
            "reset\n"
            f"load \"{gp_path(params_path)}\"\n"
            f"datafile = \"{gp_path(dat_path)}\"\n"
            f"outfile = \"{gp_path(base + '.png')}\"\n"
            "if (!exists('png')) png = 0\n"
            "set encoding utf8\n"
            "if (png) {\n"
            "    set terminal pngcairo size width,height font sprintf('Arial,%d', font_size)\n"
            "    set output outfile\n"
            "} else {\n"
            f"    bind 'r' 'load \"{gp_path(script_path)}\"'\n"
            "}\n"
            "set multiplot\n"
            + "\n".join(body) + "\n"
            "unset multiplot\n"
            "if (png) { unset output }\n"
        )
    return [script_path]


def _in_data_coords_text(text, ax):
    x, y = text.get_position()
    both = text.get_transform().contains_branch_seperately(ax.transData)
    if all(both):
        return f"first {x:.9g}", f"first {y:.9g}"
    if text.get_transform() == ax.transAxes:
        return f"graph {x:.4f}", f"graph {y:.4f}"
    px, py = (text.get_transform() + ax.transData.inverted()).transform((x, y))
    return f"first {px:.9g}", f"first {py:.9g}"


def _halign(text):
    return {"left": "left", "right": "right", "center": "center"}.get(text.get_ha(), "left")


def write_index(outdir):
    """Write scripts that show or render every exported figure in `outdir`."""
    scripts = sorted(
        f for f in os.listdir(outdir)
        if f.endswith(".gp") and not f.endswith("_params.gp") and not f.startswith("gnuplot_")
    )
    if not scripts:
        return []
    view = ["# Show every figure one after another (press Enter in the terminal for the next).", "png = 0"]
    render = ["# Write every figure as PNG with the current parameter files.", "png = 1"]
    for s in scripts:
        target = gp_path(os.path.join(outdir, s))
        view += [f"print \"{s}\"", f"load \"{target}\"", "pause -1 \"Press Enter for the next figure\""]
        render += [f"print \"{s}\"", f"load \"{target}\""]
    paths = []
    for fname, lines in (("gnuplot_view_all.gp", view), ("gnuplot_render_all.gp", render)):
        path = os.path.join(outdir, fname)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        paths.append(path)
    return paths
