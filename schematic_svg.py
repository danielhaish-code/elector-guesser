"""Clean SVG circuit schematic renderer for any GenericCircuit (Before & After)."""

from __future__ import annotations

from collections import defaultdict, deque
import html
import math

from circuit_genome import format_eng
from generic_circuit import GenericCircuit


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _compute_layout(circuit: GenericCircuit) -> tuple[dict[str, tuple[float, float]], float, float]:
    """Assign 2D schematic coordinates to all circuit nodes (left-to-right signal flow)."""
    in_node = circuit.input_source().pos_node
    supply_nodes = {s.pos_node for s in circuit.dc_supplies()}

    adj: dict[str, set[str]] = {}
    all_nodes: set[str] = set()

    def add_edge(u: str, v: str) -> None:
        all_nodes.add(u)
        all_nodes.add(v)
        if u == "0" or v == "0" or u in supply_nodes or v in supply_nodes:
            return
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    for p in circuit.passives:
        add_edge(p.node_a, p.node_b)
    for a in circuit.actives:
        if len(a.nodes) >= 2:
            if a.kind == "D":
                add_edge(a.nodes[0], a.nodes[1])
            else:
                add_edge(a.nodes[1], a.nodes[0])
                add_edge(a.nodes[1], a.nodes[2])
    for _, _, na, nb, _ in circuit.parallels:
        add_edge(na, nb)

    dist: dict[str, int] = {in_node: 0}
    q = deque([in_node])
    while q:
        cur = q.popleft()
        for nxt in sorted(adj.get(cur, ())):
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                q.append(nxt)

    signal_nodes = [n for n in sorted(all_nodes) if n != "0" and n not in supply_nodes]
    max_col = max(dist.values(), default=1)
    for n in signal_nodes:
        if n not in dist:
            max_col += 1
            dist[n] = max_col

    if "out" in dist:
        dist["out"] = max(dist.values())

    cols: dict[int, list[str]] = {}
    for n in signal_nodes:
        cols.setdefault(dist[n], []).append(n)

    n_cols = max(cols.keys(), default=0) + 1
    col_spacing = 195.0
    left_pad = 110.0
    width = max(860.0, left_pad * 2 + max(n_cols - 1, 1) * col_spacing)
    height = 460.0

    pos: dict[str, tuple[float, float]] = {}
    mid_y = height * 0.48
    for c_idx, nodes_in_col in sorted(cols.items()):
        x = left_pad + c_idx * col_spacing
        priority = {
            "col": 0, "bp_node": 0, "ps_node": 0, "sum_node": 0, "det_node": 0,
            "in_node": 1, "base": 1, "out": 1, "emit": 2,
        }
        nodes_in_col.sort(key=lambda n: (priority.get(n, 1), n))
        k = len(nodes_in_col)
        for j, node in enumerate(nodes_in_col):
            if k == 1:
                y = mid_y + (-18.0 if c_idx % 2 == 1 and node not in (in_node, "out") else 0.0)
            else:
                span = min(175.0, 95.0 * (k - 1))
                y = (mid_y - span / 2.0) + j * (span / max(k - 1, 1))
            pos[node] = (x, y)

    pos["0"] = (width * 0.5, height - 48.0)
    for s in circuit.dc_supplies():
        pos[s.pos_node] = (width * 0.5, 48.0)

    return pos, width, height


def _draw_passive_symbol(
    kind: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str,
    color: str,
    badge: str | None = None,
    label_side: int = 1,
) -> str:
    """Draw resistor, capacitor, or inductor between (x1, y1) and (x2, y2)."""
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return ""
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5

    sym_half = min(20.0, length * 0.28)
    sx1, sy1 = mx - ux * sym_half, my - uy * sym_half
    sx2, sy2 = mx + ux * sym_half, my + uy * sym_half

    parts = [
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{sx1:.1f}" y2="{sy1:.1f}" stroke="{color}" stroke-width="2" />',
        f'<line x1="{sx2:.1f}" y1="{sy2:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="2" />',
    ]

    if kind == "R":
        pts = [f"{sx1:.1f},{sy1:.1f}"]
        steps = 6
        for i in range(1, steps):
            t = i / steps
            bx = sx1 + (sx2 - sx1) * t
            by = sy1 + (sy2 - sy1) * t
            amp = 6.5 if i % 2 == 1 else -6.5
            pts.append(f"{bx + px * amp:.1f},{by + py * amp:.1f}")
        pts.append(f"{sx2:.1f},{sy2:.1f}")
        parts.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2.1" stroke-linejoin="round" />'
        )
    elif kind == "C":
        gap = 3.8
        p1x, p1y = mx - ux * gap, my - uy * gap
        p2x, p2y = mx + ux * gap, my + uy * gap
        parts.append(
            f'<line x1="{sx1:.1f}" y1="{sy1:.1f}" x2="{p1x:.1f}" y2="{p1y:.1f}" stroke="{color}" stroke-width="2" />'
        )
        parts.append(
            f'<line x1="{p2x:.1f}" y1="{p2y:.1f}" x2="{sx2:.1f}" y2="{sy2:.1f}" stroke="{color}" stroke-width="2" />'
        )
        parts.append(
            f'<line x1="{p1x - px*9.5:.1f}" y1="{p1y - py*9.5:.1f}" x2="{p1x + px*9.5:.1f}" y2="{p1y + py*9.5:.1f}" stroke="{color}" stroke-width="2.6" />'
        )
        parts.append(
            f'<line x1="{p2x - px*9.5:.1f}" y1="{p2y - py*9.5:.1f}" x2="{p2x + px*9.5:.1f}" y2="{p2y + py*9.5:.1f}" stroke="{color}" stroke-width="2.6" />'
        )
    elif kind == "L":
        n_coils = 4
        seg = (2.0 * sym_half) / n_coils
        d_cmds = [f"M {sx1:.1f} {sy1:.1f}"]
        for i in range(n_coils):
            cx1 = sx1 + ux * (i * seg + seg * 0.25) + px * 10.5
            cy1 = sy1 + uy * (i * seg + seg * 0.25) + py * 10.5
            cx2 = sx1 + ux * (i * seg + seg * 0.75) + px * 10.5
            cy2 = sy1 + uy * (i * seg + seg * 0.75) + py * 10.5
            ex = sx1 + ux * ((i + 1) * seg)
            ey = sy1 + uy * ((i + 1) * seg)
            d_cmds.append(f"C {cx1:.1f} {cy1:.1f}, {cx2:.1f} {cy2:.1f}, {ex:.1f} {ey:.1f}")
        parts.append(
            f'<path d="{" ".join(d_cmds)}" fill="none" stroke="{color}" stroke-width="2.1" />'
        )

    tag_text = f"{label} ({badge})" if badge else label
    if abs(dx) < abs(dy) * 0.8:
        # Vertical wire: place label neatly beside or below-right, alternating sides if crowded
        lx = mx + (12.0 if label_side >= 0 else -12.0)
        ly = my + 4.0
        anchor = "start" if label_side >= 0 else "end"
    else:
        lx = mx
        ly = my - (13.0 if label_side >= 0 else -20.0)
        anchor = "middle"

    parts.append(
        f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
        f'font-family="ui-monospace, monospace" font-size="10.5" font-weight="600" fill="{color}">{_esc(tag_text)}</text>'
    )
    return "\n".join(parts)


def render_circuit_svg(
    circuit: GenericCircuit,
    title: str = "Circuit Schematic",
    changed_parts: dict[str, str] | None = None,
) -> str:
    """Render a GenericCircuit to an inline SVG schematic diagram with true parallel branches."""
    changed_parts = changed_parts or {}
    pos, width, height = _compute_layout(circuit)
    supply_nodes = {s.pos_node for s in circuit.dc_supplies()}
    rail_nodes = {"0", *supply_nodes}

    elements: list[str] = []
    elements.append(f'<rect x="0" y="0" width="{width:.0f}" height="{height:.0f}" rx="12" fill="#0f172a" stroke="#1e293b" />')
    elements.append(
        f'<text x="16" y="24" font-family="system-ui, sans-serif" font-size="13" font-weight="700" fill="#e2e8f0">{_esc(title)}</text>'
    )

    # Power & Ground bus rails
    gnd_y = pos["0"][1]
    elements.append(f'<line x1="60" y1="{gnd_y:.1f}" x2="{width-60:.1f}" y2="{gnd_y:.1f}" stroke="#475569" stroke-width="2.2" />')
    elements.append(f'<text x="20" y="{gnd_y+4:.1f}" font-family="ui-monospace, monospace" font-size="11" fill="#94a3b8">GND (0)</text>')

    for s in circuit.dc_supplies():
        vy = pos[s.pos_node][1]
        elements.append(f'<line x1="60" y1="{vy:.1f}" x2="{width-60:.1f}" y2="{vy:.1f}" stroke="#ef4444" stroke-width="2" stroke-dasharray="6 3" />')
        elements.append(
            f'<text x="18" y="{vy+4:.1f}" font-family="ui-monospace, monospace" font-size="11" font-weight="700" fill="#f87171">{_esc(s.name)} ({_esc(s.raw_spec)})</text>'
        )

    def color_for(part_name: str, default_color: str = "#38bdf8") -> tuple[str, str | None]:
        st = changed_parts.get(part_name)
        if st == "added":
            return "#10b981", "NEW"
        if st == "swapped":
            return "#f59e0b", "SWAPPED"
        if st == "changed":
            return "#f59e0b", "TUNED"
        return default_color, None

    # Group ALL passive branches AND parallel extras by unordered node pair {na, nb}
    # so any components sharing endpoints are drawn cleanly SIDE-BY-SIDE IN PARALLEL!
    # Entry tuple: (chain_list, is_extra_parallel)
    grouped_branches: dict[tuple[str, str], list[tuple[str, str, list[tuple[str, str, float]], bool]]] = defaultdict(list)

    for p in circuit.passives:
        key = tuple(sorted((p.node_a, p.node_b)))
        chain = [(p.name, p.kind, p.value), *p.series_extras]
        grouped_branches[key].append((p.node_a, p.node_b, chain, False))

    for cname, ckind, na, nb, cval in circuit.parallels:
        key = tuple(sorted((na, nb)))
        grouped_branches[key].append((na, nb, [(cname, ckind, cval)], True))

    for pair_key, branches in grouped_branches.items():
        k = len(branches)
        for b_idx, (na, nb, chain, is_par_extra) in enumerate(branches):
            na_is_rail = na in rail_nodes
            nb_is_rail = nb in rail_nodes

            if na_is_rail or nb_is_rail:
                # Vertical parallel group between a signal node and GND/VCC rail
                sig_node = nb if na_is_rail else na
                rail_node = na if na_is_rail else nb
                sx, sy = pos.get(sig_node, (width * 0.5, height * 0.5))
                ry = pos[rail_node][1]

                # Spread parallel vertical branches horizontally side-by-side
                spacing_x = 68.0
                dx_off = (b_idx - (k - 1) / 2.0) * spacing_x
                bx = sx + dx_off
                tap_y = sy + (18.0 if ry > sy else -18.0)

                wire_col = "#10b981" if is_par_extra else "#64748b"
                if abs(dx_off) > 1.0:
                    # Horizontal tap from signal node to parallel column + junction dot
                    elements.append(f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{bx:.1f}" y2="{sy:.1f}" stroke="{wire_col}" stroke-width="1.8" />')
                    elements.append(f'<line x1="{bx:.1f}" y1="{sy:.1f}" x2="{bx:.1f}" y2="{tap_y:.1f}" stroke="{wire_col}" stroke-width="1.8" />')
                    elements.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="3.2" fill="#e2e8f0" />')
                    elements.append(f'<circle cx="{bx:.1f}" cy="{ry:.1f}" r="3.0" fill="#94a3b8" />')
                else:
                    tap_y = sy

                y_start = tap_y if not na_is_rail else ry
                y_end = ry if not na_is_rail else tap_y
                n_seg = len(chain)
                label_side = -1 if (b_idx == 0 and k > 1) else 1
                for s_idx, (cname, ckind, cval) in enumerate(chain):
                    t0 = s_idx / n_seg
                    t1 = (s_idx + 1) / n_seg
                    seg_y1 = y_start + (y_end - y_start) * t0
                    seg_y2 = y_start + (y_end - y_start) * t1
                    default_c = "#10b981" if is_par_extra else "#38bdf8"
                    col, badge = color_for(cname, default_c)
                    if is_par_extra and not badge:
                        badge = "PAR"
                    elements.append(
                        _draw_passive_symbol(
                            ckind,
                            bx,
                            seg_y1,
                            bx,
                            seg_y2,
                            f"{cname}: {format_eng(cval)}",
                            col,
                            badge,
                            label_side=label_side,
                        )
                    )
            else:
                # Signal-to-signal group: spread parallel branches perpendicularly with neat stubs
                ax, ay = pos.get(na, (width * 0.5, height * 0.5))
                bx, by = pos.get(nb, (width * 0.5, height * 0.5))
                dx, dy = bx - ax, by - ay
                L = max(math.hypot(dx, dy), 1e-3)
                px, py = -dy / L, dx / L

                # Keep first branch straight (offset 0) if k==1, or symmetric/stepped offsets if parallel
                if k == 1:
                    offset = 0.0
                else:
                    # Place primary branch on center or slightly offset, parallel ones cleanly spaced
                    offset = (b_idx - (k - 1) / 2.0) * 48.0

                stub = 16.0
                ux, uy = dx / L, dy / L
                p1x = ax + ux * stub + px * offset
                p1y = ay + uy * stub + py * offset
                p2x = bx - ux * stub + px * offset
                p2y = by - uy * stub + py * offset

                wire_col = "#10b981" if is_par_extra else "#64748b"
                if abs(offset) > 1.0:
                    elements.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{p1x:.1f}" y2="{p1y:.1f}" stroke="{wire_col}" stroke-width="1.7" />')
                    elements.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{p2x:.1f}" y2="{p2y:.1f}" stroke="{wire_col}" stroke-width="1.7" />')
                    elements.append(f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="3.2" fill="#e2e8f0" />')
                    elements.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="3.2" fill="#e2e8f0" />')
                else:
                    p1x, p1y, p2x, p2y = ax, ay, bx, by

                n_seg = len(chain)
                lbl_side = -1 if offset > 0 else 1
                for s_idx, (cname, ckind, cval) in enumerate(chain):
                    t0 = s_idx / n_seg
                    t1 = (s_idx + 1) / n_seg
                    sx1 = p1x + (p2x - p1x) * t0
                    sy1 = p1y + (p2y - p1y) * t0
                    sx2 = p1x + (p2x - p1x) * t1
                    sy2 = p1y + (p2y - p1y) * t1
                    default_c = "#10b981" if is_par_extra else "#38bdf8"
                    col, badge = color_for(cname, default_c)
                    if is_par_extra and not badge:
                        badge = "PAR"
                    elements.append(
                        _draw_passive_symbol(
                            ckind,
                            sx1,
                            sy1,
                            sx2,
                            sy2,
                            f"{cname}: {format_eng(cval)}",
                            col,
                            badge,
                            label_side=lbl_side,
                        )
                    )

    # Draw active devices (Diodes, BJTs, MOSFETs, JFETs)
    for a in circuit.actives:
        col, badge = color_for(a.name, "#c084fc")
        if a.kind == "D":
            x1, y1 = pos[a.nodes[0]]
            x2, y2 = pos[a.nodes[1]]
            mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            dx, dy = x2 - x1, y2 - y1
            L = max(math.hypot(dx, dy), 1e-3)
            ux, uy = dx / L, dy / L
            px, py = -uy, ux
            elements.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="2" />')
            tri = (
                f"{mx - ux*9 + px*8:.1f},{my - uy*9 + py*8:.1f} "
                f"{mx - ux*9 - px*8:.1f},{my - uy*9 - py*8:.1f} "
                f"{mx + ux*9:.1f},{my + uy*9:.1f}"
            )
            elements.append(f'<polygon points="{tri}" fill="{col}" />')
            elements.append(
                f'<line x1="{mx + ux*9 - px*8:.1f}" y1="{my + uy*9 - py*8:.1f}" '
                f'x2="{mx + ux*9 + px*8:.1f}" y2="{my + uy*9 + py*8:.1f}" stroke="{col}" stroke-width="2.5" />'
            )
            lbl = f"{a.name}: {a.model}" + (f" ({badge})" if badge else "")
            elements.append(f'<text x="{mx:.1f}" y="{my-15:.1f}" text-anchor="middle" font-family="ui-monospace, monospace" font-size="11" font-weight="700" fill="{col}">{_esc(lbl)}</text>')
        else:
            c_xy = pos[a.nodes[0]]
            b_xy = pos[a.nodes[1]]
            e_xy = pos[a.nodes[2]]
            cx = (b_xy[0] + c_xy[0] + e_xy[0]) / 3.0 + 22.0
            cy = (c_xy[1] + b_xy[1] + e_xy[1]) / 3.0
            elements.append(f'<line x1="{b_xy[0]:.1f}" y1="{b_xy[1]:.1f}" x2="{cx-16:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2" />')
            elements.append(f'<line x1="{c_xy[0]:.1f}" y1="{c_xy[1]:.1f}" x2="{cx:.1f}" y2="{cy-14:.1f}" stroke="{col}" stroke-width="2" />')
            elements.append(f'<line x1="{e_xy[0]:.1f}" y1="{e_xy[1]:.1f}" x2="{cx:.1f}" y2="{cy+14:.1f}" stroke="{col}" stroke-width="2" />')
            elements.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="20" fill="#1e293b" stroke="{col}" stroke-width="2.2" />')
            elements.append(f'<line x1="{cx-7:.1f}" y1="{cy-10:.1f}" x2="{cx-7:.1f}" y2="{cy+10:.1f}" stroke="{col}" stroke-width="2.8" />')
            elements.append(f'<line x1="{cx-7:.1f}" y1="{cy-5:.1f}" x2="{cx+7:.1f}" y2="{cy-14:.1f}" stroke="{col}" stroke-width="2" />')
            elements.append(f'<line x1="{cx-7:.1f}" y1="{cy+5:.1f}" x2="{cx+7:.1f}" y2="{cy+14:.1f}" stroke="{col}" stroke-width="2" />')
            lbl = f"{a.name}[{a.kind}]: {a.model}" + (f" ({badge})" if badge else "")
            elements.append(f'<text x="{cx+26:.1f}" y="{cy+4:.1f}" font-family="ui-monospace, monospace" font-size="11" font-weight="700" fill="{col}">{_esc(lbl)}</text>')

    # Voltage Shifter block
    for sh in circuit.shifters:
        if sh.shifter.mode == "none":
            continue
        tx, ty = pos[sh.target_node]
        sh_name = f"shifter_{sh.target_node}"
        col, _ = color_for(sh_name, "#10b981")
        bx, by = tx - 74.0, ty - 66.0
        elements.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="148" height="34" rx="6" fill="#064e3b" fill-opacity="0.7" stroke="{col}" stroke-width="1.6" stroke-dasharray="4 2" />')
        elements.append(f'<line x1="{tx:.1f}" y1="{by+34:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{col}" stroke-width="1.6" stroke-dasharray="3 2" />')
        elements.append(f'<text x="{bx+74:.1f}" y="{by+14:.1f}" text-anchor="middle" font-family="ui-monospace, monospace" font-size="10" font-weight="700" fill="#a7f3d0">V-SHIFTER: {_esc(sh.shifter.mode)}</text>')
        elements.append(f'<text x="{bx+74:.1f}" y="{by+27:.1f}" text-anchor="middle" font-family="ui-monospace, monospace" font-size="9" fill="#d1fae5">{_esc(sh.shifter.summary()[:25])}</text>')

    # Signal node dots & labels
    in_node = circuit.input_source().pos_node
    for node, (nx, ny) in pos.items():
        if node in rail_nodes:
            continue
        fill = "#22c55e" if node == in_node else ("#f43f5e" if node == "out" else "#e2e8f0")
        elements.append(f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="4.5" fill="{fill}" stroke="#0f172a" stroke-width="1.5" />')
        elements.append(
            f'<text x="{nx:.1f}" y="{ny-10:.1f}" text-anchor="middle" font-family="ui-monospace, monospace" font-size="10.5" font-weight="700" fill="{fill}">{_esc(node)}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'style="width:100%;height:auto;max-height:460px;display:block;">'
        + "\n".join(elements)
        + "</svg>"
    )
