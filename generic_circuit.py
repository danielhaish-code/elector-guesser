"""Generic SPICE schematic parser, compiler, and evolutionary mutators."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import copy
import math
import os
import random
import re

from circuit_genome import (
    HIGH_POWER_TRANSISTOR_MODELS,
    SHIFTER_MODES,
    SIZE_WEIGHTS,
    TRANSISTOR_MODELS,
    TRANSISTOR_SPECS,
    VALUE_BOUNDS,
    VoltageShifter,
    format_eng,
)

DIODE_MODELS = ("1N5711", "1N4148")

_SPICE_SCALE = {
    "t": 1e12,
    "g": 1e9,
    "meg": 1e6,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}
_VAL_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)([a-zA-Z]*)$")


def parse_spice_value(token: str) -> float:
    """Parse a SPICE numeric value token like '2.2k', '10u', '1.5Meg', or '4.7e-6'."""
    m = _VAL_RE.match(token.strip())
    if not m:
        raise ValueError(f"Cannot parse SPICE value: {token!r}")
    num = float(m.group(1))
    suffix = m.group(2).lower()
    if not suffix:
        return num
    for prefix, mult in _SPICE_SCALE.items():
        if suffix.startswith(prefix):
            return num * mult
    raise ValueError(f"Unknown SPICE unit suffix {suffix!r} in {token!r}")


def _unwrap_spice_lines(text: str) -> list[str]:
    """Join SPICE '+' continuation lines and drop comments/control directives."""
    joined: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("*"):
            continue
        if s.startswith("+") and joined:
            joined[-1] = joined[-1] + " " + s[1:].strip()
        else:
            joined.append(s)
    return joined


@dataclass
class SpiceSource:
    name: str
    pos_node: str
    neg_node: str
    raw_spec: str
    is_input: bool = False
    dc_volts: float | None = None


@dataclass
class PassivePart:
    name: str
    kind: str  # "R", "C", "L"
    node_a: str
    node_b: str
    value: float
    fixed: bool = False
    series_extras: list[tuple[str, str, float]] = field(default_factory=list)  # (name, kind, val)

    def clamp(self) -> None:
        lo, hi = VALUE_BOUNDS[self.kind]
        self.value = min(max(self.value, lo), hi)


@dataclass
class ActivePart:
    name: str
    kind: str  # "D", "Q", "M", "J"
    nodes: tuple[str, ...]
    model: str


@dataclass
class CouplingPart:
    name: str
    l1: str
    l2: str
    coupling: float


@dataclass
class ShifterAttachment:
    target_node: str
    supply_node: str
    shifter: VoltageShifter = field(default_factory=VoltageShifter)


@dataclass
class GenericCircuit:
    """Generic parsed SPICE circuit schematic ready for simulation & GA evolution."""

    title: str
    source_dir: Path
    includes: list[str]
    inline_models: list[str]
    sources: list[SpiceSource]
    passives: list[PassivePart]
    actives: list[ActivePart]
    couplings: list[CouplingPart] = field(default_factory=list)
    parallels: list[tuple[str, str, str, str, float]] = field(default_factory=list)  # (name, kind, n_a, n_b, val)
    shifters: list[ShifterAttachment] = field(default_factory=list)
    last_op: str = "seed"

    @classmethod
    def from_cir(
        cls,
        cir_path: str | Path,
        in_source_name: str | None = None,
        fixed_parts: set[str] | None = None,
    ) -> GenericCircuit:
        """Parse any standard SPICE .cir schematic file."""
        p = Path(cir_path).resolve()
        fixed_set = {x.lower() for x in (fixed_parts or {"r_src", "r_load"})}
        lines = _unwrap_spice_lines(p.read_text(encoding="utf-8", errors="ignore"))

        title = "Evolved Circuit"
        raw_text_lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        if raw_text_lines and raw_text_lines[0].startswith("*"):
            title = raw_text_lines[0].lstrip("* ").strip() or title

        includes: list[str] = []
        inline_models: list[str] = []
        sources: list[SpiceSource] = []
        passives: list[PassivePart] = []
        actives: list[ActivePart] = []
        couplings: list[CouplingPart] = []

        in_control = False
        for line in lines:
            low = line.lower()
            if low.startswith(".control"):
                in_control = True
                continue
            if low.startswith(".endc"):
                in_control = False
                continue
            if in_control:
                continue
            if low.startswith(".end") or low.startswith(".tran") or low.startswith(".op") or low.startswith(".noise") or low.startswith(".ac"):
                continue
            if low.startswith(".include") or low.startswith(".lib"):
                toks = line.split(None, 1)
                if len(toks) == 2:
                    inc = toks[1].strip().strip('"').strip("'")
                    inc_abs = (p.parent / inc).resolve()
                    includes.append(str(inc_abs))
                continue
            if low.startswith(".model"):
                inline_models.append(line)
                continue
            if low.startswith("."):
                continue

            toks = line.split()
            name = toks[0]
            head = name[0].upper()

            if head == "V" and len(toks) >= 4:
                pos, neg = toks[1], toks[2]
                spec = " ".join(toks[3:])
                dc_val = None
                m_dc = re.search(r"\bDC\s+([+-]?[\d.eE+-]+[a-zA-Z]*)", spec, re.IGNORECASE)
                if m_dc:
                    try:
                        dc_val = parse_spice_value(m_dc.group(1))
                    except ValueError:
                        dc_val = None
                elif len(toks) == 4:
                    try:
                        dc_val = parse_spice_value(toks[3])
                    except ValueError:
                        dc_val = None

                is_sig = False
                if in_source_name:
                    is_sig = name.lower() == in_source_name.lower()
                else:
                    spec_u = spec.upper()
                    if any(k in spec_u for k in ("PWL", "SIN", "PULSE", "AC", "{{")) or name.lower() in ("v_in", "vin", "v_fm", "vfm"):
                        is_sig = True
                sources.append(SpiceSource(name, pos, neg, spec, is_input=is_sig, dc_volts=dc_val))
            elif head in ("R", "C", "L") and len(toks) >= 4:
                val = parse_spice_value(toks[3])
                is_fixed = name.lower() in fixed_set
                passives.append(PassivePart(name, head, toks[1], toks[2], val, fixed=is_fixed))
            elif head == "D" and len(toks) >= 4:
                actives.append(ActivePart(name, "D", (toks[1], toks[2]), toks[3]))
            elif head == "Q" and len(toks) >= 5:
                actives.append(ActivePart(name, "Q", (toks[1], toks[2], toks[3]), toks[4]))
            elif head == "M" and len(toks) >= 6:
                actives.append(ActivePart(name, "M", (toks[1], toks[2], toks[3], toks[4]), toks[5]))
            elif head == "J" and len(toks) >= 5:
                actives.append(ActivePart(name, "J", (toks[1], toks[2], toks[3]), toks[4]))
            elif head == "K" and len(toks) >= 4:
                couplings.append(CouplingPart(name, toks[1], toks[2], float(toks[3])))

        if not any(s.is_input for s in sources) and sources:
            sources[-1].is_input = True

        return cls(
            title=title,
            source_dir=p.parent,
            includes=includes,
            inline_models=inline_models,
            sources=sources,
            passives=passives,
            actives=actives,
            couplings=couplings,
        )

    def clone(self) -> GenericCircuit:
        return copy.deepcopy(self)

    def dc_supplies(self) -> list[SpiceSource]:
        return [s for s in self.sources if not s.is_input]

    def input_source(self) -> SpiceSource:
        for s in self.sources:
            if s.is_input:
                return s
        raise ValueError("No input voltage source found in schematic")

    def signal_nodes(self) -> list[str]:
        """Return all non-ground, non-DC-supply-only signal nodes."""
        supply_nodes = {s.pos_node for s in self.dc_supplies()}
        in_node = self.input_source().pos_node
        nodes: set[str] = set()
        for p in self.passives:
            nodes.add(p.node_a)
            nodes.add(p.node_b)
        for a in self.actives:
            nodes.update(a.nodes)
        for _, _, na, nb, _ in self.parallels:
            nodes.add(na)
            nodes.add(nb)
        return sorted(n for n in nodes if n != "0" and n not in supply_nodes and n != in_node)

    def size_score(self) -> float:
        score = 0.0
        for p in self.passives:
            score += SIZE_WEIGHTS[p.kind]
            for _, skind, _ in p.series_extras:
                score += SIZE_WEIGHTS[skind]
        for a in self.actives:
            score += SIZE_WEIGHTS["D" if a.kind == "D" else "Q"]
        for _, kind, _, _, _ in self.parallels:
            score += SIZE_WEIGHTS[kind]
        for sh in self.shifters:
            score += sh.shifter.size_score()
        score += 2.0 * len(self.couplings)
        return score

    def summary_tags(self) -> str:
        parts = [f"{a.name}:{a.model}" for a in self.actives]
        for sh in self.shifters:
            if sh.shifter.mode != "none":
                parts.append(f"sh({sh.target_node})={sh.shifter.mode}")
        if self.parallels:
            parts.append(f"par={len(self.parallels)}")
        n_ser = sum(len(p.series_extras) for p in self.passives)
        if n_ser:
            parts.append(f"ser={n_ser}")
        return ", ".join(parts) if parts else "passive"

    def to_netlist(
        self,
        pwl_spec: str,
        t_step: float,
        t_stop: float,
        out_node: str,
        work_dir: Path,
        run_noise: bool = True,
        temp_c: float = 25.0,
    ) -> str:
        """Compile circuit into a runnable ngspice netlist relative to work_dir."""
        lines = [f"* {self.title}"]
        for inc_abs in self.includes:
            rel = os.path.relpath(inc_abs, work_dir).replace("\\", "/")
            lines.append(f".include {rel}")
        lines.extend(self.inline_models)
        lines.append(f".temp {temp_c:.2f}")
        lines.append("")

        lines.append("* Sources")
        for s in self.sources:
            if s.is_input:
                lines.append(f"{s.name} {s.pos_node} {s.neg_node} DC 0 AC 1 {pwl_spec}")
            else:
                lines.append(f"{s.name} {s.pos_node} {s.neg_node} {s.raw_spec}")

        lines.append("")
        lines.append("* Passive Components & Series Extras")
        for p in self.passives:
            chain = [(p.name, p.kind, p.value), *p.series_extras]
            for idx, (cname, ckind, cval) in enumerate(chain):
                na = p.node_a if idx == 0 else f"{p.name}_s{idx}"
                nb = p.node_b if idx == len(chain) - 1 else f"{p.name}_s{idx + 1}"
                lines.append(f"{cname} {na} {nb} {cval:.6e}")
                if idx > 0 and chain[idx - 1][1] == "C" and ckind == "C":
                    lines.append(f"R_bleed_{p.name}_{idx} {na} 0 10Meg")

        lines.append("")
        lines.append("* Active Devices")
        for a in self.actives:
            if a.kind == "Q":
                lines.append(f"{a.name} {a.nodes[0]} {a.nodes[1]} {a.nodes[2]} {a.model}")
            elif a.kind == "M":
                lines.append(f"{a.name} {a.nodes[0]} {a.nodes[1]} {a.nodes[2]} {a.nodes[3]} {a.model}")
            elif a.kind == "J":
                lines.append(f"{a.name} {a.nodes[0]} {a.nodes[1]} {a.nodes[2]} {a.model}")
            elif a.kind == "D":
                lines.append(f"{a.name} {a.nodes[0]} {a.nodes[1]} {a.model}")

        if self.couplings:
            lines.append("")
            lines.append("* Transformer Couplings")
            for k in self.couplings:
                lines.append(f"{k.name} {k.l1} {k.l2} {k.coupling:.5f}")

        if self.shifters:
            lines.append("")
            lines.append("* Voltage Shifters")
            for sh_idx, sh in enumerate(self.shifters, start=1):
                lines.extend(
                    _render_shifter_lines(sh_idx, sh.target_node, sh.supply_node, sh.shifter)
                )

        if self.parallels:
            lines.append("")
            lines.append("* Added Parallel Capacitors / Inductors")
            for cname, _, na, nb, cval in self.parallels:
                lines.append(f"{cname} {na} {nb} {cval:.6e}")

        # Build DC power expression across all DC voltage supplies
        dc_sups = self.dc_supplies()
        if dc_sups:
            terms = []
            for source in dc_sups:
                voltage = (
                    f"v({source.pos_node})"
                    if source.neg_node.lower() == "0"
                    else f"(v({source.pos_node}) - v({source.neg_node}))"
                )
                terms.append(f"(-{voltage} * i({source.name.lower()}))")
            pwr_terms = " + ".join(terms)
        else:
            pwr_terms = "0"

        in_src_name = self.input_source().name.lower()
        in_node = self.input_source().pos_node

        lines.extend(
            [
                "",
                ".control",
                "set wr_vecnames",
                "set wr_singlescale",
                "option numdgt=7",
                "op",
                f"let p_supply = {pwr_terms}",
                "wrdata op_metrics.txt p_supply",
            ]
        )
        if run_noise:
            lines.extend(
                [
                    f"noise v({out_node}) {in_src_name} dec 15 20 20k",
                    "setplot noise2",
                    "wrdata noise_metrics.txt onoise_total",
                ]
            )
        lines.extend(
            [
                f"tran {t_step:.9e} {t_stop:.9e} 0 {t_step:.9e}",
                f"wrdata tran_out.txt v({in_node}) v({out_node})",
                f"let p_supply_tran = {pwr_terms}",
                f"meas tran p_avg AVG p_supply_tran from={t_stop * 0.5:.9e} to={t_stop:.9e}",
            ]
        )
        for index, active in enumerate(self.actives):
            if active.kind != "Q":
                continue
            power_vector = f"p_transistor_{index}"
            collector, _, emitter = active.nodes
            lines.extend(
                [
                    f"let {power_vector} = abs(v({collector},{emitter}) * @{active.name.lower()}[ic])",
                    f"meas tran {power_vector}_avg AVG {power_vector} from={t_stop * 0.5:.9e} to={t_stop:.9e}",
                ]
            )
        lines.extend(["quit", ".endc", ".end"])
        return "\n".join(lines)

    def format_diagram(self) -> str:
        lines = [f"Schematic: {self.title}"]
        if self.actives:
            lines.append("Active Devices:")
            for a in self.actives:
                lines.append(f"  {a.name} [{a.kind}] nodes={a.nodes} model={a.model}")
        if self.shifters:
            lines.append("Voltage Shifters:")
            for sh in self.shifters:
                lines.append(f"  ({sh.target_node} <- {sh.supply_node}): {sh.shifter.summary()}")
        lines.append("Passive Branches:")
        for p in self.passives:
            chain = [(p.name, p.kind, p.value), *p.series_extras]
            chain_str = " -- ".join(f"[{n}: {format_eng(v)}]" for n, _, v in chain)
            lines.append(f"  {p.node_a:>8} -- {chain_str} -- {p.node_b}")
        if self.parallels:
            lines.append("Parallel Elements:")
            for cname, _, na, nb, cval in self.parallels:
                lines.append(f"  {na:>8} || [{cname}: {format_eng(cval)}] || {nb}")
        return "\n".join(lines)


def _render_shifter_lines(
    idx: int, target_node: str, supply_node: str, sh: VoltageShifter
) -> list[str]:
    if sh.mode == "none":
        return []
    if sh.mode == "up_divider":
        return [
            f"R_sh{idx}_top {supply_node} {target_node} {sh.r_top:.6e}",
            f"R_sh{idx}_bot {target_node} 0 {sh.r_bot:.6e}",
        ]
    if sh.mode == "down_divider":
        return [f"R_sh{idx}_bot {target_node} 0 {sh.r_bot:.6e}"]
    if sh.mode == "diode_up":
        ref = f"sh{idx}_ref"
        lines = [f"R_sh{idx}_top {supply_node} {ref} {sh.r_top:.6e}"]
        for d in range(sh.n_diodes):
            na = ref if d == 0 else f"sh{idx}_d{d}"
            nb = "0" if d == sh.n_diodes - 1 else f"sh{idx}_d{d + 1}"
            lines.append(f"D_sh{idx}_{d + 1} {na} {nb} 1N4148")
        lines.append(f"R_sh{idx}_iso {ref} {target_node} {sh.r_iso:.6e}")
        return lines
    return []


def _median_value(circuit: GenericCircuit, kind: str, default: float) -> float:
    vals = [p.value for p in circuit.passives if p.kind == kind]
    if not vals:
        return default
    vals.sort()
    return vals[len(vals) // 2]


def mutate_values(circuit: GenericCircuit, rng: random.Random, prob: float = 0.45, sigma: float = 0.30) -> None:
    """Scale passive R/C/L values, transformer coupling, and shifter resistors."""
    mutated = False
    for p in circuit.passives:
        if not p.fixed and rng.random() < prob:
            p.value *= math.exp(rng.gauss(0.0, sigma))
            p.clamp()
            mutated = True
        for idx, (sname, skind, sval) in enumerate(p.series_extras):
            if rng.random() < prob:
                lo, hi = VALUE_BOUNDS[skind]
                new_val = min(max(sval * math.exp(rng.gauss(0.0, sigma)), lo), hi)
                p.series_extras[idx] = (sname, skind, new_val)
                mutated = True

    for idx, (cname, ckind, na, nb, cval) in enumerate(circuit.parallels):
        if rng.random() < prob:
            lo, hi = VALUE_BOUNDS[ckind]
            new_val = min(max(cval * math.exp(rng.gauss(0.0, sigma)), lo), hi)
            circuit.parallels[idx] = (cname, ckind, na, nb, new_val)
            mutated = True

    for k in circuit.couplings:
        if rng.random() < prob:
            k.coupling = min(max(k.coupling + rng.gauss(0.0, 0.08), 0.1), 0.999)
            mutated = True

    for sh in circuit.shifters:
        if sh.shifter.mode != "none" and rng.random() < prob:
            sh.shifter.r_top *= math.exp(rng.gauss(0.0, sigma))
            sh.shifter.r_bot *= math.exp(rng.gauss(0.0, sigma))
            sh.shifter.r_iso *= math.exp(rng.gauss(0.0, sigma))
            sh.shifter.clamp()
            mutated = True

    if not mutated:
        mutable = [p for p in circuit.passives if not p.fixed]
        if mutable:
            p = rng.choice(mutable)
            p.value *= math.exp(rng.gauss(0.0, sigma))
            p.clamp()


def mutate_add_parallel_cap(circuit: GenericCircuit, rng: random.Random) -> None:
    if len(circuit.parallels) >= 6:
        return
    mutable = [p for p in circuit.passives if not p.fixed]
    if mutable and rng.random() < 0.65:
        p = rng.choice(mutable)
        na, nb = p.node_a, p.node_b
    else:
        nodes = circuit.signal_nodes()
        if not nodes:
            return
        na, nb = rng.choice(nodes), "0"
    c_med = _median_value(circuit, "C", 1e-6)
    val = c_med * (10.0 ** rng.uniform(-2.5, 1.5))
    lo, hi = VALUE_BOUNDS["C"]
    val = min(max(val, lo), hi)
    used = {x[0] for x in circuit.parallels}
    i = 1
    while f"C_par_{i}" in used:
        i += 1
    circuit.parallels.append((f"C_par_{i}", "C", na, nb, val))


def mutate_add_inductor(circuit: GenericCircuit, rng: random.Random) -> None:
    l_med = _median_value(circuit, "L", 1e-4)
    val = l_med * (10.0 ** rng.uniform(-1.5, 1.5))
    lo, hi = VALUE_BOUNDS["L"]
    val = min(max(val, lo), hi)

    mutable = [p for p in circuit.passives if not p.fixed and len(p.series_extras) < 2]
    if mutable and rng.random() < 0.50:
        p = rng.choice(mutable)
        used = {x[0] for x in p.series_extras}
        i = 1
        while f"L_ser_{p.name}_{i}" in used:
            i += 1
        p.series_extras.append((f"L_ser_{p.name}_{i}", "L", val))
        return

    if len(circuit.parallels) < 6:
        # Place parallel inductor across a non-supply passive branch or signal node to ground
        supply_nodes = {s.pos_node for s in circuit.dc_supplies()}
        safe_branches = [
            p for p in mutable
            if not (p.node_a in supply_nodes and p.node_b == "0")
            and not (p.node_b in supply_nodes and p.node_a == "0")
        ]
        if safe_branches and rng.random() < 0.6:
            br = rng.choice(safe_branches)
            na, nb = br.node_a, br.node_b
        else:
            nodes = circuit.signal_nodes()
            if not nodes:
                return
            na, nb = rng.choice(nodes), "0"
        existing_l = {tuple(sorted((x[2], x[3]))) for x in circuit.parallels if x[1] == "L"}
        if tuple(sorted((na, nb))) in existing_l:
            return
        used = {x[0] for x in circuit.parallels}
        i = 1
        while f"L_par_{i}" in used:
            i += 1
        circuit.parallels.append((f"L_par_{i}", "L", na, nb, val))


def mutate_add_series_resistor(circuit: GenericCircuit, rng: random.Random) -> None:
    mutable = [p for p in circuit.passives if not p.fixed and len(p.series_extras) < 2]
    if not mutable:
        return
    p = rng.choice(mutable)
    r_med = _median_value(circuit, "R", 1e3)
    val = r_med * (10.0 ** rng.uniform(-1.5, 1.0))
    lo, hi = VALUE_BOUNDS["R"]
    val = min(max(val, lo), hi)
    used = {x[0] for x in p.series_extras}
    i = 1
    while f"R_ser_{p.name}_{i}" in used:
        i += 1
    p.series_extras.append((f"R_ser_{p.name}_{i}", "R", val))


def _adapt_shifter_for_transistor(
    circuit: GenericCircuit, active: ActivePart, rng: random.Random
) -> None:
    supplies = circuit.dc_supplies()
    if not supplies or len(active.nodes) < 3:
        return
    supply_node = supplies[0].pos_node
    gate_or_base = active.nodes[1]
    kind = str(TRANSISTOR_SPECS[active.model]["kind"])
    v_on = float(TRANSISTOR_SPECS[active.model]["v_on"])

    # Reuse or create shifter attachment on this gate/base node
    target_sh = None
    for sh in circuit.shifters:
        if sh.target_node == gate_or_base:
            target_sh = sh
            break
    if target_sh is None:
        target_sh = ShifterAttachment(target_node=gate_or_base, supply_node=supply_node)
        circuit.shifters.append(target_sh)

    if kind == "NPN":
        target_sh.shifter = VoltageShifter(mode="none")
    elif kind == "NMOS":
        v_target = v_on + 0.45
        r_bot = 100e3
        r_top = r_bot * (9.0 - v_target) / max(v_target, 0.5)
        target_sh.shifter = VoltageShifter(mode="up_divider", r_top=r_top, r_bot=r_bot)
    elif kind == "NJF":
        target_sh.shifter = VoltageShifter(mode="down_divider", r_bot=100e3)
    target_sh.shifter.clamp()


def mutate_swap_device(circuit: GenericCircuit, rng: random.Random) -> None:
    if not circuit.actives:
        return
    act = rng.choice(circuit.actives)
    if act.kind == "D":
        choices = [m for m in DIODE_MODELS if m != act.model]
        if choices:
            act.model = rng.choice(choices)
        return

    if act.kind in ("Q", "M", "J"):
        choices = [m for m in TRANSISTOR_MODELS if m != act.model]
        if not choices:
            return
        new_model = rng.choice(choices)
        new_kind = str(TRANSISTOR_SPECS[new_model]["kind"])
        c_node, b_node, e_node = act.nodes[0], act.nodes[1], act.nodes[2]
        if new_kind == "NPN":
            act.kind = "Q"
            act.nodes = (c_node, b_node, e_node)
        elif new_kind == "NMOS":
            act.kind = "M"
            act.nodes = (c_node, b_node, e_node, e_node)
        elif new_kind == "NJF":
            act.kind = "J"
            act.nodes = (c_node, b_node, e_node)
        act.model = new_model
        _adapt_shifter_for_transistor(circuit, act, rng)


def upgrade_high_power_transistor(circuit: GenericCircuit, device_name: str) -> bool:
    """Replace one NPN BJT with the gated high-power candidate."""
    active = next(
        (part for part in circuit.actives if part.name.lower() == device_name.lower()),
        None,
    )
    if active is None or active.kind != "Q" or not HIGH_POWER_TRANSISTOR_MODELS:
        return False
    if active.model in HIGH_POWER_TRANSISTOR_MODELS:
        return False

    replacement = HIGH_POWER_TRANSISTOR_MODELS[0]
    model_pattern = re.compile(
        rf"^\s*\.model\s+{re.escape(replacement)}\b", re.IGNORECASE | re.MULTILINE
    )
    model_defined = any(model_pattern.search(line) for line in circuit.inline_models)
    if not model_defined:
        for include in circuit.includes:
            include_path = Path(include)
            if include_path.is_file() and model_pattern.search(
                include_path.read_text(encoding="utf-8", errors="ignore")
            ):
                model_defined = True
                break
    if not model_defined:
        circuit.inline_models.append(
            ".model TIP41C NPN(IS=1E-14 BF=60 VAF=100 IKF=4 XTB=1.5 BR=5 "
            "CJC=300E-12 CJE=700E-12 RB=0.5 RC=0.2 RE=0.1 TF=500E-12 TR=5E-7)"
        )

    active.model = replacement
    circuit.last_op = f"upgrade_to_{replacement}"
    return True


def downgrade_high_power_transistor(
    circuit: GenericCircuit, device_name: str, replacement: str
) -> bool:
    """Restore one high-power BJT to its original lower-power NPN model."""
    active = next(
        (part for part in circuit.actives if part.name.lower() == device_name.lower()),
        None,
    )
    if (
        active is None
        or active.kind != "Q"
        or active.model not in HIGH_POWER_TRANSISTOR_MODELS
        or replacement not in TRANSISTOR_MODELS
        or TRANSISTOR_SPECS[replacement]["kind"] != "NPN"
    ):
        return False
    active.model = replacement
    circuit.last_op = f"downgrade_to_{replacement}"
    return True


def mutate_shifter(circuit: GenericCircuit, rng: random.Random) -> None:
    supplies = circuit.dc_supplies()
    transistors = [a for a in circuit.actives if a.kind in ("Q", "M", "J")]
    if not supplies or not transistors:
        return
    if not circuit.shifters:
        _adapt_shifter_for_transistor(circuit, rng.choice(transistors), rng)
        return
    sh = rng.choice(circuit.shifters)
    if rng.random() < 0.45:
        sh.shifter.mode = rng.choice(SHIFTER_MODES)
    if sh.shifter.mode == "diode_up":
        sh.shifter.n_diodes = rng.randint(1, 5)
    sh.shifter.r_top *= math.exp(rng.gauss(0.0, 0.35))
    sh.shifter.r_bot *= math.exp(rng.gauss(0.0, 0.35))
    sh.shifter.r_iso *= math.exp(rng.gauss(0.0, 0.35))
    sh.shifter.clamp()


def mutate_prune(circuit: GenericCircuit, rng: random.Random) -> None:
    with_extras = [p for p in circuit.passives if p.series_extras]
    if circuit.parallels and (not with_extras or rng.random() < 0.5):
        circuit.parallels.pop(rng.randrange(len(circuit.parallels)))
    elif with_extras:
        p = rng.choice(with_extras)
        p.series_extras.pop(rng.randrange(len(p.series_extras)))


def mutate_generic_circuit(circuit: GenericCircuit, rng: random.Random) -> GenericCircuit:
    """Apply a generic evolutionary mutation to any SPICE circuit."""
    child = circuit.clone()
    has_dc_transistor = bool(child.dc_supplies() and any(a.kind in ("Q", "M", "J") for a in child.actives))

    r = rng.random()
    if r < 0.44:
        mutate_values(child, rng, prob=0.50, sigma=0.30)
        child.last_op = "tune_values"
    elif r < 0.62:
        mutate_add_parallel_cap(child, rng)
        mutate_values(child, rng, prob=0.25, sigma=0.20)
        child.last_op = "add_parallel_capacitor"
    elif r < 0.76:
        mutate_add_inductor(child, rng)
        mutate_values(child, rng, prob=0.25, sigma=0.20)
        child.last_op = "add_inductor"
    elif r < 0.85:
        mutate_add_series_resistor(child, rng)
        mutate_values(child, rng, prob=0.25, sigma=0.20)
        child.last_op = "add_series_resistor"
    elif r < 0.93 and child.actives:
        mutate_swap_device(child, rng)
        child.last_op = "swap_device_type"
    elif r < 0.96 and has_dc_transistor:
        mutate_shifter(child, rng)
        child.last_op = "tune_voltage_shifter"
    else:
        mutate_prune(child, rng)
        mutate_values(child, rng, prob=0.30, sigma=0.20)
        child.last_op = "prune_and_tune"
    return child


def diff_circuits(before: GenericCircuit, after: GenericCircuit) -> list[dict]:
    """Compute a structured, AI-readable list of component & topology changes."""
    changes: list[dict] = []

    before_passives = {p.name: p for p in before.passives}
    for pa in after.passives:
        pb = before_passives.get(pa.name)
        if pb is not None:
            rel_diff = abs(pa.value - pb.value) / max(abs(pb.value), 1e-18)
            if rel_diff > 0.01:
                changes.append(
                    {
                        "type": "value_change",
                        "part": pa.name,
                        "kind": pa.kind,
                        "from": format_eng(pb.value),
                        "to": format_eng(pa.value),
                        "summary": f"Changed {pa.name} ({pa.node_a}–{pa.node_b}): {format_eng(pb.value)} -> {format_eng(pa.value)}",
                    }
                )
            b_ser = {x[0]: x for x in pb.series_extras}
            a_ser = {x[0]: x for x in pa.series_extras}
            for sname, (__, skind, sval) in a_ser.items():
                if sname not in b_ser:
                    changes.append(
                        {
                            "type": "add_series",
                            "part": sname,
                            "kind": skind,
                            "branch": pa.name,
                            "to": format_eng(sval),
                            "summary": f"Inserted series {skind} {sname} ({format_eng(sval)}) on {pa.name} ({pa.node_a}–{pa.node_b})",
                        }
                    )
                else:
                    old_v = b_ser[sname][2]
                    if abs(sval - old_v) / max(abs(old_v), 1e-18) > 0.01:
                        changes.append(
                            {
                                "type": "value_change",
                                "part": sname,
                                "kind": skind,
                                "from": format_eng(old_v),
                                "to": format_eng(sval),
                                "summary": f"Changed series {sname}: {format_eng(old_v)} -> {format_eng(sval)}",
                            }
                        )
            for sname in b_ser:
                if sname not in a_ser:
                    changes.append(
                        {
                            "type": "remove_part",
                            "part": sname,
                            "summary": f"Removed series part {sname} from {pa.name}",
                        }
                    )

    b_par = {x[0]: x for x in before.parallels}
    a_par = {x[0]: x for x in after.parallels}
    for pname, (__, pkind, na, nb, pval) in a_par.items():
        if pname not in b_par:
            changes.append(
                {
                    "type": "add_parallel",
                    "part": pname,
                    "kind": pkind,
                    "nodes": [na, nb],
                    "to": format_eng(pval),
                    "summary": f"Added parallel {pkind} {pname} ({format_eng(pval)}) across {na} || {nb}",
                }
            )
        else:
            old_v = b_par[pname][4]
            if abs(pval - old_v) / max(abs(old_v), 1e-18) > 0.01:
                changes.append(
                    {
                        "type": "value_change",
                        "part": pname,
                        "kind": pkind,
                        "from": format_eng(old_v),
                        "to": format_eng(pval),
                        "summary": f"Changed parallel {pname} ({na} || {nb}): {format_eng(old_v)} -> {format_eng(pval)}",
                    }
                )
    for pname in b_par:
        if pname not in a_par:
            changes.append({"type": "remove_part", "part": pname, "summary": f"Pruned parallel {pname}"})

    b_act = {a.name: a for a in before.actives}
    for aa in after.actives:
        ab = b_act.get(aa.name)
        if ab and (ab.model != aa.model or ab.kind != aa.kind):
            changes.append(
                {
                    "type": "swap_device",
                    "part": aa.name,
                    "from_model": ab.model,
                    "to_model": aa.model,
                    "from_kind": ab.kind,
                    "to_kind": aa.kind,
                    "summary": f"Swapped {aa.name}: {ab.model} [{ab.kind}] -> {aa.model} [{aa.kind}]",
                }
            )

    b_sh = {s.target_node: s.shifter.summary() for s in before.shifters}
    for sa in after.shifters:
        prev_s = b_sh.get(sa.target_node, "none")
        cur_s = sa.shifter.summary()
        if prev_s != cur_s:
            changes.append(
                {
                    "type": "voltage_shifter",
                    "part": f"shifter_{sa.target_node}",
                    "target_node": sa.target_node,
                    "from": prev_s,
                    "to": cur_s,
                    "summary": f"Voltage shifter on {sa.target_node}: {prev_s} -> {cur_s}",
                }
            )

    return changes


def crossover_generic(
    parent_a: GenericCircuit, parent_b: GenericCircuit, rng: random.Random
) -> GenericCircuit:
    """Combine passive values, extras, active devices, and shifters from two parents."""
    child = parent_a.clone()
    for pa, pb, pc in zip(parent_a.passives, parent_b.passives, child.passives):
        if not pc.fixed and rng.random() < 0.5:
            pc.value = math.sqrt(pa.value * pb.value)
            pc.clamp()
        if rng.random() < 0.5:
            pc.series_extras = copy.deepcopy(pb.series_extras)

    if rng.random() < 0.5:
        child.actives = copy.deepcopy(parent_b.actives)
        child.shifters = copy.deepcopy(parent_b.shifters)

    merged_par: list[tuple[str, str, str, str, float]] = []
    used: set[str] = set()
    for item in [*parent_a.parallels, *parent_b.parallels]:
        if len(merged_par) >= 6:
            break
        if rng.random() < 0.5:
            cname, ckind, na, nb, val = item
            if cname in used:
                i = 1
                prefix = "C_par" if ckind == "C" else "L_par"
                while f"{prefix}_{i}" in used:
                    i += 1
                cname = f"{prefix}_{i}"
            used.add(cname)
            merged_par.append((cname, ckind, na, nb, val))
    child.parallels = merged_par
    child.last_op = "crossover"
    return child
