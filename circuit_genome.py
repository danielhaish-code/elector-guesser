"""Circuit genome representation, multi-family transistors, voltage shifters, and GA mutators."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import copy
import math
import random

TRANSISTOR_SPECS: dict[str, dict[str, str | float | bool]] = {
    "2N3904": {
        "kind": "NPN", "v_on": 0.65, "theta_ja_c_per_w": 200.0,
        "safe_junction_c": 125.0, "high_power": False, "cost_tier": 1.0,
    },
    "2N2222A": {
        "kind": "NPN", "v_on": 0.65, "theta_ja_c_per_w": 200.0,
        "safe_junction_c": 125.0, "high_power": False, "cost_tier": 1.0,
    },
    "BC547B": {
        "kind": "NPN", "v_on": 0.65, "theta_ja_c_per_w": 200.0,
        "safe_junction_c": 125.0, "high_power": False, "cost_tier": 1.0,
    },
    "2N5088": {
        "kind": "NPN", "v_on": 0.65, "theta_ja_c_per_w": 200.0,
        "safe_junction_c": 125.0, "high_power": False, "cost_tier": 1.0,
    },
    "TIP41C": {
        "kind": "NPN", "v_on": 0.70, "theta_ja_c_per_w": 62.5,
        "safe_junction_c": 125.0, "high_power": True, "cost_tier": 3.0,
    },
    "2N7000": {
        "kind": "NMOS", "v_on": 2.25, "theta_ja_c_per_w": 100.0,
        "safe_junction_c": 125.0, "high_power": False, "cost_tier": 1.0,
    },
    "BS170": {
        "kind": "NMOS", "v_on": 1.95, "theta_ja_c_per_w": 100.0,
        "safe_junction_c": 125.0, "high_power": False, "cost_tier": 1.0,
    },
    "BSS138": {
        "kind": "NMOS", "v_on": 1.25, "theta_ja_c_per_w": 100.0,
        "safe_junction_c": 125.0, "high_power": False, "cost_tier": 1.0,
    },
    "2N5457": {
        "kind": "NJF", "v_on": -0.60, "theta_ja_c_per_w": 100.0,
        "safe_junction_c": 125.0, "high_power": False, "cost_tier": 1.0,
    },
    "J201": {
        "kind": "NJF", "v_on": -0.35, "theta_ja_c_per_w": 100.0,
        "safe_junction_c": 125.0, "high_power": False, "cost_tier": 1.0,
    },
}
TRANSISTOR_MODELS = tuple(
    model for model, spec in TRANSISTOR_SPECS.items() if not spec["high_power"]
)
HIGH_POWER_TRANSISTOR_MODELS = tuple(
    model for model, spec in TRANSISTOR_SPECS.items() if spec["high_power"]
)

SHIFTER_MODES = ("none", "up_divider", "diode_up", "down_divider")

VALUE_BOUNDS: dict[str, tuple[float, float]] = {
    "R": (10.0, 5.0e6),       # 10 ohm to 5 Mohm
    "C": (1.0e-12, 470.0e-6), # 1 pF to 470 uF
    "L": (1.0e-6, 100.0e-3),  # 1 uH to 100 mH
}

SIZE_WEIGHTS: dict[str, float] = {
    "R": 1.0,
    "C": 1.5,
    "L": 2.0,
    "Q": 2.0,
    "D": 0.8,
}

# Candidate anchor pairs for adding parallel capacitors
PARALLEL_CAP_PAIRS: tuple[tuple[str, str], ...] = (
    ("emit", "0"),        # Emitter/Source bypass capacitor (boosts AC gain)
    ("col", "base"),      # Miller compensation capacitor (noise / bandwidth control)
    ("col", "0"),         # Collector/Drain shunt capacitor (HF noise roll-off)
    ("base", "0"),        # Base/Gate input filter capacitor
    ("out", "0"),         # Output load shunt capacitor
    ("in_node", "base"),  # Parallel cap across input coupling
    ("col", "out"),       # Parallel cap across output coupling
)

# Candidate anchor pairs for adding shunt inductors (never across vcc-0 or in_src-0)
SHUNT_INDUCTOR_PAIRS: tuple[tuple[str, str], ...] = (
    ("col", "vcc"),       # Collector/Drain peaking choke parallel to Rc
    ("emit", "0"),        # Emitter/Source shunt inductor
    ("out", "0"),         # Output shunt inductor
    ("col", "base"),      # Feedback inductor
)

MAX_SERIES_PER_BRANCH = 2
MAX_ADDED_PARALLEL = 6


def format_eng(value: float) -> str:
    """Format a component value cleanly for SPICE netlists and diagrams."""
    prefixes = [
        (1e6, "Meg"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "u"),
        (1e-9, "n"),
        (1e-12, "p"),
    ]
    abs_val = abs(value)
    for scale, suffix in prefixes:
        if abs_val >= scale * 0.999:
            return f"{value / scale:.4g}{suffix}"
    return f"{value:.4e}"


@dataclass
class Component:
    """Single passive component (R, C, or L) inside a branch or parallel slot."""

    name: str
    kind: str  # "R", "C", "L"
    value: float
    mutable: bool = True

    def clamp(self) -> None:
        lo, hi = VALUE_BOUNDS[self.kind]
        self.value = min(max(self.value, lo), hi)


@dataclass
class Branch:
    """Anchored circuit branch connecting start_node -> end_node as a series chain."""

    branch_id: str
    start_node: str
    end_node: str
    core: Component
    series_extras: list[Component] = field(default_factory=list)
    allow_series_r: bool = True
    allow_series_l: bool = True

    def all_series(self) -> list[Component]:
        return [self.core, *self.series_extras]


@dataclass
class ParallelElement:
    """Passive component placed in parallel between node_a and node_b."""

    comp: Component
    node_a: str
    node_b: str


@dataclass
class VoltageShifter:
    """DC voltage level shifter on the base/gate node to match BJT/MOSFET/JFET bias."""

    mode: str = "none"  # "none", "up_divider", "diode_up", "down_divider"
    r_top: float = 220e3
    r_bot: float = 100e3
    r_iso: float = 100e3
    n_diodes: int = 3

    def clamp(self) -> None:
        lo, hi = VALUE_BOUNDS["R"]
        self.r_top = min(max(self.r_top, 1e3), hi)
        self.r_bot = min(max(self.r_bot, lo), hi)
        self.r_iso = min(max(self.r_iso, 1e3), hi)
        self.n_diodes = min(max(int(self.n_diodes), 1), 5)

    def size_score(self) -> float:
        if self.mode == "none":
            return 0.0
        if self.mode == "up_divider":
            return 2.0 * SIZE_WEIGHTS["R"]
        if self.mode == "down_divider":
            return SIZE_WEIGHTS["R"]
        if self.mode == "diode_up":
            return 2.0 * SIZE_WEIGHTS["R"] + self.n_diodes * SIZE_WEIGHTS["D"]
        return 0.0

    def to_spice_lines(self) -> list[str]:
        if self.mode == "none":
            return ["* Voltage shifter: none (direct feedback bias)"]
        if self.mode == "up_divider":
            return [
                "* Voltage shifter: resistive upward divider (vcc -> base -> 0)",
                f"R_sh_top vcc base {self.r_top:.6e}",
                f"R_sh_bot base 0 {self.r_bot:.6e}",
            ]
        if self.mode == "down_divider":
            return [
                "* Voltage shifter: downward gate/base pull-down divider (base -> 0)",
                f"R_sh_bot base 0 {self.r_bot:.6e}",
            ]
        if self.mode == "diode_up":
            lines = [
                f"* Voltage shifter: {self.n_diodes}-diode upward level shifter",
                f"R_sh_top vcc sh_ref {self.r_top:.6e}",
            ]
            for idx in range(self.n_diodes):
                n_a = "sh_ref" if idx == 0 else f"sh_d{idx}"
                n_b = "0" if idx == self.n_diodes - 1 else f"sh_d{idx + 1}"
                lines.append(f"D_sh_{idx + 1} {n_a} {n_b} 1N4148")
            lines.append(f"R_sh_iso sh_ref base {self.r_iso:.6e}")
            return lines
        return []

    def summary(self) -> str:
        if self.mode == "none":
            return "none"
        if self.mode == "up_divider":
            return f"up_divider(Rtop={format_eng(self.r_top)}, Rbot={format_eng(self.r_bot)})"
        if self.mode == "down_divider":
            return f"down_divider(Rbot={format_eng(self.r_bot)})"
        if self.mode == "diode_up":
            return (
                f"diode_up({self.n_diodes}x1N4148, Rtop={format_eng(self.r_top)}, "
                f"Riso={format_eng(self.r_iso)})"
            )
        return self.mode


@dataclass
class CircuitGenome:
    """Evolvable circuit diagram supporting BJT/MOSFET/JFET and voltage shifters."""

    branches: list[Branch]
    parallels: list[ParallelElement]
    transistor_model: str = "2N3904"
    shifter: VoltageShifter = field(default_factory=VoltageShifter)

    def clone(self) -> CircuitGenome:
        return copy.deepcopy(self)

    def device_kind(self) -> str:
        return str(TRANSISTOR_SPECS[self.transistor_model]["kind"])

    def size_score(self) -> float:
        score = SIZE_WEIGHTS["Q"] + self.shifter.size_score()
        for br in self.branches:
            for c in br.all_series():
                score += SIZE_WEIGHTS[c.kind]
        for par in self.parallels:
            score += SIZE_WEIGHTS[par.comp.kind]
        return score

    def component_summary(self) -> dict[str, int]:
        counts = {"R": 0, "C": 0, "L": 0, "Q": 1, "D": 0}
        for br in self.branches:
            for c in br.all_series():
                counts[c.kind] += 1
        for par in self.parallels:
            counts[par.comp.kind] += 1
        if self.shifter.mode == "up_divider":
            counts["R"] += 2
        elif self.shifter.mode == "down_divider":
            counts["R"] += 1
        elif self.shifter.mode == "diode_up":
            counts["R"] += 2
            counts["D"] += self.shifter.n_diodes
        return counts

    def _transistor_spice_line(self) -> str:
        kind = self.device_kind()
        if kind == "NPN":
            return f"Q1 col base emit {self.transistor_model}"
        if kind == "NMOS":
            # M1 Drain Gate Source Bulk Model (bulk tied to source)
            return f"M1 col base emit emit {self.transistor_model}"
        if kind == "NJF":
            # J1 Drain Gate Source Model
            return f"J1 col base emit {self.transistor_model}"
        raise ValueError(f"Unsupported transistor kind: {kind}")

    def to_netlist(
        self,
        pwl_spec: str,
        t_step: float,
        t_stop: float,
        lib_path: Path | str = "../models/transistors.lib",
    ) -> str:
        """Compile genome into a complete, ngspice-runnable netlist."""
        lines = [
            f"* Evolved Single-Transistor ({self.device_kind()}: {self.transistor_model}) Audio Amplifier",
            f".include {lib_path}",
            "",
            "* Power Supply & Audio Input",
            "V_cc vcc 0 DC 9.0",
            f"V_in in_src 0 DC 0 AC 1 {pwl_spec}",
            "R_src in_src in_node 600",
            "",
            "* Active Transistor",
            self._transistor_spice_line(),
            "",
            *self.shifter.to_spice_lines(),
            "",
            "* Branches (Core + Series Resistors / Inductors)",
        ]

        for br in self.branches:
            chain = br.all_series()
            for idx, comp in enumerate(chain):
                n_a = br.start_node if idx == 0 else f"{br.branch_id}_n{idx}"
                n_b = br.end_node if idx == len(chain) - 1 else f"{br.branch_id}_n{idx + 1}"
                lines.append(f"{comp.name} {n_a} {n_b} {comp.value:.6e}")
                if idx > 0 and chain[idx - 1].kind == "C" and comp.kind == "C":
                    lines.append(f"R_bleed_{br.branch_id}_{idx} {n_a} 0 10Meg")

        lines.append("")
        lines.append("* Parallel Capacitors / Inductors")
        for par in self.parallels:
            lines.append(f"{par.comp.name} {par.node_a} {par.node_b} {par.comp.value:.6e}")

        lines.extend(
            [
                "",
                ".control",
                "set wr_vecnames",
                "set wr_singlescale",
                "option numdgt=7",
                "op",
                "let p_supply = -v(vcc) * i(v_cc)",
                "let v_ce = v(col) - v(emit)",
                "wrdata op_metrics.txt v(base) v(emit) v(col) v_ce p_supply",
                "noise v(out) v_in dec 20 20 20k",
                "setplot noise2",
                "wrdata noise_metrics.txt onoise_total",
                "setplot tran1",
                f"tran {t_step:.9e} {t_stop:.9e} 0 {t_step:.9e}",
                "wrdata tran_out.txt v(in_src) v(out)",
                "quit",
                ".endc",
                ".end",
            ]
        )
        return "\n".join(lines)

    def format_diagram(self) -> str:
        """Render a human-readable schematic diagram summary of the evolved circuit."""
        kind = self.device_kind()
        term_names = {
            "NPN": "col, base, emit",
            "NMOS": "drain=col, gate=base, source=emit",
            "NJF": "drain=col, gate=base, source=emit",
        }[kind]
        lines = [
            f"Transistor: {self.transistor_model} [{kind}] ({term_names})",
            f"Voltage Shifter: {self.shifter.summary()}",
            "Branches (series chains):",
        ]
        for br in self.branches:
            chain_str = " -- ".join(
                f"[{c.name}: {format_eng(c.value)}]" for c in br.all_series()
            )
            lines.append(f"  {br.start_node:>7} -- {chain_str} -- {br.end_node}")
        if self.parallels:
            lines.append("Parallel elements:")
            for par in self.parallels:
                lines.append(
                    f"  {par.node_a:>7} || [{par.comp.name}: {format_eng(par.comp.value)}] || {par.node_b}"
                )
        else:
            lines.append("Parallel elements: (none)")
        return "\n".join(lines)


def seed_amplifier_genome() -> CircuitGenome:
    """Create the initial single-transistor feedback audio amplifier genome."""
    branches = [
        Branch("cin", "in_node", "base", Component("C_in", "C", 10e-6), allow_series_l=True),
        Branch("rfb", "col", "base", Component("R_fb", "R", 330e3)),
        Branch("rc", "vcc", "col", Component("R_c", "R", 2.2e3)),
        Branch("re", "emit", "0", Component("R_e", "R", 180.0)),
        Branch("cout", "col", "out", Component("C_out", "C", 10e-6), allow_series_l=True),
        Branch(
            "rload",
            "out",
            "0",
            Component("R_load", "R", 10e3, mutable=False),
            allow_series_r=False,
            allow_series_l=False,
        ),
    ]
    return CircuitGenome(
        branches=branches,
        parallels=[],
        transistor_model="2N3904",
        shifter=VoltageShifter(mode="none"),
    )


def match_shifter_to_transistor(genome: CircuitGenome, rng: random.Random) -> None:
    """Adjust the voltage shifter and feedback/source resistors to bias the new transistor."""
    kind = genome.device_kind()
    v_on = float(TRANSISTOR_SPECS[genome.transistor_model]["v_on"])
    branch_map = {br.branch_id: br for br in genome.branches}

    if kind == "NPN":
        if rng.random() < 0.65:
            genome.shifter = VoltageShifter(mode="none")
            branch_map["rfb"].core.value = rng.uniform(220e3, 680e3)
        else:
            genome.shifter = VoltageShifter(mode="up_divider", r_top=100e3, r_bot=18e3)
    elif kind == "NMOS":
        # Shift gate voltage up to ~ (v_on + 0.35 V) using resistive divider or diode stack
        if rng.random() < 0.6:
            # Target V_gate around v_on + 0.45 V on 9V supply
            v_target = v_on + 0.45
            r_bot = 100e3
            r_top = r_bot * (9.0 - v_target) / max(v_target, 0.5)
            genome.shifter = VoltageShifter(mode="up_divider", r_top=r_top, r_bot=r_bot)
        else:
            n_diodes = max(2, min(4, round((v_on + 0.4) / 0.65)))
            genome.shifter = VoltageShifter(
                mode="diode_up", r_top=22e3, r_iso=150e3, n_diodes=n_diodes
            )
        # Keep R_fb high so shifter controls gate DC voltage cleanly
        branch_map["rfb"].core.value = max(branch_map["rfb"].core.value, 1.0e6)
    elif kind == "NJF":
        # Shift gate voltage down near ground so V_GS = V_G - I_D*R_s is negative
        genome.shifter = VoltageShifter(mode="down_divider", r_bot=100e3)
        branch_map["rfb"].core.value = max(branch_map["rfb"].core.value, 2.2e6)
        # Ensure enough source self-bias resistance for JFET pinch-off headroom
        if branch_map["re"].core.value < 330.0:
            branch_map["re"].core.value = 470.0
    genome.shifter.clamp()


def _next_parallel_name(genome: CircuitGenome, prefix: str) -> str:
    used = {p.comp.name for p in genome.parallels}
    i = 1
    while f"{prefix}_{i}" in used:
        i += 1
    return f"{prefix}_{i}"


def _next_series_name(branch: Branch, prefix: str) -> str:
    used = {c.name for c in branch.all_series()}
    i = 1
    while f"{prefix}_{branch.branch_id}_{i}" in used:
        i += 1
    return f"{prefix}_{branch.branch_id}_{i}"


def mutate_values(genome: CircuitGenome, rng: random.Random, prob: float = 0.5, sigma: float = 0.35) -> None:
    """Randomly scale mutable R, C, L, and voltage shifter resistor values in log space."""
    all_comps: list[Component] = []
    for br in genome.branches:
        all_comps.extend(c for c in br.all_series() if c.mutable)
    all_comps.extend(p.comp for p in genome.parallels if p.comp.mutable)

    mutated = False
    for comp in all_comps:
        if rng.random() < prob:
            comp.value *= math.exp(rng.gauss(0.0, sigma))
            comp.clamp()
            mutated = True

    if genome.shifter.mode != "none" and rng.random() < prob:
        genome.shifter.r_top *= math.exp(rng.gauss(0.0, sigma))
        genome.shifter.r_bot *= math.exp(rng.gauss(0.0, sigma))
        genome.shifter.r_iso *= math.exp(rng.gauss(0.0, sigma))
        genome.shifter.clamp()
        mutated = True

    if not mutated and all_comps:
        comp = rng.choice(all_comps)
        comp.value *= math.exp(rng.gauss(0.0, sigma))
        comp.clamp()


def mutate_add_parallel_capacitor(genome: CircuitGenome, rng: random.Random) -> None:
    """Add a capacitor in parallel across a circuit branch/node pair."""
    if len(genome.parallels) >= MAX_ADDED_PARALLEL:
        return
    n_a, n_b = rng.choice(PARALLEL_CAP_PAIRS)
    val = 10.0 ** rng.uniform(-11.0, -4.3)
    name = _next_parallel_name(genome, "C_par")
    genome.parallels.append(ParallelElement(Component(name, "C", val), n_a, n_b))


def mutate_add_inductor(genome: CircuitGenome, rng: random.Random) -> None:
    """Add an inductor in series on a branch or in parallel across a safe node pair."""
    if rng.random() < 0.7:
        eligible = [
            br
            for br in genome.branches
            if br.allow_series_l and len(br.series_extras) < MAX_SERIES_PER_BRANCH
        ]
        if eligible:
            br = rng.choice(eligible)
            val = 10.0 ** rng.uniform(-6.0, -1.5)
            name = _next_series_name(br, "L_ser")
            br.series_extras.append(Component(name, "L", val))
            return

    if len(genome.parallels) < MAX_ADDED_PARALLEL:
        existing_l_pairs = {
            tuple(sorted((p.node_a, p.node_b)))
            for p in genome.parallels
            if p.comp.kind == "L"
        }
        candidates = [
            pair for pair in SHUNT_INDUCTOR_PAIRS if tuple(sorted(pair)) not in existing_l_pairs
        ]
        if candidates:
            n_a, n_b = rng.choice(candidates)
            val = 10.0 ** rng.uniform(-4.5, -1.0)
            name = _next_parallel_name(genome, "L_par")
            genome.parallels.append(ParallelElement(Component(name, "L", val), n_a, n_b))


def mutate_add_series_resistor(genome: CircuitGenome, rng: random.Random) -> None:
    """Insert a resistor in series into an existing branch."""
    eligible = [
        br
        for br in genome.branches
        if br.allow_series_r and len(br.series_extras) < MAX_SERIES_PER_BRANCH
    ]
    if not eligible:
        return
    br = rng.choice(eligible)
    val = 10.0 ** rng.uniform(1.3, 4.7)
    name = _next_series_name(br, "R_ser")
    br.series_extras.append(Component(name, "R", val))


def mutate_transistor(genome: CircuitGenome, rng: random.Random) -> None:
    """Switch active transistor across BJT/MOSFET/JFET models and adapt voltage shifter."""
    prev_kind = genome.device_kind()
    choices = [m for m in TRANSISTOR_MODELS if m != genome.transistor_model]
    if choices:
        genome.transistor_model = rng.choice(choices)
        if genome.device_kind() != prev_kind or rng.random() < 0.5:
            match_shifter_to_transistor(genome, rng)


def mutate_voltage_shifter(genome: CircuitGenome, rng: random.Random) -> None:
    """Mutate the voltage shifter topology, diode count, or bias resistances."""
    if rng.random() < 0.45:
        genome.shifter.mode = rng.choice(SHIFTER_MODES)
    if genome.shifter.mode == "diode_up" and rng.random() < 0.6:
        genome.shifter.n_diodes = rng.randint(1, 5)
    genome.shifter.r_top *= math.exp(rng.gauss(0.0, 0.35))
    genome.shifter.r_bot *= math.exp(rng.gauss(0.0, 0.35))
    genome.shifter.r_iso *= math.exp(rng.gauss(0.0, 0.35))
    genome.shifter.clamp()


def mutate_prune(genome: CircuitGenome, rng: random.Random) -> None:
    """Remove an added parallel or series extra component to keep circuit size lean."""
    series_branches = [br for br in genome.branches if br.series_extras]
    if genome.parallels and (not series_branches or rng.random() < 0.5):
        genome.parallels.pop(rng.randrange(len(genome.parallels)))
    elif series_branches:
        br = rng.choice(series_branches)
        br.series_extras.pop(rng.randrange(len(br.series_extras)))


def mutate_genome(genome: CircuitGenome, rng: random.Random) -> CircuitGenome:
    """Apply evolutionary mutations across values, topology, device type, and voltage shifter."""
    child = genome.clone()
    op_roll = rng.random()
    if op_roll < 0.36:
        mutate_values(child, rng, prob=0.55, sigma=0.35)
    elif op_roll < 0.53:
        mutate_add_parallel_capacitor(child, rng)
        mutate_values(child, rng, prob=0.30, sigma=0.20)
    elif op_roll < 0.66:
        mutate_add_inductor(child, rng)
        mutate_values(child, rng, prob=0.30, sigma=0.20)
    elif op_roll < 0.76:
        mutate_add_series_resistor(child, rng)
        mutate_values(child, rng, prob=0.30, sigma=0.20)
    elif op_roll < 0.87:
        mutate_transistor(child, rng)
    elif op_roll < 0.94:
        mutate_voltage_shifter(child, rng)
    else:
        mutate_prune(child, rng)
        mutate_values(child, rng, prob=0.35, sigma=0.25)
    return child


def crossover(parent_a: CircuitGenome, parent_b: CircuitGenome, rng: random.Random) -> CircuitGenome:
    """Combine branch chains, parallel elements, transistor model, and shifter from parents."""
    child_branches: list[Branch] = []
    for br_a, br_b in zip(parent_a.branches, parent_b.branches):
        picked = copy.deepcopy(br_a if rng.random() < 0.5 else br_b)
        if picked.core.mutable and rng.random() < 0.5:
            picked.core.value = math.sqrt(br_a.core.value * br_b.core.value)
            picked.core.clamp()
        child_branches.append(picked)

    merged_parallels: list[ParallelElement] = []
    used_names: set[str] = set()
    for src_par in [*parent_a.parallels, *parent_b.parallels]:
        if len(merged_parallels) >= MAX_ADDED_PARALLEL:
            break
        if rng.random() < 0.5:
            par = copy.deepcopy(src_par)
            base_prefix = "C_par" if par.comp.kind == "C" else "L_par"
            if par.comp.name in used_names:
                i = 1
                while f"{base_prefix}_{i}" in used_names:
                    i += 1
                par.comp.name = f"{base_prefix}_{i}"
            used_names.add(par.comp.name)
            merged_parallels.append(par)

    use_a = rng.random() < 0.5
    q_model = parent_a.transistor_model if use_a else parent_b.transistor_model
    # Keep transistor and its matching voltage shifter paired together cleanly
    shifter = copy.deepcopy(parent_a.shifter if use_a else parent_b.shifter)
    return CircuitGenome(
        branches=child_branches,
        parallels=merged_parallels,
        transistor_model=q_model,
        shifter=shifter,
    )
