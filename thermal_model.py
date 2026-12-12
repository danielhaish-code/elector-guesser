"""Approximate board- and transistor-level electrothermal model and references."""

from __future__ import annotations

from typing import Any

from circuit_genome import TRANSISTOR_SPECS

AMBIENT_TEMPERATURE_C = 25.0
BOARD_THERMAL_RESISTANCE_C_PER_W = 80.0
MAX_TEMPERATURE_C = 125.0
MAX_SIMULATION_TEMPERATURE_C = 150.0
TRANSISTOR_UPGRADE_THRESHOLD_C = 125.0
THERMAL_TOLERANCE_C = 0.1
MAX_THERMAL_ITERATIONS = 12

# These are representative coefficients, not guaranteed values for unknown BOM parts.
TEMPERATURE_COEFFICIENTS_PER_C = {
    "R": 100e-6,
    "C": 30e-6,
    "L": 200e-6,
}

COMPONENT_REFERENCES: list[dict[str, Any]] = [
    {
        "family": "Resistor",
        "representative_part": "Vishay CRCW-HP e3 thick-film chip resistor",
        "source_url": "https://www.vishay.com/docs/20043/crcwhpe3.pdf",
        "resource_type": "Manufacturer datasheet PDF",
        "model": "100 ppm/°C assumed resistance coefficient",
        "notes": "Confirm the TCR for the exact resistance and package; this is not a guaranteed value for every CRCW-HP variant.",
    },
    {
        "family": "Capacitor",
        "representative_part": "Murata GRM1885C1H103JA01D C0G/NP0 ceramic capacitor",
        "source_url": "https://www.murata.com/en-global/products/capacitor/ceramiccapacitor/overview/lineup/smd/grm",
        "resource_type": "Manufacturer product page; select exact part for its specification sheet",
        "model": "30 ppm/°C representative capacitance coefficient",
        "notes": "The GRM page links part-specific specifications. No capacitor ESR or dielectric-loss model is added.",
    },
    {
        "family": "Inductor",
        "representative_part": "Coilcraft 0402HP chip inductor family",
        "source_url": "https://www.coilcraft.com/pdfs/0402hp.pdf",
        "resource_type": "Manufacturer datasheet PDF",
        "model": "200 ppm/°C assumed inductance coefficient",
        "notes": "The assumed coefficient is not a guaranteed 0402HP datasheet limit.",
    },
    {
        "family": "Transformer",
        "representative_part": "Coilcraft LPR6235 flyback transformer",
        "source_url": "https://www.coilcraft.com/pdfs/lpr6235.pdf",
        "resource_type": "Manufacturer datasheet PDF",
        "model": "Coupled inductances use the inductor coefficient; copper winding loss is not added.",
        "notes": "Use the exact transformer datasheet and winding resistance for a part-level model.",
    },
    {
        "family": "Transistor",
        "representative_part": "onsemi 2N3904 and TIP41C NPN transistors",
        "source_url": "https://www.onsemi.com/download/data-sheet/pdf/2n3904-d.pdf",
        "additional_source_url": "https://www.onsemi.com/download/data-sheet/pdf/tip41c-d.pdf",
        "resource_type": "Manufacturer datasheet PDF",
        "model": "Per-device power times representative junction-to-ambient thermal resistance; ngspice uses the hottest estimated junction temperature.",
        "notes": "The TIP41C SPICE model and package thermal estimates are approximate, not onsemi vendor models. Actual mounting, heatsinking, and device data are required for hardware design.",
    },
]


def estimate_board_temperature(power_w: float, transistor_power_w: float = 0.0) -> float:
    """Estimate board temperature from supply power excluding measured transistor losses."""
    board_power_w = max(0.0, power_w - max(0.0, transistor_power_w))
    rise_c = board_power_w * BOARD_THERMAL_RESISTANCE_C_PER_W
    return min(AMBIENT_TEMPERATURE_C + rise_c, MAX_TEMPERATURE_C)


def estimate_junction_temperature(
    model: str, transistor_power_w: float, board_temperature_c: float
) -> float | None:
    """Estimate a transistor junction temperature from its model's thermal assumption."""
    spec = TRANSISTOR_SPECS.get(model)
    if spec is None:
        return None
    theta_ja = spec.get("theta_ja_c_per_w")
    if not isinstance(theta_ja, (int, float)):
        return None
    return board_temperature_c + max(0.0, transistor_power_w) * float(theta_ja)


def apply_temperature(circuit: Any, temperature_c: float) -> Any:
    """Return a circuit copy with representative R/C/L drift from ambient."""
    heated = circuit.clone()
    delta_c = temperature_c - AMBIENT_TEMPERATURE_C

    def adjusted(kind: str, value: float) -> float:
        coefficient = TEMPERATURE_COEFFICIENTS_PER_C.get(kind, 0.0)
        return value * (1.0 + coefficient * delta_c)

    for part in heated.passives:
        part.value = adjusted(part.kind, part.value)
        part.series_extras = [
            (name, kind, adjusted(kind, value))
            for name, kind, value in part.series_extras
        ]
    heated.parallels = [
        (name, kind, node_a, node_b, adjusted(kind, value))
        for name, kind, node_a, node_b, value in heated.parallels
    ]
    return heated
