from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

from thermal_model import (
    apply_temperature,
    estimate_board_temperature,
    estimate_junction_temperature,
)


class CloneableCircuit:
    def __init__(self) -> None:
        self.passives = [
            SimpleNamespace(
                kind="R",
                value=1000.0,
                series_extras=[("R_extra", "R", 100.0)],
            ),
            SimpleNamespace(kind="C", value=1e-6, series_extras=[]),
            SimpleNamespace(kind="L", value=1e-3, series_extras=[]),
        ]
        self.parallels = [("C_extra", "C", "node_a", "node_b", 10e-9)]

    def clone(self) -> CloneableCircuit:
        return copy.deepcopy(self)


class ThermalModelTests(unittest.TestCase):
    def test_temperature_drift_scales_each_passive_family_without_mutating_seed(self) -> None:
        seed = CloneableCircuit()

        heated = apply_temperature(seed, 35.0)

        self.assertAlmostEqual(heated.passives[0].value, 1001.0)
        self.assertAlmostEqual(heated.passives[0].series_extras[0][2], 100.1)
        self.assertAlmostEqual(heated.passives[1].value, 1.0003e-6)
        self.assertAlmostEqual(heated.passives[2].value, 1.002e-3)
        self.assertAlmostEqual(heated.parallels[0][4], 10.003e-9)
        self.assertEqual(seed.passives[0].value, 1000.0)
        self.assertEqual(seed.passives[1].value, 1e-6)

    def test_board_temperature_uses_power_and_is_bounded(self) -> None:
        self.assertAlmostEqual(estimate_board_temperature(1.0), 105.0)
        self.assertAlmostEqual(estimate_board_temperature(2.0), 125.0)
        self.assertAlmostEqual(estimate_board_temperature(-0.1), 25.0)

    def test_board_estimate_excludes_measured_transistor_power(self) -> None:
        self.assertAlmostEqual(estimate_board_temperature(1.0, 0.5), 65.0)

    def test_junction_estimate_uses_device_thermal_assumption(self) -> None:
        self.assertAlmostEqual(estimate_junction_temperature("2N3904", 0.5, 25.0), 125.0)
        self.assertAlmostEqual(estimate_junction_temperature("TIP41C", 0.5, 25.0), 56.25)
        self.assertIsNone(estimate_junction_temperature("UNKNOWN", 0.5, 25.0))


if __name__ == "__main__":
    unittest.main()
