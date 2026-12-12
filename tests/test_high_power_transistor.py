from __future__ import annotations

from pathlib import Path
import unittest

from circuit_genome import TRANSISTOR_MODELS
from evolve_circuit import _recommended_high_power_devices
from generic_circuit import (
    ActivePart,
    GenericCircuit,
    SpiceSource,
    downgrade_high_power_transistor,
    upgrade_high_power_transistor,
)


class HighPowerTransistorTests(unittest.TestCase):
    def make_circuit(self, kind: str = "Q") -> GenericCircuit:
        return GenericCircuit(
            title="Thermal test",
            source_dir=Path.cwd(),
            includes=[],
            inline_models=[],
            sources=[
                SpiceSource("VCC", "vcc", "0", "12", dc_volts=12.0),
                SpiceSource("VIN", "in", "0", "SIN(0 1m 1k)", is_input=True),
            ],
            passives=[],
            actives=[ActivePart("Q1", kind, ("col", "base", "0"), "2N3904")],
        )

    def test_tip41c_is_not_an_ordinary_transistor_swap_choice(self) -> None:
        self.assertNotIn("TIP41C", TRANSISTOR_MODELS)

    def test_upgrade_gate_uses_125c_and_excludes_tip41c(self) -> None:
        circuit = self.make_circuit()

        self.assertEqual(
            _recommended_high_power_devices(circuit, {"Q1": 124.99}),
            [],
        )
        self.assertEqual(
            _recommended_high_power_devices(circuit, {"Q1": 125.0}),
            ["Q1"],
        )
        circuit.actives[0].model = "TIP41C"
        self.assertEqual(
            _recommended_high_power_devices(circuit, {"Q1": 200.0}),
            [],
        )

    def test_upgrade_is_bjt_only_and_adds_an_approximate_model(self) -> None:
        circuit = self.make_circuit()

        self.assertTrue(upgrade_high_power_transistor(circuit, "Q1"))
        self.assertEqual(circuit.actives[0].model, "TIP41C")
        self.assertEqual(circuit.last_op, "upgrade_to_TIP41C")
        self.assertIn(".model TIP41C", circuit.inline_models[0])
        self.assertFalse(upgrade_high_power_transistor(circuit, "Q1"))

        non_bjt = self.make_circuit(kind="M")
        self.assertFalse(upgrade_high_power_transistor(non_bjt, "Q1"))

    def test_hot_upgrade_can_be_restored_to_the_original_model(self) -> None:
        circuit = self.make_circuit()
        self.assertTrue(upgrade_high_power_transistor(circuit, "Q1"))

        self.assertTrue(downgrade_high_power_transistor(circuit, "Q1", "2N3904"))
        self.assertEqual(circuit.actives[0].model, "2N3904")
        self.assertFalse(downgrade_high_power_transistor(circuit, "Q1", "TIP41C"))

    def test_netlist_measures_each_bjt_power_during_transient(self) -> None:
        netlist = self.make_circuit().to_netlist(
            pwl_spec="SIN(0 1m 1k)",
            t_step=1e-5,
            t_stop=1e-2,
            out_node="out",
            work_dir=Path.cwd(),
            run_noise=False,
        )

        self.assertIn("let p_transistor_0 = abs(v(col,0) * @q1[ic])", netlist)
        self.assertIn("meas tran p_transistor_0_avg AVG p_transistor_0", netlist)


if __name__ == "__main__":
    unittest.main()
