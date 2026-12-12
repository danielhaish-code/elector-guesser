"""Simulate (and optionally GA-evolve) an RLC + 90-deg phase shifter + diode FM radio."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
from pathlib import Path
import random
import subprocess
import time
import numpy as np

from audio_utils import write_wav_normalized
from fm_utils import evaluate_demodulated_audio, generate_fm_transmission
from sim_runner import NGSPICE_EXE, format_pwl_multiline, parse_wrdata

ROOT = Path(__file__).resolve().parent
DIODE_MODELS = ("1N5711", "1N4148")


def build_fm_netlist(params: dict, pwl_spec: str, t_step: float, t_stop: float, lib_path: str) -> str:
    """Render the RLC + 90-deg phase shifter + diode FM radio SPICE netlist."""
    extra_lines = []
    for idx, (kind, n_a, n_b, val) in enumerate(params.get("extras", []), start=1):
        extra_lines.append(f"{kind}_ex_{idx} {n_a} {n_b} {val:.6e}")
    extras_block = "\n".join(extra_lines) if extra_lines else "* (no extra parallel/series elements)"

    return f"""* FM Radio Demodulator (RLC Filter + 90-deg Phase Shifter + Diode Detector)
.include {lib_path}

* FM Transmission Input
V_fm fm_in 0 DC 0 AC 1 {pwl_spec}

* 1. RLC Bandpass Filter
R_src fm_in bp_node {params['r_src']:.6e}
L_bp bp_node 0 {params['l_bp']:.6e}
C_bp bp_node 0 {params['c_bp']:.6e}
R_bp bp_node 0 {params['r_bp']:.6e}

* 2. 90-Degree Quadrature Phase Shifter & Combiner
C_q bp_node ps_node {params['c_q']:.6e}
L_q ps_node 0 {params['l_q']:.6e}
C_qtank ps_node 0 {params['c_qtank']:.6e}
R_q ps_node 0 {params['r_q']:.6e}
R_sum1 bp_node sum_node {params['r_sum1']:.6e}
R_sum2 ps_node sum_node {params['r_sum2']:.6e}

* 3. Diode Envelope Detector & Audio Filter
D_det sum_node det_node {params['diode_model']}
R_det det_node 0 {params['r_det']:.6e}
C_det det_node 0 {params['c_det']:.6e}
C_out det_node out {params['c_out']:.6e}
R_load out 0 10k

* Extra Evolved Parallel Capacitors / Inductors
{extras_block}

.control
set wr_vecnames
set wr_singlescale
option numdgt=7
tran {t_step:.9e} {t_stop:.9e} 0 {t_step:.9e}
wrdata fm_tran.txt v(fm_in) v(sum_node) v(out)
quit
.endc
.end
"""


def seed_fm_params() -> dict:
    """Default RLC + 90-deg phase shifter + diode values tuned for 455 kHz FM."""
    return {
        "r_src": 1.0e3,
        "l_bp": 47e-6,
        "c_bp": 2.60e-9,
        "r_bp": 2.2e3,
        "c_q": 220e-12,
        "l_q": 100e-6,
        "c_qtank": 1.00e-9,
        "r_q": 1.8e3,
        "r_sum1": 1.0e3,
        "r_sum2": 1.0e3,
        "diode_model": "1N5711",
        "r_det": 10e3,
        "c_det": 2.2e-9,
        "c_out": 470e-9,
        "extras": [],
    }


def evaluate_fm_circuit(
    params: dict,
    times_rf: np.ndarray,
    msg_rf: np.ndarray,
    pwl_spec: str,
    rf_sample_rate: int,
    work_dir: Path,
    audio_out_wav: Path | None = None,
) -> dict:
    """Run ngspice transient simulation on FM input samples and score recovered audio."""
    work_dir.mkdir(parents=True, exist_ok=True)
    tran_file = work_dir / "fm_tran.txt"
    if tran_file.exists():
        tran_file.unlink()

    lib_rel = os.path.relpath(ROOT / "models" / "transistors.lib", work_dir).replace("\\", "/")
    t_step = 1.0 / (2.0 * rf_sample_rate)  # 2x oversampled SPICE step for crisp 455 kHz cycles
    t_stop = float(times_rf[-1])
    netlist = build_fm_netlist(params, pwl_spec, t_step, t_stop, lib_rel)
    (work_dir / "run_fm.cir").write_text(netlist, encoding="ascii")

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(NGSPICE_EXE), "-b", "run_fm.cir"],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=20.0,
    )
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0 or not tran_file.exists():
        return {"valid": False, "loss": 1e6, "audio_corr": 0.0, "abs_corr": 0.0, "audio_snr_db": -50.0}

    _, rows = parse_wrdata(tran_file)
    sim_t = rows[:, 0]
    sim_out = np.interp(times_rf, sim_t, rows[:, 3])

    metrics = evaluate_demodulated_audio(times_rf, sim_out, msg_rf, rf_sample_rate)
    if audio_out_wav is not None:
        write_wav_normalized(audio_out_wav, 44100, metrics["audio_out_norm"])

    # Size penalty for extra passive components
    size_score = 13.0 + 1.5 * len(params.get("extras", []))
    # Prefer high correlation, high audio SNR, strong audio level, and compact size
    if metrics["abs_corr"] < 0.1 or metrics["audio_peak_mv"] < 0.5:
        loss = 1e5 + (1.0 - metrics["abs_corr"]) * 100.0
    else:
        loss = (
            (1.0 - metrics["abs_corr"]) * 25.0
            + max(0.0, 40.0 - metrics["audio_snr_db"]) * 0.25
            - min(metrics["audio_peak_mv"], 400.0) * 0.005
            + 0.05 * size_score
        )

    return {
        "valid": True,
        "loss": float(loss),
        "sim_time_s": elapsed_s,
        "size_score": size_score,
        **{k: v for k, v in metrics.items() if k != "audio_out_norm"},
    }


def mutate_fm_params(params: dict, rng: random.Random) -> dict:
    """Mutate RLC filter, 90-deg shifter, detector RC, diode type, or add parallel C/L."""
    child = copy.deepcopy(params)
    numeric_keys = [
        "r_src", "l_bp", "c_bp", "r_bp",
        "c_q", "l_q", "c_qtank", "r_q",
        "r_sum1", "r_sum2", "r_det", "c_det", "c_out",
    ]
    roll = rng.random()
    if roll < 0.70:
        for k in numeric_keys:
            if rng.random() < 0.35:
                child[k] *= math.exp(rng.gauss(0.0, 0.25))
                child[k] = max(child[k], 1e-12)
    elif roll < 0.85 and len(child["extras"]) < 4:
        node = rng.choice(["bp_node", "ps_node", "sum_node", "det_node", "out"])
        kind = "C" if rng.random() < 0.75 else "L"
        val = 10.0 ** (rng.uniform(-11.0, -7.5) if kind == "C" else rng.uniform(-6.0, -3.5))
        child["extras"].append((kind, node, "0", val))
    elif roll < 0.93 and child["extras"]:
        child["extras"].pop(rng.randrange(len(child["extras"])))
    else:
        child["diode_model"] = rng.choice(DIODE_MODELS)
    return child


def main() -> None:
    parser = argparse.ArgumentParser(description="FM Radio (RLC + 90-deg shifter + diode) simulator & GA")
    parser.add_argument("--evolve", action="store_true", help="Run GA to optimize FM demodulator")
    parser.add_argument("--pop-size", type=int, default=12)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    rf_sr = 3_000_000
    times_rf, fm_volts, msg_rf, _ = generate_fm_transmission(
        duration_s=0.003,
        rf_sample_rate=rf_sr,
        carrier_hz=455_000.0,
        freq_dev_hz=30_000.0,
        carrier_amp_v=2.5,
        target_audio_wav=ROOT / "data" / "fm_audio_target.wav",
        fm_samples_path=ROOT / "data" / "fm_tx_samples.npz",
    )
    pwl_spec = format_pwl_multiline(times_rf, fm_volts)

    seed = seed_fm_params()
    seed_res = evaluate_fm_circuit(
        seed,
        times_rf,
        msg_rf,
        pwl_spec,
        rf_sr,
        work_dir=ROOT / "build" / "fm_seed",
        audio_out_wav=ROOT / "data" / "fm_audio_out.wav",
    )

    print("=== Seed FM Radio (RLC Filter + 90-deg Phase Shifter + Diode) ===")
    print(f"Sim time         : {seed_res.get('sim_time_s', 0)*1000:.1f} ms")
    print(f"Audio Corr       : {seed_res['audio_corr']:+.4f} (|r|={seed_res['abs_corr']:.4f})")
    print(f"Audio SNR        : {seed_res['audio_snr_db']:.2f} dB")
    print(f"Audio Peak Out   : {seed_res['audio_peak_mv']:.2f} mV (RMSE={seed_res['audio_rmse_mv']:.2f} mV)")
    print(f"Loss             : {seed_res['loss']:.3f}")

    if not args.evolve:
        return

    rng = random.Random(42)
    pop = [copy.deepcopy(seed)] + [mutate_fm_params(seed, rng) for _ in range(args.pop_size - 1)]
    workers_dir = ROOT / "build" / "fm_workers"
    best = (seed, seed_res)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for gen in range(args.generations):
            futs = [
                pool.submit(
                    evaluate_fm_circuit,
                    ind,
                    times_rf,
                    msg_rf,
                    pwl_spec,
                    rf_sr,
                    workers_dir / f"w_{i}",
                )
                for i, ind in enumerate(pop)
            ]
            res_list = [f.result() for f in futs]
            scored = sorted(zip(pop, res_list), key=lambda x: x[1]["loss"])
            if scored[0][1]["loss"] < best[1]["loss"]:
                best = (copy.deepcopy(scored[0][0]), dict(scored[0][1]))
            b = scored[0][1]
            print(
                f"Gen {gen:02d} | loss={b['loss']:.3f} | |corr|={b['abs_corr']:.4f} | "
                f"SNR={b['audio_snr_db']:.2f}dB | peak={b['audio_peak_mv']:.1f}mV | "
                f"diode={scored[0][0]['diode_model']}"
            )
            elites = [copy.deepcopy(g) for g, _ in scored[:3]]
            next_pop = list(elites)
            while len(next_pop) < args.pop_size:
                parent = min(rng.sample(scored, 3), key=lambda x: x[1]["loss"])[0]
                next_pop.append(mutate_fm_params(parent, rng))
            pop = next_pop

    best_params, best_res = best
    lib_rel = "../models/transistors.lib"
    (ROOT / "circuits" / "best_fm_radio.cir").write_text(
        build_fm_netlist(best_params, pwl_spec, 1.0 / (2.0 * rf_sr), float(times_rf[-1]), lib_rel),
        encoding="ascii",
    )
    evaluate_fm_circuit(
        best_params,
        times_rf,
        msg_rf,
        pwl_spec,
        rf_sr,
        work_dir=ROOT / "build" / "fm_best",
        audio_out_wav=ROOT / "data" / "fm_audio_best.wav",
    )
    print(
        f"\nBest FM Radio: |corr|={best_res['abs_corr']:.4f}, "
        f"SNR={best_res['audio_snr_db']:.2f} dB, peak={best_res['audio_peak_mv']:.2f} mV"
    )


if __name__ == "__main__":
    main()
