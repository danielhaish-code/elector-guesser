"""Generic circuit-improvement framework: give circuit .cir + input file + target output file."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import re
import subprocess
import time
import numpy as np

from data_io import load_signal_file, save_signal_file
from generic_circuit import (
    GenericCircuit,
    crossover_generic,
    downgrade_high_power_transistor,
    diff_circuits,
    mutate_generic_circuit,
    mutate_values,
    upgrade_high_power_transistor,
)
from sim_runner import NGSPICE_EXE, format_pwl_multiline, parse_wrdata
from thermal_model import (
    AMBIENT_TEMPERATURE_C,
    MAX_THERMAL_ITERATIONS,
    MAX_SIMULATION_TEMPERATURE_C,
    THERMAL_TOLERANCE_C,
    TRANSISTOR_UPGRADE_THRESHOLD_C,
    apply_temperature,
    estimate_board_temperature,
    estimate_junction_temperature,
)
from circuit_genome import TRANSISTOR_SPECS

ROOT = Path(__file__).resolve().parent


def estimate_steady_frequency(times: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """Estimate dominant steady frequency and cycle-period variation from rising crossings."""
    if len(times) < 8 or len(values) != len(times):
        return 0.0, 1.0
    start = len(values) // 4
    signal = values[start:] - float(np.mean(values[start:]))
    segment_times = times[start:]
    rising = np.flatnonzero((signal[:-1] <= 0.0) & (signal[1:] > 0.0))
    if len(rising) < 4:
        return 0.0, 1.0

    crossings = []
    for index in rising:
        y0, y1 = signal[index], signal[index + 1]
        fraction = -y0 / (y1 - y0) if y1 != y0 else 0.0
        crossings.append(segment_times[index] + fraction * (segment_times[index + 1] - segment_times[index]))
    periods = np.diff(crossings)
    median_period = float(np.median(periods))
    if median_period <= 0.0:
        return 0.0, 1.0
    variation = float(np.std(periods) / median_period)
    return 1.0 / median_period, variation


def _recommended_high_power_devices(
    circuit: GenericCircuit, junction_temperatures_c: dict[str, float]
) -> list[str]:
    return [
        active.name
        for active in circuit.actives
        if active.kind == "Q"
        and not bool(TRANSISTOR_SPECS.get(active.model, {}).get("high_power", False))
        and junction_temperatures_c.get(active.name, 0.0)
        >= TRANSISTOR_UPGRADE_THRESHOLD_C
    ]


def _run_thermal_pass(
    circuit: GenericCircuit,
    pwl_spec: str,
    t_step: float,
    t_stop: float,
    out_node: str,
    run_noise: bool,
    temperature_c: float,
    work_dir: Path,
) -> dict:
    """Run one fixed-temperature ngspice pass and extract steady supply power."""
    work_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("op_metrics.txt", "noise_metrics.txt", "tran_out.txt"):
        path = work_dir / fname
        if path.exists():
            path.unlink()

    netlist = circuit.to_netlist(
        pwl_spec=pwl_spec,
        t_step=t_step,
        t_stop=t_stop,
        out_node=out_node,
        work_dir=work_dir,
        run_noise=run_noise,
        temp_c=temperature_c,
    )
    (work_dir / "run.cir").write_text(netlist, encoding="ascii")

    started = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(NGSPICE_EXE), "-b", "run.cir"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=20.0,
        )
    except subprocess.TimeoutExpired:
        return {"error": "ngspice timed out"}

    if proc.returncode != 0 or not (work_dir / "tran_out.txt").exists():
        output = (proc.stdout + "\n" + proc.stderr).strip()
        return {
            "error": f"ngspice failed at {temperature_c:.2f} C: {output[-500:]}"
        }

    power_match = re.search(
        r"\bp_avg\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
        proc.stdout + "\n" + proc.stderr,
        re.IGNORECASE,
    )
    if power_match is None:
        return {"error": "ngspice did not report the transient average supply power"}
    power_w = float(power_match.group(1))
    if not math.isfinite(power_w):
        return {"error": "ngspice reported non-finite transient average supply power"}

    transistor_power_w = {}
    for index, active in enumerate(circuit.actives):
        if active.kind != "Q":
            continue
        measurement_name = f"p_transistor_{index}_avg"
        transistor_match = re.search(
            rf"\b{re.escape(measurement_name)}\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
            proc.stdout + "\n" + proc.stderr,
            re.IGNORECASE,
        )
        if transistor_match is None:
            return {"error": f"ngspice did not report average power for transistor {active.name}"}
        device_power = float(transistor_match.group(1))
        if not math.isfinite(device_power):
            return {"error": f"ngspice reported non-finite power for transistor {active.name}"}
        transistor_power_w[active.name] = max(0.0, device_power)

    try:
        _, tran_rows = parse_wrdata(work_dir / "tran_out.txt")
    except (OSError, ValueError) as exc:
        return {"error": f"could not read transient output: {exc}"}

    noise_uv = 0.0
    if run_noise:
        try:
            _, noise_rows = parse_wrdata(work_dir / "noise_metrics.txt")
            noise_uv = float(abs(noise_rows[0, 1]) * 1e6)
        except (OSError, ValueError, IndexError) as exc:
            return {"error": f"could not read noise output: {exc}"}

    return {
        "tran_rows": tran_rows,
        "power_w": max(0.0, power_w),
        "transistor_power_w": transistor_power_w,
        "noise_uv": noise_uv,
        "elapsed_s": time.perf_counter() - started,
    }


def _invalid_candidate(error: str, circuit: GenericCircuit) -> dict:
    return {
        "valid": False,
        "loss": 1e6,
        "sim_time_s": 0.0,
        "rmse_mv": 999.0,
        "corr": 0.0,
        "abs_corr": 0.0,
        "snr_db": 0.0,
        "scale_fit": 0.0,
        "out_peak_mv": 0.0,
        "heat_mw": 0.0,
        "noise_uv": 0.0,
        "size_score": circuit.size_score(),
        "frequency_hz": 0.0,
        "target_frequency_hz": 0.0,
        "frequency_stability_pct": 100.0,
        "temperature_c": AMBIENT_TEMPERATURE_C,
        "simulation_temperature_c": AMBIENT_TEMPERATURE_C,
        "max_junction_temperature_c": AMBIENT_TEMPERATURE_C,
        "temperature_rise_c": 0.0,
        "transistor_power_w": {},
        "transistor_junction_temperatures_c": {},
        "high_power_upgrade_recommended": False,
        "thermal_iterations": 0,
        "thermal_error": error,
    }


def evaluate_generic_candidate(
    idx: int,
    circuit: GenericCircuit,
    pwl_spec: str,
    t_step: float,
    t_stop: float,
    eval_times: np.ndarray,
    target_vals: np.ndarray,
    out_node: str,
    mode: str,
    allow_invert: bool,
    ac_coupled: bool,
    run_noise: bool,
    workers_dir: Path,
    save_output_path: Path | None = None,
    output_sample_rate: float = 44100.0,
    original_device_models: dict[str, str] | None = None,
) -> dict:
    """Simulate a GenericCircuit in ngspice and score against target output waveform."""
    work_dir = workers_dir / f"w_{idx}"
    temperature_c = AMBIENT_TEMPERATURE_C
    simulation_temperature_c = AMBIENT_TEMPERATURE_C
    junction_temperatures_c: dict[str, float] = {}
    sim_result = {}
    thermal_iterations = 0
    elapsed_s = 0.0
    noise_simulated = False
    for _ in range(MAX_THERMAL_ITERATIONS):
        heated_circuit = apply_temperature(circuit, temperature_c)
        run_noise_this_pass = run_noise and thermal_iterations > 0
        sim_result = _run_thermal_pass(
            heated_circuit,
            pwl_spec,
            t_step,
            t_stop,
            out_node,
            run_noise=run_noise_this_pass,
            temperature_c=simulation_temperature_c,
            work_dir=work_dir,
        )
        thermal_iterations += 1
        noise_simulated = noise_simulated or run_noise_this_pass
        if "error" in sim_result:
            return _invalid_candidate(sim_result["error"], circuit)
        elapsed_s += sim_result["elapsed_s"]
        transistor_power_w = sim_result["transistor_power_w"]
        estimated_temperature_c = estimate_board_temperature(
            sim_result["power_w"], sum(transistor_power_w.values())
        )
        junction_temperatures_c = {}
        for active in circuit.actives:
            if active.kind != "Q":
                continue
            junction_temperature_c = estimate_junction_temperature(
                active.model,
                transistor_power_w.get(active.name, 0.0),
                estimated_temperature_c,
            )
            if junction_temperature_c is not None:
                junction_temperatures_c[active.name] = junction_temperature_c
        max_junction_temperature_c = max(
            [estimated_temperature_c, *junction_temperatures_c.values()]
        )
        estimated_simulation_temperature_c = min(
            max_junction_temperature_c, MAX_SIMULATION_TEMPERATURE_C
        )
        if (
            abs(estimated_temperature_c - temperature_c) <= THERMAL_TOLERANCE_C
            and abs(estimated_simulation_temperature_c - simulation_temperature_c)
            <= THERMAL_TOLERANCE_C
        ):
            temperature_c = estimated_temperature_c
            simulation_temperature_c = estimated_simulation_temperature_c
            break
        temperature_c = estimated_temperature_c
        simulation_temperature_c = estimated_simulation_temperature_c
    else:
        return _invalid_candidate("thermal estimate did not converge", circuit)

    if run_noise and not noise_simulated:
        heated_circuit = apply_temperature(circuit, temperature_c)
        sim_result = _run_thermal_pass(
            heated_circuit,
            pwl_spec,
            t_step,
            t_stop,
            out_node,
            run_noise=True,
            temperature_c=simulation_temperature_c,
            work_dir=work_dir,
        )
        if "error" in sim_result:
            return _invalid_candidate(sim_result["error"], circuit)
        elapsed_s += sim_result["elapsed_s"]

    tran_rows = sim_result["tran_rows"]
    heat_mw = sim_result["power_w"] * 1e3
    noise_uv = sim_result["noise_uv"]
    transistor_power_w = sim_result["transistor_power_w"]
    high_power_upgrade_recommended = bool(
        _recommended_high_power_devices(circuit, junction_temperatures_c)
    )
    sim_t = tran_rows[:, 0]
    sim_vout = np.interp(eval_times, sim_t, tran_rows[:, 2])
    output_frequency_hz, frequency_variation = estimate_steady_frequency(sim_t, tran_rows[:, 2])
    target_frequency_hz, _ = estimate_steady_frequency(eval_times, target_vals)

    # Ignore initial 15% settle transient when evaluating steady-state waveform match
    settle_idx = max(1, int(0.15 * len(eval_times)))
    y = sim_vout[settle_idx:].copy()
    tgt = target_vals[settle_idx:].copy()
    if ac_coupled:
        y = y - np.mean(y)
        tgt = tgt - np.mean(tgt)

    y_std = float(np.std(y))
    t_std = float(np.std(tgt))
    corr = float(np.dot(y - np.mean(y), tgt - np.mean(tgt)) / (len(y) * y_std * t_std)) if (y_std > 1e-12 and t_std > 1e-12) else 0.0
    abs_corr = abs(corr)

    # Exact RMSE (respecting optional polarity inversion for inverting amplifier stages)
    if allow_invert and corr < 0:
        rmse_v = float(np.sqrt(np.mean((y + tgt) ** 2)))
    else:
        rmse_v = float(np.sqrt(np.mean((y - tgt) ** 2)))

    # Optimal linear fit SNR (independent of overall scale)
    denom = float(np.dot(tgt, tgt))
    scale = float(np.dot(y, tgt) / denom) if denom > 1e-18 else 0.0
    fit_err = y - scale * tgt
    sig_rms = float(np.sqrt(np.mean((scale * tgt) ** 2)))
    err_rms = float(np.sqrt(np.mean(fit_err ** 2)))
    snr_db = 20.0 * float(np.log10(max(sig_rms, 1e-12) / max(err_rms, 1e-12)))

    out_peak_mv = float(np.max(np.abs(y)) * 1e3)
    rmse_mv = rmse_v * 1e3
    size_score = circuit.size_score()

    if save_output_path is not None:
        out_to_save = sim_vout - np.mean(sim_vout[settle_idx:]) if ac_coupled else sim_vout
        save_signal_file(save_output_path, eval_times, out_to_save, sample_rate=output_sample_rate)

    # Lightweight preview arrays (<= 240 points) for web UI waveform chart
    step_ds = max(1, len(eval_times) // 240)
    preview_t = eval_times[::step_ds].tolist()
    preview_tgt = target_vals[::step_ds].tolist()
    preview_out = (sim_vout - np.mean(sim_vout[settle_idx:]) if ac_coupled else sim_vout)[::step_ds].tolist()

    if not np.isfinite([rmse_mv, corr, heat_mw, noise_uv]).all() or out_peak_mv < 0.2:
        loss = 1e6
    elif mode == "frequency":
        if target_frequency_hz <= 0.0 or output_frequency_hz <= 0.0:
            loss = 1e6
        else:
            frequency_error = abs(math.log(output_frequency_hz / target_frequency_hz))
            loss = (
                100.0 * frequency_error
                + 40.0 * frequency_variation
                + max(0.0, 20.0 - out_peak_mv) * 0.2
                + 0.03 * heat_mw
                + 0.05 * size_score
            )
    elif mode == "corr":
        loss = (
            (1.0 - abs_corr) * 25.0
            + max(0.0, 40.0 - snr_db) * 0.25
            - min(out_peak_mv, 500.0) * 0.004
            + 0.04 * heat_mw
            + 0.04 * noise_uv
            + 0.05 * size_score
        )
    else:
        # 'exact' mode: directly match target waveform amplitude & shape
        tgt_rms_mv = max(float(np.sqrt(np.mean(tgt ** 2)) * 1e3), 1.0)
        loss = (
            (rmse_mv / (0.1 * tgt_rms_mv))
            + (1.0 - abs_corr) * 10.0
            + max(0.0, 40.0 - snr_db) * 0.10
            + 0.05 * heat_mw
            + 0.06 * noise_uv
            + 0.05 * size_score
        )

    transistor_thermal_penalty = sum(
        1000.0
        + max(
            0.0,
            junction_temperature_c
            - float(TRANSISTOR_SPECS[active.model].get("safe_junction_c", 125.0)),
        )
        * 100.0
        for active in circuit.actives
        if active.kind == "Q" and active.model in TRANSISTOR_SPECS
        for junction_temperature_c in [junction_temperatures_c.get(active.name, 0.0)]
        if junction_temperature_c
        >= float(TRANSISTOR_SPECS[active.model].get("safe_junction_c", 125.0))
    )
    replacement_cost_penalty = 0.0
    for active in circuit.actives:
        if active.kind != "Q" or not bool(
            TRANSISTOR_SPECS.get(active.model, {}).get("high_power", False)
        ):
            continue
        original_model = (original_device_models or {}).get(active.name, active.model)
        if active.model != original_model:
            replacement_cost_penalty += max(
                0.0,
                float(TRANSISTOR_SPECS[active.model].get("cost_tier", 1.0))
                - float(TRANSISTOR_SPECS.get(original_model, {}).get("cost_tier", 1.0)),
            ) * 100.0
    loss += transistor_thermal_penalty + replacement_cost_penalty

    return {
        "valid": bool(loss < 1e5),
        "loss": float(loss),
        "sim_time_s": elapsed_s,
        "rmse_mv": rmse_mv,
        "corr": corr,
        "abs_corr": abs_corr,
        "snr_db": snr_db,
        "scale_fit": scale,
        "out_peak_mv": out_peak_mv,
        "heat_mw": heat_mw,
        "noise_uv": noise_uv,
        "size_score": size_score,
        "frequency_hz": float(output_frequency_hz),
        "target_frequency_hz": float(target_frequency_hz),
        "frequency_stability_pct": float(frequency_variation * 100.0),
        "temperature_c": float(temperature_c),
        "temperature_rise_c": float(temperature_c - AMBIENT_TEMPERATURE_C),
        "simulation_temperature_c": float(simulation_temperature_c),
        "max_junction_temperature_c": float(max_junction_temperature_c),
        "transistor_power_w": transistor_power_w,
        "transistor_junction_temperatures_c": junction_temperatures_c,
        "high_power_upgrade_recommended": high_power_upgrade_recommended,
        "thermal_iterations": thermal_iterations,
        "preview_t": preview_t,
        "preview_tgt": preview_tgt,
        "preview_out": preview_out,
    }


def run_generic_evolution(
    circuit_path: Path,
    input_path: Path,
    output_path: Path,
    out_dir: Path,
    in_source: str | None = None,
    out_node: str = "out",
    in_scale: float = 1.0,
    out_scale: float = 1.0,
    in_sample_rate: float | None = None,
    out_sample_rate: float | None = None,
    mode: str = "exact",
    allow_invert: bool = True,
    ac_coupled: bool = True,
    run_noise: bool = True,
    fixed_parts: set[str] | None = None,
    pop_size: int = 16,
    generations: int = 12,
    workers: int = 4,
    seed: int = 42,
) -> dict:
    """Run GA optimization on any SPICE schematic + input/output data files."""
    rng = random.Random(seed)
    in_times, in_volts, in_sr = load_signal_file(input_path, sample_rate=in_sample_rate, scale=in_scale)
    tgt_times, tgt_volts, tgt_sr = load_signal_file(output_path, sample_rate=out_sample_rate, scale=out_scale)

    t_stop = float(min(in_times[-1], tgt_times[-1]))
    # Keep evaluation grid dense enough for target, while SPICE steps cleanly through RF/audio
    max_sr = max(in_sr, tgt_sr)
    t_step = 1.0 / (2.0 * max_sr) if max_sr > 100_000 else 1.0 / max_sr
    eval_mask = tgt_times <= t_stop + 1e-12
    eval_times = tgt_times[eval_mask]
    target_vals = tgt_volts[eval_mask]
    pwl_spec = format_pwl_multiline(in_times, in_volts)

    seed_circuit = GenericCircuit.from_cir(
        circuit_path, in_source_name=in_source, fixed_parts=fixed_parts
    )
    original_device_models = {
        active.name: active.model
        for active in seed_circuit.actives
        if active.kind == "Q"
    }
    workers_dir = out_dir / "_workers"
    workers_dir.mkdir(parents=True, exist_ok=True)

    population = [seed_circuit.clone()] + [
        mutate_generic_circuit(seed_circuit, rng) for _ in range(pop_size - 1)
    ]

    best_overall: tuple[GenericCircuit, dict] | None = None
    seed_metrics: dict | None = None
    history: list[dict] = []
    improvement_steps: list[dict] = []

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for gen in range(generations):
            futs = [
                pool.submit(
                    evaluate_generic_candidate,
                    idx,
                    ind,
                    pwl_spec,
                    t_step,
                    t_stop,
                    eval_times,
                    target_vals,
                    out_node,
                    mode,
                    allow_invert,
                    ac_coupled,
                    run_noise,
                    workers_dir,
                    original_device_models=original_device_models,
                )
                for idx, ind in enumerate(population)
            ]
            results = [f.result() for f in futs]
            if gen == 0:
                seed_metrics = results[0]
                best_overall = (seed_circuit.clone(), dict(seed_metrics))

            scored = sorted(zip(population, results), key=lambda x: x[1]["loss"])
            gen_best_c, gen_best_m = scored[0]
            if gen_best_m["loss"] + 1e-6 < best_overall[1]["loss"]:
                prev_c, prev_m = best_overall
                step_changes = diff_circuits(prev_c, gen_best_c)
                if step_changes:
                    improvement_steps.append(
                        {
                            "step": len(improvement_steps) + 1,
                            "generation": gen,
                            "operation": gen_best_c.last_op,
                            "loss_before": round(prev_m["loss"], 4),
                            "loss_after": round(gen_best_m["loss"], 4),
                            "rmse_before_mv": round(prev_m["rmse_mv"], 3),
                            "rmse_after_mv": round(gen_best_m["rmse_mv"], 3),
                            "corr_before": round(prev_m["abs_corr"], 4),
                            "corr_after": round(gen_best_m["abs_corr"], 4),
                            "snr_before_db": round(prev_m["snr_db"], 2),
                            "snr_after_db": round(gen_best_m["snr_db"], 2),
                            "heat_before_mw": round(prev_m["heat_mw"], 3),
                            "heat_after_mw": round(gen_best_m["heat_mw"], 3),
                            "changes": step_changes,
                            "summary": "; ".join(c["summary"] for c in step_changes),
                        }
                    )
                best_overall = (gen_best_c.clone(), dict(gen_best_m))

            valid_n = sum(1 for _, m in scored if m["valid"])
            row = {
                "generation": gen,
                "valid": valid_n,
                "loss": gen_best_m["loss"],
                "rmse_mv": gen_best_m["rmse_mv"],
                "abs_corr": gen_best_m["abs_corr"],
                "snr_db": gen_best_m["snr_db"],
                "heat_mw": gen_best_m["heat_mw"],
                "noise_uv": gen_best_m["noise_uv"],
                "size": gen_best_m["size_score"],
                "frequency_hz": gen_best_m["frequency_hz"],
                "target_frequency_hz": gen_best_m["target_frequency_hz"],
                "frequency_stability_pct": gen_best_m["frequency_stability_pct"],
                "temperature_c": gen_best_m["temperature_c"],
                "temperature_rise_c": gen_best_m["temperature_rise_c"],
                "max_junction_temperature_c": gen_best_m["max_junction_temperature_c"],
                "tags": gen_best_c.summary_tags(),
            }
            history.append(row)
            print(
                f"Gen {gen:02d} ({valid_n:02d}/{pop_size} ok) | loss={row['loss']:.3f} | "
                f"|corr|={row['abs_corr']:.4f} | SNR={row['snr_db']:.2f}dB | "
                f"rmse={row['rmse_mv']:.2f}mV | heat={row['heat_mw']:.2f}mW | "
                f"size={row['size']:.1f} | {row['tags']}"
            )

            hot_parent = next(
                (
                    (circuit, metrics)
                    for circuit, metrics in scored
                    if metrics["high_power_upgrade_recommended"]
                ),
                None,
            )
            thermal_candidates = []
            if hot_parent is not None:
                hot_circuit, hot_metrics = hot_parent
                overheated_devices = _recommended_high_power_devices(
                    hot_circuit,
                    hot_metrics["transistor_junction_temperatures_c"],
                )
                upgraded = hot_circuit.clone()
                if any(
                    upgrade_high_power_transistor(upgraded, device_name)
                    for device_name in overheated_devices
                ):
                    thermal_candidates.append(upgraded)
            for candidate, _ in scored:
                downgrade_candidate = candidate.clone()
                downgraded = False
                for active in candidate.actives:
                    original_model = original_device_models.get(active.name)
                    if original_model is None or active.model == original_model:
                        continue
                    if downgrade_high_power_transistor(
                        downgrade_candidate, active.name, original_model
                    ):
                        downgraded = True
                        break
                if downgraded:
                    thermal_candidates.append(downgrade_candidate)
                    break
            thermal_candidates = thermal_candidates[:pop_size]
            elite_count = min(3, max(0, pop_size - len(thermal_candidates)))
            elites = [c.clone() for c, _ in scored[:elite_count]]
            next_pop = [*elites, *thermal_candidates]
            if len(next_pop) < pop_size:
                tuned = scored[0][0].clone()
                mutate_values(tuned, rng, prob=0.60, sigma=0.12)
                next_pop.append(tuned)
            while len(next_pop) < pop_size:
                pa = min(rng.sample(scored, min(3, len(scored))), key=lambda x: x[1]["loss"])[0]
                if rng.random() < 0.45:
                    pb = min(rng.sample(scored, min(3, len(scored))), key=lambda x: x[1]["loss"])[0]
                    child = crossover_generic(pa, pb, rng)
                else:
                    child = pa.clone()
                if rng.random() < 0.85:
                    child = mutate_generic_circuit(child, rng)
                next_pop.append(child)
            population = next_pop

    elapsed = time.perf_counter() - t_start
    assert best_overall is not None and seed_metrics is not None
    best_c, best_m = best_overall

    out_dir.mkdir(parents=True, exist_ok=True)
    best_cir = out_dir / "best_circuit.cir"
    overall_changes = diff_circuits(seed_circuit, best_c)
    best_hot_circuit = apply_temperature(best_c, best_m["temperature_c"])
    best_hot_circuit.title = (
        f"{best_c.title} - hot-state equivalent at {best_m['temperature_c']:.2f} C"
    )
    best_netlist_text = best_hot_circuit.to_netlist(
        pwl_spec=pwl_spec,
        t_step=t_step,
        t_stop=t_stop,
        out_node=out_node,
        work_dir=out_dir,
        run_noise=run_noise,
        temp_c=best_m["simulation_temperature_c"],
    )
    # Also create a clean human-readable .cir without the massive inline PWL dump for display/download
    display_pwl_spec = "SIN(0 20m 1k) ; replace with input PWL or file"
    if mode == "frequency":
        display_pwl_spec = "PWL(0 0 1e-9 0.2 2e-9 0) ; startup pulse example"
    display_netlist = best_hot_circuit.to_netlist(
        pwl_spec=display_pwl_spec,
        t_step=t_step,
        t_stop=t_stop,
        out_node=out_node,
        work_dir=out_dir,
        run_noise=run_noise,
        temp_c=best_m["simulation_temperature_c"],
    )
    best_cir.write_text(best_netlist_text, encoding="ascii")

    out_ext = ".wav" if output_path.suffix.lower() == ".wav" else ".dat"
    best_out_file = out_dir / f"best_output{out_ext}"
    best_eval_res = evaluate_generic_candidate(
        idx=0,
        circuit=best_c,
        pwl_spec=pwl_spec,
        t_step=t_step,
        t_stop=t_stop,
        eval_times=eval_times,
        target_vals=target_vals,
        out_node=out_node,
        mode=mode,
        allow_invert=allow_invert,
        ac_coupled=ac_coupled,
        run_noise=run_noise,
        workers_dir=out_dir / "_best_eval",
        save_output_path=best_out_file,
        output_sample_rate=tgt_sr,
        original_device_models=original_device_models,
    )

    clean_seed_m = {k: v for k, v in seed_metrics.items() if not k.startswith("preview_")}
    clean_best_m = {k: v for k, v in best_m.items() if not k.startswith("preview_")}
    payload = {
        "elapsed_s": elapsed,
        "circuit": str(circuit_path),
        "input": str(input_path),
        "output": str(output_path),
        "mode": mode,
        "seed_metrics": clean_seed_m,
        "best_metrics": clean_best_m,
        "overall_changes": overall_changes,
        "improvement_steps": improvement_steps,
        "best_diagram": best_c.format_diagram(),
        "best_netlist_clean": display_netlist,
        "history": history,
        "waveforms": {
            "times": best_eval_res["preview_t"],
            "target": best_eval_res["preview_tgt"],
            "seed_out": seed_metrics.get("preview_out", []),
            "best_out": best_eval_res["preview_out"],
        },
        "best_circuit_file": str(best_cir),
        "best_output_file": str(best_out_file),
    }
    (out_dir / "evolution_history.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("\n=== Generic Circuit Evolution Complete ===")
    print(f"Elapsed     : {elapsed:.2f} s")
    print(
        f"Seed -> Best: loss {seed_metrics['loss']:.3f} -> {best_m['loss']:.3f} | "
        f"|corr| {seed_metrics['abs_corr']:.4f} -> {best_m['abs_corr']:.4f} | "
        f"SNR {seed_metrics['snr_db']:.2f} -> {best_m['snr_db']:.2f} dB | "
        f"rmse {seed_metrics['rmse_mv']:.2f} -> {best_m['rmse_mv']:.2f} mV"
    )
    print(f"Improvement steps recorded: {len(improvement_steps)}")
    print("\n--- Best Schematic ---")
    print(best_c.format_diagram())
    print(f"\nSaved circuit : {best_cir}")
    print(f"Saved output  : {best_out_file}")
    return {
        "seed_circuit": seed_circuit,
        "best_circuit": best_c,
        **payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generic SPICE Circuit + Input/Output Data Optimizer")
    parser.add_argument("--circuit", type=Path, required=True, help="Input schematic .cir file")
    parser.add_argument("--input", type=Path, required=True, help="Input signal file (.dat/.csv/.wav/.npz)")
    parser.add_argument("--output", type=Path, required=True, help="Desired output file (.dat/.csv/.wav/.npz)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "latest")
    parser.add_argument("--in-source", type=str, default=None, help="Voltage source name in .cir (auto if omitted)")
    parser.add_argument("--out-node", type=str, default="out", help="Output node name in .cir")
    parser.add_argument("--in-scale", type=float, default=1.0, help="Scale factor for input values (e.g. WAV full-scale V)")
    parser.add_argument("--out-scale", type=float, default=1.0, help="Scale factor for target output values")
    parser.add_argument("--in-sr", type=float, default=None, help="Sample rate (Hz) if input is 1-col .dat")
    parser.add_argument("--out-sr", type=float, default=None, help="Sample rate (Hz) if target is 1-col .dat")
    parser.add_argument("--mode", choices=("exact", "corr", "frequency"), default="exact")
    parser.add_argument("--no-invert", action="store_true", help="Do not allow 180-deg phase inversion in exact mode")
    parser.add_argument("--dc-coupled", action="store_true", help="Do not subtract DC mean before comparing waveforms")
    parser.add_argument("--no-noise", action="store_true", help="Skip .noise analysis for passive/RF circuits")
    parser.add_argument("--fixed", type=str, default="R_src,R_load", help="Comma-separated fixed part names")
    parser.add_argument("--pop-size", type=int, default=16)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fixed_parts = {x.strip() for x in args.fixed.split(",") if x.strip()}
    run_generic_evolution(
        circuit_path=args.circuit,
        input_path=args.input,
        output_path=args.output,
        out_dir=args.out_dir,
        in_source=args.in_source,
        out_node=args.out_node,
        in_scale=args.in_scale,
        out_scale=args.out_scale,
        in_sample_rate=args.in_sr,
        out_sample_rate=args.out_sr,
        mode=args.mode,
        allow_invert=not args.no_invert,
        ac_coupled=not args.dc_coupled,
        run_noise=not args.no_noise,
        fixed_parts=fixed_parts,
        pop_size=args.pop_size,
        generations=args.generations,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
