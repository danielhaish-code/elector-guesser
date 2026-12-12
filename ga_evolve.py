"""Genetic Algorithm optimizer that evolves an analog audio amplifier circuit."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import time
import numpy as np

from audio_utils import generate_test_wav, read_wav_normalized, write_wav_normalized
from circuit_genome import (
    CircuitGenome,
    TRANSISTOR_MODELS,
    crossover,
    format_eng,
    match_shifter_to_transistor,
    mutate_genome,
    mutate_values,
    seed_amplifier_genome,
)
from sim_runner import evaluate_netlist, format_pwl_multiline

ROOT = Path(__file__).resolve().parent


def evaluate_candidate(
    idx: int,
    genome: CircuitGenome,
    pwl_spec: str,
    times: np.ndarray,
    in_volts: np.ndarray,
    sample_rate: int,
    t_step: float,
    t_stop: float,
    target_gain: float,
    workers_dir: Path,
) -> dict:
    """Compile a genome and evaluate it in an isolated worker directory."""
    work_dir = workers_dir / f"w_{idx}"
    work_dir.mkdir(parents=True, exist_ok=True)
    lib_path = os.path.relpath(ROOT / "models" / "transistors.lib", work_dir).replace("\\", "/")
    netlist = genome.to_netlist(
        pwl_spec=pwl_spec,
        t_step=t_step,
        t_stop=t_stop,
        lib_path=lib_path,
    )
    try:
        return evaluate_netlist(
            netlist=netlist,
            times=times,
            in_volts=in_volts,
            sample_rate=sample_rate,
            work_dir=work_dir,
            target_gain=target_gain,
            size_score=genome.size_score(),
            timeout_s=10.0,
        )
    except Exception as exc:
        return {
            "valid": False,
            "loss": 1e6,
            "error": str(exc),
            "measured_gain": 0.0,
            "waveform_rmse_mv": 999.0,
            "thd_pct": 100.0,
            "heat_total_mw": 999.0,
            "noise_uv_rms": 999.0,
            "size_score": genome.size_score(),
        }


def tournament_select(
    scored_pop: list[tuple[CircuitGenome, dict]], rng: random.Random, k: int = 3
) -> CircuitGenome:
    """Pick the lowest-loss candidate from k random individuals."""
    sample = rng.sample(scored_pop, min(k, len(scored_pop)))
    best = min(sample, key=lambda item: item[1]["loss"])
    return best[0]


def run_ga(
    input_wav: Path,
    target_gain: float = 12.0,
    pop_size: int = 16,
    generations: int = 15,
    workers: int = 4,
    seed: int = 42,
    input_full_scale_v: float = 0.04,
) -> tuple[CircuitGenome, dict, list[dict]]:
    """Run multi-objective GA optimization starting from the seed transistor amplifier."""
    rng = random.Random(seed)
    if not input_wav.exists():
        generate_test_wav(input_wav, sample_rate=44100, duration_s=0.05, peak_fraction=0.5)

    sr, in_norm = read_wav_normalized(input_wav)
    in_volts = in_norm * input_full_scale_v
    times = np.arange(len(in_volts), dtype=np.float64) / sr
    t_step = 1.0 / sr
    t_stop = float(times[-1])
    pwl_spec = format_pwl_multiline(times, in_volts)

    target_wav = ROOT / "data" / "target.wav"
    write_wav_normalized(target_wav, sr, np.clip(in_volts * target_gain, -1.0, 1.0))

    workers_dir = ROOT / "build" / "ga_workers"
    workers_dir.mkdir(parents=True, exist_ok=True)

    # Seed population: keep exact seed circuit + diverse BJT/MOSFET/JFET + shifted variants
    base_seed = seed_amplifier_genome()
    population: list[CircuitGenome] = [base_seed.clone()]
    for idx in range(1, pop_size):
        if idx < len(TRANSISTOR_MODELS):
            variant = base_seed.clone()
            variant.transistor_model = TRANSISTOR_MODELS[idx]
            match_shifter_to_transistor(variant, rng)
            population.append(variant)
        else:
            population.append(mutate_genome(base_seed, rng))

    history: list[dict] = []
    best_overall: tuple[CircuitGenome, dict] | None = None
    seed_metrics: dict | None = None

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for gen in range(generations):
            futures = [
                pool.submit(
                    evaluate_candidate,
                    idx,
                    genome,
                    pwl_spec,
                    times,
                    in_volts,
                    sr,
                    t_step,
                    t_stop,
                    target_gain,
                    workers_dir,
                )
                for idx, genome in enumerate(population)
            ]
            results = [fut.result() for fut in futures]
            if gen == 0:
                seed_metrics = results[0]

            scored = list(zip(population, results))
            scored.sort(key=lambda item: item[1]["loss"])

            gen_best_genome, gen_best_metrics = scored[0]
            if best_overall is None or gen_best_metrics["loss"] < best_overall[1]["loss"]:
                best_overall = (gen_best_genome.clone(), dict(gen_best_metrics))

            valid_count = sum(1 for _, m in scored if m.get("valid", False))
            summary = {
                "generation": gen,
                "valid_count": valid_count,
                "loss": gen_best_metrics["loss"],
                "gain": gen_best_metrics["measured_gain"],
                "rmse_mv": gen_best_metrics["waveform_rmse_mv"],
                "thd_pct": gen_best_metrics["thd_pct"],
                "heat_mw": gen_best_metrics["heat_total_mw"],
                "noise_uv": gen_best_metrics["noise_uv_rms"],
                "size": gen_best_metrics["size_score"],
                "transistor": gen_best_genome.transistor_model,
                "device_kind": gen_best_genome.device_kind(),
                "shifter": gen_best_genome.shifter.mode,
                "components": gen_best_genome.component_summary(),
            }
            history.append(summary)

            print(
                f"Gen {gen:02d} ({valid_count:02d}/{pop_size} ok) | "
                f"loss={summary['loss']:.3f} | "
                f"gain={summary['gain']:+.2f}x | "
                f"rmse={summary['rmse_mv']:.2f}mV | "
                f"thd={summary['thd_pct']:.2f}% | "
                f"heat={summary['heat_mw']:.2f}mW | "
                f"noise={summary['noise_uv']:.2f}uV | "
                f"size={summary['size']:.1f} | "
                f"dev={summary['transistor']}[{summary['device_kind']}/{summary['shifter']}]"
            )

            # Build next generation (elitism + fine-tuning + crossover/mutation)
            elite_count = min(3, pop_size)
            next_pop = [g.clone() for g, _ in scored[:elite_count]]

            # Local fine-tuning offspring of the current best
            if len(next_pop) < pop_size:
                tuned = scored[0][0].clone()
                mutate_values(tuned, rng, prob=0.65, sigma=0.12)
                next_pop.append(tuned)

            while len(next_pop) < pop_size:
                p_a = tournament_select(scored, rng)
                if rng.random() < 0.50:
                    p_b = tournament_select(scored, rng)
                    child = crossover(p_a, p_b, rng)
                else:
                    child = p_a.clone()
                if rng.random() < 0.85:
                    child = mutate_genome(child, rng)
                next_pop.append(child)

            population = next_pop

    total_time = time.perf_counter() - t_start
    assert best_overall is not None and seed_metrics is not None
    best_genome, best_metrics = best_overall

    # Save best evolved netlist, WAV output, and evolution log
    best_cir_path = ROOT / "circuits" / "best_evolved.cir"
    best_netlist = best_genome.to_netlist(
        pwl_spec=pwl_spec,
        t_step=t_step,
        t_stop=t_stop,
        lib_path="../models/transistors.lib",
    )
    best_cir_path.write_text(best_netlist, encoding="ascii")

    best_wav_path = ROOT / "data" / "output_best.wav"
    best_eval_dir = ROOT / "build" / "best_eval"
    best_eval_dir.mkdir(parents=True, exist_ok=True)
    best_lib_rel = os.path.relpath(ROOT / "models" / "transistors.lib", best_eval_dir).replace("\\", "/")
    evaluate_netlist(
        netlist=best_genome.to_netlist(
            pwl_spec=pwl_spec,
            t_step=t_step,
            t_stop=t_stop,
            lib_path=best_lib_rel,
        ),
        times=times,
        in_volts=in_volts,
        sample_rate=sr,
        work_dir=best_eval_dir,
        target_gain=target_gain,
        size_score=best_genome.size_score(),
        output_wav=best_wav_path,
    )

    history_path = ROOT / "data" / "ga_history.json"
    history_path.write_text(
        json.dumps(
            {
                "elapsed_s": total_time,
                "target_gain": target_gain,
                "seed_metrics": seed_metrics,
                "best_metrics": best_metrics,
                "best_diagram": best_genome.format_diagram(),
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Evolution Complete ===")
    print(f"Elapsed Time : {total_time:.2f} s ({pop_size * generations} circuit sims)")
    print(
        f"Seed -> Best : loss {seed_metrics['loss']:.3f} -> {best_metrics['loss']:.3f} | "
        f"gain {seed_metrics['measured_gain']:.2f}x -> {best_metrics['measured_gain']:.2f}x | "
        f"rmse {seed_metrics['waveform_rmse_mv']:.2f} -> {best_metrics['waveform_rmse_mv']:.2f} mV | "
        f"heat {seed_metrics['heat_total_mw']:.2f} -> {best_metrics['heat_total_mw']:.2f} mW | "
        f"noise {seed_metrics['noise_uv_rms']:.2f} -> {best_metrics['noise_uv_rms']:.2f} uV"
    )
    print("\n--- Best Evolved Circuit Diagram ---")
    print(best_genome.format_diagram())
    print(f"\nSaved netlist : {best_cir_path}")
    print(f"Saved WAV     : {best_wav_path}")
    print(f"Saved log     : {history_path}")
    return best_genome, best_metrics, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Evolve analog audio amplifier via GA + ngspice")
    parser.add_argument("--input-wav", type=Path, default=ROOT / "data" / "input.wav")
    parser.add_argument("--target-gain", type=float, default=12.0)
    parser.add_argument("--pop-size", type=int, default=16)
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_ga(
        input_wav=args.input_wav,
        target_gain=args.target_gain,
        pop_size=args.pop_size,
        generations=args.generations,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
