"""Shared ngspice simulation runner and audio/heat/noise/distortion evaluator."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

from audio_utils import (
    generate_test_wav,
    read_wav_normalized,
    write_wav_normalized,
)

ROOT = Path(__file__).resolve().parent


def _resolve_ngspice_executable() -> Path:
    configured = os.environ.get("NGSPICE_EXE")
    if configured:
        configured_path = Path(configured).expanduser()
        if configured_path.is_file():
            return configured_path
        located = shutil.which(configured)
        if located:
            return Path(located)
        return configured_path

    installed = shutil.which("ngspice")
    if installed:
        return Path(installed)
    if os.name == "nt":
        return ROOT / "tools" / "ngspice" / "Spice64" / "bin" / "ngspice_con.exe"
    return Path("ngspice")


NGSPICE_EXE = _resolve_ngspice_executable()


def ngspice_available() -> bool:
    return NGSPICE_EXE.is_file() and (os.name == "nt" or os.access(NGSPICE_EXE, os.X_OK))


def format_pwl_multiline(times: np.ndarray, volts: np.ndarray, per_line: int = 8) -> str:
    """Format (time, volt) samples into an inline SPICE PWL(...) specification."""
    pairs = [f"{t:.8e} {v:.8e}" for t, v in zip(times, volts)]
    lines = ["PWL(" + " ".join(pairs[:per_line])]
    for i in range(per_line, len(pairs), per_line):
        lines.append("+ " + " ".join(pairs[i : i + per_line]))
    lines[-1] += ")"
    return "\n".join(lines)


def parse_wrdata(path: Path) -> tuple[list[str], np.ndarray]:
    """Parse an ngspice wrdata ASCII file with header row (wr_vecnames)."""
    if not path.exists():
        raise FileNotFoundError(f"Missing ngspice output file: {path}")
    lines = [ln.strip() for ln in path.read_text(encoding="ascii").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError(f"Unexpected empty wrdata file: {path}")
    headers = lines[0].split()
    rows = np.loadtxt(lines[1:], dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[np.newaxis, :]
    return headers, rows


def estimate_thd_pct(signal: np.ndarray, sample_rate: int, f0_hz: float = 1000.0) -> float:
    """Estimate harmonic distortion (%) for a dominant test tone after startup settle."""
    tail = signal[len(signal) // 2 :]
    if len(tail) < 32:
        return 100.0
    tail = tail - np.mean(tail)
    win = np.hanning(len(tail))
    spec = np.abs(np.fft.rfft(tail * win))
    freqs = np.fft.rfftfreq(len(tail), d=1.0 / sample_rate)

    def peak_near(target_hz: float, bw_hz: float = 120.0) -> float:
        mask = np.abs(freqs - target_hz) <= bw_hz
        return float(np.max(spec[mask])) if np.any(mask) else 0.0

    fund = peak_near(f0_hz)
    if fund <= 1e-12:
        return 100.0
    harmonics_sq = sum(peak_near(k * f0_hz) ** 2 for k in (2, 3, 4, 5))
    return 100.0 * float(np.sqrt(harmonics_sq)) / fund


def evaluate_netlist(
    netlist: str,
    times: np.ndarray,
    in_volts: np.ndarray,
    sample_rate: int,
    work_dir: Path,
    target_gain: float = 12.0,
    size_score: float = 9.0,
    output_wav: Path | None = None,
    timeout_s: float = 15.0,
) -> dict:
    """Run ngspice on a full SPICE netlist string and return performance metrics."""
    if not ngspice_available():
        raise FileNotFoundError(
            "ngspice executable is unavailable; install ngspice or set the NGSPICE_EXE environment variable"
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("op_metrics.txt", "noise_metrics.txt", "tran_out.txt"):
        p = work_dir / fname
        if p.exists():
            p.unlink()

    cir_path = work_dir / "run_amp.cir"
    cir_path.write_text(netlist, encoding="ascii")

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(NGSPICE_EXE), "-b", "run_amp.cir"],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed_s = time.perf_counter() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            f"ngspice failed (code {proc.returncode}):\n{proc.stdout[-500:]}\n{proc.stderr[-500:]}"
        )

    _, op_rows = parse_wrdata(work_dir / "op_metrics.txt")
    # op_metrics.txt columns: scale v(base) v(emit) v(col) v_ce p_supply
    v_base, v_emit, v_col, v_ce, p_supply = op_rows[0, 1:6]

    _, noise_rows = parse_wrdata(work_dir / "noise_metrics.txt")
    onoise_total_v = float(noise_rows[0, 1])

    _, tran_rows = parse_wrdata(work_dir / "tran_out.txt")
    sim_t = tran_rows[:, 0]
    sim_vout = tran_rows[:, 2]

    out_sampled = np.interp(times, sim_t, sim_vout)
    settle_idx = min(len(times) // 4, int(0.005 * sample_rate))
    steady_in = in_volts[settle_idx:]
    steady_out = out_sampled[settle_idx:] - np.mean(out_sampled[settle_idx:])

    denom = float(np.dot(steady_in, steady_in))
    measured_gain = float(np.dot(steady_out, steady_in) / denom) if denom > 1e-18 else 0.0

    # Compare magnitude-aligned waveform against target gain magnitude
    target_steady = steady_in * (-target_gain if measured_gain < 0 else target_gain)
    rmse_v = float(np.sqrt(np.mean((steady_out - target_steady) ** 2)))
    rms_out = float(np.sqrt(np.mean(steady_out ** 2)))
    snr_db = 20.0 * float(np.log10(max(rms_out, 1e-12) / max(onoise_total_v, 1e-12)))
    thd_pct = estimate_thd_pct(steady_out, sample_rate, f0_hz=1000.0)

    if output_wav is not None:
        write_wav_normalized(output_wav, sample_rate, np.clip(out_sampled, -1.0, 1.0))

    heat_total_mw = float(abs(p_supply) * 1e3)
    noise_uv_rms = float(abs(onoise_total_v) * 1e6)
    waveform_rmse_mv = rmse_v * 1e3

    # Reject non-amplifying or heavily clipping circuits
    valid = np.isfinite([waveform_rmse_mv, thd_pct, heat_total_mw, noise_uv_rms]).all()
    if not valid or abs(measured_gain) < 1.5 or thd_pct > 25.0:
        loss = 1e6
    else:
        loss = (
            (waveform_rmse_mv / 10.0)
            + 0.50 * thd_pct
            + 0.06 * heat_total_mw
            + 0.08 * noise_uv_rms
            + 0.05 * size_score
        )

    return {
        "valid": bool(valid and loss < 1e5),
        "loss": float(loss),
        "sim_time_s": elapsed_s,
        "v_base_v": float(v_base),
        "v_emit_v": float(v_emit),
        "v_col_v": float(v_col),
        "v_ce_v": float(v_ce),
        "heat_total_mw": heat_total_mw,
        "noise_uv_rms": noise_uv_rms,
        "snr_db": snr_db,
        "measured_gain": measured_gain,
        "target_gain": target_gain,
        "waveform_rmse_mv": waveform_rmse_mv,
        "thd_pct": thd_pct,
        "size_score": float(size_score),
        "peak_in_mv": float(np.max(np.abs(steady_in)) * 1e3),
        "peak_out_mv": float(np.max(np.abs(steady_out)) * 1e3),
    }


def run_simulation(
    input_wav: Path,
    target_wav: Path,
    output_wav: Path,
    input_full_scale_v: float = 0.04,
    target_gain: float = 12.0,
) -> dict:
    """Run ngspice on circuits/seed_bjt_amp.cir for standalone verification."""
    sr, in_norm = read_wav_normalized(input_wav)
    in_volts = in_norm * input_full_scale_v
    times = np.arange(len(in_volts), dtype=np.float64) / sr
    t_step = 1.0 / sr
    t_stop = float(times[-1])

    write_wav_normalized(target_wav, sr, np.clip(in_volts * target_gain, -1.0, 1.0))

    from circuit_genome import seed_amplifier_genome

    genome = seed_amplifier_genome()
    pwl_spec = format_pwl_multiline(times, in_volts)
    work_dir = ROOT / "build"
    work_dir.mkdir(parents=True, exist_ok=True)
    lib_rel = os.path.relpath(ROOT / "models" / "transistors.lib", work_dir).replace("\\", "/")
    netlist = genome.to_netlist(
        pwl_spec=pwl_spec,
        t_step=t_step,
        t_stop=t_stop,
        lib_path=lib_rel,
    )
    return evaluate_netlist(
        netlist=netlist,
        times=times,
        in_volts=in_volts,
        sample_rate=sr,
        work_dir=work_dir,
        target_gain=target_gain,
        size_score=genome.size_score(),
        output_wav=output_wav,
    )


def main() -> None:
    input_wav = ROOT / "data" / "input.wav"
    target_wav = ROOT / "data" / "target.wav"
    output_wav = ROOT / "data" / "output_sim.wav"

    generate_test_wav(input_wav, sample_rate=44100, duration_s=0.05, peak_fraction=0.5)
    metrics = run_simulation(input_wav, target_wav, output_wav, target_gain=12.0)

    print("=== Single-Transistor Audio Amplifier Simulation ===")
    print(f"Sim time         : {metrics['sim_time_s']*1000:.1f} ms")
    print(
        f"DC Bias          : Vb={metrics['v_base_v']:.3f} V, "
        f"Ve={metrics['v_emit_v']:.3f} V, Vc={metrics['v_col_v']:.3f} V, "
        f"Vce={metrics['v_ce_v']:.3f} V"
    )
    print(
        f"Audio Gain       : {metrics['measured_gain']:.2f}x "
        f"(in peak={metrics['peak_in_mv']:.1f} mV -> out peak={metrics['peak_out_mv']:.1f} mV)"
    )
    print(f"Waveform RMSE    : {metrics['waveform_rmse_mv']:.2f} mV (vs {metrics['target_gain']:.1f}x target)")
    print(f"THD (1 kHz)      : {metrics['thd_pct']:.2f} %")
    print(f"Heat (Power)     : Total Supply={metrics['heat_total_mw']:.2f} mW")
    print(f"Noise (20-20kHz) : {metrics['noise_uv_rms']:.2f} uVrms (SNR = {metrics['snr_db']:.1f} dB)")
    print(f"Size Score       : {metrics['size_score']:.1f}")
    print(f"Fitness Loss     : {metrics['loss']:.3f}")


if __name__ == "__main__":
    main()
