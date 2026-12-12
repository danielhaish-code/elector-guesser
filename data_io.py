"""Generic time-series data I/O supporting .dat, .txt, .csv, .wav, and .npz files."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from audio_utils import read_wav_normalized, write_wav_normalized


def load_signal_file(
    path: str | Path,
    sample_rate: float | None = None,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Load (times, values) from .dat/.txt/.csv, .wav, or .npz.

    Supported formats:
      - .wav: 16-bit PCM WAV, normalized [-1, 1] * scale
      - .dat / .txt / .csv:
          * 2 columns: time  voltage (ignores comment lines starting with # or *)
          * 1 column: voltage samples (requires sample_rate or defaults to 44100 Hz)
      - .npz: looks for (times, values) or (times_rf, fm_volts) / (times_rf, msg_rf)
    """
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".wav":
        sr, norm = read_wav_normalized(p)
        values = norm * scale
        times = np.arange(len(values), dtype=np.float64) / float(sr)
        return times, values, float(sr)

    if suffix == ".npz":
        data = np.load(p)
        if "times" in data and "values" in data:
            times = data["times"].astype(np.float64)
            values = data["values"].astype(np.float64) * scale
        elif "times_rf" in data and "fm_volts" in data:
            times = data["times_rf"].astype(np.float64)
            values = data["fm_volts"].astype(np.float64) * scale
        else:
            keys = list(data.keys())
            raise ValueError(f"Unsupported .npz keys in {p}: {keys}")
        dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0 / 44100.0
        return times, values, 1.0 / dt

    # Text / .dat / .csv
    rows: list[list[float]] = []
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("*") or line.startswith(";"):
            continue
        # Allow comma, semicolon, or whitespace separation
        parts = line.replace(",", " ").replace(";", " ").split()
        try:
            nums = [float(tok) for tok in parts]
        except ValueError:
            # Skip header row
            continue
        if nums:
            rows.append(nums)

    if not rows:
        raise ValueError(f"No numeric samples found in {p}")

    arr = np.asarray(rows, dtype=np.float64)
    if arr.shape[1] >= 2:
        times = arr[:, 0]
        values = arr[:, 1] * scale
        dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0 / 44100.0
        sr = (1.0 / dt) if dt > 0 else 44100.0
        return times, values, sr

    values = arr[:, 0] * scale
    sr = float(sample_rate) if sample_rate else 44100.0
    times = np.arange(len(values), dtype=np.float64) / sr
    return times, values, sr


def save_signal_file(
    path: str | Path,
    times: np.ndarray,
    values: np.ndarray,
    sample_rate: float | None = None,
) -> None:
    """Save simulated (time, value) waveform to .dat/.csv or .wav."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower()

    if suffix == ".wav":
        sr = int(round(sample_rate)) if sample_rate else 44100
        peak = float(np.max(np.abs(values)))
        norm = (values / peak * 0.85) if peak > 1.0 else values
        write_wav_normalized(p, sr, norm)
        return

    with open(p, "w", encoding="ascii") as f:
        f.write("# time_s value_v\n")
        for t, v in zip(times, values):
            f.write(f"{t:.9e} {v:.9e}\n")
