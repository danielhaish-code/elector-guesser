"""Utilities for converting WAV/ADC audio samples to SPICE PWL files and back."""

from pathlib import Path
import wave
import numpy as np


def generate_test_wav(
    path: str | Path,
    sample_rate: int = 44100,
    duration_s: float = 0.05,
    peak_fraction: float = 0.5,
) -> tuple[int, np.ndarray]:
    """Create a 16-bit mono WAV test clip (1 kHz + 2.5 kHz audio tone)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    n_samples = int(sample_rate * duration_s)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    # Smooth Hann fade-in over first 2 ms to avoid step transients at t=0
    fade_len = min(n_samples, int(0.002 * sample_rate))
    envelope = np.ones(n_samples, dtype=np.float64)
    if fade_len > 0:
        envelope[:fade_len] = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len) / fade_len))

    signal = (0.7 * np.sin(2.0 * np.pi * 1000.0 * t) + 0.3 * np.sin(2.0 * np.pi * 2500.0 * t)) * envelope
    signal = signal / np.max(np.abs(signal)) * peak_fraction

    pcm = np.clip(np.round(signal * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return sample_rate, signal


def read_wav_normalized(path: str | Path) -> tuple[int, np.ndarray]:
    """Read a mono/stereo 16-bit PCM WAV file into float64 samples in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Only 16-bit PCM WAV is supported (got sampwidth={sampwidth})")

    data = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return sr, data


def write_wav_normalized(path: str | Path, sample_rate: int, samples: np.ndarray) -> None:
    """Write float64 samples (clipped to [-1, 1]) as a 16-bit mono WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def wav_to_pwl(
    wav_path: str | Path,
    pwl_path: str | Path,
    full_scale_volts: float = 0.04,
) -> tuple[int, np.ndarray, float]:
    """Convert WAV samples into an ngspice PWL voltage vector file (time voltage pairs)."""
    sr, samples = read_wav_normalized(wav_path)
    volts = samples * full_scale_volts
    times = np.arange(len(volts), dtype=np.float64) / sr

    pwl_path = Path(pwl_path)
    pwl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pwl_path, "w", encoding="ascii") as f:
        for t, v in zip(times, volts):
            f.write(f"{t:.9e} {v:.9e}\n")

    duration = float(times[-1]) if len(times) > 0 else 0.0
    return sr, volts, duration
