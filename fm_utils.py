"""FM transmission sample generator and demodulated audio quality utilities."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from audio_utils import write_wav_normalized


def generate_fm_transmission(
    duration_s: float = 0.004,
    rf_sample_rate: int = 4_000_000,
    carrier_hz: float = 455_000.0,
    freq_dev_hz: float = 30_000.0,
    carrier_amp_v: float = 2.5,
    audio_sample_rate: int = 44100,
    target_audio_wav: Path | None = None,
    fm_samples_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate FM-modulated RF/IF samples from a clean audio message signal.

    Returns:
        times_rf: RF sample timestamps (s)
        fm_volts: FM-modulated voltage samples (V)
        msg_rf: Ground-truth audio message at RF timestamps (normalized [-1, 1])
        msg_audio: Ground-truth audio message resampled at audio_sample_rate
    """
    n_rf = int(round(duration_s * rf_sample_rate))
    times_rf = np.arange(n_rf, dtype=np.float64) / rf_sample_rate

    # Clean audio message: 1 kHz fundamental + 2 kHz harmonic with smooth fade-in
    fade_len = min(n_rf, int(0.0003 * rf_sample_rate))
    env = np.ones(n_rf, dtype=np.float64)
    if fade_len > 0:
        env[:fade_len] = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len) / fade_len))

    msg_rf = (
        0.75 * np.sin(2.0 * np.pi * 1000.0 * times_rf)
        + 0.25 * np.sin(2.0 * np.pi * 2000.0 * times_rf)
    ) * env
    msg_rf /= max(float(np.max(np.abs(msg_rf))), 1e-12)

    # Instantaneous phase: 2*pi*fc*t + 2*pi*df * integral(m(tau) dtau)
    dt = 1.0 / rf_sample_rate
    phase_mod = 2.0 * np.pi * freq_dev_hz * np.cumsum(msg_rf) * dt
    fm_volts = carrier_amp_v * np.cos(2.0 * np.pi * carrier_hz * times_rf + phase_mod)

    # Resample ground-truth audio message to 44.1 kHz WAV
    n_audio = max(1, int(round(duration_s * audio_sample_rate)))
    times_audio = np.arange(n_audio, dtype=np.float64) / audio_sample_rate
    msg_audio = np.interp(times_audio, times_rf, msg_rf)

    if target_audio_wav is not None:
        write_wav_normalized(target_audio_wav, audio_sample_rate, msg_audio * 0.8)

    if fm_samples_path is not None:
        fm_samples_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            fm_samples_path,
            times_rf=times_rf,
            fm_volts=fm_volts,
            msg_rf=msg_rf,
            rf_sample_rate=rf_sample_rate,
            carrier_hz=carrier_hz,
            freq_dev_hz=freq_dev_hz,
        )

    return times_rf, fm_volts, msg_rf, msg_audio


def evaluate_demodulated_audio(
    times_rf: np.ndarray,
    sim_out_rf: np.ndarray,
    msg_rf: np.ndarray,
    rf_sample_rate: int,
    audio_sample_rate: int = 44100,
    settle_s: float = 0.0008,
) -> dict:
    """Compare simulated demodulator output against the original audio message."""
    settle_idx = min(len(times_rf) // 3, int(settle_s * rf_sample_rate))
    t_steady = times_rf[settle_idx:]
    y = sim_out_rf[settle_idx:] - np.mean(sim_out_rf[settle_idx:])
    m = msg_rf[settle_idx:] - np.mean(msg_rf[settle_idx:])

    # Optimal signed linear fit y ~ scale * m (handles discriminator slope polarity)
    denom = float(np.dot(m, m))
    scale = float(np.dot(y, m) / denom) if denom > 1e-18 else 0.0
    residual = y - scale * m

    y_std = float(np.std(y))
    m_std = float(np.std(m))
    corr = float(np.dot(y, m) / (len(y) * y_std * m_std)) if y_std > 1e-12 and m_std > 1e-12 else 0.0

    signal_rms = float(np.sqrt(np.mean((scale * m) ** 2)))
    err_rms = float(np.sqrt(np.mean(residual ** 2)))
    audio_snr_db = 20.0 * float(np.log10(max(signal_rms, 1e-12) / max(err_rms, 1e-12)))

    # Resample simulated audio output to 44.1 kHz
    duration_s = float(times_rf[-1] - times_rf[0])
    n_audio = max(1, int(round(duration_s * audio_sample_rate)))
    times_audio = np.arange(n_audio, dtype=np.float64) / audio_sample_rate
    audio_out = np.interp(times_audio, times_rf, sim_out_rf)
    audio_out = audio_out - np.mean(audio_out[len(audio_out) // 4 :])
    peak = float(np.max(np.abs(audio_out)))
    audio_norm = (audio_out / peak * 0.8) if peak > 1e-9 else audio_out

    return {
        "audio_corr": corr,
        "abs_corr": abs(corr),
        "audio_snr_db": audio_snr_db,
        "audio_peak_mv": float(np.max(np.abs(y)) * 1e3),
        "fit_scale_mv": abs(scale) * 1e3,
        "audio_rmse_mv": err_rms * 1e3,
        "audio_out_norm": audio_norm,
    }
