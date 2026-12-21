"""
Utilitaires audio (numpy / scipy) partagés par la diarisation, la transcription
et la synthèse vocale. Ils servent surtout à mieux gérer les voix criées
(saturation, niveau très élevé) et à raccorder le volume du doublage à l'original.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
from scipy import signal


def to_mono(data: np.ndarray) -> np.ndarray:
    """Convertit un tableau (frames,) ou (frames, channels) en mono float32."""
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    return data


def resample(data: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or data.size == 0:
        return data.astype(np.float32)
    g = gcd(int(sr_in), int(sr_out))
    return signal.resample_poly(data, sr_out // g, sr_in // g).astype(np.float32)


def read_mono_slice(
    path: str | Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> Tuple[np.ndarray, int]:
    """Lit une portion d'un fichier audio et la renvoie en mono float32."""
    info = sf.info(str(path))
    sr = info.samplerate
    start = int(max(0, round(start_sec * sr)))
    stop = info.frames if end_sec is None else int(min(info.frames, round(end_sec * sr)))
    if stop <= start:
        return np.zeros(0, dtype=np.float32), sr
    data, _ = sf.read(str(path), start=start, frames=stop - start, dtype="float32", always_2d=True)
    return to_mono(data), sr


def limit_peak(data: np.ndarray, ceiling: float = 0.97) -> np.ndarray:
    """
    Évite l'écrêtage brutal en réduisant le gain global si le signal dépasse `ceiling`.
    Un simple `np.clip` déforme les cris (Demucs produit souvent des pics > 1.0).
    """
    data = np.asarray(data, dtype=np.float32)
    if data.size == 0:
        return data
    peak = float(np.max(np.abs(data)))
    if peak > ceiling:
        data = data * (ceiling / peak)
    return data.astype(np.float32)


def clipping_ratio(data: np.ndarray, threshold: float = 0.98) -> float:
    """Proportion d'échantillons saturés (proche de ±1)."""
    if data.size == 0:
        return 0.0
    return float(np.mean(np.abs(data) >= threshold))


def active_rms(data: np.ndarray, sr: int, frame_ms: float = 30.0) -> float:
    """RMS calculé uniquement sur les trames de parole (ignore silences et pauses)."""
    if data.size == 0:
        return 0.0
    frame = max(1, int(sr * frame_ms / 1000.0))
    usable = (data.size // frame) * frame
    if usable == 0:
        return float(np.sqrt(np.mean(data * data)))
    frames = data[:usable].reshape(-1, frame)
    energy = np.mean(frames * frames, axis=1)
    peak_energy = float(np.max(energy))
    if peak_energy <= 1e-12:
        return 0.0
    active = energy[energy >= peak_energy * 0.01]  # -20 dB sous la trame la plus forte
    return float(np.sqrt(np.mean(active))) if active.size else 0.0


def _filter(data: np.ndarray, sr: int, low: float | None, high: float | None) -> np.ndarray:
    nyq = sr / 2.0
    if low and high:
        sos = signal.butter(4, [low / nyq, min(high, nyq * 0.95) / nyq], btype="bandpass", output="sos")
    elif low:
        sos = signal.butter(4, low / nyq, btype="highpass", output="sos")
    elif high:
        sos = signal.butter(4, min(high, nyq * 0.95) / nyq, btype="lowpass", output="sos")
    else:
        return data
    return signal.sosfilt(sos, data).astype(np.float32)


WHISPER_VARIANTS = ("normal", "bandpass")


def prepare_for_whisper(data: np.ndarray, sr: int, variant: str = "normal") -> np.ndarray:
    """
    Prépare un extrait pour Faster-Whisper (16 kHz mono, niveau normalisé).

    - "normal"   : passe-haut léger + normalisation du pic.
    - "bandpass" : bande 100-4500 Hz, qui atténue les harmoniques parasites des cris saturés.
    """
    mono = to_mono(data)
    if mono.size == 0:
        return mono
    mono = resample(mono, sr, 16000)
    if variant == "bandpass":
        mono = _filter(mono, 16000, 100.0, 4500.0)
    else:
        mono = _filter(mono, 16000, 70.0, None)
    peak = float(np.max(np.abs(mono)))
    if peak > 1e-6:
        mono = mono * (0.9 / peak)
    # Whisper a besoin d'un peu de silence autour des mots collés au bord de l'extrait.
    pad = np.zeros(int(0.15 * 16000), dtype=np.float32)
    return np.concatenate([pad, mono.astype(np.float32), pad])


def loudness_gain(
    speech: np.ndarray,
    sr: int,
    reference: np.ndarray,
    ref_sr: int,
    min_gain_db: float = -9.0,
    max_gain_db: float = 9.0,
) -> float:
    """Gain linéaire à appliquer à `speech` pour égaler le niveau de parole de `reference`."""
    speech_rms = active_rms(speech, sr)
    ref_rms = active_rms(reference, ref_sr)
    if speech_rms < 1e-5 or ref_rms < 1e-5:
        return 1.0
    gain_db = 20.0 * np.log10(ref_rms / speech_rms)
    gain_db = float(np.clip(gain_db, min_gain_db, max_gain_db))
    return float(10.0 ** (gain_db / 20.0))


def match_loudness_file(
    speech_path: str | Path,
    reference_path: str | Path,
    min_gain_db: float = -9.0,
    max_gain_db: float = 9.0,
) -> float:
    """
    Réécrit `speech_path` avec le niveau de parole de `reference_path` (réplique originale).
    Un cri doublé par une voix murmurée est ainsi remis au bon volume, sans saturation.
    Retourne le gain appliqué.
    """
    speech, sr = read_mono_slice(speech_path)
    reference, ref_sr = read_mono_slice(reference_path)
    if speech.size == 0 or reference.size == 0:
        return 1.0
    gain = loudness_gain(speech, sr, reference, ref_sr, min_gain_db, max_gain_db)
    if abs(gain - 1.0) < 0.03:
        return 1.0
    out = limit_peak(speech * gain, 0.95)
    sf.write(str(speech_path), out, sr, subtype="PCM_16")
    return gain


def speech_duration(data: np.ndarray, sr: int, frame_ms: float = 20.0) -> float:
    """Durée entre la première et la dernière trame audible (silences d'extrémité exclus)."""
    if data.size == 0:
        return 0.0
    frame = max(1, int(sr * frame_ms / 1000.0))
    usable = (data.size // frame) * frame
    if usable == 0:
        return data.size / sr
    energy = np.mean(data[:usable].reshape(-1, frame) ** 2, axis=1)
    voiced = np.nonzero(energy >= float(np.max(energy)) * 0.003)[0]  # -25 dB sous le pic
    if voiced.size == 0:
        return 0.0
    return float((voiced[-1] - voiced[0] + 1) * frame / sr)


def normalize_peak_file(path: str | Path, target: float = 0.9) -> None:
    """Ramène le pic d'un WAV à `target` (jamais d'écrêtage)."""
    data, sr = read_mono_slice(path)
    if data.size == 0:
        return
    peak = float(np.max(np.abs(data)))
    if peak > 1e-6 and abs(peak - target) > 0.02:
        sf.write(str(path), (data * (target / peak)).astype(np.float32), sr, subtype="PCM_16")
