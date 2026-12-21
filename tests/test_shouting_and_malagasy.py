"""
Tests des améliorations « voix criées » et malgache.
Lancement (depuis la racine du projet) : venv/bin/python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules import audio_utils, malagasy_text  # noqa: E402
from modules import step2_diarization as step2  # noqa: E402
from modules import step3_translation as step3  # noqa: E402
from modules import step4_voice_cloning as step4  # noqa: E402


class AudioUtilsTests(unittest.TestCase):
    def test_limit_peak_scales_instead_of_clipping(self):
        data = np.array([0.5, 2.0, -1.0], dtype=np.float32)
        out = audio_utils.limit_peak(data, 0.97)
        self.assertAlmostEqual(float(np.max(np.abs(out))), 0.97, places=5)
        np.testing.assert_allclose(out / out[1], data / data[1], rtol=1e-5)

    def test_loudness_gain_is_clamped(self):
        sr = 16000
        quiet = (0.01 * np.sin(np.linspace(0, 2000, sr))).astype(np.float32)
        loud = (0.5 * np.sin(np.linspace(0, 2000, sr))).astype(np.float32)
        gain = audio_utils.loudness_gain(quiet, sr, loud, sr, -9.0, 9.0)
        self.assertAlmostEqual(20 * np.log10(gain), 9.0, places=3)

    def test_prepare_for_whisper_is_16k_and_normalised(self):
        sr = 44100
        t = np.linspace(0, 1, sr, endpoint=False)
        stereo = np.stack([np.sin(2 * np.pi * 300 * t)] * 2, axis=1).astype(np.float32) * 3.0
        for variant in audio_utils.WHISPER_VARIANTS:
            out = audio_utils.prepare_for_whisper(stereo, sr, variant)
            self.assertEqual(out.ndim, 1)
            self.assertAlmostEqual(out.size / 16000, 1.3, delta=0.01)
            self.assertLessEqual(float(np.max(np.abs(out))), 0.91)

    def test_speech_duration_ignores_edge_silence(self):
        sr = 16000
        audio = np.zeros(sr * 3, dtype=np.float32)
        audio[sr:2 * sr] = 0.3 * np.sin(np.linspace(0, 3000, sr))
        self.assertAlmostEqual(audio_utils.speech_duration(audio, sr), 1.0, delta=0.05)


class MalagasyTextTests(unittest.TestCase):
    def test_numbers_become_words(self):
        self.assertEqual(malagasy_text.number_to_words(5), "dimy")
        self.assertEqual(malagasy_text.number_to_words(25), "dimy amby roapolo")
        self.assertEqual(malagasy_text.number_to_words(1000), "arivo")

    def test_chunks_only_contain_vocabulary_and_keep_pauses(self):
        chunks = malagasy_text.prepare_chunks("Salama ! Nahoana ianao no tsy tonga, Édouard ? J'ai 3 fois…")
        self.assertGreaterEqual(len(chunks), 4)
        self.assertEqual(chunks[0], ("salama", "strong"))
        for text, pause in chunks:
            self.assertTrue(set(text) <= malagasy_text.MMS_ALLOWED, text)
            self.assertIn(pause, ("strong", "weak", "none"))
        self.assertIn("telo", " ".join(c for c, _ in chunks))

    def test_long_chunks_are_split(self):
        chunks = malagasy_text.prepare_chunks(" ".join(["tsara"] * 100), max_chars=60)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c) <= 60 for c, _ in chunks))


class ShoutedTextTests(unittest.TestCase):
    def test_uppercase_is_lowered_before_translation(self):
        self.assertEqual(step3._normaliser_texte_crie("WORTHY!"), "Worthy!")
        self.assertEqual(step3._normaliser_texte_crie("I'M NOT AFRAID. I WILL FIGHT!"), "I'm not afraid. I will fight!")
        self.assertEqual(step3._normaliser_texte_crie("Hello World"), "Hello World")


class HallucinationTests(unittest.TestCase):
    def test_loops_and_noise_are_removed(self):
        clean = step3._nettoyer_transcription
        self.assertEqual(clean("Ah! " * 30), "Ah!")
        self.assertEqual(clean("No! No! No! No!"), "No!")
        self.assertEqual(clean("I'm not sure what's going on here. " * 8), "")
        self.assertEqual(clean("the the the the the"), "")
        self.assertEqual(clean("RRRRRRRRRRRRRRRRRRRR"), "")
        self.assertEqual(clean("Grrrrrrrr"), "")
        self.assertEqual(clean("1 2 3 4 5 6 7 8 9 10 11 12 13 14"), "")
        self.assertEqual(clean("Implementing Regulation (EU) No 182/2011"), "")
        self.assertEqual(clean("МУЗЫКАЛЬНАЯ ЗАСТАВКА"), "")
        self.assertEqual(clean("AHHHHHHHHHHHHHH", 2.0), "AHH")
        self.assertEqual(clean("I choose!", 2.0), "I choose!")
        self.assertEqual(clean("Every ending is a return to the first breath.", 5.0), "Every ending is a return to the first breath.")


class FakeWhisper:
    """Simule Whisper : rien d'intelligible pendant `good_after` appels, puis une phrase."""

    def __init__(self, good_after: int):
        self.calls = []
        self.good_after = good_after

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        ok = len(self.calls) > self.good_after
        seg = SimpleNamespace(
            text=" WORTHY!" if ok else " ", start=0.0, end=1.0,
            avg_logprob=-0.3 if ok else -2.5, no_speech_prob=0.1 if ok else 0.9,
        )
        info = SimpleNamespace(language="en", language_probability=0.95)
        return iter([seg]), info


class TranscriptionTests(unittest.TestCase):
    def _run(self, whisper):
        engine = step3.TranscripteurTraducteur.__new__(step3.TranscripteurTraducteur)
        engine.whisper = whisper
        engine.whisper_device = "cpu"
        engine.whisper_model_size = "tiny"
        engine.source_lang = "auto"
        engine._language_votes = {}
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "seg.wav"
            sf.write(str(wav), 0.5 * np.sin(np.linspace(0, 4000, 32000)).astype(np.float32), 16000)
            return engine.transcrire_audio(wav)

    def test_shouted_segment_is_recovered_with_other_variant(self):
        whisper = FakeWhisper(good_after=1)
        text, lang = self._run(whisper)
        self.assertEqual((text, lang), ("WORTHY!", "en"))
        self.assertEqual(len(whisper.calls), 2)
        # Les filtres internes qui jettent les cris doivent être désactivés
        self.assertIsNone(whisper.calls[0]["no_speech_threshold"])
        self.assertIsNone(whisper.calls[0]["log_prob_threshold"])

    def test_pure_noise_returns_empty(self):
        text, _ = self._run(FakeWhisper(good_after=99))
        self.assertEqual(text, "")


class DiarizationTests(unittest.TestCase):
    def test_fragmented_clusters_are_regrouped(self):
        rng = np.random.default_rng(0)
        centers = np.eye(3, 16) * 5.0
        X = np.vstack([c + rng.normal(0, 0.05, (20, 16)) for c in centers] + [centers[0] + rng.normal(0, 0.05, (1, 16))])
        labels = np.arange(len(X))  # un « acteur » par fenêtre
        out = step2._limit_speaker_clusters(X, labels, max_speakers=4, min_windows=2)
        self.assertLessEqual(len(np.unique(out)), 4)
        self.assertEqual(len(np.unique(out[:20])), 1)
        self.assertEqual(out[0], out[60])
        self.assertNotEqual(out[0], out[20])


class XttsStabilityTests(unittest.TestCase):
    def test_runaway_generation_is_retried_and_best_kept(self):
        sr = 24000
        durations = iter([12.0, 0.9])  # 1er essai : XTTS « bavarde », 2e essai : correct
        manager = step4.VoiceManager.__new__(step4.VoiceManager)

        def fake_once(speaker, text, ref, lang, out, kwargs):
            dur = next(durations)
            sf.write(str(out), 0.3 * np.sin(np.linspace(0, 8000 * dur, int(sr * dur))).astype(np.float32), sr)

        manager._xtts_once = fake_once
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tts_raw.wav"
            manager._speak_xtts_stable("V1", "Commencer.", "ref.wav", "fr", out)
            data, rate = sf.read(str(out))
            self.assertAlmostEqual(len(data) / rate, 0.9, delta=0.05)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["tts_raw.wav"])


if __name__ == "__main__":
    unittest.main()
