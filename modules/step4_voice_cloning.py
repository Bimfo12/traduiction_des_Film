"""
Étape 4 : Synthèse vocale & Clonage de Voix des Acteurs (Multilingue).
Prend en charge :
- XTTS-v2 pour le clonage vocal dans les langues supportées (FR, EN, ES, DE, IT, PT, ...)
- Meta MMS-TTS (ex: facebook/mms-tts-mlg pour le Malgache) via transformers VitsModel
- Google Text-to-Speech (gTTS) en secours ou si explicitement sélectionné
"""

import atexit
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

# Permet l'import direct de config quel que soit le dossier d'exécution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf
import torch
from pydub import AudioSegment
from gtts import gTTS

import config
from clonnage_vocal import install_torchaudio_patch, patch_xtts_transformers_compat
from pydub.silence import detect_nonsilent
from modules.segment_sync import assembler_segment_video_musique_voix, get_media_duration
from modules import audio_utils, malagasy_text

# Patch de sécurité pour torchaudio.load afin d'éviter l'erreur libnvrtc.so.13 / torchcodec
install_torchaudio_patch()


class SeedVCWorker:
    """Keeps Seed-VC loaded in its own interpreter and converts many dialogue clips."""

    def __init__(self) -> None:
        default_repo_dir = (Path(config.BASE_DIR) / "external" / "seed-vc").resolve()
        self.repo_dir = Path(
            os.environ.get("SEED_VC_REPO_DIR") or config.SEED_VC_REPO_DIR
        ).expanduser().resolve()
        configured_python = str(
            os.environ.get("SEED_VC_PYTHON") or config.SEED_VC_PYTHON
        )
        resolved_python = shutil.which(configured_python) or configured_python

        # Auto-provision Seed-VC on Colab if the notebook cell or CLI didn't run setup yet.
        is_colab = Path("/content").is_dir() or str(config.BASE_DIR).startswith("/content")
        needs_repo = not (self.repo_dir / "inference.py").is_file()
        needs_env = (
            not os.environ.get("SEED_VC_PYTHON")
            and Path(resolved_python).resolve() == Path(sys.executable).resolve()
        )
        if is_colab and self.repo_dir == default_repo_dir and (needs_repo or needs_env):
            import importlib
            import seed_vc_setup

            importlib.reload(seed_vc_setup)
            settings = seed_vc_setup.ensure_seed_vc_environment(config.BASE_DIR)
            self.repo_dir = Path(settings["SEED_VC_REPO_DIR"]).expanduser().resolve()
            configured_python = settings["SEED_VC_PYTHON"]

        if not (self.repo_dir / "inference.py").is_file():
            raise FileNotFoundError(
                "Seed-VC introuvable. Clone son dépôt dans "
                f"{self.repo_dir} ou configure SEED_VC_REPO_DIR."
            )

        self.python = shutil.which(configured_python) or configured_python
        if not Path(self.python).is_file():
            raise FileNotFoundError(
                f"Interpréteur Seed-VC introuvable : {self.python}. "
                "Configure SEED_VC_PYTHON avec le Python de son environnement."
            )

        worker_script = Path(__file__).with_name("seed_vc_worker.py").resolve()
        self.process = subprocess.Popen(
            [self.python, str(worker_script), "--repo", str(self.repo_dir)],
            cwd=self.repo_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        if self.process.stdout is None:
            self.process.terminate()
            raise RuntimeError("Impossible de lire le canal de démarrage Seed-VC.")
        ready_line = self.process.stdout.readline()
        if not ready_line:
            self.process.wait()
            raise RuntimeError(
                "Seed-VC n'a pas pu démarrer. Vérifie ses dépendances dans "
                f"l'environnement {self.python}."
            )
        try:
            ready = json.loads(ready_line)
        except json.JSONDecodeError as exc:
            self.close()
            raise RuntimeError(f"Réponse de démarrage Seed-VC invalide : {ready_line!r}") from exc
        if not ready.get("ready"):
            self.close()
            raise RuntimeError(f"Réponse de démarrage Seed-VC inattendue : {ready!r}")
        atexit.register(self.close)

    def convert(
        self,
        source_path: Path,
        reference_path: str | Path,
        output_path: Path,
    ) -> Path:
        if self.process.poll() is not None or self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("Le processus Seed-VC s'est arrêté avant la conversion.")

        request = {
            "command": "convert",
            "source": str(source_path.resolve()),
            "target": str(Path(reference_path).resolve()),
            "destination": str(output_path.resolve()),
            "diffusion_steps": int(config.SEED_VC_DIFFUSION_STEPS),
            "inference_cfg_rate": float(config.SEED_VC_INFERENCE_CFG_RATE),
            "fp16": bool(config.SEED_VC_FP16),
        }
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        response_line = self.process.stdout.readline()
        if not response_line:
            raise RuntimeError("Seed-VC s'est arrêté sans retourner de résultat.")

        response = json.loads(response_line)
        if not response.get("ok"):
            raise RuntimeError(f"Échec Seed-VC : {response.get('error', 'erreur inconnue')}")

        converted_path = Path(response["destination"])
        if not converted_path.is_file() or converted_path.stat().st_size <= 1000:
            raise RuntimeError("Seed-VC a retourné un fichier audio vide ou incomplet.")
        return converted_path

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is None or process.poll() is not None:
            return
        if process.stdin is not None:
            process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class VoiceManager:
    """
    Gestionnaire de synthèse vocale multilingue pour les acteurs du film.
    Supporte :
    - XTTS v2 (clonage vocal de l'acteur pour les langues supportées)
    - Meta MMS-TTS (ex: facebook/mms-tts-mlg pour le Malgache)
    - gTTS (Google TTS)
    """

    def __init__(
        self,
        voices: Dict[str, str] | None = None,
        engine: str | None = None,
        model_name: str = config.XTTS_MODEL_NAME,
        gpu: bool = config.USE_CUDA,
        segments_dir: str | Path | None = None,
        target_lang: str | None = None,
    ):
        self.target_lang = config.resolve_language_code(target_lang or config.TARGET_LANGUAGE)
        requested_engine = (engine or config.TTS_ENGINE or "auto").lower()
        self.engine = config.resolve_tts_engine_for_language(requested_engine, self.target_lang)
        self.voices = voices or {}
        self.segments_dir = Path(segments_dir).resolve() if segments_dir else None
        self.use_gpu = bool(gpu and torch.cuda.is_available())
        self.device = torch.device("cuda" if self.use_gpu else "cpu")
        self.cloneur = None
        self.xtts = None
        self.vc_model = None
        self.seed_vc_worker = None
        self.mms_vc_engine = str(
            getattr(config, "MMS_VOICE_CONVERSION_ENGINE", "freevc")
        ).strip().lower()
        self._mms_models: Dict[str, tuple] = {}

        if self.target_lang == "mg" and requested_engine in ("xtts", "gtts"):
            print("🇲🇬 Langue cible Malgache détectée : utilisation de facebook/mms-tts-mlg + clonage vocal de l'acteur.")

        if self.engine == "mms":
            mms_model_id = config.get_mms_model_for_language(self.target_lang)
            if not mms_model_id:
                raise RuntimeError(f"Aucun modèle MMS-TTS trouvé pour la langue '{self.target_lang}'.")
            self._load_mms_model(mms_model_id)
            if getattr(config, "MMS_ENABLE_VOICE_CONVERSION", True):
                if self.mms_vc_engine == "seed_vc":
                    print("Chargement du convertisseur vocal Seed-VC dans son environnement isolé...")
                    self.seed_vc_worker = SeedVCWorker()
                    print("✓ Processus Seed-VC prêt (modèles chargés à la première conversion).")
                elif self.mms_vc_engine == "freevc":
                    self._load_vc_model()
                else:
                    raise ValueError(
                        "MMS_VOICE_CONVERSION_ENGINE doit valoir 'seed_vc' ou 'freevc'."
                    )
        elif self.engine == "xtts":
            print("Chargement du moteur de clonage vocal XTTS v2...")
            try:
                from clonnage_vocal import CloneurVocalActeur
                seg_folder = self.segments_dir or (Path(config.DEFAULT_WORK_DIR) / "video" / "segments")
                self.cloneur = CloneurVocalActeur(
                    segments_dir=seg_folder,
                    model_name=model_name,
                    gpu=self.use_gpu
                )
                self.xtts = self.cloneur.tts
                print("✓ Modèle XTTS v2 initialisé pour le clonage de chaque acteur.")
            except Exception as e:
                print(f"⚠️ Échec chargement CloneurVocalActeur ({e}), tentative TTS directe...")
                try:
                    patch_xtts_transformers_compat()
                    from TTS.api import TTS
                    patch_xtts_transformers_compat()
                    self.xtts = TTS(
                        model_name=model_name,
                        progress_bar=False,
                        gpu=self.use_gpu
                    )
                    print("✓ XTTS v2 direct initialisé.")
                except Exception as e2:
                    raise RuntimeError(
                        f"Impossible d'initialiser XTTS pour cloner les voix : {e2}"
                    ) from e2
        else:
            print("✓ Moteur de synthèse vocale : Google Text-to-Speech (gTTS)")

    def _load_vc_model(self) -> None:
        """Charge le modèle de conversion vocale Coqui FreeVC24 pour cloner la voix de l'acteur sur MMS-TTS."""
        if self.vc_model is not None:
            return

        vc_model_name = getattr(
            config,
            "VOICE_CONVERSION_MODEL_NAME",
            "voice_conversion_models/multilingual/vctk/freevc24",
        )
        print(f"Chargement du modèle de conversion vocale ({vc_model_name}) pour conserver la voix des acteurs...")
        try:
            patch_xtts_transformers_compat()
            from TTS.api import TTS
            patch_xtts_transformers_compat()
        except Exception as exc:
            print(f"⚠️ Conversion vocale indisponible ({exc}). Repli sur la voix synthétique MMS sans clonage.")
            return

        # Sur Colab, les libs cuDNN chargées pour Faster-Whisper peuvent entrer en conflit avec celles de
        # PyTorch (CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH) : on retente sans cuDNN, puis sur CPU.
        attempts = [(True, True), (True, False), (False, False)] if self.use_gpu else [(False, True)]
        last_exc: Exception | None = None
        for use_gpu, cudnn in attempts:
            torch.backends.cudnn.enabled = cudnn
            try:
                self.vc_model = TTS(model_name=vc_model_name, progress_bar=False, gpu=use_gpu)
                mode = ("GPU" if use_gpu else "CPU") + ("" if cudnn else " sans cuDNN")
                print(f"✓ Conversion vocale prête ({vc_model_name}, {mode}).")
                return
            except Exception as exc:
                last_exc = exc
                print(f"  ⚠️ Conversion vocale : échec ({exc}), nouvel essai...")
        self.vc_model = None
        print(
            f"⚠️ Conversion vocale indisponible ({last_exc}). "
            "Repli sur la voix synthétique MMS sans clonage."
        )

    @staticmethod
    def _is_cudnn_error(exc: Exception) -> bool:
        return "cudnn" in str(exc).lower()

    def _convert_voice(self, source_wav: Path, reference_wav: str | Path, output_path: Path) -> None:
        """Conversion FreeVC24 ; en cas d'erreur cuDNN, nouvelle tentative sans cuDNN."""
        try:
            self.vc_model.voice_conversion_to_file(
                source_wav=str(source_wav), target_wav=str(reference_wav), file_path=str(output_path)
            )
        except Exception as exc:
            if not self._is_cudnn_error(exc) or not torch.backends.cudnn.enabled:
                raise
            print("  ⚠️ Erreur cuDNN : désactivation de cuDNN pour la conversion vocale.")
            torch.backends.cudnn.enabled = False
            self.vc_model.voice_conversion_to_file(
                source_wav=str(source_wav), target_wav=str(reference_wav), file_path=str(output_path)
            )

    def _resolve_reference_wav(
        self,
        speaker: str,
        reference_wav: str | Path | None = None,
    ) -> str | None:
        """Résout le chemin vers la voix de référence d'un acteur (priorité à la référence consolidée)."""
        ref_source = self.voices.get(speaker)
        if not ref_source and reference_wav:
            ref_source = reference_wav
        if ref_source and os.path.isfile(str(ref_source)):
            return str(Path(ref_source).resolve())
        return None

    def _load_mms_model(self, model_id: str) -> tuple:
        """Charge et met en cache un modèle Meta MMS-TTS (ex: facebook/mms-tts-mlg)."""
        if model_id in self._mms_models:
            return self._mms_models[model_id]

        from transformers import AutoTokenizer, VitsModel

        print(f"Chargement du modèle Meta MMS-TTS ({model_id}) sur {self.device}...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = VitsModel.from_pretrained(model_id)
        model.to(self.device)
        model.eval()
        # VITS est stochastique : moins de bruit = voix plus stable et plus intelligible
        model.noise_scale = float(getattr(config, "MMS_NOISE_SCALE", model.noise_scale))
        model.noise_scale_duration = float(getattr(config, "MMS_NOISE_SCALE_DURATION", model.noise_scale_duration))
        model.speaking_rate = float(getattr(config, "MMS_SPEAKING_RATE", model.speaking_rate))
        self._mms_models[model_id] = (model, tokenizer)
        sr = int(getattr(model.config, "sampling_rate", 16000))
        print(f"✓ Modèle MMS-TTS prêt : {model_id} ({sr} Hz)")
        return model, tokenizer

    @staticmethod
    def _normalize_text_for_mms(text: str) -> str:
        """Normalise la ponctuation typographique avant tokenisation VitsTokenizer."""
        replacements = {
            "’": "'",
            "‘": "'",
            "ʼ": "'",
            "`": "'",
            "«": '"',
            "»": '"',
            "“": '"',
            "”": '"',
            "—": "-",
            "–": "-",
            "…": "...",
        }
        cleaned = text
        for src_ch, dst_ch in replacements.items():
            cleaned = cleaned.replace(src_ch, dst_ch)
        return re.sub(r"\s+", " ", cleaned).strip()

    def _mms_waveform(self, model, tokenizer, text: str, model_id: str) -> np.ndarray | None:
        """Génère la forme d'onde MMS d'un morceau de texte (None si rien à prononcer)."""
        if not text.strip():
            return None
        inputs = tokenizer(text, return_tensors="pt")
        if inputs["input_ids"].numel() == 0:
            alnum_only = re.sub(r"[^\w\s'-]", " ", text).strip()
            inputs = tokenizer(alnum_only, return_tensors="pt")
        if inputs["input_ids"].numel() == 0:
            return None
        inputs = {key: val.to(self.device) for key, val in inputs.items()}
        with torch.no_grad():
            waveform = model(**inputs).waveform
        audio_np = waveform[0].detach().cpu().float().numpy()
        if audio_np.size == 0:
            raise RuntimeError(f"Waveform vide générée par {model_id}.")
        return audio_np

    def _speak_mms(
        self,
        text: str,
        output_path: Path,
        language: str,
        reference_wav: str | Path | None = None,
    ) -> Path:
        """
        Synthétise la parole avec Meta MMS-TTS (ex: facebook/mms-tts-mlg),
        puis applique la conversion vocale (FreeVC24) vers la voix de référence de l'acteur si disponible.
        """
        model_id = config.get_mms_model_for_language(language)
        if not model_id:
            raise RuntimeError(f"Aucun modèle MMS-TTS configuré pour la langue '{language}'.")

        model, tokenizer = self._load_mms_model(model_id)
        sampling_rate = int(getattr(model.config, "sampling_rate", 16000))

        if language == "mg":
            # Chiffres -> mots, lettres hors vocabulaire translittérées, pauses aux ponctuations
            chunks = malagasy_text.prepare_chunks(
                text, max_chars=int(getattr(config, "MMS_MAX_CHARS_PER_CHUNK", 160))
            )
        else:
            chunks = [(self._normalize_text_for_mms(text), "none")]

        pause_sec = float(getattr(config, "MMS_SENTENCE_PAUSE_SECONDS", 0.18))
        pause_lengths = {"strong": pause_sec, "weak": pause_sec * 0.6, "none": 0.0}
        pieces: List[np.ndarray] = []
        for idx, (chunk, pause) in enumerate(chunks):
            wave = self._mms_waveform(model, tokenizer, chunk, model_id)
            if wave is None:
                continue
            pieces.append(wave)
            if pause_lengths[pause] > 0 and idx < len(chunks) - 1:
                pieces.append(np.zeros(int(pause_lengths[pause] * sampling_rate), dtype=np.float32))

        if not pieces:
            raise ValueError(f"Texte impossible à tokeniser pour {model_id} : {text!r}")

        audio_np = np.clip(np.concatenate(pieces), -1.0, 1.0)
        peak = float(np.max(np.abs(audio_np)))
        if peak > 1e-6:
            audio_np = audio_np * (0.9 / peak)

        # MMS supplies Malagasy pronunciation; voice conversion only transfers the actor timbre.
        has_ref = bool(reference_wav and os.path.isfile(str(reference_wav)))
        if (self.vc_model is not None or self.seed_vc_worker is not None) and has_ref:
            mms_raw_path = output_path.with_name(output_path.stem + "_mms_raw.wav")
            try:
                # Short source clips need a little padding for stable voice conversion.
                min_samples = int(0.5 * sampling_rate)
                if audio_np.shape[0] < min_samples:
                    pad_each = (min_samples - audio_np.shape[0]) // 2 + int(0.05 * sampling_rate)
                    audio_for_vc = np.pad(audio_np, (pad_each, pad_each), mode="constant")
                else:
                    audio_for_vc = audio_np

                sf.write(str(mms_raw_path), audio_for_vc, sampling_rate, subtype="PCM_16")
                if self.seed_vc_worker is not None:
                    self.seed_vc_worker.convert(
                        source_path=mms_raw_path,
                        reference_path=reference_wav,
                        output_path=output_path,
                    )
                else:
                    self._convert_voice(mms_raw_path, reference_wav, output_path)
                if output_path.is_file() and output_path.stat().st_size > 1000:
                    source_duration = audio_np.shape[0] / sampling_rate
                    converted_duration = get_media_duration(output_path)
                    duration_tolerance = max(0.12, source_duration * 0.05)
                    if converted_duration < source_duration - duration_tolerance:
                        print(
                            f"  ⚠️ {self.mms_vc_engine.upper()} a raccourci la réplique "
                            f"({converted_duration:.2f}s au lieu de {source_duration:.2f}s). "
                            "Conservation de la synthèse MMS complète pour ne pas couper la phrase."
                        )
                        sf.write(str(output_path), audio_np, sampling_rate, subtype="PCM_16")
                    else:
                        audio_utils.normalize_peak_file(output_path, 0.9)
                    return output_path
                raise RuntimeError(f"Fichier de sortie {self.mms_vc_engine.upper()} vide ou trop petit.")
            except Exception as exc:
                print(
                    f"  ⚠️ Conversion vocale {self.mms_vc_engine.upper()} en échec ({exc}), "
                    "conservation de la voix MMS brute."
                )
                sf.write(str(output_path), audio_np, sampling_rate, subtype="PCM_16")
                return output_path
            finally:
                mms_raw_path.unlink(missing_ok=True)

        if getattr(config, "MMS_ENABLE_VOICE_CONVERSION", True) and not has_ref:
            print(f"  ⚠️ Référence vocale absente pour {output_path.stem}; MMS sera utilisé sans clonage.")

        sf.write(str(output_path), audio_np, sampling_rate, subtype="PCM_16")
        return output_path

    @staticmethod
    def _xtts_generation_kwargs(temperature_offset: float = 0.0) -> Dict:
        kwargs = {
            "repetition_penalty": float(getattr(config, "XTTS_REPETITION_PENALTY", 10.0)),
            "top_k": int(getattr(config, "XTTS_TOP_K", 50)),
            "top_p": float(getattr(config, "XTTS_TOP_P", 0.85)),
        }
        temperature = float(getattr(config, "XTTS_TEMPERATURE", 0.0))
        if temperature > 0:
            kwargs["temperature"] = max(0.1, temperature + temperature_offset)
        return kwargs

    def _xtts_once(self, speaker: str, text: str, ref_source: str, xtts_lang: str, output_path: Path, kwargs: Dict) -> None:
        """Une génération XTTS (cloneur personnalisé, sinon XTTS direct)."""
        if self.cloneur is not None:
            try:
                self.cloneur.cloner_voix(
                    text=text,
                    reference_segment=ref_source,
                    output_file=output_path,
                    language=xtts_lang,
                    generation_kwargs=kwargs,
                )
                return
            except Exception as e:
                if self.xtts is None:
                    raise
                print(f"  ⚠️ CloneurVocalActeur en échec pour {speaker} ({e}), essai XTTS direct...")

        try:
            try:
                self.xtts.tts_to_file(
                    text=text, speaker_wav=ref_source, language=xtts_lang, file_path=str(output_path), **kwargs
                )
            except TypeError:
                self.xtts.tts_to_file(
                    text=text, speaker_wav=ref_source, language=xtts_lang, file_path=str(output_path)
                )
        except Exception as e:
            hint = ""
            if "get_seq_length" in str(e):
                hint = " (incompatibilité transformers >= 5.x : installez 'transformers>=4.43.0,<5.0.0' et redémarrez le runtime)"
            raise RuntimeError(f"Échec du clonage XTTS pour {speaker} : {e}{hint}") from e

    def _speak_xtts_stable(self, speaker: str, text: str, ref_source: str, xtts_lang: str, output_path: Path) -> Path:
        """
        XTTS « bavarde » parfois sur les textes très courts (ex: un mot qui dure 12 s) ou s'arrête trop tôt.
        On compare la durée parlée à la durée attendue et on régénère (autre graine, température plus
        basse) en gardant la meilleure tentative.
        """
        max_attempts = max(1, int(getattr(config, "XTTS_MAX_ATTEMPTS", 3)))
        max_ratio = float(getattr(config, "XTTS_MAX_DURATION_RATIO", 2.2))
        min_ratio = float(getattr(config, "XTTS_MIN_DURATION_RATIO", 0.35))
        expected = max(0.8, len(text.strip()) / float(getattr(config, "TTS_CHARS_PER_SEC", 14.0)))
        base_seed = torch.initial_seed() % 2147483647

        best_path: Path | None = None
        best_error = float("inf")
        try:
            for attempt in range(max_attempts):
                candidate = output_path.with_name(f"{output_path.stem}_try{attempt}.wav")
                if attempt:
                    torch.manual_seed((base_seed + 1009 * attempt) % 2147483647)
                self._xtts_once(
                    speaker, text, ref_source, xtts_lang, candidate,
                    self._xtts_generation_kwargs(-0.08 * attempt),
                )
                samples, sr = audio_utils.read_mono_slice(candidate)
                duration = audio_utils.speech_duration(samples, sr)
                ratio = duration / expected
                error = abs(np.log(max(ratio, 1e-3)))
                if error < best_error:
                    if best_path is not None:
                        best_path.unlink(missing_ok=True)
                    best_path, best_error = candidate, error
                else:
                    candidate.unlink(missing_ok=True)
                if min_ratio <= ratio <= max_ratio:
                    break
                print(f"  ↻ XTTS : {duration:.1f}s pour ~{expected:.1f}s attendues, nouvelle tentative ({attempt + 1}/{max_attempts}).")
            shutil.move(str(best_path), str(output_path))
            return output_path
        finally:
            for leftover in output_path.parent.glob(f"{output_path.stem}_try*.wav"):
                leftover.unlink(missing_ok=True)

    def register_voice(self, speaker: str, voice_file: str | Path):
        """Enregistre ou met à jour la référence vocale d'un acteur."""
        self.voices[speaker] = str(Path(voice_file).resolve())

    def speak(
        self,
        speaker: str,
        text: str,
        output_file: str | Path,
        language: str | None = None,
        reference_wav: str | Path | None = None
    ) -> Path:
        """
        Génère un fichier WAV dans la langue cible demandée :
        - Malgache ('mg') : facebook/mms-tts-mlg
        - Langues supportées par XTTS : clonage vocal XTTS v2
        - Autres / gTTS : Meta MMS-TTS ou Google TTS
        """
        output_path = Path(output_file).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if not text or not text.strip():
            raise ValueError("Le texte à synthétiser est vide.")

        lang_code = config.resolve_language_code(language or self.target_lang)
        lang_info = config.get_language_info(lang_code)
        effective_engine = config.resolve_tts_engine_for_language(self.engine, lang_code)

        # Méthode 1 : Meta MMS-TTS (ex: facebook/mms-tts-mlg pour le Malgache) + conversion vocale acteur
        if effective_engine == "mms":
            ref_source = self._resolve_reference_wav(speaker, reference_wav)
            return self._speak_mms(
                text=text,
                output_path=output_path,
                language=lang_code,
                reference_wav=ref_source,
            )

        # Méthode 2 : Clonage vocal de l'acteur via XTTS v2
        if effective_engine == "xtts":
            xtts_lang = lang_info.get("xtts_code") or config.XTTS_LANGUAGE
            ref_source = self._resolve_reference_wav(speaker, reference_wav)

            if not ref_source:
                raise RuntimeError(
                    f"Aucune référence vocale valide trouvée pour l'acteur {speaker}."
                )

            if self.cloneur is None and self.xtts is None:
                raise RuntimeError(
                    f"Aucun extrait de référence valide pour cloner la voix de {speaker}."
                )
            return self._speak_xtts_stable(speaker, text, ref_source, xtts_lang, output_path)

        # Méthode 3 : gTTS (Google TTS)
        gtts_lang = lang_info.get("gtts_code") or lang_code
        temp_mp3 = output_path.with_suffix(".mp3")
        speech = gTTS(text=text, lang=gtts_lang, slow=False)
        speech.save(str(temp_mp3))

        # Convertir en WAV 24kHz mono PCM 16-bit
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(temp_mp3),
                "-ar", "24000",
                "-ac", "1",
                "-c:a", "pcm_s16le",
                str(output_path)
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True
        )

        if temp_mp3.exists() and temp_mp3 != output_path:
            temp_mp3.unlink()

        return output_path



def _aligner_volume_sur_original(tts_path: Path, original_path: str | Path | None) -> None:
    """Raccorde le volume de la voix doublée à celui de la réplique originale (cris, murmures)."""
    if not getattr(config, "MATCH_ORIGINAL_LOUDNESS", True):
        return
    if not original_path or not os.path.isfile(str(original_path)):
        return
    try:
        gain = audio_utils.match_loudness_file(
            tts_path,
            original_path,
            min_gain_db=float(getattr(config, "LOUDNESS_MIN_GAIN_DB", -9.0)),
            max_gain_db=float(getattr(config, "LOUDNESS_MAX_GAIN_DB", 9.0)),
        )
        if gain != 1.0:
            print(f"  🔊 Volume aligné sur l'original (gain {20 * np.log10(gain):+.1f} dB).")
    except Exception as exc:
        print(f"  ⚠️ Alignement du volume impossible ({exc}).")


def trim_edge_silence(
    audio: AudioSegment,
    silence_thresh_offset: int = 18,
    min_silence_len: int = 100,
    keep_ms: int = 30
) -> AudioSegment:
    """
    Supprime uniquement les silences au début et à la fin.
    Les pauses entre les mots/phrases sont conservées.
    """

    if len(audio) == 0:
        return audio

    # Évite un seuil trop bas sur les fichiers très faibles
    silence_thresh = max(audio.dBFS - silence_thresh_offset, -50)

    ranges = detect_nonsilent(
        audio,
        min_silence_len=min_silence_len,
        silence_thresh=silence_thresh
    )

    # Aucun contenu détecté
    if not ranges:
        return audio

    start = max(0, ranges[0][0] - keep_ms)
    end = min(len(audio), ranges[-1][1] + keep_ms)

    return audio[start:end]


def fit_audio_duration(
    input_path: str | Path,
    output_path: str | Path,
    target_duration_ms: float,
    min_speed: float = config.TTS_MIN_SPEED,
    max_speed: float = config.TTS_MAX_SPEED,
) -> tuple[bool, int]:
    """
    Ajuste légèrement le débit d'une voix TTS.

    - 0.90 = maximum ~10 % plus lent
    - 1.15 = maximum ~15 % plus rapide

    Si l'écart est trop important, on privilégie la voix naturelle
    plutôt qu'une accélération/ralentissement extrême.

    Retourne:
        (success, durée_finale_ms)
    """

    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Audio introuvable : {input_path}")

    target_duration_ms = float(target_duration_ms)

    if target_duration_ms <= 0:
        return False, 0

    # ---------------------------------------------------------
    # Charger le TTS
    # ---------------------------------------------------------
    audio = AudioSegment.from_file(input_path)

    if len(audio) <= 0:
        raise ValueError("Audio TTS vide")

    # ---------------------------------------------------------
    # Supprimer seulement les silences aux extrémités
    # ---------------------------------------------------------
    audio = trim_edge_silence(
        audio,
        silence_thresh_offset=18,
        min_silence_len=100,
        keep_ms=40,
    )

    source_duration_ms = len(audio)

    if source_duration_ms <= 0:
        raise ValueError("Audio vide après suppression des silences")

    source_duration_sec = source_duration_ms / 1000.0
    target_duration_sec = target_duration_ms / 1000.0

    # ---------------------------------------------------------
    # Facteur nécessaire
    #
    # Exemple:
    # TTS 4s / cible 2s = 2.0x
    # TTS 2s / cible 4s = 0.5x
    # ---------------------------------------------------------
    required_speed = source_duration_sec / target_duration_sec

    print(
        f"    TTS      : {source_duration_sec:.2f}s"
    )
    print(
        f"    Cible    : {target_duration_sec:.2f}s"
    )
    print(
        f"    Facteur  : {required_speed:.2f}x"
    )

    # ---------------------------------------------------------
    # Limitation du débit
    # ---------------------------------------------------------
    speed = max(
        min_speed,
        min(max_speed, required_speed)
    )

    if abs(speed - required_speed) > 0.01:
        print(
            f"    ⚠️ Ajustement limité : "
            f"{required_speed:.2f}x → {speed:.2f}x"
        )

    # ---------------------------------------------------------
    # Cas proche de la durée cible :
    # pas besoin de modification agressive
    # ---------------------------------------------------------
    if abs(required_speed - 1.0) <= 0.03:
        speed = 1.0
        print("    ✅ Durée suffisamment proche, aucun time-stretch.")

    # ---------------------------------------------------------
    # Préparer fichier temporaire
    # ---------------------------------------------------------
    temp_input = output_path.with_name(
        output_path.stem + "_temp.wav"
    )

    audio.export(
        temp_input,
        format="wav"
    )

    try:
        # -----------------------------------------------------
        # Construire atempo
        # -----------------------------------------------------
        filters = []
        remaining_speed = speed

        while remaining_speed > 2.0:
            filters.append("atempo=2.0")
            remaining_speed /= 2.0

        while remaining_speed < 0.5:
            filters.append("atempo=0.5")
            remaining_speed /= 0.5

        filters.append(
            f"atempo={remaining_speed:.6f}"
        )

        filter_string = ",".join(filters)

        # -----------------------------------------------------
        # FFmpeg
        # -----------------------------------------------------
        command = [
            "ffmpeg",
            "-y",
            "-i", str(temp_input),
            "-filter:a", filter_string,
            "-ar", "24000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            str(output_path),
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg erreur :\n{result.stderr}"
            )

    finally:
        temp_input.unlink(missing_ok=True)

    # ---------------------------------------------------------
    # Durée finale réelle
    # ---------------------------------------------------------
    result_audio = AudioSegment.from_file(output_path)
    final_duration_ms = len(result_audio)

    print(
        f"    ✅ Durée finale : "
        f"{final_duration_ms / 1000:.2f}s"
    )

    return True, final_duration_ms


def _infer_target_language(dialogues: List[Dict], target_lang: str | None = None) -> str:
    """Détermine la langue cible depuis l'argument explicite, les dialogues ou la config."""
    if target_lang:
        return config.resolve_language_code(target_lang)
    for d in dialogues or []:
        if d.get("target_language"):
            return config.resolve_language_code(d["target_language"])
    return config.resolve_language_code(config.TARGET_LANGUAGE)


def generer_doublage(
    dialogues: List[Dict],
    speaker_references: Dict[str, str],
    original_audio_path: str | Path,
    output_dir: str | Path,
    final_audio_path: str | Path | None = None,
    engine: str | None = None,
    target_lang: str | None = None,
) -> Path:
    """
    Génère les répliques doublées dans la langue cible (via XTTS, facebook/mms-tts-mlg ou gTTS),
    ajuste leurs durées, et les superpose sur la piste audio complète synchronisée.
    """
    output_dir = Path(output_dir).resolve()
    tts_dir = output_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)

    resolved_target = _infer_target_language(dialogues, target_lang)
    lang_info = config.get_language_info(resolved_target)
    lang_tag = resolved_target.upper()
    effective_engine = config.resolve_tts_engine_for_language(engine or config.TTS_ENGINE, resolved_target)

    if final_audio_path is None:
        default_name = "film_francais.wav" if resolved_target == "fr" else f"film_{resolved_target}.wav"
        final_audio_path = output_dir / default_name
    else:
        final_audio_path = Path(final_audio_path).resolve()

    print("=" * 60)
    print(f"🎙️ ÉTAPE 4 : SYNTHÈSE VOCALE & ASSEMBLAGE ({lang_info['flag']} {lang_info['name'].upper()})")
    print("=" * 60)
    vc_suffix = (
        f" + {config.get_voice_conversion_label()} (clonage vocal)"
        if effective_engine == "mms" and getattr(config, "MMS_ENABLE_VOICE_CONVERSION", True)
        else ""
    )
    print(f"Langue cible : {lang_info['flag']} {lang_info['name']} ({resolved_target})")
    print(f"Moteur TTS   : {effective_engine.upper()}" + (f" ({config.get_mms_model_for_language(resolved_target)}{vc_suffix})" if effective_engine == "mms" else ""))
    print(f"Nombre de répliques à doubler : {len(dialogues)}")
    print(f"Acteurs référencés : {len(speaker_references)}")

    # Mesure de la durée originale
    original_audio = AudioSegment.from_file(str(original_audio_path))
    total_duration_ms = len(original_audio)
    print(f"Durée totale du film : {total_duration_ms / 1000:.2f} secondes")

    # Initialisation de VoiceManager
    voice_manager = VoiceManager(
        voices=speaker_references,
        engine=effective_engine,
        gpu=config.USE_CUDA,
        segments_dir=output_dir / "segments",
        target_lang=resolved_target,
    )

    dubbed_segments = []
    total = len(dialogues)
    cloned_dir = output_dir / "tts_cloned"

    # Tri des dialogues pour calculer la durée disponible
    dialogues = sorted(dialogues, key=lambda d: (d["start"], d["index"]))

    for idx_loop, dialog in enumerate(dialogues):
        idx = dialog["index"]
        speaker = dialog["speaker"]
        target_text = (
            dialog.get("target_text")
            or dialog.get("malgache_text")
            or dialog.get("french_text")
            or ""
        ).strip()
        if not target_text:
            continue
        start_sec = dialog["start"]
        end_sec = dialog["end"]
        duration_sec = dialog["duration"]

        # Calcul de la durée réellement disponible jusqu'à la réplique suivante
        guard_sec = float(getattr(config, "DUBBING_GUARD_SECONDS", 0.08))

        if idx_loop + 1 < len(dialogues):
            next_start_sec = dialogues[idx_loop + 1]["start"]
        else:
            next_start_sec = total_duration_ms / 1000.0

        available_sec = next_start_sec - start_sec - guard_sec

        if available_sec <= 0.10:
            print(f"  ⚠️ Aucune place suffisante avant la réplique suivante; réplique {idx} ignorée.")
            continue

        # La durée cible tient compte de la place réelle avant la réplique suivante.
        target_sec = min(duration_sec, available_sec)
        target_duration_ms = target_sec * 1000.0

        print(f"\n[{idx_loop + 1}/{total}] Voix pour {speaker} ({start_sec:.2f}s -> {end_sec:.2f}s, originale {duration_sec:.2f}s, cible {target_sec:.2f}s)")
        print(
            f"  Texte {lang_tag} : \"{target_text[:80]}...\" "
            if len(target_text) > 80
            else f"  Texte {lang_tag} : \"{target_text}\""
        )

        raw_tts_file = tts_dir / f"tts_{idx:05d}_{speaker}_raw.wav"
        fitted_tts_file = tts_dir / f"tts_{idx:05d}_{speaker}.wav"
        precloned_file = cloned_dir / f"cloned_{idx:05d}_{speaker}.wav"

        try:
            # Fixe une graine aléatoire par acteur pour stabiliser XTTS / MMS-TTS
            seed = int.from_bytes(speaker.encode("utf-8"), "little") % 2147483647
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            # Cache optionnel des fichiers TTS; désactivé par défaut pour
            # éviter de réutiliser une voix générique après un changement de moteur.
            source_file = None
            if config.REUSE_TTS_CACHE and precloned_file.is_file() and precloned_file.stat().st_size > 1000:
                print(f"  ✨ Réutilisation du clonage existant : {precloned_file.name}")
                source_file = precloned_file
            elif config.REUSE_TTS_CACHE and raw_tts_file.is_file() and raw_tts_file.stat().st_size > 1000:
                print(f"  ✨ Réutilisation de l'audio TTS existant : {raw_tts_file.name}")
                source_file = raw_tts_file
            else:
                ref_segment = speaker_references.get(speaker) or dialog.get("audio_segment_original")
                if voice_manager.engine == "xtts" and not ref_segment:
                    print(f"  ❌ Aucune référence disponible pour {speaker}, réplique ignorée.")
                    continue

                if ref_segment:
                    voice_manager.register_voice(speaker, ref_segment)

                voice_manager.speak(
                    speaker=speaker,
                    text=target_text,
                    output_file=raw_tts_file,
                    language=resolved_target,
                    reference_wav=ref_segment
                )
                source_file = raw_tts_file
                _aligner_volume_sur_original(raw_tts_file, dialog.get("audio_segment_original"))

            # 2. Ajustement de la durée pour caler au timing exact du film
            success, real_duration_ms = fit_audio_duration(
                source_file,
                fitted_tts_file,
                target_duration_ms,
                min_speed=config.TTS_MIN_SPEED,
                max_speed=config.TTS_MAX_SPEED,
            )

            if not success:
                raise RuntimeError(
                    f"Impossible d'ajuster la réplique {idx}"
                )

            dubbed_segments.append({
                "index": idx,
                "speaker": speaker,
                "start_ms": int(start_sec * 1000),
                "duration_ms": real_duration_ms,
                "target_duration_ms": int(target_duration_ms),
                "end_limit_ms": int(
                    min(
                        start_sec + target_sec,
                        next_start_sec - guard_sec,
                    )
                    * 1000.0
                ),
                "audio_path": str(fitted_tts_file),
            })
            print(f"  ✓ Réplique {lang_tag} synchronisée et calée.")

        except Exception as e:
            print(f"  ❌ Erreur génération réplique {idx} ({speaker}): {e}")

    # 3. Réassemblage de la piste globale synchronisée (stricte sans chevauchement)
    if total > 0 and len(dubbed_segments) == 0:
        raise RuntimeError(
            "Aucune réplique n'a pu être synthétisée (0/"
            f"{total}). Vérifiez l'erreur ci-dessus "
            "(si 'get_seq_length' apparaît avec XTTS, installez \"transformers>=4.43.0,<5.0.0\" puis redémarrez le runtime)."
        )

    print(f"\nAssemblage final de la piste audio {lang_info['name']} ({len(dubbed_segments)} répliques assemblées)...")
    final_audio = AudioSegment.silent(duration=total_duration_ms, frame_rate=24000)

    dubbed_segments = sorted(dubbed_segments, key=lambda item: (item["start_ms"], item["index"]))
    for seg in dubbed_segments:
        seg_audio_file = seg["audio_path"]

        if not os.path.exists(seg_audio_file):
            continue

        desired_start_ms = seg["start_ms"]

        # Les répliques gardent leur position source; leur durée est bornée
        # par le début prévu de la suivante afin d'éviter un décalage en chaîne.
        start_ms = desired_start_ms

        if start_ms >= total_duration_ms:
            break

        hard_limit_ms = min(total_duration_ms, seg["end_limit_ms"])

        max_duration_ms = hard_limit_ms - start_ms

        if max_duration_ms < 100:
            continue

        speech = AudioSegment.from_file(seg_audio_file)

        if len(speech) == 0:
            continue

        # Coupe stricte pour éviter tout chevauchement
        if len(speech) > max_duration_ms:
            overflow_ms = len(speech) - max_duration_ms
            speech = speech[:max_duration_ms]

            if overflow_ms > 150:
                print(
                    f"  ⚠️ Réplique {seg['index']} tronquée de {overflow_ms / 1000:.2f}s "
                    f"pour éviter un chevauchement."
                )

        if len(speech) < 80:
            continue

        fade_in_ms = min(15, len(speech) // 4)
        fade_out_ms = min(30, len(speech) // 4)

        speech = speech.fade_in(fade_in_ms).fade_out(fade_out_ms)

        final_audio = final_audio.overlay(speech, position=start_ms)

    final_audio.export(str(final_audio_path), format="wav")
    print(f"✅ Bande audio doublée ({lang_info['name']}) prête : {final_audio_path}")
    return final_audio_path


def _lire_texte_segment(
    idx: int,
    speaker: str,
    texts_dir: Path,
    dialog_entry: Dict | None = None,
) -> str:
    """
    Récupère le texte traduit d'une réplique en priorité depuis son fichier texte individuel
    (`texts/text_XXXXX_Vk.txt`), sinon depuis `dialogues_traduits.json`.
    """
    candidates = []
    if dialog_entry and dialog_entry.get("text_file"):
        candidates.append(Path(dialog_entry["text_file"]))
    candidates.append(texts_dir / f"text_{idx:05d}_{speaker}.txt")

    for path in candidates:
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()

    if dialog_entry:
        return (
            dialog_entry.get("target_text")
            or dialog_entry.get("malgache_text")
            or dialog_entry.get("french_text")
            or ""
        ).strip()
    return ""


def _synthetiser_voix_normale(
    voice_manager: VoiceManager,
    idx: int,
    speaker: str,
    text: str,
    speaker_references: Dict[str, str],
    fallback_audio: str | Path | None,
    tts_dir: Path,
    cloned_dir: Path,
    target_lang: str | None = None,
) -> Path:
    """
    Génère la voix TTS (XTTS, MMS-TTS ou gTTS) à sa vitesse NATURELLE (1.0x, sans accélération ni ralentissement),
    en supprimant uniquement les silences aux extrémités.
    """
    raw_tts_file = tts_dir / f"tts_{idx:05d}_{speaker}_raw.wav"
    normal_tts_file = tts_dir / f"tts_{idx:05d}_{speaker}.wav"
    precloned_file = cloned_dir / f"cloned_{idx:05d}_{speaker}.wav"

    seed = int.from_bytes(speaker.encode("utf-8"), "little") % 2147483647
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    source_file: Path | None = None
    if config.REUSE_TTS_CACHE and precloned_file.is_file() and precloned_file.stat().st_size > 1000:
        print(f"  ✨ Réutilisation du clonage existant : {precloned_file.name}")
        source_file = precloned_file
    elif config.REUSE_TTS_CACHE and raw_tts_file.is_file() and raw_tts_file.stat().st_size > 1000:
        print(f"  ✨ Réutilisation de l'audio TTS existant : {raw_tts_file.name}")
        source_file = raw_tts_file
    else:
        ref_segment = speaker_references.get(speaker) or fallback_audio
        if voice_manager.engine == "xtts" and not ref_segment:
            raise RuntimeError(f"Aucune référence vocale disponible pour {speaker}.")

        if ref_segment:
            voice_manager.register_voice(speaker, ref_segment)

        voice_manager.speak(
            speaker=speaker,
            text=text,
            output_file=raw_tts_file,
            language=target_lang or voice_manager.target_lang,
            reference_wav=ref_segment,
        )
        source_file = raw_tts_file
        _aligner_volume_sur_original(raw_tts_file, fallback_audio)

    audio = AudioSegment.from_file(str(source_file))
    audio = trim_edge_silence(audio, silence_thresh_offset=18, min_silence_len=100, keep_ms=40)
    if len(audio) <= 0:
        raise ValueError(f"Audio TTS vide après trim pour la réplique {idx}.")

    audio.export(str(normal_tts_file), format="wav")
    return normal_tts_file


def generer_doublage_par_segments(
    dialogues: List[Dict],
    speaker_references: Dict[str, str],
    output_dir: str | Path,
    engine: str | None = None,
    music_volume: float = 0.70,
    voice_volume: float = 1.00,
    target_lang: str | None = None,
) -> Path:
    """
    Étape 4 (segment par segment) :
    - Récupère les segments vidéo, musique et fichiers texte individuels étape par étape.
    - Génère la voix TTS (XTTS v2 ou facebook/mms-tts-mlg pour Malgache ou gTTS) à vitesse normale (1.0x).
    - Fusionne chaque réplique avec sa vidéo (image) et sa musique respective :
      * Si la traduction est plus longue -> étire l'image et la musique.
      * Si la traduction est plus courte -> garde la durée normale du segment.
    - Produit `assembled_manifest.json` ordonné pour l'assemblage final (Étape 5).
    """
    output_dir = Path(output_dir).resolve()
    manifest_path = output_dir / "timeline_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifeste timeline introuvable : {manifest_path}. "
            "Exécutez d'abord le fractionnement vidéo/musique."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    entries = manifest.get("entries") or []
    video_info = manifest.get("video_info") or {}
    fps_str = str(video_info.get("fps_str") or "25/1")

    resolved_target = _infer_target_language(dialogues, target_lang)
    lang_info = config.get_language_info(resolved_target)
    lang_tag = resolved_target.upper()
    effective_engine = config.resolve_tts_engine_for_language(engine or config.TTS_ENGINE, resolved_target)

    texts_dir = output_dir / "texts"
    tts_dir = output_dir / "tts"
    cloned_dir = output_dir / "tts_cloned"
    dubbed_seg_dir = output_dir / "dubbed_segments"
    tts_dir.mkdir(parents=True, exist_ok=True)
    dubbed_seg_dir.mkdir(parents=True, exist_ok=True)

    dialog_by_index: Dict[int, Dict] = {int(d["index"]): d for d in dialogues}

    print("=" * 60)
    print(f"🎙️ ÉTAPE 4 : DOUBLAGE SEGMENT PAR SEGMENT ({lang_info['flag']} {lang_info['name'].upper()})")
    print("=" * 60)
    print(f"Langue cible      : {lang_info['flag']} {lang_info['name']} ({resolved_target})")
    vc_suffix = (
        f" + {config.get_voice_conversion_label()} (clonage vocal)"
        if effective_engine == "mms" and getattr(config, "MMS_ENABLE_VOICE_CONVERSION", True)
        else ""
    )
    print(
        f"Moteur TTS        : {effective_engine.upper()}"
        + (f" ({config.get_mms_model_for_language(resolved_target)}{vc_suffix})" if effective_engine == "mms" else "")
        + " (vitesse 1.0x sans altération)"
    )
    print(f"Segments timeline : {len(entries)}")
    print(f"Acteurs           : {len(speaker_references)}")

    voice_manager = VoiceManager(
        voices=speaker_references,
        engine=effective_engine,
        gpu=config.USE_CUDA,
        segments_dir=output_dir / "segments",
        target_lang=resolved_target,
    )

    use_ducking = bool(getattr(config, "USE_DUCKING", True))
    preset = str(getattr(config, "VIDEO_SEGMENT_PRESET", "fast"))
    crf = int(getattr(config, "VIDEO_SEGMENT_CRF", 18))
    bitrate = str(getattr(config, "AUDIO_BITRATE", "192k"))

    assembled_entries: List[Dict] = []
    dialogue_entries = [e for e in entries if e["kind"] == "dialogue"]
    total_dialogues = len(dialogue_entries)
    diag_counter = 0

    for entry in entries:
        order = int(entry["order"])
        kind = entry["kind"]

        if kind == "gap":
            g_clip = Path(entry["clip_path"])
            if not g_clip.is_file():
                raise FileNotFoundError(f"Clip hors-dialogue introuvable : {g_clip}")
            assembled_entries.append({
                "order": order,
                "kind": "gap",
                "clip_path": str(g_clip),
                "orig_duration": float(entry["duration"]),
                "final_duration": float(entry["duration"]),
            })
            continue

        diag_counter += 1
        idx = int(entry["index"])
        speaker = entry["speaker"]
        orig_duration = float(entry["duration"])
        v_seg = Path(entry.get("video_segment_path") or (output_dir / "video_segments" / f"video_{idx:05d}_{speaker}.mp4"))
        m_seg = Path(entry.get("music_segment_path") or (output_dir / "music_segments" / f"music_{idx:05d}_{speaker}.wav"))
        out_clip = dubbed_seg_dir / f"part_{order:05d}_seg_{idx:05d}_{speaker}.mp4"

        dialog_entry = dialog_by_index.get(idx)
        target_text = _lire_texte_segment(idx, speaker, texts_dir, dialog_entry)

        print(f"\n[{diag_counter}/{total_dialogues}] Segment #{idx} ({speaker}, durée orig: {orig_duration:.2f}s)")
        if target_text:
            preview = f"{target_text[:80]}..." if len(target_text) > 80 else target_text
            print(f"  📝 Texte {lang_tag} : \"{preview}\"")
        else:
            print("  (Texte vide : conservation de l'image et de la musique originales)")

        voice_wav: Path | None = None
        if target_text:
            try:
                fallback_audio = (dialog_entry or {}).get("audio_segment_original") or entry.get("audio_path")
                voice_wav = _synthetiser_voix_normale(
                    voice_manager=voice_manager,
                    idx=idx,
                    speaker=speaker,
                    text=target_text,
                    speaker_references=speaker_references,
                    fallback_audio=fallback_audio,
                    tts_dir=tts_dir,
                    cloned_dir=cloned_dir,
                    target_lang=resolved_target,
                )
                voice_dur = get_media_duration(voice_wav)
                if voice_dur > orig_duration + 0.02:
                    print(
                        f"  ↔️ Voix {effective_engine.upper()} ({voice_dur:.2f}s) > original ({orig_duration:.2f}s) : "
                        f"étirement vidéo + musique à {voice_dur:.2f}s ({voice_dur / orig_duration:.2f}x)."
                    )
                else:
                    print(
                        f"  ✓ Voix {effective_engine.upper()} ({voice_dur:.2f}s) ≤ original ({orig_duration:.2f}s) : "
                        f"durée normale conservée ({orig_duration:.2f}s)."
                    )
            except Exception as e:
                print(f"  ❌ Erreur synthèse réplique {idx} ({speaker}) : {e}. Conservation vidéo/musique originales.")
                voice_wav = None

        _, _, final_dur = assembler_segment_video_musique_voix(
            video_segment_path=v_seg,
            music_segment_path=m_seg,
            voice_wav_path=voice_wav,
            orig_duration=orig_duration,
            output_clip_path=out_clip,
            fps_str=fps_str,
            music_volume=music_volume,
            voice_volume=voice_volume,
            use_ducking=use_ducking,
            preset=preset,
            crf=crf,
            bitrate=bitrate,
        )

        assembled_entries.append({
            "order": order,
            "kind": "dialogue",
            "index": idx,
            "speaker": speaker,
            "clip_path": str(out_clip),
            "orig_duration": orig_duration,
            "final_duration": final_dur,
        })

    assembled_manifest = {
        "video_info": video_info,
        "target_language": resolved_target,
        "tts_engine": effective_engine,
        "clips": sorted(assembled_entries, key=lambda c: int(c["order"])),
    }
    assembled_manifest_path = output_dir / "assembled_manifest.json"
    with open(assembled_manifest_path, "w", encoding="utf-8") as f:
        json.dump(assembled_manifest, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"✅ ÉTAPE 4 TERMINÉE : {len(assembled_entries)} petit(s) clip(s) vidéo prêt(s) !")
    print(f"📁 Dossier clips : {dubbed_seg_dir}")
    print(f"📄 Manifeste     : {assembled_manifest_path}")
    print("=" * 60 + "\n")
    return assembled_manifest_path


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python step4_voice_cloning.py <dialogues_traduits.json> <speakers_info.json> <audio_original.wav> [audio_sortie.wav] [target_lang]")
        sys.exit(1)

    with open(sys.argv[1], "r", encoding="utf-8") as f_d:
        d_input = json.load(f_d)

    with open(sys.argv[2], "r", encoding="utf-8") as f_s:
        s_info = json.load(f_s)
        s_refs = s_info.get("references", {})

    orig_audio = sys.argv[3]
    out_audio = sys.argv[4] if len(sys.argv) >= 5 else None
    tgt_lang = sys.argv[5] if len(sys.argv) >= 6 else None

    generer_doublage(d_input, s_refs, orig_audio, Path(sys.argv[1]).parent, out_audio, target_lang=tgt_lang)
