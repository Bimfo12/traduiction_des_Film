#!/usr/bin/env python3
"""
Clonage Vocal Amélioré avec XTTS v2.
Basé sur clonnage-vocal/clonnage-vocal.py avec les améliorations suivantes :
1. Utilise directement les extraits audio des acteurs dans 'workspace/video/segments' comme référence vocale (speaker_wav).
2. Patch automatique pour éviter les erreurs de bibliothèques CUDA (torchcodec / libnvrtc.so.13).
3. Permet de cloner la voix d'un acteur spécifique pour n'importe quel texte en français.
4. Permet de cloner et doubler automatiquement toutes les répliques du film avec la vraie voix de chaque acteur.
"""

import argparse
import functools
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Permet l'import direct de config quel que soit le dossier d'exécution
sys.path.insert(0, str(Path(__file__).resolve().parent))

import soundfile as sf
import torch
import torchaudio
from pydub import AudioSegment

import config

_ORIG_TORCHAUDIO_LOAD = torchaudio.load


def install_torchaudio_patch() -> None:
    """Patch de sécurité pour torchaudio.load (évite l'erreur torchcodec / libnvrtc.so.13)."""
    if getattr(torchaudio.load, "_is_safe_patched", False):
        return

    def _safe_torchaudio_load(filepath, *args, **kwargs):
        try:
            data, sr = sf.read(str(filepath), dtype="float32")
            waveform = torch.from_numpy(data)
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0)
            else:
                waveform = waveform.transpose(0, 1)
            return waveform, sr
        except Exception:
            return _ORIG_TORCHAUDIO_LOAD(filepath, *args, **kwargs)

    _safe_torchaudio_load._is_safe_patched = True
    torchaudio.load = _safe_torchaudio_load


def patch_xtts_transformers_compat() -> None:
    """
    Applique les correctifs de compatibilité entre coqui-tts (XTTS v2) et
    transformers >= 5.x (notamment le renommage past_key_values -> cache
    introduit dans transformers 5.24+ qui provoque
    "'NoneType' object has no attribute 'get_seq_length'").
    """
    import transformers
    import transformers.pytorch_utils as _pt_utils

    # transformers >= 5.1 a supprimé isin_mps_friendly utilisé par certaines versions de TTS
    if not hasattr(_pt_utils, "isin_mps_friendly"):
        def _isin_mps_friendly(elements: torch.Tensor, test_elements: torch.Tensor | int) -> torch.Tensor:
            if not torch.is_tensor(test_elements):
                test_elements = torch.tensor(test_elements, device=elements.device, dtype=elements.dtype)
            return torch.isin(elements, test_elements)

        _pt_utils.isin_mps_friendly = _isin_mps_friendly

    try:
        major_version = int(str(transformers.__version__).split(".", 1)[0])
    except (ValueError, IndexError):
        major_version = 0

    if major_version < 5:
        return

    print(
        f"⚠️ transformers {transformers.__version__} détecté (>= 5.0) : "
        "application du patch de compatibilité XTTS (cache / past_key_values). "
        "Pour une compatibilité optimale, utilisez transformers<5.0.0."
    )

    try:
        from TTS.tts.layers.xtts.gpt_inference import GPT2InferenceModel
    except Exception:
        return

    if getattr(GPT2InferenceModel, "_xtts_v5_patched", False):
        return

    orig_prepare = GPT2InferenceModel.prepare_inputs_for_generation

    @functools.wraps(orig_prepare)
    def _patched_prepare(self, input_ids, past_key_values=None, **kwargs):
        cache_obj = kwargs.pop("cache", None)
        if past_key_values is None and cache_obj is not None:
            past_key_values = cache_obj

        try:
            model_inputs = orig_prepare(self, input_ids, past_key_values=past_key_values, **kwargs)
        except AttributeError as exc:
            if "get_seq_length" in str(exc) and past_key_values is None:
                from transformers import DynamicCache
                past_key_values = DynamicCache()
                model_inputs = orig_prepare(self, input_ids, past_key_values=past_key_values, **kwargs)
            else:
                raise

        if isinstance(model_inputs, dict):
            pkv = model_inputs.get("past_key_values")
            if pkv is not None and "cache" not in model_inputs:
                model_inputs["cache"] = pkv
        return model_inputs

    GPT2InferenceModel.prepare_inputs_for_generation = _patched_prepare

    orig_forward = GPT2InferenceModel.forward

    @functools.wraps(orig_forward)
    def _patched_forward(self, *args, past_key_values=None, **kwargs):
        cache_arg = kwargs.pop("cache", None)
        if past_key_values is None and cache_arg is not None:
            past_key_values = cache_arg

        use_cache = kwargs.get("use_cache", getattr(getattr(self, "config", None), "use_cache", True))
        if past_key_values is None and use_cache:
            from transformers import DynamicCache
            past_key_values = DynamicCache()

        outputs = orig_forward(self, *args, past_key_values=past_key_values, **kwargs)

        if hasattr(outputs, "past_key_values") and getattr(outputs, "past_key_values", None) is None:
            outputs.past_key_values = getattr(outputs, "cache", None) or past_key_values
        if hasattr(outputs, "cache") and getattr(outputs, "cache", None) is None:
            outputs.cache = getattr(outputs, "past_key_values", None) or past_key_values
        return outputs

    GPT2InferenceModel.forward = _patched_forward
    GPT2InferenceModel._xtts_v5_patched = True


install_torchaudio_patch()


class CloneurVocalActeur:
    """
    Gestionnaire de clonage vocal XTTS v2 utilisant les segments originaux des acteurs.
    """

    def __init__(
        self,
        segments_dir: str | Path = "workspace/video/segments",
        model_name: str = config.XTTS_MODEL_NAME,
        gpu: bool = config.USE_CUDA
    ):
        self.segments_dir = Path(segments_dir).resolve()
        self.model_name = model_name
        self.use_gpu = gpu and torch.cuda.is_available()

        print("=" * 70)
        print("🎙️ INITIALISATION DU CLONEUR VOCAL XTTS V2")
        print("=" * 70)
        print(f"Modèle XTTS         : {self.model_name}")
        print(f"Périphérique        : {'GPU NVIDIA' if self.use_gpu else 'CPU'}")
        print(f"Dossier des segments: {self.segments_dir}")

        print("Chargement du modèle XTTS v2 en mémoire...")
        patch_xtts_transformers_compat()
        from TTS.api import TTS
        patch_xtts_transformers_compat()
        self.tts = TTS(
            model_name=self.model_name,
            progress_bar=False,
            gpu=self.use_gpu
        )
        print("✓ Modèle XTTS v2 prêt.")

        self.actor_segments = self._indexer_segments_acteurs()

    def _indexer_segments_acteurs(self) -> Dict[str, List[Path]]:
        """Indexe tous les fichiers de segments par acteur (V1, V2, V3...)."""
        indexed = {}
        if not self.segments_dir.is_dir():
            print(f"⚠️ Le dossier des segments n'existe pas encore : {self.segments_dir}")
            return indexed

        for file in sorted(self.segments_dir.glob("*.wav")):
            # Format attendu : segment_00004_V4.wav
            match = re.search(r"_(V\d+)\.wav$", file.name)
            if match:
                actor = match.group(1)
                indexed.setdefault(actor, []).append(file)
            else:
                # Segment sans nom d'acteur spécifique
                indexed.setdefault("default", []).append(file)

        print(f"✓ {len(indexed)} acteur(s) répertorié(s) dans les segments.")
        return indexed

    def get_reference_audio(self, actor_or_segment: str) -> Path:
        """
        Trouve le meilleur fichier audio de référence pour un acteur.
        Sélectionne le segment le plus long de cet acteur pour maximiser la qualité du clonage.
        """
        # Si c'est un chemin direct vers un fichier
        direct_path = Path(actor_or_segment)
        if direct_path.is_file():
            return direct_path

        candidate_file = self.segments_dir / actor_or_segment
        if candidate_file.is_file():
            return candidate_file

        # Si c'est un identifiant d'acteur comme 'V4' ou 'V2'
        actor_name = actor_or_segment.upper()
        if actor_name in self.actor_segments and self.actor_segments[actor_name]:
            # Trier les segments de cet acteur par taille de fichier (plus long = meilleure référence)
            best_segment = max(self.actor_segments[actor_name], key=lambda f: f.stat().st_size)
            return best_segment

        raise FileNotFoundError(
            f"Impossible de trouver un audio de référence pour '{actor_or_segment}'. "
            f"Acteurs disponibles : {list(self.actor_segments.keys())}"
        )

    def cloner_voix(
        self,
        text: str,
        reference_segment: str | Path,
        output_file: str | Path,
        language: str = "fr",
        generation_kwargs: Optional[Dict] = None,
    ) -> Path:
        """
        Génère une phrase en clonant la voix de l'acteur issu du segment donné.
        `generation_kwargs` : réglages XTTS (temperature, top_k, top_p, repetition_penalty...).
        """
        ref_path = self.get_reference_audio(reference_segment)
        out_path = Path(output_file).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\n🎙️ Génération de parole avec la voix de l'acteur :")
        print(f"  • Référence vocale : {ref_path.name} ({ref_path})")
        print(f"  • Texte FR         : \"{text}\"")
        print(f"  • Fichier cible    : {out_path.name}")

        kwargs = dict(generation_kwargs or {})
        try:
            self.tts.tts_to_file(
                text=text,
                speaker_wav=str(ref_path),
                language=language,
                file_path=str(out_path),
                **kwargs,
            )
        except TypeError:
            # Version de TTS qui n'accepte pas ces réglages : génération avec les valeurs par défaut
            if not kwargs:
                raise
            self.tts.tts_to_file(
                text=text,
                speaker_wav=str(ref_path),
                language=language,
                file_path=str(out_path),
            )

        print(f"✅ Voix générée avec succès : {out_path}")
        return out_path

    def cloner_tous_les_dialogues(
        self,
        dialogues_json: str | Path = "workspace/video/dialogues_traduits.json",
        output_dir: str | Path = "workspace/video/tts_cloned"
    ):
        """
        Clone la voix de chaque acteur pour toutes les répliques traduites du film.
        """
        dialogues_json = Path(dialogues_json).resolve()
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        if not dialogues_json.is_file():
            raise FileNotFoundError(f"Fichier de dialogues introuvable : {dialogues_json}")

        with open(dialogues_json, "r", encoding="utf-8") as f:
            dialogues = json.load(f)

        print("=" * 70)
        print(f"🎬 CLONAGE EN LOT DES {len(dialogues)} RÉPLIQUES DU FILM")
        print("=" * 70)

        for i, d in enumerate(dialogues, start=1):
            idx = d["index"]
            speaker = d["speaker"]
            target_text = d.get("target_text") or d.get("malgache_text") or d.get("french_text", "")
            original_segment = d.get("audio_segment_original")
            target_lang = d.get("target_language", "fr")

            # Référence : soit le segment exact de la réplique, soit le meilleur segment de l'acteur
            ref = original_segment if (original_segment and Path(original_segment).is_file()) else speaker

            out_file = output_dir / f"cloned_{idx:05d}_{speaker}.wav"
            print(f"\n[{i}/{len(dialogues)}] Acteur {speaker} - Réplique #{idx}")

            try:
                self.cloner_voix(
                    text=target_text,
                    reference_segment=ref,
                    output_file=out_file,
                    language=target_lang
                )
            except Exception as e:
                print(f"❌ Erreur lors du clonage de la réplique #{idx} : {e}")

        print("\n" + "=" * 70)
        print(f"🎉 Toutes les répliques clonées sont disponibles dans : {output_dir}")
        print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Clonage vocal XTTS v2 basé sur les segments originaux des acteurs."
    )
    parser.add_argument(
        "--segments-dir",
        type=str,
        default="/home/edouard/Bureau/traduiction_des_Film/workspace/video/segments",
        help="Dossier contenant les segments audio des acteurs"
    )
    parser.add_argument(
        "--segment",
        type=str,
        default=None,
        help="Chemin ou nom du fichier segment de l'acteur (ex: segment_00004_V4.wav)"
    )
    parser.add_argument(
        "--actor",
        type=str,
        default="V4",
        help="Nom de l'acteur (ex: V4, V2...) si --segment n'est pas fourni"
    )
    parser.add_argument(
        "--text",
        type=str,
        default="Bonjour, ceci est un test de synthèse vocale utilisant ma propre voix d'acteur.",
        help="Texte en français à faire prononcer par l'acteur"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sortie_acteur_clone.wav",
        help="Chemin du fichier audio de sortie"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Lister tous les acteurs et segments disponibles dans workspace/video/segments"
    )
    parser.add_argument(
        "--all-dialogues",
        action="store_true",
        help="Cloner automatiquement toutes les répliques traduites du film (dialogues_traduits.json)"
    )
    parser.add_argument(
        "--dialogues-json",
        type=str,
        default="/home/edouard/Bureau/traduiction_des_Film/workspace/video/dialogues_traduits.json",
        help="Chemin du fichier dialogues_traduits.json"
    )

    args = parser.parse_args()

    # Si l'utilisateur demande juste de lister les acteurs disponibles
    if args.list:
        seg_dir = Path(args.segments_dir).resolve()
        files = sorted(seg_dir.glob("*.wav"))
        actors = {}
        for f in files:
            m = re.search(r"_(V\d+)\.wav$", f.name)
            if m:
                actors.setdefault(m.group(1), []).append(f)
        print("=" * 60)
        print(f"📁 SEGMENTS TROUVÉS DANS : {seg_dir}")
        print(f"Total de segments : {len(files)} | Acteurs : {len(actors)}")
        print("=" * 60)
        for act, seg_list in sorted(actors.items(), key=lambda x: int(x[0][1:])):
            best = max(seg_list, key=lambda f: f.stat().st_size)
            print(f"  • Acteur {act:5s} : {len(seg_list)} segment(s) | Meilleure référence : {best.name}")
        return

    cloneur = CloneurVocalActeur(segments_dir=args.segments_dir)

    if args.all_dialogues:
        cloneur.cloner_tous_les_dialogues(dialogues_json=args.dialogues_json)
    else:
        ref_source = args.segment if args.segment else args.actor
        cloneur.cloner_voix(
            text=args.text,
            reference_segment=ref_source,
            output_file=args.output,
            language="fr"
        )


if __name__ == "__main__":
    main()

