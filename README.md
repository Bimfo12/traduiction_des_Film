# 🎬 Système de Traduction et Doublage Complet de Film en Français (VF)

Ce projet permet de traduire un film entier de l'anglais vers le français avec :
- **Préservation intégrale de la musique de fond et des effets sonores** (grâce à Demucs et au mixage de `main_via_gpt.py`).
- **Identification des acteurs et calage temporel** des dialogues.
- **Synthèse vocale claire et audible** avec Google TTS (`gTTS`) ou clonage vocal (`XTTS v2`).
- **Traduction en lot de n'importe quel dossier de voix** en VF.

## Clonage vocal malgache avec Seed-VC

Pour la cible malgache, `facebook/mms-tts-mlg` génère d'abord la parole, puis
Seed-VC transfère le timbre de l'acteur. Le dépôt Seed-VC est chargé comme
processus persistant afin que ses modèles restent en mémoire entre les
répliques.

Dans Colab, la cellule de lancement du notebook clone Seed-VC et prépare
automatiquement un environnement Python 3.10 séparé au premier lancement. En
local, prépare-le manuellement :

   ```bash
   mkdir -p external
   git clone https://github.com/Plachtaa/seed-vc external/seed-vc
   ```

2. Installe Seed-VC dans un environnement Python séparé, en suivant son
   README officiel. Ne lance pas ses exigences dans l'environnement principal
   du projet : Seed-VC épingle des versions de Torch et Transformers différentes.

3. Avant d'importer `config.py` ou `pipeline.py`, indique les chemins de cet
   environnement :

   ```bash
   export SEED_VC_REPO_DIR="/chemin/vers/traduiction_des_Film/external/seed-vc"
   export SEED_VC_PYTHON="/chemin/vers/seed-vc-env/bin/python"
   ```

   Le pipeline convertit chaque réplique MMS avec l'inférence officielle de
   Seed-VC, qui rééchantillonne les entrées pour son modèle à 22,05 kHz. Le
   moteur se règle avec `MMS_VOICE_CONVERSION_ENGINE`; `freevc` permet de
   revenir à l'ancien convertisseur.

Seed-VC est distribué sous licence GPL-3.0 et son dépôt officiel est archivé ;
vérifie les obligations de licence avant de distribuer une version modifiée du
projet.

---

## 🏗️ Architecture du Projet

```
traduiction_des_Film/
│
├── config.py                              # Configuration globale (seuils, modèles, périphériques)
├── pipeline.py                            # Orchestrateur complet reliant les 5 étapes + musique
├── main.py                                # Point d'entrée simple d'utilisation
├── main_via_gpt.py                        # Script copié depuis english-french-voice
├── traduire_voix.py                       # Traduit tous les fichiers du dossier voices/ en VF
├── requirements.txt                       # Dépendances Python
│
├── modules/
│   ├── step1_extract_audio.py             # Étape 1 : Extraction audio (FFmpeg)
│   ├── audio_separator.py                 # Étape 1b & 4b : Séparation Demucs & mixage musique de fond
│   ├── step2_diarization.py               # Étape 2 : Diarisation & extraction des voix des acteurs
│   ├── step3_translation.py               # Étape 3 : Transcription (Whisper) & Traduction (MarianMT)
│   ├── step4_voice_cloning.py             # Étape 4 : Synthèse vocale gTTS / XTTS & calage temporel
│   └── step5_merge_video.py               # Étape 5 : Fusion vidéo + bande-son mixée finale
│
├── pretrained_models/ -> cache partagé    # Modèle SpeechBrain
├── workspace/                             # Segments, voix extraites, dialogues JSON
└── output/                                # Films finaux doublés en VF
```

---

## 🎵 Préservation de la Musique de Fond (Demucs + Mixage)

Inspiré directement de `main_via_gpt.py` :
1. **Séparation Demucs** : l'audio du film est séparé en deux pistes :
   - `vocals.wav` : voix originale seule (les dialogues en anglais).
   - `no_vocals.wav` : **musique de fond originale, bruitages et ambiances**, sans les voix anglaises.
2. **Traduction & Synthèse VF** : seules les répliques sont traduites et synthétisées en français (`french_voices_only.wav`).
3. **Mixage final (FFmpeg amix)** : la nouvelle voix française est mixée par-dessus la musique de fond originale (`no_vocals.wav`). La musique de fond n'est donc **jamais perdue** !

---

## 🎙️ Traduction de tous les fichiers de voix en VF

Pour traduire automatiquement l'ensemble des fichiers de voix présents dans `workspace/video/voices/` en français (VF) avec la méthode de `main_via_gpt.py` :

```bash
# Avec le script dédié :
python traduire_voix.py

# Ou en spécifiant les dossiers :
python traduire_voix.py --voices-dir workspace/video/voices --output-dir workspace/video/voices_vf

# Ou via main_via_gpt.py directement :
python main_via_gpt.py --voices
```

Ce script produit pour chaque voix :
- Un fichier MP3 et WAV traduit en français (`V1_reference_vf.mp3`, `V1_reference_vf.wav`, etc.).
- Un fichier récapitulatif `recapitulatif_traduction.txt` et `recapitulatif_traduction.json`.

---

## 🚀 Traduire un Film Entier

### 1. Activer l'environnement virtuel
```bash
cd /home/edouard/Bureau/traduiction_des_Film
source venv/bin/activate
```

### 2. Lancer la traduction complète
```bash
python main.py video.mp4
```

### 3. Options avancées du pipeline (`pipeline.py`) & Mode Multilingue

```bash
# Mode interactif (demande la vidéo et la langue cible) :
python main.py

# Lister toutes les langues supportées :
python main.py --list-languages

# Traduire un film vers le Malgache (utilise NLLB-200 + facebook/mms-tts-mlg pour le TTS) :
python main.py video.mp4 --target-lang mg
# (ou : python pipeline.py video.mp4 -t malagasy)

# Traduire un film vers l'Espagnol, l'Anglais, l'Allemand, etc. :
python pipeline.py video.mp4 --target-lang es
python pipeline.py video.mp4 --source-lang fr --target-lang en

# Forcer un moteur TTS spécifique ('auto', 'xtts', 'mms', 'gtts') :
python pipeline.py video.mp4 --target-lang fr --tts xtts
python pipeline.py video.mp4 --target-lang mg --tts mms

# Reprendre le pipeline à une étape précise (ex: après avoir ajusté dialogues_traduits.json) :
python pipeline.py video.mp4 --target-lang mg --step 4

# Spécifier le nombre connu d'acteurs principaux :
python pipeline.py video.mp4 --speakers 2
```

### 4. Voix criées et malgache

- **Voix criées** : Whisper retente avec un signal filtré puis avec le mixage original si Demucs a abîmé le cri
  (réglages `WHISPER_*` dans `config.py`), le texte en MAJUSCULES est remis en casse de phrase avant traduction,
  l'écrêtage est remplacé par une limitation de gain, et le volume du doublage est aligné sur la réplique
  originale (`MATCH_ORIGINAL_LOUDNESS`).
- **Diarisation** : `MAX_AUTO_SPEAKERS` évite un « acteur » par fenêtre ; utilisez `--speakers N` si vous connaissez le nombre.
- **XTTS** : une génération trop longue/courte par rapport au texte est régénérée (`XTTS_MAX_ATTEMPTS`).
- **Malgache** : nombres écrits en lettres, lettres hors vocabulaire MMS translittérées, pauses aux ponctuations,
  NLLB 1.3B sur GPU (`MALAGASY_TRANSLATION_MODEL`).

Tests : `venv/bin/python -m unittest discover -s tests`
# traduiction_des_Film
