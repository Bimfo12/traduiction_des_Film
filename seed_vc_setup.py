"""Provision a Python 3.10 Seed-VC environment for the Colab notebook."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


SEED_VC_URL = "https://github.com/Plachtaa/seed-vc.git"
SEED_VC_PYTHON_VERSION = "3.10"


def _run(command: list[str], *, cwd: Path | None = None) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def _host_has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return shutil.which("nvidia-smi") is not None


def _is_seed_vc_env_valid(python_path: Path, repo_dir: Path, require_cuda: bool) -> bool:
    if not python_path.is_file() or not (repo_dir / "inference.py").is_file():
        return False
    check_code = (
        "import dac, einops, librosa, matplotlib, munch, safetensors, soundfile, "
        "torch, torchaudio, transformers; "
        "import inference; "
        + ("raise SystemExit(0 if torch.cuda.is_available() else 2)" if require_cuda else "print('ok')")
    )
    res = subprocess.run([str(python_path), "-c", check_code], cwd=repo_dir)
    return res.returncode == 0


def ensure_seed_vc_environment(project_dir: str | Path) -> dict[str, str]:
    """Clone Seed-VC if needed and prepare an isolated, compatible runtime."""
    project_dir = Path(project_dir).expanduser().resolve()
    repo_dir = project_dir / "external" / "seed-vc"
    env_dir = (
        Path("/content/seed-vc-env")
        if Path("/content").is_dir()
        else project_dir / ".seed-vc-env"
    )
    python_path = env_dir / "bin" / "python"
    ready_marker = env_dir / ".pipeline-ready"
    require_cuda = _host_has_cuda()

    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    if not (repo_dir / "inference.py").is_file():
        if repo_dir.exists():
            raise RuntimeError(
                f"Le dossier {repo_dir} existe mais ne contient pas inference.py. "
                "Renomme-le ou supprime-le, puis relance la cellule de lancement."
            )
        print("📥 Clonage du dépôt Seed-VC...")
        _run(["git", "clone", "--depth", "1", SEED_VC_URL, str(repo_dir)])

    if ready_marker.is_file() and not _is_seed_vc_env_valid(python_path, repo_dir, require_cuda):
        print("🔄 Environnement Seed-VC existant incomplet ou sans CUDA, réinstallation...")
        ready_marker.unlink(missing_ok=True)

    if not ready_marker.is_file() or not python_path.is_file():
        if env_dir.exists() and not ready_marker.is_file():
            shutil.rmtree(env_dir)
        print("🐍 Préparation de l'environnement Python 3.10 isolé pour Seed-VC...")
        _run([sys.executable, "-m", "pip", "install", "-q", "uv"])
        uv_path = shutil.which("uv")
        if not uv_path:
            candidate = Path(sys.executable).resolve().parent / "uv"
            if candidate.is_file():
                uv_path = str(candidate)
        if not uv_path:
            raise RuntimeError("uv a été installé, mais son exécutable est introuvable dans PATH.")

        _run([uv_path, "python", "install", SEED_VC_PYTHON_VERSION])
        _run([uv_path, "venv", "--python", SEED_VC_PYTHON_VERSION, str(env_dir)])
        torch_cmd = [
            uv_path, "pip", "install", "--python", str(python_path),
            "torch==2.4.0", "torchvision==0.19.0", "torchaudio==2.4.0",
        ]
        if require_cuda:
            torch_cmd[4:4] = ["--index-url", "https://download.pytorch.org/whl/cu121"]
        _run(torch_cmd)
        _run([
            uv_path, "pip", "install", "--python", str(python_path),
            "numpy==1.26.4", "scipy==1.13.1", "librosa==0.10.2",
            "huggingface-hub>=0.28.1", "munch==4.0.0", "einops==0.8.0",
            "soundfile", "safetensors", "matplotlib",
            "descript-audio-codec==1.0.0", "transformers==4.46.3",
            "pyyaml", "tqdm",
        ])
        _run(
            [
                str(python_path), "-c",
                "import dac, einops, librosa, matplotlib, munch, safetensors, soundfile, "
                "torch, torchaudio, transformers; "
                "import inference; print('Seed-VC runtime imports OK')",
            ],
            cwd=repo_dir,
        )
        ready_marker.write_text("ready\n", encoding="utf-8")

    if require_cuda:
        _run(
            [str(python_path), "-c", "import torch; "
             "print('Seed-VC CUDA disponible:', torch.cuda.is_available()); "
             "raise SystemExit(0 if torch.cuda.is_available() else 2)"],
        )

    settings = {
        "SEED_VC_REPO_DIR": str(repo_dir),
        "SEED_VC_PYTHON": str(python_path),
    }
    os.environ.update(settings)
    print(f"✅ Seed-VC prêt : {repo_dir}")
    print(f"🐍 Environnement Seed-VC : {python_path}")
    return settings
