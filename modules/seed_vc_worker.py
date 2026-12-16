"""Persistent subprocess adapter for the external Seed-VC repository."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve()
    inference_path = repo / "inference.py"
    if not inference_path.is_file():
        raise FileNotFoundError(f"Seed-VC inference.py introuvable : {inference_path}")

    os.chdir(repo)
    sys.path.insert(0, str(repo))

    # Seed-VC prints progress to stdout. Reserve stdout for the JSON protocol
    # and keep model logs visible on stderr for the parent pipeline.
    with contextlib.redirect_stdout(sys.stderr):
        import inference as seed_inference

    print(json.dumps({"ready": True}), flush=True)

    original_load_models = seed_inference.load_models
    loaded_models = None

    def load_models_once(model_args):
        nonlocal loaded_models
        if loaded_models is None:
            loaded_models = original_load_models(model_args)
        return loaded_models

    seed_inference.load_models = load_models_once

    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("command") == "close":
                break

            source = Path(request["source"]).resolve()
            target = Path(request["target"]).resolve()
            destination = Path(request["destination"]).resolve()
            diffusion_steps = int(request["diffusion_steps"])
            cfg_rate = float(request["inference_cfg_rate"])

            with tempfile.TemporaryDirectory(prefix="seed_vc_") as temp_dir:
                output_dir = Path(temp_dir)
                model_args = SimpleNamespace(
                    fp16=bool(request["fp16"]),
                    f0_condition=False,
                    checkpoint=None,
                    config=None,
                    auto_f0_adjust=False,
                    semi_tone_shift=0,
                    source=str(source),
                    target=str(target),
                    diffusion_steps=diffusion_steps,
                    length_adjust=1.0,
                    inference_cfg_rate=cfg_rate,
                    output=str(output_dir),
                )
                with contextlib.redirect_stdout(sys.stderr):
                    seed_inference.main(model_args)

                output_name = (
                    f"vc_{source.name.split('.')[0]}_{target.name.split('.')[0]}_"
                    f"1.0_{diffusion_steps}_{cfg_rate}.wav"
                )
                converted = output_dir / output_name
                if not converted.is_file() or converted.stat().st_size <= 1000:
                    candidates = [
                        p for p in sorted(output_dir.glob("*.wav"))
                        if p.stat().st_size > 1000
                    ]
                    if len(candidates) == 1:
                        converted = candidates[0]
                    else:
                        raise RuntimeError(
                            f"Seed-VC n'a pas produit le fichier attendu : {converted.name}"
                        )
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(converted, destination)

            print(json.dumps({"ok": True, "destination": str(destination)}), flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)


if __name__ == "__main__":
    main()
