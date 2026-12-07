# -*- coding: utf-8 -*-
"""Conversion de l'adaptateur PEFT en GGUF pour llama.cpp (convert_lora_to_gguf.py).

    python -m sowhen.cli export-gguf                        # sowhen-lora-adapter-v6 -> GGUF
    python -m sowhen.cli export-gguf --adapter DIR --out sowhen-gguf/x.gguf

Le convertisseur a besoin de la configuration du modèle de base (config.json,
pas les poids) : dossier `--base`, ou identifiant du Hub `--base-model-id`
(défaut : unsloth/Llama-3.2-3B-Instruct, téléchargement de la config seule).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from . import config

CONVERTER_CANDIDATES = [
    os.environ.get("LLAMA_CPP_DIR", ""),
    str(Path.home() / ".unsloth" / "llama.cpp"),
    str(Path.home() / "llama.cpp"),
]


def find_converter(explicit=None):
    for base in ([explicit] if explicit else []) + CONVERTER_CANDIDATES:
        if not base:
            continue
        p = Path(base)
        p = p if p.suffix == ".py" else p / "convert_lora_to_gguf.py"
        if p.exists():
            return p
    sys.exit("convert_lora_to_gguf.py introuvable : passer --converter ou définir LLAMA_CPP_DIR "
             "(dossier d'un clone de llama.cpp).")


def add_arguments(e):
    e.add_argument("--adapter", type=Path, default=config.ROOT / "sowhen-lora-adapter-v6")
    e.add_argument("--out", type=Path, default=config.GGUF_DIR / "sowhen-lora-adapter-v6.gguf")
    e.add_argument("--base", type=Path, help="dossier contenant config.json du modèle de base")
    e.add_argument("--base-model-id", default="unsloth/Llama-3.2-3B-Instruct")
    e.add_argument("--outtype", default="f16", choices=["f16", "bf16", "f32", "q8_0"])
    e.add_argument("--converter", help="chemin de convert_lora_to_gguf.py ou du dossier llama.cpp")


def cmd_export_gguf(args):
    cfg_path = args.adapter / "adapter_config.json"
    if not cfg_path.exists():
        sys.exit(f"{cfg_path} absent : entraîner d'abord (python -m sowhen.cli train).")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("use_rslora"):
        sys.exit("adaptateur rsLoRA : le GGUF n'en garde que alpha, l'échelle serait fausse.")
    print(f"Adaptateur : r={cfg.get('r')} alpha={cfg.get('lora_alpha')} "
          f"modules={sorted(cfg.get('target_modules') or [])}")
    converter = find_converter(args.converter)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(converter), "--outfile", str(args.out),
           "--outtype", args.outtype]
    if args.base and (args.base / "config.json").exists():
        cmd += ["--base", str(args.base)]
    else:
        cmd += ["--base-model-id", args.base_model_id]
    cmd.append(str(args.adapter))
    print(" ".join(cmd))
    env = dict(os.environ, HF_HUB_OFFLINE="0")
    subprocess.run(cmd, check=True, env=env)
    print(f"GGUF écrit : {args.out} ({args.out.stat().st_size / 1024 ** 2:.1f} Mio)")
    print("Pour le servir : set SOWHEN_LORA=" + args.out.name + " puis start-llm.bat")
