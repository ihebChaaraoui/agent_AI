# -*- coding: utf-8 -*-
"""Interface en ligne de commande : train / export-gguf / evaluate.

Chaque sous-commande importe son module à l'exécution : `train --help` ne
charge ni torch ni le RAG, et un module absent ne bloque pas les autres.
"""

import argparse
import importlib
import os


def _lazy(module, func):
    def run(args):
        return getattr(importlib.import_module(f"sowhen.{module}"), func)(args)
    return run


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--online", action="store_true",
                        help="autoriser les requêtes HF Hub (lève le mode hors-ligne)")

    p = argparse.ArgumentParser(description="SoWhen? — LoRA + RAG local")
    sub = p.add_subparsers(dest="cmd", required=True)

    from .train import add_arguments as train_args  # léger : pas d'import torch
    t = sub.add_parser("train", parents=[common], help="entraînement LoRA v6 (GPU)")
    train_args(t)
    t.set_defaults(func=_lazy("train", "cmd_train"))

    from .export_gguf import add_arguments as export_args
    e = sub.add_parser("export-gguf", parents=[common],
                       help="adaptateur PEFT -> GGUF pour llama.cpp")
    export_args(e)
    e.set_defaults(func=_lazy("export_gguf", "cmd_export_gguf"))

    from .evaluate import build_parser as eval_parser
    eval_parser(sub)

    args = p.parse_args()
    if getattr(args, "online", False):
        os.environ["HF_HUB_OFFLINE"] = "0"
    args.func(args)


if __name__ == "__main__":
    main()
