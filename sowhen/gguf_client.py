# -*- coding: utf-8 -*-
"""Client llama-server : lancement du serveur, appel OpenAI, prompt et contrôles.

llama.cpp ne fait pas de retrieval : ce module met en forme le bloc d'extraits
côté client (chat_gguf.py) et fournit l'accès HTTP brut (ask8091.py).
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

from . import config
from .data import rag_user_prompt
from .textcheck import unverified_numbers

REFUSAL = config.GUARDRAIL_REFUSAL


def url(port=config.GGUF_PORT):
    host = os.environ.get("GGUF_HOST", "127.0.0.1")
    return f"http://{host}:{port}"


def post(port, path, payload, timeout=600):
    req = urllib.request.Request(url(port) + path,
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def healthy(port=config.GGUF_PORT):
    try:
        with urllib.request.urlopen(url(port) + "/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def start_server(port, lora_path, timeout=180):
    env = dict(os.environ)
    env["PATH"] = config.CUDA_DLL_DIR + os.pathsep + env.get("PATH", "")
    cmd = [config.SERVER_EXE, "-m", str(config.BASE_GGUF), "--port", str(port),
           "--host", "127.0.0.1", "-ngl", "99", "-c", "4096", "-np", "1",
           "--repeat-penalty", "1.15"]
    if lora_path:
        cmd += ["--lora", str(lora_path)]
    log_path = config.GGUF_DIR / f"server_{port}.log"
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if healthy(port):
            print(f"serveur démarré sur {url(port)} ({time.time() - t0:.1f}s, "
                  f"LoRA {'oui' if lora_path else 'non'})")
            return proc
        if proc.poll() is not None:
            proc.terminate()
            sys.exit(f"llama-server a échoué au démarrage, voir {log_path}")
        time.sleep(1)
    proc.terminate()
    sys.exit(f"serveur pas prêt après {timeout} s, voir {log_path}")


def build_messages(question, hits):
    context = "\n\n".join(
        f"[Source {i + 1} | {h['id']} | similarité={h['cos']:.3f}]\n{h['text']}"
        for i, h in enumerate(hits))
    return [{"role": "system", "content": config.system_prompt()},
            {"role": "user", "content": rag_user_prompt(question, context)}]


def check_numbers(answer, hits):
    facts = " ".join(h["text"] for h in hits)
    return sorted(set(unverified_numbers(answer, facts)))
