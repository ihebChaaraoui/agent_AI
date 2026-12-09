# -*- coding: utf-8 -*-
"""Client llama-server : lancement du serveur, appel OpenAI, prompt et contrôles.

llama.cpp ne fait pas de retrieval : ce module met en forme le bloc d'extraits
côté client (chat_gguf.py).
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

from . import config
from .data import rag_user_prompt


def url(port=config.GGUF_PORT):
    host = os.environ.get("GGUF_HOST", "127.0.0.1")
    return f"http://{host}:{port}"


def post(port, path, payload, timeout=600):
    req = urllib.request.Request(url(port) + path,
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# -- génération : LangChain ou HTTP -------------------------------------------------
# Les deux backends envoient la même requête à llama-server : mêmes messages, et
# max_tokens, repeat_penalty… passés tels quels (LangChain les met dans le corps
# JSON par extra_body ; sinon il enverrait max_completion_tokens). Ils rendent le
# même dict, forme OpenAI : choices[0].message.content, choices[0].finish_reason,
# usage.
_CLIENTS = {}
_LANGCHAIN = None            # None : pas encore essayé ; False : indisponible


def _chat_openai():
    global _LANGCHAIN
    if _LANGCHAIN is None:
        try:
            from langchain_openai import ChatOpenAI
            _LANGCHAIN = ChatOpenAI
        except Exception as e:                       # paquet absent ou cassé
            print(f"(LangChain indisponible : {e} — appel HTTP direct)")
            _LANGCHAIN = False
    return _LANGCHAIN or None


def _langchain_client(port, temperature, timeout):
    key = (url(port), temperature, timeout)
    if key not in _CLIENTS:
        _CLIENTS[key] = _chat_openai()(
            base_url=url(port) + "/v1", api_key="sk-local", model="local",
            temperature=temperature, timeout=timeout, max_retries=0)
    return _CLIENTS[key]


def _langchain_completion(payload, port, timeout):
    body = {k: v for k, v in payload.items() if k not in ("messages", "temperature")}
    llm = _langchain_client(port, payload.get("temperature"), timeout)
    msg = llm.invoke(payload["messages"], extra_body=body)
    meta = msg.response_metadata or {}
    return {"choices": [{"index": 0, "finish_reason": meta.get("finish_reason"),
                         "message": {"role": "assistant", "content": msg.content}}],
            "usage": dict(meta.get("token_usage") or {}),
            "model": meta.get("model_name"), "backend": "langchain"}


def chat_completion(payload, port=config.GGUF_PORT, timeout=600):
    """POST /v1/chat/completions, par LangChain (config.LLM_BACKEND) ou en HTTP."""
    if config.LLM_BACKEND != "http" and _chat_openai():
        return _langchain_completion(payload, port, timeout)
    return post(port, "/v1/chat/completions", payload, timeout)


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
