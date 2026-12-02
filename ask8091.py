# -*- coding: utf-8 -*-
"""Appel direct de llama-server (port 8091) — API OpenAI, sans RAG.

Le serveur ne fait pas de retrieval : les faits SoWhen? ne sortiront pas d'ici
(le modèle répond depuis ses poids). Pour de vraies réponses, utiliser
chat_gguf.py, qui ajoute les extraits avant l'appel.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sowhen.config import GGUF_PORT
from sowhen.gguf_client import post, url


def ask(question, system=None, max_tokens=300, temperature=0.0):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})
    payload = {"messages": messages, "max_tokens": max_tokens,
               "temperature": temperature}
    data = post(GGUF_PORT, "/v1/chat/completions", payload)
    return data["choices"][0]["message"]["content"].strip(), data


def main():
    ap = argparse.ArgumentParser(description="appel direct de llama-server 8091")
    ap.add_argument("question", nargs="*")
    ap.add_argument("--system", default=None)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    def one(q):
        try:
            answer, data = ask(q, args.system, args.max_tokens, args.temperature)
        except Exception as e:
            sys.exit(f"échec ({url(GGUF_PORT)}) : {e}\n"
                     "serveur lancé ? -> sowhen-gguf\\serve_v5.cmd")
        usage = data.get("usage", {})
        print(answer)
        print(f"[{usage.get('completion_tokens', '?')} tokens]")

    if args.question:
        one(" ".join(args.question))
        return
    while True:
        try:
            q = input("\n8091 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q in ("/q", "/quit"):
            break
        one(q)


if __name__ == "__main__":
    main()
