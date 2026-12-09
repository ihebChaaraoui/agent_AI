# -*- coding: utf-8 -*-
"""Le vrai pipeline RAG (`answer_one`) sans le modèle, pour construire le jeu v6.

- capture : renvoie le prompt exact que `answer_one` enverrait au modèle (route,
  question réécrite, extraits, historique, drapeaux), sans appeler le serveur ;
- replay : injecte une réponse rédigée comme si le modèle l'avait produite et
  renvoie le texte final après tous les garde-fous (chiffres, noms, rôles,
  secteur, répétitions, fiche exacte). Une réponse d'entraînement doit en
  ressortir inchangée ;
- render : reconstruit les messages d'un exemple par `rag_messages` /
  `conversation_messages`, les fonctions de l'inférence.

Le japonais suit le chemin direct (`config.JA_DIRECT`) : le jeu v6 apprend au
modèle à répondre en japonais. La traduction de la question vers le français,
qui sert à la recherche, est fournie par la graine (champ `fr`) : aucun appel
au serveur.
"""

import contextlib
import hashlib
import io
from types import SimpleNamespace

from .. import config

TRANSLATED_MARK = "⟦traduit⟧ "


class _Captured(Exception):
    pass


class Pipeline:
    def __init__(self):
        from .. import chat_gguf as c
        from ..rag import get_embedder, load_rag

        self.c = c
        self.emb, self.docs = load_rag()
        self.embedder = get_embedder()
        self.by_id = {d["id"]: d for d in self.docs}
        self.args = SimpleNamespace(top_k=7, max_tokens=350, temperature=0.0,
                                    min_score=config.MIN_RETRIEVAL_SCORE,
                                    soft_min_score=c.SOFT_MIN_SCORE)

    # -- empreinte du corpus et des invites -------------------------------------
    def fingerprint(self):
        """Change si documents.json ou les consignes de l'invite changent : le jeu
        rendu doit alors être recapturé et revalidé."""
        c = self.c
        h = hashlib.sha256()
        for d in self.docs:
            h.update(d["id"].encode() + b"\0" + d["text"].encode() + b"\0")
        for part in (config.SYSTEM_PROMPT, c._STYLE, c._STYLE_EN, c._CAUTIOUS,
                     c._CAUTIOUS_EN, c._ENTITY_RULE, c._ENTITY_RULE_EN, c._LANG_RULE_EN,
                     c._LANG_RULE_JA, c._TONE, c._TONE_EN, c._LANG_ONLY_EN, c._LANG_ONLY_JA,
                     str(c._REGISTER_RULE)):
            h.update(part.encode() + b"\0")
        return h.hexdigest()[:16]

    # -- appel du pipeline avec bouchons -----------------------------------------
    @contextlib.contextmanager
    def _patched(self, ask, ask_conversation, fr=None):
        c = self.c
        saved = (c.ask, c.ask_conversation, c.translate, c.post, c.chat_completion,
                 config.JA_DIRECT, config.CORRECT_QUESTIONS)

        def translate(text, target, max_tokens=900):
            if target == "French" and fr:
                return fr
            # Toute autre traduction signale une réponse dans la mauvaise langue.
            return TRANSLATED_MARK + text

        def post(*a, **k):
            raise RuntimeError("le pipeline SFT n'appelle jamais le serveur")

        c.ask, c.ask_conversation, c.translate = ask, ask_conversation, translate
        c.post = c.chat_completion = post
        config.JA_DIRECT = True
        # La correction de la question appelle le modèle : coupée, le jeu v6 a été
        # capturé sans elle et doit se rejouer à l'identique.
        config.CORRECT_QUESTIONS = False
        try:
            yield
        finally:
            (c.ask, c.ask_conversation, c.translate, c.post, c.chat_completion,
             config.JA_DIRECT, config.CORRECT_QUESTIONS) = saved

    def _run(self, question, history, fr, ask, ask_conversation):
        trace = {}
        log = io.StringIO()
        final = None
        with self._patched(ask, ask_conversation, fr), contextlib.redirect_stdout(log):
            try:
                final = self.c.answer_one(question, self.embedder, self.emb, self.docs,
                                          self.args, history=history or [], collect=True,
                                          trace=trace)["answer"]
            except _Captured:
                pass
        return trace, final, log.getvalue()

    def capture(self, question, history=None, fr=None):
        """Plan du tour : {route, call?, final?, trace}. `call` est None pour une
        réponse fixe (le modèle n'est pas appelé : rien à apprendre)."""
        call = {}

        def ask(q, hits, port=None, max_tokens=300, temperature=0.0, history=None,
                cautious=False, entity=False, lang="fr", register=None):
            call.update(kind="rag", question=q, history=history or [], cautious=cautious,
                        entity=entity, lang=lang, register=register,
                        hits=[self._hit_ref(h) for h in hits])
            raise _Captured

        def ask_conversation(q, max_tokens=200, temperature=0.3, history=None, lang="fr",
                             register=None):
            call.update(kind="conversation", question=q, history=history or [], lang=lang,
                        register=register, hits=[])
            raise _Captured

        trace, final, log = self._run(question, history, fr, ask, ask_conversation)
        return {"route": trace.get("route"), "call": call or None, "final": final,
                "trace": trace, "log": log}

    def replay(self, question, answer, history=None, fr=None):
        """Texte final quand le modèle répond `answer` (à chaque appel)."""
        calls = []

        def ask(q, hits, **kw):
            calls.append("rag")
            return answer, {"usage": {}}

        def ask_conversation(q, **kw):
            calls.append("conversation")
            return answer, {"usage": {}}

        trace, final, log = self._run(question, history, fr, ask, ask_conversation)
        return {"final": final, "calls": calls, "trace": trace, "log": log}

    # -- rendu -----------------------------------------------------------------
    def _hit_ref(self, h):
        ref = {"id": h["id"], "cos": float(h["cos"])}
        if self.by_id.get(h["id"], {}).get("text") != h["text"]:
            ref["text"] = h["text"]        # extrait raccourci par fit_hits
        return ref

    def hits_of(self, call):
        return [{"id": r["id"], "cos": r["cos"], "score": r["cos"],
                 "text": r.get("text") or self.by_id[r["id"]]["text"]} for r in call["hits"]]

    def render(self, call, answer=None):
        """Messages du prompt (et la réponse en dernier tour si donnée)."""
        c = self.c
        saved = config.JA_DIRECT
        config.JA_DIRECT = True
        try:
            if call["kind"] == "conversation":
                msgs = c.conversation_messages(call["question"], history=call["history"],
                                               lang=call["lang"], register=call["register"])
            else:
                msgs = c.rag_messages(call["question"], self.hits_of(call),
                                      history=call["history"], cautious=call["cautious"],
                                      entity=call["entity"], lang=call["lang"],
                                      register=call["register"])
        finally:
            config.JA_DIRECT = saved
        if answer is not None:
            msgs = msgs + [{"role": "assistant", "content": answer}]
        return msgs
