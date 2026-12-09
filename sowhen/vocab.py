# -*- coding: utf-8 -*-
"""Correction déterministe de l'orthographe d'après le vocabulaire du corpus.

Le lexique est tiré de sowhen-rag/documents.json, sans modèle ni liste écrite à
la main :

- graphie de référence : un nom à majuscule interne (« MetaHuman », « SoWhen »),
  écrit ainsi dans au moins 80 % de ses emplois en milieu de phrase, retrouve
  cette graphie quelle que soit la casse écrite (« Metahuman », « SOWHEN »). Les
  sigles tout en capitales ne sont pas concernés (« IT », « VIVE » rendraient
  faux les mots « it », « vive ») ;
- « ? » de marque : un nom presque toujours suivi d'un « ? » collé (« SoWhen? »)
  le retrouve quand il manque ;
- faute de frappe sur un nom propre du corpus (mot écrit avec une majuscule en
  milieu de phrase dans au moins 80 % de ses emplois) : un mot inconnu du
  corpus, à une lettre près d'un seul de ces noms (deux lettres à partir de 9
  caractères), avec la même initiale, prend sa graphie (« Michellin » ->
  « Michelin »). Tapé en minuscules, le mot doit faire au moins 7 lettres
  (« michlin » est corrigé, « stats » ne devient pas « States »). Une simple différence de terminaison (« Others » / « Other »)
  n'est pas une faute. Dans une réponse, seul un mot à majuscule en milieu de
  phrase est concerné.

Les URL et adresses e-mail ne sont jamais modifiées.
"""

import re
from collections import Counter, defaultdict

_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9]*")
_URLISH = re.compile(r"(?:https?://|www\.)\S+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
                     r"|\b[\w-]+\.(?:fr|com|io|net|org|eu|jp)(?![A-Za-z0-9])\S*",
                     re.IGNORECASE)
# (?![A-Za-z0-9]) et non \b : « sowhen.frのサイト » est une adresse, le japonais
# compte comme lettre pour \b.
# Début de phrase, de ligne ou d'élément de liste : la majuscule y est grammaticale.
_SENTENCE_START = re.compile(r"(?:^|[.!?…:;\n•·\-–—\"«“(\[]\s*)$")

MIN_SHARE = 0.8          # part de la graphie dominante parmi les emplois en milieu de phrase
MIN_COUNT = 3            # emplois en milieu de phrase pour fixer une graphie
MIN_FUZZY_LEN = 5        # longueur minimale d'un nom corrigé à une lettre près
MIN_LOWER_LEN = 7        # idem pour un mot tapé en minuscules (« stats » n'est pas « States »)
LONG_NAME = 9            # à partir de là, deux lettres d'écart sont tolérées


def _key(word):
    return word.lower()


def _spans(text):
    """Intervalles des URL et e-mails, à laisser intacts."""
    return [m.span() for m in _URLISH.finditer(text)]


def _inside(pos, spans):
    return any(a <= pos < b for a, b in spans)


def _distance(a, b, limit):
    """Distance de Damerau-Levenshtein (transposition comptée 1), bornée :
    renvoie limit + 1 dès qu'elle est dépassée."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = ca != cb
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if (prev2 is not None and i > 1 and j > 1 and ca == b[j - 2]
                    and a[i - 2] == cb):
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


class Vocabulary:
    def __init__(self, docs):
        forms = defaultdict(Counter)       # clé -> graphies en milieu de phrase
        marked = Counter()                 # clé -> emplois suivis d'un « ? » collé
        total = Counter()                  # clé -> tous les emplois
        for d in docs:
            for text in (d.get("text", ""), d.get("question", "")):
                spans = _spans(text)
                for m in _WORD.finditer(text):
                    if _inside(m.start(), spans):
                        continue
                    k = _key(m.group(0))
                    total[k] += 1
                    if text[m.end():m.end() + 1] == "?":
                        marked[k] += 1
                    if not _SENTENCE_START.search(text[max(0, m.start() - 3):m.start()]):
                        forms[k][m.group(0)] += 1
        self.known = set(total)
        self.canonical = {}
        for k, c in forms.items():
            form, n = c.most_common(1)[0]
            if (len(k) >= 2 and form != k and n >= MIN_COUNT
                    and n >= MIN_SHARE * sum(c.values())):
                self.canonical[k] = form
        # Graphie imposée quelle que soit la casse : casse mixte avec majuscule
        # interne (« MetaHuman », « ChatGPT »), 4 lettres et plus. Les sigles tout
        # en capitales sont exclus : « VIVE », « FLAME » sont aussi des mots courants.
        self.case_fixed = {k for k, form in self.canonical.items()
                           if len(k) >= 4 and k.isalpha() and form[1:] != form[1:].lower()
                           and form != form.upper()}
        self.marked = {k for k in self.case_fixed
                       if total[k] >= 20 and marked[k] >= 0.9 * total[k]}
        self.names = defaultdict(list)     # initiale -> noms propres candidats
        for k in self.canonical:
            if len(k) >= MIN_FUZZY_LEN and k.isalpha():
                self.names[k[0]].append(k)

    # -- correction -----------------------------------------------------------------
    def _near_name(self, key):
        limit = 2 if len(key) >= LONG_NAME else 1
        best, found = limit + 1, []
        for name in self.names.get(key[0], ()):
            d = _distance(key, name, limit)
            if d < best:
                best, found = d, [name]
            elif d == best:
                found.append(name)
        if best > limit or len(found) != 1:
            return None
        name = found[0]
        if key.startswith(name) or name.startswith(key):
            return None                    # terminaison (pluriel, accord) : pas une faute
        return name

    def _near_brand(self, key):
        """La marque (« SoWhen? ») à une lettre près, quelle que soit l'initiale :
        « owhen », « sowen », « swhen », « sowhe »."""
        if len(key) < MIN_FUZZY_LEN or not key.isalpha():
            return None
        found = [b for b in self.marked if _distance(key, b, 1) <= 1]
        return found[0] if len(found) == 1 else None

    def _fix(self, text, fuzzy, keep=frozenset()):
        spans = _spans(text)
        out, changes, last = [], [], 0
        for m in _WORD.finditer(text):
            word = m.group(0)
            if _inside(m.start(), spans):
                continue
            k = _key(word)
            target = None
            if k in self.case_fixed:
                target = self.canonical[k]
            elif (k not in self.known and k not in keep
                    and fuzzy(word, text[max(0, m.start() - 3):m.start()])):
                near = self._near_brand(k)
                if (not near and len(k) >= (MIN_FUZZY_LEN if word[:1].isupper()
                                             else MIN_LOWER_LEN)):
                    near = self._near_name(k)
                if near:
                    target, k = self.canonical[near], near
            if target is None:
                continue
            after = text[m.end():]
            if k in self.marked and not re.match(r"\s?\?", after):
                target += "?"
            if target != word:
                out.append(text[last:m.start()] + target)
                last = m.end()
                changes.append((word, target))
        if not changes:
            return text, []
        out.append(text[last:])
        return "".join(out), changes

    def fix_question(self, text):
        """Question de l'utilisateur : graphies et fautes de frappe sur les noms."""
        return self._fix(text, fuzzy=lambda word, before: True)

    def fix_answer(self, text, keep_from=""):
        """Réponse du modèle. Les mots de `keep_from` (question, historique) ne sont
        pas « corrigés » vers un nom du corpus : la personne a pu nommer une
        entité qui n'y figure pas."""
        keep = {_key(w) for w in _WORD.findall(keep_from)}
        return self._fix(text, keep=keep, fuzzy=lambda word, before: (
            word[:1].isupper() and not _SENTENCE_START.search(before)))


_CACHE = {}


def vocabulary(docs):
    """Lexique du corpus, construit une fois par liste de fiches."""
    key = id(docs)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = Vocabulary(docs)
    return _CACHE[key]
