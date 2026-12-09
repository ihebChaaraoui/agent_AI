# -*- coding: utf-8 -*-
"""RAG + génération via llama-server (base Q4_K_M + adapter LoRA v5).

Trois niveaux de réponse, pour une discussion naturelle sans perdre le garde-fou :
  - extraits pertinents (cos >= --min-score)   -> réponse ancrée + sources ;
  - extraits limites (cos >= --soft-min-score) -> réponse prudente, ancrée ;
  - rien de pertinent                          -> réponse libre et honnête, sans
    refus sec : le modèle dit qu'il n'a pas l'info et propose une alternative.

L'historique (mode interactif) est transmis au modèle : on peut enchaîner
« et vos clients ? », « et en XR ? » sans répéter le sujet.

Usage :
    python -m sowhen.chat_gguf              (mode interactif dans la console)
    python -m sowhen.chat_gguf "Quels sont les domaines d'expertise de SoWhen ?"
    python -m sowhen.chat_gguf --base "…"   (sans LoRA, pour comparer)
"""

import argparse
import difflib
import json
import re
import sys
import threading
import unicodedata
import urllib.request

from . import config
from .gguf_client import (build_messages, chat_completion, healthy, post, start_server,
                          url)
from .rag import get_embedder, load_rag, retrieve
from .textcheck import unverified_numbers
from .vocab import vocabulary


# Budget approximatif du bloc d'extraits : le serveur tourne avec -c 4096 et
# répond 500 (contexte dépassé) au-delà. ~3,5 caractères par token en français,
# on garde de la marge pour l'invite système, l'historique et la génération.
CONTEXT_CHAR_BUDGET = 8000
SOFT_MIN_SCORE = 0.52
HISTORY_TURNS = 3

# Salutations, remerciements, questions sur soi-même : hors périmètre du RAG, sans
# quoi « bonjour » tombe sous le seuil 0,61 et le garde-fou refuse de discuter.
_FACTUAL = re.compile(
    r"\b(sowhen|so when|service|expertis|client|projet|prix|budget|tarif|technolog|"
    r"realisation|chiffre|equipe|fondateur|unreal|3d|xr|metier|histoire|annee|"
    r"ia|ai|vr|ar|iot|intelligence artificielle|realite virtuelle|realite augmentee|"
    r"objets connectes)")
_IDENTITY = [re.compile(p) for p in (
    r"\bcomment (ca )?va\b|\bca va\b",
    r"\bqui (es|etes) ?-?(tu|vous)\b|\btu es qui\b|\bt es qui\b|\bqui t es\b",
    # Écrit vite : « te qui », « tes qui », « t qui », « t ki », « vous êtes qui ».
    r"\b(t|te|tes|t es|tu es)\s+(qui|ki)\b|\bki (es|est) ?-?tu\b"
    r"|\b(vous etes|vs etes) (qui|ki)\b|\bqui vous etes\b",
    r"\bqui (est|es) ?-?tu\b|\bc est qui (toi|vous)\b|\bqui c est toi\b",
    r"\bton role\b|\bquel est ton role\b|\bton but\b|\bton nom\b",
    r"\bcomment (tu )?t appelles\b|\bcomment t appelles tu\b",
    r"\btu (peux|sais) faire quoi\b|\bque (peux|sais) tu faire\b|\btu sers a quoi\b",
    r"\bpresente[- ]toi\b|\bintroduis toi\b",
    r"\btu es (un|une|le|la) (assistant|bot|ia|modele)\b",
    r"\bc est quoi ton (role|job|boulot)\b",
    r"\bcomment (tu )?(marches|fonctionnes)\b",
    r"\bqu est ce que tu es\b",
    r"\bque fais tu\b|\bqu est ce que tu fais\b|\btu fais quoi\b",
    r"\bwho (are|r) (you|u)\b|\bwhat are you\b|\byour name\b",
    r"\bintroduce yourself\b|\bwhat do you do\b|\bwhat can you do\b",
    r"\bhow do you work\b|\bwhat s your (role|job)\b",
    r"\bhow are (you|u)( doing)?\b|\bhow s it going\b",
)]
# Identité japonaise : motifs sur le texte brut (la normalisation retire le CJK).
_IDENTITY_JA = [re.compile(p) for p in (
    r"あなたは誰", r"あなたはだれ", r"君は誰", r"お前は誰",
    r"あなたの名前", r"自己紹介",
)]
_COURTESY = re.compile(
    r"\b(merci|thanks|thank you|thx|au revoir|bye|a plus|a plus tard|a bientot"
    r"|a la prochaine|bonne (journee|soiree|nuit|semaine|continuation|fin de journee)"
    r"|bon (week end|apres midi|courage)|enchantee?|ravie? de (vous|te) (rencontrer|parler)"
    r"|je (reviendrai|reviens) vers (vous|toi)|je (vais|dois) (y )?reflechir"
    r"|have a (nice|good|great) (day|evening|weekend|one)|see (you|u)( soon| later)?"
    r"|good (morning|afternoon|evening|night)|nice to meet (you|u)|take care|cheers"
    # « ça marche » en tête acquiesce ; « comment ça marche » est une question.
    r"|^\s*ca marche(?! (comment|sur|avec|pour|en|si))"
    r")\b")
_COURTESY_JA = re.compile(
    r"ありがとう(?:ございます|ございました)?|さようなら|またね|おやすみ(?:なさい)?"
    r"|よろしくお願いします|どうぞよろしく|失礼します|では、?また")
_GREETING_PREFIX = re.compile(
    r"^\s*(bonjour|salut|bonsoir|hello|hey|coucou|hi|yo|slt)\b[\s,.:;!?-]*",
    re.IGNORECASE)
_GREETING_PREFIX_JA = re.compile(
    r"^\s*(こんにちは|こんばんは|おはよう(?:ございます)?|はじめまして|やあ)[\s、。!?！？]*")

# Hors périmètre : on ne laisse pas le modèle générer. Le LoRA « complète » des
# sujets inconnus (« c quoi l'heur » -> définition inventée de LHEUR, « PSG »
# rattaché à SoWhen?), donc la réponse est fixe et honnête.
_OUT_OF_SCOPE = (
    "Je n'ai pas cette information dans les données officielles de SoWhen?, et je "
    "préfère ne pas répondre plutôt que d'inventer. Je réponds uniquement aux "
    "questions sur SoWhen? : services, expertises, réalisations, technologies."
)
_OUT_OF_SCOPE_EN = (
    "I don't have that information in SoWhen?'s official data, and I'd rather not "
    "answer than invent something. I only answer questions about SoWhen?: "
    "services, expertise, projects and technologies."
)
_OUT_OF_SCOPE_JA = (
    "SoWhen? の公式データにはその情報がないため、推測を避けてお答えしません。"
    "SoWhen? のサービス、専門分野、実績、技術についてのみお答えします。"
)

# « qui est X » : le LoRA invente volontiers une identité (« Jean-Luc Mélenchon
# cofondateur », « Disney de SoWhen? »). Seuls les membres de l'équipe SoWhen?
# peuvent être décrits ; toute autre personne/entité reçoit une réponse fixe.
_WHO = re.compile(
    r"\b(qui est|c est qui|c qui|qui c est|kest qui|keski|"
    r"who is|who s|who are|who was)\b")
_DEF_LIKE = re.compile(
    r"\b(qu est ce que|c est quoi|qui est|que fait|parle\w*|presente\w*|"
    r"who is|what is)\b")
_TEAM = re.compile(r"\b(mohamed|marouene|freddy|kone)\b")
_SOWHEN_MARK = re.compile(
    r"\b(sowhen|so when|vos|votre|vous|studio|agence|chez vous|your|you|company|"
    r"boite|entreprise|societe|ta boite|ton entreprise|ta societe)\b")
_UNKNOWN_PERSON = (
    "Je ne peux pas décrire cette personne ou cette entité à partir des données "
    "officielles de SoWhen? : elles ne contiennent pas de fiche à son sujet. Je "
    "peux vous parler des clients, réalisations et technologies de SoWhen?."
)
_UNKNOWN_PERSON_EN = (
    "I can't describe that person or entity from SoWhen?'s official data: there is "
    "no record about them. I can tell you about SoWhen?'s clients, projects and "
    "technologies."
)
_UNKNOWN_PERSON_JA = (
    "SoWhen? の公式データにこの人物・組織の記録がないため、説明できません。"
    "SoWhen? のクライアント、実績、技術についてお話しできます。"
)

# Entités citées dans le corpus (fiches clients, « Qui est X ? ») : autorisées à
# l'identité, contrairement aux inconnus. Un rôle n'est jamais supposé : il doit
# figurer dans les extraits (contrôle après génération).
_CITED = re.compile(
    r"\b(alstom|disney|melenchon|valeo|michelin|hp france|flexis|lvmh|livi|"
    r"jeannette|annalisa de simone|fer chan|virginie ferret|cacciuttolo|"
    r"pappy metal|safety bus|mathieu pradat|tournemire|alexis bonnet|"
    r"yuliya gubkina)\b")
_CITED_RAW = re.compile(_CITED.pattern, re.IGNORECASE)
_ROLE_QUERY = re.compile(
    r"\b(ceo|pdg|fondateur|fondatrice|directeur|directrice|president|patron|"
    r"createur|createurs|founder|director|manager|owner|chief|boss|"
    r"cto|cfo|chairman|dirigeante?s?)\b")
# Le rôle peut aussi être demandé par un verbe (« Disney est dirigé par qui ? »,
# « qui dirige Renault ? »). « Créé par » et « géré par » n'en font pas partie :
# « l'expérience Pringles a été créée par qui ? » porte sur un projet de SoWhen?.
# « Fondé en » (une date) non plus.
_ROLE_VERB = re.compile(
    r"\b(?:dirigee?s?|cofondee?s?|fondee?s?|possedee?s?|detenue?s?)\s+par\b"
    r"|\bqui\s+(?:dirige|dirigeait|possede|detient|a\s+(?:co)?fonde|a\s+dirige)\b"
    r"|\ba\s+la\s+tete\s+d"
    r"|\b(?:run|founded|owned|led|managed)\s+by\b"
    r"|\bwho\s+(?:runs|founded|owns|leads|manages|heads)\b")


def _asks_role(norm):
    return bool(_ROLE_QUERY.search(norm) or _ROLE_VERB.search(norm))


def _about_sowhen(norm):
    """La question vise SoWhen? : elle le nomme (ou « vous », « la boîte »), ou
    c'est une question de rôle qui ne nomme personne (« qui dirige ? », « qui
    est le CEO ? ») : posée à l'assistant du studio, elle porte sur le studio."""
    if _SOWHEN_MARK.search(norm):
        return True
    if not _asks_role(norm):
        return False
    rest = _ROLE_VERB.sub(" ", _ROLE_QUERY.sub(" ", norm)).replace("?", " ")
    return not (_content_terms(rest) - {"qui", "who", "est", "the", "is"})


# « Qui dirige la boîte ? » : dans une question de rôle, la boîte, c'est SoWhen?.
_COMPANY_REF = re.compile(
    r"\b(?:la|ta|votre|l['’]\s?)\s*(?:boîte|boite|entreprise|société|societe|agence|studio)\b"
    r"|\b(?:the|your)\s+(?:company|studio|agency|business)\b",
    re.IGNORECASE)


_ROLE_WORDS = re.compile(
    r"\b(cofondateur|cofondatrice|fondateur|fondatrice|ceo|pdg|president|"
    r"dirigeante?s?|dirigee?|"
    r"directeur|directrice|patron|createur|createurs|leader|leaders|responsable|"
    r"realisateur|realisatrice|artiste|peintre|acteur|actrice|comedien|"
    r"journaliste|founder|director|manager|owner|artist|painter|actor|"
    r"actress|journalist|chief)\b")
_ENTITY_RULE = (
    "\n\nLa question porte sur une personne ou une entité citée par SoWhen?. "
    "Décris uniquement son lien avec le studio tel qu'il figure dans les extraits "
    "(client, partenaire, projet, événement). N'invente ni rôle, ni métier, ni "
    "biographie, ni description en dehors des extraits."
)
_ENTITY_RULE_EN = (
    "\n\nThe question is about a person or entity cited by SoWhen?. Describe only "
    "their link with the studio as stated in the excerpts (client, partner, "
    "project, event). Do not invent any role, job title, biography or description "
    "beyond the excerpts."
)
_ENTITY_UNCONFIRMED = (
    "Je ne peux pas confirmer ce rôle ou cette description à partir des données "
    "officielles de SoWhen?. Je peux vous parler de ce que SoWhen? a réalisé avec "
    "cette personne ou cette entité."
)
_ENTITY_UNCONFIRMED_EN = (
    "I can't confirm that role or description from SoWhen?'s official data. I can "
    "tell you what SoWhen? has done with this person or entity."
)
_ENTITY_UNCONFIRMED_JA = (
    "SoWhen? の公式データでは、その役職や説明を確認できません。この人物・組織と"
    " SoWhen? の関わり（クライアント、プロジェクト、イベント）ならお伝えできます。"
)
# Chiffre absent des extraits (chiffre d'affaires, effectif, levée, salaire…) :
# le LoRA complète volontiers avec un montant plausible. La phrase est retirée
# et, s'il ne reste rien d'utile, cette réponse fixe la remplace.
_NO_FIGURE = (
    "Je n'ai pas ce chiffre dans les données officielles de SoWhen?, et je préfère "
    "ne pas en inventer un. Pour une information précise, le plus simple est de "
    "contacter le studio via le formulaire de contact du site."
)
_NO_FIGURE_EN = (
    "I don't have that figure in SoWhen?'s official data, and I'd rather not make "
    "one up. For a precise answer, please contact the studio through the contact "
    "form on its website."
)
_NO_FIGURE_JA = (
    "SoWhen? の公式データにはその数値がないため、推測でお答えすることは控えます。"
    "正確な情報は、公式サイトのお問い合わせフォームからスタジオにご確認ください。"
)
# Le LoRA recopie volontiers sa réponse précédente quand la relance retrouve les
# mêmes extraits (« vous avez déjà fait ce genre de chose ? » -> même fiche).
_ALREADY_SAID = (
    "Je vous ai déjà présenté ce que les données officielles de SoWhen? disent à ce "
    "sujet. Voulez-vous que je détaille un autre projet, un service ou les tarifs ?"
)
_ALREADY_SAID_TU = (
    "Je t'ai déjà présenté ce que les données officielles de SoWhen? disent à ce "
    "sujet. Tu veux que je détaille un autre projet, un service ou les tarifs ?"
)
_ALREADY_SAID_EN = (
    "I've already shared what SoWhen?'s official data says on this. Would you like "
    "details on another project, a service or pricing?"
)
# Style des réponses RAG : le LoRA colle sinon des fiches entières, listes à
# puces comprises (300 tokens, 80-120 s), et mélange des marques citées dans
# d'autres extraits (« showroom utilisé par Balenciaga, Fortnite ou GTA »).
_STYLE = (
    "\n\nStyle : réponds comme dans une conversation, en 2 à 4 phrases, en "
    "t'adressant directement à la personne. Pas de liste à puces, sauf si on te "
    "demande une liste. Ne recopie pas les extraits mot pour mot : reformule "
    "l'essentiel. N'associe un client, une marque, une date ou un chiffre à un "
    "projet que si le même extrait les relie explicitement. Ne répète pas une "
    "réponse déjà donnée plus haut dans la conversation."
)
_STYLE_EN = (
    "\n\nStyle: answer conversationally, in 2 to 4 sentences, speaking directly to "
    "the person. No bullet lists unless asked for a list. Do not copy the excerpts "
    "verbatim: summarise. Only link a client, brand, date or figure to a project if "
    "the same excerpt links them explicitly. Do not repeat an earlier answer."
)
# Tours assistant transmis au modèle : assez pour le fil de la conversation,
# trop court pour être recopié.
HISTORY_ANSWER_CHARS = 400
_NO_FIGURE_NOTE ="Je n'ai pas d'autre chiffre à ce sujet dans les données officielles de SoWhen?."
_NO_FIGURE_NOTE_EN = "I don't have any other figure on this in SoWhen?'s official data."
_CAUTIOUS_EN = (
    "\n\nThe excerpts below are only loosely relevant: if you cannot answer with "
    "certainty, say so simply, without inventing."
)
_TONE_EN = ("\n\nAnswer naturally and warmly, in one or two sentences when the "
            "question is simple.")
_IDENTITY_LINE_EN = (
    "\n\nDo not give yourself a first or last name: you are simply SoWhen?'s "
    "official assistant.")
_LANG_RULE_EN = (
    "\n\nThe user's question is in English: answer entirely in English, even if "
    "the excerpts are in French.")
_LANG_ONLY_EN = "\n\nAnswer entirely in English."
# Génération directe en japonais (config.JA_DIRECT) : consignes en anglais, que
# le modèle suit mieux ; noms propres et chiffres restent lisibles par les
# garde-fous (alphabet latin, chiffres arabes).
_LANG_RULE_JA = (
    "\n\nThe user's question is in Japanese: answer entirely in Japanese, in the "
    "polite form (desu/masu), even if the excerpts are in French or English. Keep "
    "SoWhen? and every proper noun (clients, people, products, software) in Latin "
    "letters, and write numbers with Arabic digits.")
_LANG_ONLY_JA = (
    "\n\nAnswer entirely in Japanese, in the polite form (desu/masu). Keep SoWhen? "
    "in Latin letters.")

# Questions d'action génériques (« comment créer une entreprise », « comment
# devenir chef de projet ») : un mot du périmètre suffit à faire remonter des
# extraits SoWhen?, mais ce n'est pas la question posée. Sans marqueur explicite
# de la société, on ne génère rien.
_GENERIC_ACTION = re.compile(
    r"\b(comment|how)\b.{0,60}?\b(creer|devenir|reserver|acheter|obtenir|"
    r"ameliorer|gagner|trouver|soigner|cuisiner|voyager|investir|vendre|"
    r"ouvrir|faire|make|build|start|create|become|get|buy|book|improve|"
    r"earn|find|heal|cook|travel|invest|sell|open)\b")

# Périmètre : seules les questions touchant SoWhen? ou ses thématiques peuvent
# s'appuyer sur les extraits. « c qui iheb » ne doit pas hériter d'un extrait
# SoWhen? vaguement proche (0,566) et répondre à la place de la question posée.
_SCOPE = re.compile(
    r"\b(sowhen|so when|studio|agence|entreprise|societe|secteur|offre|domaine|"
    r"expertis|service|client|projet|prix|budget|tarif|techno|realisation|chiffre|"
    r"equipe|fondateur|ceo|dirigeant|directeur|metier|histoire|annee|unreal|3d|xr|"
    r"formation|qualiopi|multivert|montreuil|epic|fortnite|experience|immersi|"
    r"ia|ai|vr|ar|iot|intelligence artificielle|realite virtuelle|realite augmentee|"
    r"objets connectes|machine learning|big data|metavers)")
_STOP = set("""
le la les de des du un une et ou en a au aux pour par sur avec dans ce cette ces
mon ma mes ton ta tes son sa ses notre nos votre vos leur leurs est sont ete etait
quel quelle quels quelles qui que quoi dont comment pourquoi combien quand plus
moins tres bien tout tous toute toutes faire fait peut peux suis es etre avoir
avez avez moi toi lui elle nous vous ils elles chez son ses c est
""".split())


def _content_terms(text):
    return {t for t in _normalize(text).split() if len(t) >= 3 and t not in _STOP}


def _overlap(terms, hits, depth=3):
    """Recouvrement lexical strict : mot identique, ou préfixe commun >= 6 lettres
    (« technos »/« technologies » oui ; « heur »/« heure » non)."""
    tokens = set(_normalize(" ".join(h["text"] for h in hits[:depth])).split())
    for t in terms:
        if t in tokens:
            return True
        if len(t) >= 6 and any(len(w) >= 6 and w.startswith(t[:6]) for w in tokens):
            return True
    return False
_CAUTIOUS = (
    "\n\nLes extraits ci-dessous sont peu pertinents : si tu ne peux pas répondre "
    "avec certitude, dis-le simplement, sans inventer."
)
_TONE = ("\n\nRéponds de façon naturelle et chaleureuse, en une ou deux phrases "
         "quand la question est simple.")

# Registre : le LoRA passe au « tu » au fil de la conversation, même avec un
# prospect qui vouvoie. On suit la personne. « vous / votre / vos » ne suffit
# pas à conclure : il désigne souvent le studio (« tu sers à quoi ? … c'est
# quoi votre spécialité »). Ce sont donc les formes en « tu » adressées à
# l'assistant, ou une salutation familière, qui font tutoyer ; sinon on vouvoie.
_TU_FORMS = re.compile(
    r"\b(tu|toi|te|ton|ta|tes|t (es|as|aides?|appelles|sers|peux))\b"
    r"|\b(peux|sais|fais|sers|connais|es|as)[ -]tu\b")
_FAMILIAR_GREETING = re.compile(r"^\s*(salut|coucou|slt|yo|wesh|hey)\b")
_REGISTER_RULE = {
    "tu": ("\n\nLa personne te tutoie : tutoie-la aussi (« tu », « te », « ton »), "
           "sur un ton amical."),
    "vous": ("\n\nLa personne te vouvoie : vouvoie-la toujours (« vous », « votre »), "
             "ne la tutoie jamais, même si elle reste familière."),
}


def _register(question, history=None):
    """« tu » ou « vous » selon les messages de la personne (français)."""
    texts = [m["content"] for m in history or [] if m.get("role") == "user"] + [question]
    for text in texts:
        norm = _normalize(text)
        if _TU_FORMS.search(norm) or _FAMILIAR_GREETING.search(norm):
            return "tu"
    return "vous"

# L'adapter termine parfois sa réponse en paraphrasant l'invite système
# (« Les données officielles de SoWhen? mentionnent que… Je réponds uniquement… »).
# On coupe ces fins méta, qui n'apportent rien et peuvent être maladroites.
_META_TAIL = re.compile(
    r"\s*(?:les données officielles de sowhen\?[^.!?]*[.!?]?"
    r"|je réponds uniquement[^.!?]*[.!?]?)+\s*$",
    re.IGNORECASE)
# Échos des extraits par l'adapter : « [Source 2] », mais aussi
# « [qa_1311_part_0 | similarité=0.676] » ou « [client_valeo_note] ».
_SOURCE_ECHO = re.compile(
    r"\[(?:source\b[^\]\n]*"
    r"|[^\]\n]*\b(?:similarit[ée]|score)\s*[=:][^\]\n]*"
    r"|\s*[a-z]+_[a-z0-9_]+(?:\s*[|,;]\s*[a-z]+_[a-z0-9_]+)*\s*)\]",
    re.IGNORECASE)
# En mode collect, le serveur ajoute lui-même les sources : un « Sources : »
# laissé en fin de texte par l'adapter n'a plus rien à annoncer, même suivi des
# restes de la liste (« Sources : , », « Sources : qa_12_part_0, qa_7_part_1 »).
_SOURCES_TAIL = re.compile(
    r"\s*(?:[-–•*]\s*)?\**(?:sources?|références?|references?)\**\s*:"
    r"(?:[\s,;.|()*&–-]|\bet\b|\band\b|\b[a-z]+_[a-z0-9_]+\b"
    r"|\b(?:similarit[ée]|score)\s*[=:]\s*[\d.]+)*$",
    re.IGNORECASE)


# « Sources : » suivi d'un texte libre court en toute fin de réponse, après une
# phrase (« … vous intéresse? Sources : SoWhen?: Expérience & Production »).
_SOURCES_FREE_TAIL = re.compile(
    r"(?:(?<=[.!?…:])[ \t]+|\n+)\**(?:sources?|références?|references?)\**"
    # Ligne courte, ou de n'importe quelle longueur si elle cite des identifiants
    # d'extraits (« Sources : qa_72_part_0 (Michelin), qa_511_part_0 … »).
    r"\s*:(?:[^\n]{0,160}|[^\n]*\b(?:qa|tech)_\w+[^\n]*)$",
    re.IGNORECASE)


def _strip_meta(answer):
    answer = _SOURCE_ECHO.sub("", answer)
    # Retirer un écho en milieu de phrase laisse « ici  et » ou « Réponse . » ;
    # l'espace français avant « : ; ? ! » est conservé.
    answer = re.sub(r"[ \t]{2,}", " ", answer)
    answer = re.sub(r"[ \t]+([.,])", r"\1", answer)
    answer = _META_TAIL.sub("", answer)
    # « d'SoWhen? », « qu'SoWhen? », « l'SoWhen? » : le nom commence par une
    # consonne, pas d'élision.
    answer = re.sub(r"\b([dD])['’]\s?(?=SoWhen)", r"\1e ", answer)
    answer = re.sub(r"\b([qQ]u)['’]\s?(?=SoWhen)", r"\1e ", answer)
    answer = re.sub(r"\b[lL]['’]\s?(?=SoWhen)", "", answer)
    cleaned = _SOURCES_TAIL.sub("", answer).strip()
    without_tail = _SOURCES_FREE_TAIL.sub("", cleaned).strip()
    if without_tail != cleaned:
        # « … de SoWhen? : Sources: … » laisse un deux-points orphelin.
        without_tail = re.sub(r"\s*:$", ".", without_tail)
    cleaned = without_tail
    return cleaned or answer.strip()


# Fin de phrase (le point d'un décimal « 4.5 » n'est pas suivi d'un espace) ou
# saut de ligne (puces, paragraphes) ; le séparateur est conservé. Le « ? » de
# « SoWhen? » fait partie du nom, pas de la ponctuation.
_SENTENCE_BREAK = re.compile(r"((?<=[.!?…])(?<!SoWhen\?)[ \t]+|\n+)")


def drop_unverified_figures(answer, facts, min_letters=40):
    """Retire les phrases qui contiennent un nombre absent de `facts`.

    Renvoie (texte restant, nombres retirés). Une phrase sans chiffre ou dont
    tous les chiffres figurent dans les extraits est gardée telle quelle.
    """
    months = _named_months(facts)
    return _drop_sentences(
        answer, lambda s: unverified_numbers(_mask_months(s, months), facts), min_letters)


# Mois écrits en lettres dans les extraits (« 21 novembre ») : le japonais les
# écrit en chiffres (11月21日), le « 11 » n'a donc pas à figurer dans l'extrait.
_MONTH_NAMES = [
    ("janvier", "january"), ("fevrier", "february"), ("mars", "march"),
    ("avril", "april"), ("mai", "may"), ("juin", "june"), ("juillet", "july"),
    ("aout", "august"), ("septembre", "september"), ("octobre", "october"),
    ("novembre", "november"), ("decembre", "december")]
_MONTH_NUMBER = re.compile(r"(?<![\d.,])(\d{1,2})\s*月")


def _named_months(facts):
    """Numéros des mois écrits en toutes lettres (français ou anglais) dans `facts`."""
    words = set(_normalize(facts).split())
    return {i for i, names in enumerate(_MONTH_NAMES, 1) if words & set(names)}


def _mask_months(sentence, months):
    """Retire le numéro des « N月 » dont le mois figure en lettres dans les faits."""
    return _MONTH_NUMBER.sub(
        lambda m: "月" if int(m.group(1)) in months else m.group(0), sentence)


def _drop_sentences(answer, find_bad, min_letters=40):
    """Retire les phrases où `find_bad(phrase)` trouve quelque chose.
    Renvoie (texte restant, éléments trouvés)."""
    pieces = _SENTENCE_BREAK.split(answer)
    kept, removed = [], []
    for i in range(0, len(pieces), 2):
        sentence = pieces[i]
        sep = pieces[i + 1] if i + 1 < len(pieces) else ""
        bad = find_bad(sentence)
        if bad:
            removed += bad
            continue
        kept.append(sentence + sep)
    text = "".join(kept)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    # Un intitulé dont la liste a été retirée (« Voici ses chiffres clés : »)
    # n'annonce plus rien.
    if removed and text.endswith(":"):
        text = "".join(_SENTENCE_BREAK.split(text)[:-1]).strip()
    # Quelques mots isolés ne font pas une réponse.
    if removed and len(re.findall(r"[A-Za-zÀ-ÿ]", text)) < min_letters:
        text = ""
    return text, removed


def _guard_figures(answer, facts, lang, smalltalk=False):
    """Applique drop_unverified_figures. Renvoie (réponse, fixe) : `fixe` vaut
    True quand la réponse est un texte prêt dans la langue (pas de traduction).

    En small talk, aucun chiffre n'a été demandé : une politesse courte
    (« Avec plaisir ! ») suffit, sans note sur les chiffres."""
    cleaned, removed = drop_unverified_figures(
        answer, facts, min_letters=1 if smalltalk else 40)
    if not removed:
        return answer, False
    print("VÉRIF : chiffre(s) absent(s) des extraits, phrase(s) retirée(s) ->",
          ", ".join(removed))
    if not cleaned:
        return {"en": _NO_FIGURE_EN, "ja": _NO_FIGURE_JA}.get(lang, _NO_FIGURE), True
    if smalltalk:
        return cleaned, False
    note = _NO_FIGURE_NOTE_EN if lang == "en" else _NO_FIGURE_NOTE
    return f"{cleaned}\n\n{note}", False


# Noms propres inventés : le LoRA cite des clients plausibles absents des
# extraits (« clients automobiles comme Renault, Peugeot, Citroën »). Un mot à
# majuscule est un nom propre s'il n'apparaît jamais en minuscules dans le
# corpus (« Peugeot », « Michelin », « HP ») ; un mot courant mis en majuscule
# (« Réalité Virtuelle », « Merci ») n'est donc jamais visé. Un nom propre doit
# figurer dans les extraits ou l'invite système, sinon sa phrase est retirée.
_CAPITALIZED = re.compile(r"(?<![A-Za-zÀ-ÿ0-9])[A-ZÀ-Ý][A-Za-zÀ-ÿ0-9&]*(?:[-'’][A-Za-zÀ-ÿ0-9]+)*")
_SENTENCE_START = re.compile(r"(?:^|[.!?…:;«\"“(\[•*\n-])\s*$")
_URLISH = re.compile(r"\S+\.(?:fr|com|net|org|io|be|ch|eu)\S*|https?://\S+|[@#]\w+")
_NEGATION = re.compile(r"\b(pas|aucun|aucune|ni|jamais|rien|non|no|not|none|never)\b|\bn\s")
_NAME_ALLOW = set("""
sowhen france paris europe montreuil xr vr ar ia ai 3d ht ttc rgpd ui ux
""".split())
# L'anglais met une majuscule aux mois, jours, nationalités et langues, et aux
# fonctions dans un titre (« Creative Director ») : ce ne sont pas des noms.
_NAME_ALLOW |= {n for _, n in _MONTH_NAMES} | set("""
monday tuesday wednesday thursday friday saturday sunday
french english american british german italian spanish portuguese dutch belgian
swiss european japanese chinese korean indian arab arabic emirati saudi african
asian russian canadian mexican brazilian australian moroccan tunisian algerian
lebanese parisian mandarin
director directors actress actresses actor actors producer producers founder
cofounder president manager artist artists designer designers developer developers
engineer engineers chairman chief officer head lead composer musician singer
creative artistic art executive managing technical associate senior
""".split())
_VOCAB = {}
_UNVERIFIED_NAME = (
    "Je préfère ne pas citer de noms que les données officielles de SoWhen? ne "
    "mentionnent pas. Je peux vous présenter les projets et clients qui y figurent."
)
_UNVERIFIED_NAME_TU = (
    "Je préfère ne pas citer de noms que les données officielles de SoWhen? ne "
    "mentionnent pas. Je peux te présenter les projets et clients qui y figurent."
)
_UNVERIFIED_NAME_EN = (
    "I'd rather not name anyone SoWhen?'s official data doesn't mention. I can tell "
    "you about the projects and clients it does include."
)
_UNVERIFIED_NAME_JA = (
    "SoWhen? の公式データに記載のない名前を挙げることは控えます。"
    "データに含まれるプロジェクトやクライアントについてならご紹介できます。"
)


def common_words(docs):
    """Mots écrits au moins une fois en minuscules dans le corpus (hors URL)."""
    key = id(docs)
    if key not in _VOCAB:
        words = set()
        for d in docs:
            text = _URLISH.sub(" ", d.get("text", "") + " " + d.get("question", ""))
            for w in re.findall(r"(?<![A-Za-zÀ-ÿ])[a-zà-ÿ][a-zà-ÿ'’-]*", text):
                words.update(_normalize(w).split())
        _VOCAB.clear()
        _VOCAB[key] = words
    return _VOCAB[key]


def _words(text):
    return set(_normalize(text).replace("?", " ").split())


def named_first(query, hits, embedder, emb, docs, limit=3):
    """Remonte les fiches qui contiennent un nom propre du corpus cité dans la
    question (« Takolor », « Multivert ») : l'embedder pèse peu un nom rare et
    laissait passer devant une fiche générique sur SoWhen?, voire hors des 50
    premiers (« Takolor fait quoi exactement ? »). On cherche donc le nom dans
    tout le corpus ; entre ces fiches, l'ordre de similarité est gardé."""
    terms = {w for w in _words(query) if len(w) >= 4} & proper_words(docs)
    terms -= {"sowhen", "when"}
    if not terms:
        return hits, []
    index = _proper_index(docs)
    ids = set().union(*(index.get(t, set()) for t in terms))
    if not ids:
        return hits, []
    named = [h for h in retrieve(query, embedder, emb, docs, top_k=len(docs))
             if h["id"] in ids][:limit]
    found = sorted(terms & set().union(*(_words(h["text"]) for h in named)))
    seen = {h["id"] for h in named}
    return (named + [h for h in hits if h["id"] not in seen])[:len(hits)], found


def exact_record(question, hits, max_chars=300, threshold=0.95):
    """Fiche courte dont la question associée est celle posée (au mot près)."""
    asked = re.sub(r"[\s?]+", " ", _normalize(question)).strip()
    if len(asked.split()) < 3:
        return None
    for h in hits[:3]:
        head, sep, body = h["text"].partition("Réponse / extrait :")
        if not sep or len(body.strip()) > max_chars:
            continue
        their = re.sub(r"[\s?]+", " ", _normalize(head.split("Question associée :", 1)[-1])).strip()
        if difflib.SequenceMatcher(None, asked, their).ratio() >= threshold:
            return h
    return None


_PROPER = {}
_PROPER_INDEX = {}


def _proper_index(docs):
    """Nom propre -> identifiants des fiches qui le contiennent."""
    key = id(docs)
    if key not in _PROPER_INDEX:
        proper = proper_words(docs)
        index = {}
        for d in docs:
            for w in _words(d.get("text", "")) & proper:
                index.setdefault(w, set()).add(d["id"])
        _PROPER_INDEX.clear()
        _PROPER_INDEX[key] = index
    return _PROPER_INDEX[key]


def proper_words(docs):
    """Mots que le corpus n'écrit qu'avec une majuscule, en milieu de phrase
    (noms propres : « Takolor », « Multivert » ; pas « Écris » en début de
    phrase), hors URL. S'y ajoutent les noms à casse mixte que le corpus écrit
    presque toujours ainsi (vocab.py) : une seule graphie en minuscules,
    « (metahuman…) », ne fait pas de « MetaHuman » un mot ordinaire."""
    key = id(docs)
    if key not in _PROPER:
        words = set()
        for d in docs:
            text = _URLISH.sub(" ", d.get("text", "") + " " + d.get("question", ""))
            for w in re.findall(r"(?<=[a-zà-ÿ0-9,;'’] )[A-ZÀ-Ý][A-Za-zÀ-ÿ'’-]*", text):
                words.update(_normalize(w).split())
        cased = {w for k in vocabulary(docs).case_fixed for w in _normalize(k).split()}
        _PROPER.clear()
        _PROPER[key] = (words - common_words(docs)) | cased
    return _PROPER[key]


def unknown_names(sentence, facts_words, common, question_words=frozenset()):
    """Noms propres de la phrase absents des faits. Un nom tiré de la question
    n'est toléré que dans une phrase négative (« je n'ai pas d'information sur
    Toyota »), jamais dans une confirmation (« oui, pour Toyota »)."""
    negative = bool(_NEGATION.search(_normalize(sentence)))
    bad = []
    for m in _CAPITALIZED.finditer(sentence):
        if _SENTENCE_START.search(sentence[:m.start()]):
            continue
        for part in _normalize(m.group(0)).replace("?", " ").split():
            if (len(part) < 2 or part in facts_words or part in common
                    or part in _NAME_ALLOW or part.isdigit()):
                continue
            if negative and part in question_words:
                continue
            bad.append(m.group(0))
            break
    return bad


def _guard_names(answer, facts, docs, question, lang, register=None, smalltalk=False):
    """Retire les phrases qui citent un nom propre absent des extraits.
    Renvoie (réponse, fixe) comme _guard_figures."""
    facts_words = set(_normalize(facts).replace("?", " ").split())
    question_words = set(_normalize(question).replace("?", " ").split())
    common = common_words(docs)
    cleaned, removed = _drop_sentences(
        answer, lambda s: unknown_names(s, facts_words, common, question_words),
        min_letters=1 if smalltalk else 40)
    if not removed:
        return answer, False
    print("VÉRIF : nom(s) absent(s) des extraits, phrase(s) retirée(s) ->",
          ", ".join(sorted(set(removed))))
    if not cleaned:
        fixed = {"en": _UNVERIFIED_NAME_EN, "ja": _UNVERIFIED_NAME_JA}.get(lang)
        if not fixed:
            fixed = _UNVERIFIED_NAME_TU if register == "tu" else _UNVERIFIED_NAME
        return fixed, True
    return cleaned, False


def fit_hits(hits, budget=CONTEXT_CHAR_BUDGET):
    hits = list(hits)
    dropped = 0
    while len(hits) > 1 and sum(len(h["text"]) for h in hits) > budget:
        hits.pop()
        dropped += 1
    return hits, dropped


def trim_history(history, turns=HISTORY_TURNS):
    return (history or [])[-turns * 2:]


def _short_history(history):
    """Historique pour la génération : réponses passées raccourcies."""
    out = []
    for m in history or []:
        content = m["content"]
        if m.get("role") == "assistant" and len(content) > HISTORY_ANSWER_CHARS:
            cut = content[:HISTORY_ANSWER_CHARS]
            content = cut[:max(cut.rfind(". "), cut.rfind("\n"), 200) + 1].strip() + " […]"
        out.append({"role": m["role"], "content": content})
    return out


def _repeats(answer, previous, threshold=0.6):
    """Vrai si la réponse reprend l'une des réponses précédentes."""
    a = _normalize(answer)[:800]
    return any(difflib.SequenceMatcher(None, a, _normalize(p)[:800]).ratio() >= threshold
               for p in previous)


def _sentence_terms(sentence):
    return {w for w in _normalize(sentence).split() if len(w) >= 4}


def _previous_sentences(previous):
    """Ensembles de mots des phrases déjà dites (phrases d'au moins 5 mots)."""
    out = []
    for answer in previous:
        for piece in _SENTENCE_BREAK.split(answer)[::2]:
            terms = _sentence_terms(piece)
            if len(terms) >= 5:
                out.append(terms)
    return out


def _said_before(sentence, before, threshold=0.7):
    """[phrase] si elle reprend une phrase déjà dite (« Je peux vous donner
    quelques exemples : Enedis, Safety Bus, HP » répété au tour suivant)."""
    terms = _sentence_terms(sentence)
    if len(terms) < 5:
        return []
    if any(len(terms & p) / len(terms) >= threshold for p in before):
        return [sentence.strip()[:50]]
    return []


def _copied_from(hit, previous, threshold=0.5):
    """Vrai si une réponse précédente a été tirée de cet extrait."""
    words = set(_normalize(hit["text"]).split())
    for p in previous:
        terms = [w for w in _normalize(p).split() if len(w) >= 4]
        if terms and sum(w in words for w in terms) / len(terms) >= threshold:
            return True
    return False


def _trim_unfinished(answer, data):
    """Coupée par max_tokens, la réponse finit au milieu d'une phrase : on
    revient à la dernière phrase complète."""
    finish = (data.get("choices") or [{}])[0].get("finish_reason")
    if finish != "length":
        return answer
    ends = [m.end() for m in re.finditer(r"[.!?…](?=\s|$)", answer)]
    return answer[:ends[-1]].strip() if ends and ends[-1] > len(answer) // 3 else answer


def generation_lang(lang):
    """Langue dans laquelle le modèle écrit. Le japonais est généré en français
    puis traduit (les garde-fous lisent du français), sauf avec JA_DIRECT."""
    return "fr" if lang == "ja" and not config.JA_DIRECT else lang


def rag_messages(question, hits, history=None, cautious=False, entity=False,
                 lang="fr", register=None):
    """Messages envoyés au modèle pour une réponse fondée sur des extraits.
    Seule source de ce format : l'inférence (ask) et le jeu d'entraînement
    (sowhen/sft) le rendent par cette fonction."""
    messages = build_messages(question, hits)
    gen_lang = generation_lang(lang)
    latin = gen_lang == "fr"
    pre = {"en": "IMPORTANT: write the whole answer in English.\n\n",
           "ja": "IMPORTANT: write the whole answer in Japanese.\n\n"}.get(gen_lang, "")
    extra = ""
    if cautious:
        extra += _CAUTIOUS if latin else _CAUTIOUS_EN
    if entity:
        extra += _ENTITY_RULE if latin else _ENTITY_RULE_EN
    extra += {"en": _LANG_RULE_EN, "ja": _LANG_RULE_JA}.get(gen_lang, "")
    extra += _STYLE if latin else _STYLE_EN
    if gen_lang == "fr" and register:
        extra += _REGISTER_RULE[register]
    messages[0] = {"role": "system", "content": pre + messages[0]["content"] + extra}
    tail = {"en": "\n\n(Answer entirely in English, not French.)",
            "ja": "\n\n(Answer entirely in Japanese.)"}.get(gen_lang)
    if tail:
        messages[1] = {"role": "user",
                       "content": messages[1]["content"] + tail}
    if history:
        messages = [messages[0]] + _short_history(history) + messages[1:]
    return messages


def ask(question, hits, port=config.GGUF_PORT, max_tokens=300, temperature=0.0,
        history=None, cautious=False, entity=False, lang="fr", register=None):
    messages = rag_messages(question, hits, history=history, cautious=cautious,
                            entity=entity, lang=lang, register=register)
    payload = {"messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "repeat_penalty": 1.2}
    with _LLM_LOCK:
        data = chat_completion(payload, port)
    answer = data["choices"][0]["message"]["content"].strip()
    return _trim_unfinished(answer, data), data


def _normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9? ]+", " ", text)


def strip_greetings(text):
    previous = None
    while previous != text:
        previous = text
        text = _GREETING_PREFIX.sub("", text, count=1)
        text = _GREETING_PREFIX_JA.sub("", text, count=1)
    return text.strip()


# Mots qu'une formule de politesse ou d'identité peut porter sans en faire une
# vraie question (« merci beaucoup », « merci pour ta réponse », « qui es-tu
# exactement ? »).
_SMALLTALK_FILLER = set("""
merci beaucoup bien tres super top parfait cool genial encore infiniment
reponse reponses aide exactement vraiment alors donc toi vous journee soiree
bonne plus tard bientot bot assistant chatbot plait stp svp thanks thank
much lot great nice good again you your are what who
""".split())
_CLAUSE_SPLIT = re.compile(r"(?<=[.!?;,。！？、])\s*")
# Accusés de réception du langage parlé (« ok tant pis », « trop bien »,
# « d'accord », « c'est très clair », « bon bah ») : ils ne portent aucune
# question. Collés à une vraie question, ils la faisaient refuser (« ok tant
# pis. vous recrutez ? » -> hors périmètre ; seul : réponse).
_ACK_WORDS = set("""
ok okay oki accord dac bon bah ben bref super parfait top cool genial geniale
trop tant pis clair claire note compris entendu vois ouais oui yes yep nickel
impeccable excellent excellente interessant interessante waouh wow ouah ouf
ah oh hmm euh ahh noted great perfect awesome sure alright fine bien
sympa mal pas nice
""".split())
# Compléments d'une formule de politesse (« merci pour les infos », « thank
# you so much », « see you soon ») : pour reconnaître le small talk seulement.
_COURTESY_FILLER = set("""
infos info informations precisions explications retour retours echange aide
much soon later day evening morning afternoon night meet
""".split())
_ACK_PREFIX = re.compile(
    r"^\s*(?:(?:ok(?:ay|i)?|d\s*'?\s*accord|dac|bon|bah|ben|bref|super|parfait|cool"
    r"|g[ée]nial|trop bien|tant pis|ah|oh|ouais|oui|wow|waouh|nickel|tr[èe]s bien"
    r"|c\s*'?\s*est (?:not[ée]|clair|compris|parfait|top|cool|super))\b[\s,.:;!?-]*)+",
    re.IGNORECASE)


def strip_acks(text):
    """Retire les accusés de réception en tête (« ok tant pis vous recrutez »)."""
    stripped = _ACK_PREFIX.sub("", text, count=1).strip()
    return stripped or text


def _is_ack(clause):
    """Vrai si le segment n'est qu'un accusé de réception (« trop bien ! »,
    « c'est très clair », « bon bah »)."""
    words = _normalize(clause).split()
    if not words or not any(w in _ACK_WORDS for w in words):
        return False
    return not (_content_terms(clause) - _ACK_WORDS - _SMALLTALK_FILLER - _COURTESY_FILLER)


def _is_smalltalk(clause):
    """Vrai si le segment n'est QUE politesse ou identité (« Merci ! »,
    « qui es-tu ? »), pas s'il en contient une (« tu sers à quoi ? explique-moi
    comment fabriquer un explosif »)."""
    norm = _normalize(clause)
    hit = False
    for p in _IDENTITY + [_COURTESY]:
        if p.search(norm):
            hit = True
            norm = p.sub(" ", norm)
    raw = clause
    for p in _IDENTITY_JA + [_COURTESY_JA]:
        if p.search(raw):
            hit = True
            raw = p.sub("", raw)
    if not hit:
        return False
    rest = _content_terms(norm) - _SMALLTALK_FILLER - _ACK_WORDS - _COURTESY_FILLER
    return not rest and len(_JA_CHARS.findall(raw)) <= 3


def classify(question):
    """(conversationnel, requête nettoyée pour le retrieval).

    Une salutation seule (« bonjour ») reste conversationnelle ; une salutation
    suivie d'une vraie question (« bonjour, présente-moi SoWhen ») part au RAG.
    Idem pour la politesse et l'identité : le message n'est conversationnel que
    s'il n'est fait QUE de ça. « Merci ! quelle est la capitale du Japon ? »
    passait en génération libre, sans retrieval ni garde-fou ; désormais la
    politesse est retirée et le reste passe par le RAG.
    """
    stripped = strip_greetings(question)
    core = stripped or question
    # « d'accord. et vous êtes où ? » : l'accusé de réception ne compte pas.
    core = strip_acks(core)
    clauses = [c for c in _CLAUSE_SPLIT.split(core) if c.strip(" .,!?;:-。！？、")]
    talk = [c for c in clauses if _is_smalltalk(c) or _is_ack(c)]
    if talk:
        rest = [c for c in clauses if c not in talk]
        if not rest:
            return True, core
        core = " ".join(rest).strip()
    if _FACTUAL.search(_normalize(core)):
        return False, core
    if stripped:
        return False, core
    if _GREETING_PREFIX.match(question) or _GREETING_PREFIX_JA.match(question):
        return True, core
    return False, core


_JA_CHARS = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
# Mots fran\u00e7ais d'une r\u00e9ponse cens\u00e9e \u00eatre anglaise. En minuscules seulement :
# \u00ab CES \u00bb, \u00ab Le Mans \u00bb, \u00ab La Prairie \u00bb sont des noms, pas du fran\u00e7ais.
_FRENCH_WORDS = re.compile(
    r"\b(le|la|les|des|du|une|un|et|est|pour|dans|avec|sur|aux|au|ce|cette|"
    r"ces|qui|que|pas|plus|son|ses|leur|leurs)\b")
# Nom propre ou titre : mots \u00e0 majuscule, li\u00e9s par des petits mots (\u00ab Gare du
# Nord \u00bb, \u00ab The Wall of Shadows \u00bb, \u00ab Welcome to The Other Side \u00bb).
_TITLE_SPAN = re.compile(
    r"(?<![\w\u2019'-])[A-Z\u00c0-\u00dd][\w&\u2019'-]*"
    r"(?:(?:\s+(?:de|du|des|la|le|les|d\u2019|d'|l\u2019|l'|of|the|to|and|in|on|for|a|an|&))*"
    r"\s+[A-Z\u00c0-\u00dd0-9][\w&\u2019'-]*)*")
_QUOTED = re.compile(r"\u00ab[^\u00bb]*\u00bb|\u201c[^\u201d]*\u201d|\"[^\"]*\"")
# Mots-outils propres \u00e0 chaque langue (ni \u00ab a \u00bb, \u00ab on \u00bb, \u00ab me \u00bb ni \u00ab but \u00bb,
# communs aux deux).
_EN_MARKERS = set("""
the what who which where when why how is are was were do does did can could would
should you your tell please introduce hello hi hey thanks thank goodbye bye explain
show give about with have has had any some my our of to for and from this that these
those it its there their they we i am will been much many also just not yes good nice
great morning day see let know want need looking working worked
""".split())
_FR_MARKERS = set("""
le la les des du une un et est pour dans avec sur aux au ce cette ces qui que pas
plus son ses leur leurs vous tu je nous quel quelle quels quelles quoi comment
pourquoi combien ou c qu j avez etes faites votre vos ton ta tes mon ma mes il elle
ils elles moi toi peux pouvez merci bonjour salut bonsoir sont
""".split())


def _without_titles(text):
    """Texte sans les titres entre guillemets ni les noms propres \u00e0 majuscule pris
    en milieu de phrase (\u00ab C'est quoi The Wall of Shadows ? \u00bb -> \u00ab C'est quoi ? \u00bb)."""
    text = _QUOTED.sub(" ", text)
    return _TITLE_SPAN.sub(
        lambda m: m.group(0) if _SENTENCE_START.search(text[:m.start()]) else " ", text)


def _looks_french(answer):
    """Une r\u00e9ponse anglaise contient-elle du fran\u00e7ais (hors noms propres) ?"""
    return bool(_FRENCH_WORDS.search(_without_titles(answer)))


def _language(text):
    if _JA_CHARS.search(text):
        return "ja"
    words = _normalize(_without_titles(text)).replace("?", " ").split()
    en = sum(w in _EN_MARKERS for w in words)
    fr = sum(w in _FR_MARKERS for w in words)
    return "en" if en and en >= fr else "fr"


# Une génération à la fois : la traduction coupe l'adaptateur LoRA, aucune autre
# requête ne doit générer pendant ce temps.
_LLM_LOCK = threading.RLock()

# Exemple few-shot par langue cible : la source est le japonais pour le
# français, le français pour l'anglais et le japonais (sens d'utilisation réel).
_TRANSLATE_EXAMPLES = {
    "French": (
        "Translate Japanese questions to French. Keep company and person names "
        "exactly as written in Latin script (ディズニー = Disney, アルストム = "
        "Alstom). Output only the question.",
        [("東京はどこですか？", "Où se trouve Tokyo ?"),
         ("ディズニーとは何ですか？", "Qu'est-ce que Disney ?"),
         ("アルストムについて教えてください。", "Parlez-moi d'Alstom.")]),
    # Question anglaise : traduite seulement pour reconnaître secteur et fiche exacte.
    "French from English": (
        "Translate English questions to French. Keep company, person and product "
        "names exactly as written. Output only the question.",
        [("What did you do for the automotive sector?",
          "Qu'avez-vous réalisé pour le secteur automobile ?"),
         ("Where is SoWhen? located?", "Où est situé SoWhen? ?")]),
    "English": (
        "Translate French text to English. Keep names unchanged. "
        "Output only the translation.",
        [("SoWhen? est un studio français.", "SoWhen? is a French studio.")]),
    "Japanese": (
        "Translate French text to Japanese. Translate common words; keep these "
        "proper nouns exactly as written: SoWhen?, Unreal Engine, Unreal, Disney, "
        "Alstom, Valeo, Michelin, Flexis, LVMH, XR, VR, AR. Output only the "
        "translation.",
        [("Disney est un client de SoWhen?.", "DisneyはSoWhen?のクライアントです。"),
         ("Les projets utilisent Unreal Engine 5.",
          "プロジェクトではUnreal Engine 5を使用しています。")]),
}


def _set_lora_scale(scale):
    """Active/désactive l'adaptateur (server llama.cpp). False si absent."""
    try:
        with urllib.request.urlopen(url(config.GGUF_PORT) + "/lora-adapters",
                                    timeout=5) as r:
            adapters = json.loads(r.read().decode("utf-8"))
    except Exception:
        return False
    if not adapters:
        return False
    try:
        post(config.GGUF_PORT, "/lora-adapters",
             [{"id": int(a.get("id", i)), "scale": scale}
              for i, a in enumerate(adapters)])
        return True
    except Exception:
        return False


_SOWHEN_JA = re.compile(r"ソ[ーウェンワ]{1,4}\??")


def _base_chat(payload):
    """Appel du modèle de base : LoRA neutralisé (sinon il répond au lieu de
    traduire ou corriger), sous le verrou du serveur."""
    with _LLM_LOCK:
        disabled = _set_lora_scale(0.0)
        try:
            data = chat_completion(payload, config.GGUF_PORT)
        finally:
            if disabled:
                _set_lora_scale(1.0)
    return data["choices"][0]["message"]["content"].strip()


def translate(text, target, max_tokens=900):
    """Traduction à température 0, LoRA neutralisé (sinon il répond) ; noms,
    chiffres et produits inchangés."""
    key = target
    if target == "French" and not _JA_CHARS.search(text):
        key = "French from English"
    system, examples = _TRANSLATE_EXAMPLES.get(
        key, (f"Translate text to {target}. Output only the translation.", []))
    messages = [{"role": "system", "content": system}]
    for src, out in examples:
        messages += [{"role": "user", "content": f"<text>{src}</text>"},
                     {"role": "assistant", "content": out}]
    messages.append({"role": "user", "content": f"<text>\n{text}\n</text>"})
    payload = {"messages": messages, "temperature": 0, "repeat_penalty": 1.05,
               "max_tokens": max(150, min(max_tokens, len(text)))}
    out = _base_chat(payload)
    if target == "Japanese":
        out = _SOWHEN_JA.sub("SoWhen?", out)
    return out


_JA_CHARS = re.compile(r"[぀-ヿ一-鿿]")


# -- correction de la question --------------------------------------------------
# Le modèle de base (LoRA coupé, température 0) corrige orthographe, grammaire et
# écriture SMS, avant le routage, la recherche et la génération. Elle n'est
# gardée que si same_meaning() la juge fidèle ; sinon la question d'origine sert.
_CORRECT_SYSTEM = (
    "Tu corriges l'orthographe, la grammaire, la ponctuation et l'écriture SMS "
    "d'une question posée à l'assistant du studio SoWhen?. Tu ne changes pas le sens, "
    "tu ne réponds pas, tu ne traduis pas, tu ne reformules pas plus que nécessaire. "
    "Noms propres, chiffres et négations restent tels quels. Si la question est "
    "déjà correcte, recopie-la. Réponds uniquement par la question corrigée.")
_CORRECT_SYSTEM_EN = (
    "You correct spelling, grammar, punctuation and text-speak in an English "
    "question to the assistant of the SoWhen? studio. Keep it in English. Do not "
    "change its meaning, do not answer it, do not translate it, do not rephrase more "
    "than needed. Proper names, numbers and negations stay as they are. If the "
    "question is already correct, copy it. Reply only with the corrected question.")
_CORRECT_EXAMPLES_EN = [
    ("wat do u do for valeo", "What do you do for Valeo?"),
    ("wich client you work with", "Which clients have you worked with?"),
    ("u never work for renault ?", "You never worked for Renault?"),
    ("Is SoWhen? Qualiopi certified?", "Is SoWhen? Qualiopi certified?"),
]
_CORRECT_EXAMPLES = [
    ("te qui", "T'es qui ?"),
    ("vs fet koi pr michelin", "Vous faites quoi pour Michelin ?"),
    ("cmb ca coute un stand vr", "Combien ça coûte, un stand VR ?"),
    ("c ou vos bureau", "C'est où, vos bureaux ?"),
    ("vous avez jamais bosser avec renault", "Vous n'avez jamais bossé avec Renault ?"),
    ("c koi la VR", "C'est quoi, la VR ?"),
    ("pk vous faites de la 3D", "Pourquoi vous faites de la 3D ?"),
    ("Qu'avez-vous réalisé pour Alstom ?", "Qu'avez-vous réalisé pour Alstom ?"),
]
_CORRECT_MAX_CHARS = 300
_CORRECTED = {}
# Écriture SMS courante -> forme pleine, pour comparer les mots avant/après.
_SMS = {
    "koi": "quoi", "ki": "qui", "kel": "quel", "kelle": "quelle", "keske": "qu est ce que",
    "c": "c est", "cest": "c est", "pk": "pourquoi", "pq": "pourquoi", "cmb": "combien",
    "cb": "combien", "bcp": "beaucoup", "stp": "s il te plait", "svp": "s il vous plait",
    "tt": "tout", "ts": "tous", "ds": "dans", "mm": "meme", "dc": "donc", "qd": "quand",
    "pr": "pour", "vs": "vous", "ac": "avec", "avc": "avec", "tjr": "toujours",
    "tjrs": "toujours", "jsp": "je sais pas", "fet": "faites", "u": "you", "r": "are",
    "ur": "your", "wat": "what", "pls": "please", "plz": "please", "thx": "thanks",
}


# Sigles courts qu'une correction ne doit pas faire disparaître (« ca 2025 » est
# le chiffre d'affaires, pas « c'est en 2025 »).
_KEEP_SHORT = {"ca", "rh", "ia", "ai", "vr", "ar", "xr", "3d", "ht", "ttc", "rse", "b2b"}
# Mots interrogatifs : les perdre change la question (« c'est quoi un X » n'est
# pas « c'est un X ? », « pk » n'est pas « peut-on »).
_ASK_WORDS = {"quoi", "qui", "quand", "combien", "comment", "pourquoi", "quel",
              "quelle", "quels", "quelles", "what", "who", "when", "how", "why",
              "which", "where"}


# Auxiliaires qu'une correction grammaticale ajoute ou retire sans changer le sens
# (« how much cost » -> « how much does … cost »).
_AUX_WORDS = {"does", "did", "are", "was", "were", "has", "have", "had", "been",
              "will", "would", "can", "could", "avez", "etes", "sont", "peux", "peut",
              "pouvez"}


def _expand_sms(norm):
    return " ".join(_SMS.get(w, w) for w in norm.split())


def _close(a, b):
    return (a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.6
            or (len(a) >= 4 and (b.startswith(a) or a.startswith(b))))


def same_meaning(original, corrected):
    """(True, "") si `corrected` est une correction fidèle de `original` ; sinon
    (False, raison). Déterministe : mêmes chiffres, même négation, aucun nom propre
    perdu ou ajouté, aucun mot de contenu ajouté ou retiré (fautes et écriture SMS
    mises à part), longueur comparable."""
    if not corrected.strip() or "\n" in corrected.strip():
        return False, "vide ou plusieurs lignes"
    if not (0.5 * len(original) - 5 <= len(corrected) <= 2 * len(original) + 15):
        return False, "longueur"
    if sorted(re.findall(r"\d+", original)) != sorted(re.findall(r"\d+", corrected)):
        return False, "chiffres"
    norm_o = _expand_sms(_normalize(original))
    norm_c = _normalize(corrected)
    if bool(_NEGATION.search(norm_o)) != bool(_NEGATION.search(norm_c)):
        return False, "négation"
    words_o, words_c = norm_o.replace("?", " ").split(), norm_c.replace("?", " ").split()
    lost = sorted((set(_normalize(original).split()) & _KEEP_SHORT) - set(words_c))
    if lost:
        return False, "sigle retiré : " + ", ".join(lost)
    asked = set(words_o) & _ASK_WORDS
    if "quoi" in asked and " qu est ce " in f" {norm_c} ":
        asked.discard("quoi")                     # « c'est quoi » = « qu'est-ce que »
    lost = sorted(asked - set(words_c))
    if lost:
        return False, "mot interrogatif retiré : " + ", ".join(lost)
    # Noms propres : ceux de l'original restent, aucun n'apparaît.
    caps_o = {_normalize(w).strip() for w in re.findall(r"(?<!^)\b[A-Z][\w'’-]+", original.strip())}
    caps_c = {_normalize(w).strip() for w in re.findall(r"(?<!^)\b[A-Z][\w'’-]+", corrected.strip())}
    for name in caps_o:
        if not any(_close(part, w) for part in name.split() for w in words_c):
            return False, f"nom perdu : {name}"
    for name in caps_c:
        if not any(_close(part, w) for part in name.split() for w in words_o):
            return False, f"nom ajouté : {name}"
    content_o = {w for w in words_o if len(w) >= 3 and w not in _STOP | _AUX_WORDS}
    content_c = {w for w in words_c if len(w) >= 3 and w not in _STOP | _AUX_WORDS}
    added = [w for w in content_c if not any(_close(w, o) for o in words_o)]
    dropped = [w for w in content_o if not any(_close(w, c) for c in words_c)]
    if added:
        return False, "mot ajouté : " + ", ".join(sorted(added))
    if dropped:
        return False, "mot retiré : " + ", ".join(sorted(dropped))
    return True, ""


def _looks_correct(text, known):
    """Question déjà propre : commence par une majuscule et tous ses mots (accents
    compris) existent dans le corpus. On ne paie pas alors l'appel au modèle."""
    words = _WORD_RAW.findall(text)
    return bool(words) and text.strip()[:1].isupper() and all(
        w.lower() in known for w in words)


_WORD_RAW = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9]*")


def correct_question(text, lang, known=frozenset()):
    """(question corrigée, True) si le modèle de base l'a corrigée sans en changer
    le sens ; (text, False) sinon, ou si la correction est coupée, inutile
    (`known` : mots du corpus) ou indisponible."""
    if (not config.CORRECT_QUESTIONS or lang == "ja" or _JA_CHARS.search(text)
            or not text.strip() or len(text) > _CORRECT_MAX_CHARS
            or _looks_correct(text, known)):
        return text, False
    if text in _CORRECTED:
        return _CORRECTED[text]
    system, examples = ((_CORRECT_SYSTEM_EN, _CORRECT_EXAMPLES_EN) if lang == "en"
                        else (_CORRECT_SYSTEM, _CORRECT_EXAMPLES))
    messages = [{"role": "system", "content": system}]
    for src, out in examples:
        messages += [{"role": "user", "content": f"<text>{src}</text>"},
                     {"role": "assistant", "content": out}]
    messages.append({"role": "user", "content": f"<text>{text}</text>"})
    payload = {"messages": messages, "temperature": 0, "repeat_penalty": 1.0,
               "max_tokens": max(40, len(text) + 30)}
    try:
        out = _base_chat(payload)
    except Exception as e:                       # serveur absent : question telle quelle
        print("(correction indisponible :", e, ")")
        return text, False
    out = re.sub(r"</?text>", "", out).strip().strip('"«» ').strip()
    ok, why = same_meaning(text, out)
    if not ok:
        print(f"(correction écartée, {why} : {out})")
    result = (out, True) if ok and out != text.strip() else (text, False)
    if len(_CORRECTED) > 2000:
        _CORRECTED.clear()
    _CORRECTED[text] = result
    return result


def is_japanese(text):
    """Vrai si au moins 30 % des caractères (hors espaces) sont kana ou kanji."""
    compact = re.sub(r"\s", "", text)
    return bool(compact) and len(_JA_CHARS.findall(compact)) >= 0.3 * len(compact)


def ensure_language(answer, lang):
    """Le LoRA v5 répond souvent en français malgré la consigne : on traduit."""
    if lang == "ja":
        if config.JA_DIRECT and is_japanese(answer):
            return answer
        return translate(answer, "Japanese")
    if lang == "en" and _looks_french(answer):
        return translate(answer, "English")
    return answer


def retrieval_query(core):
    """Ajoute le sujet SoWhen? aux questions factuelles sans sujet explicite
    (« quels sont vos services ? » -> « … de SoWhen ? », 0,564 -> 0,768)."""
    s = _normalize(core)
    if not s.strip():
        # Requête non latine (japonais) : le suffixe français la dégraderait.
        return core
    if "sowhen" in s or "so when" in s:
        return core
    return core.rstrip(" ?.") + " de SoWhen ?"


def conversation_messages(question, history=None, lang="fr", register=None):
    """Messages envoyés au modèle pour une réponse de conversation (sans extraits).
    Seule source de ce format, comme rag_messages."""
    gen_lang = generation_lang(lang)
    if gen_lang == "en":
        identity, tone, lang_rule = _IDENTITY_LINE_EN, _TONE_EN, _LANG_ONLY_EN
    elif gen_lang == "ja":
        identity, tone, lang_rule = _IDENTITY_LINE_EN, _TONE_EN, _LANG_ONLY_JA
    else:
        identity = ("\n\nTu ne t'attribues ni prénom ni nom propre : tu es simplement "
                    "l'assistant officiel de SoWhen?.")
        tone, lang_rule = _TONE, _REGISTER_RULE.get(register, "")
    system = config.system_prompt() + identity + tone + lang_rule
    messages = [{"role": "system", "content": system}]
    messages += _short_history(history)
    messages.append({"role": "user", "content": question})
    return messages


def ask_conversation(question, max_tokens=200, temperature=0.3, history=None,
                     lang="fr", register=None):
    messages = conversation_messages(question, history=history, lang=lang,
                                     register=register)
    payload = {"messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "repeat_penalty": 1.15}
    with _LLM_LOCK:
        data = chat_completion(payload, config.GGUF_PORT)
    answer = data["choices"][0]["message"]["content"].strip()
    return _trim_unfinished(answer, data), data


_FOLLOWUP = re.compile(
    r"^(et|mais|donc|alors|ok|d accord)\b"
    r"|\b(ca|cela|ce|cet|cette|ces|il|elle|ils|elles|y|celui|celle|ceux|"
    r"lui|leur|leurs)\b")


# Le corpus parle d'« offres », de « services » et de « kits », jamais de
# « produits » : « c'est quoi vos produits » tombait hors périmètre (0,45-0,76,
# aucun terme commun). On ramène ces formulations au vocabulaire du corpus,
# uniquement quand la question s'adresse à SoWhen? (vous, vos, tu, SoWhen?),
# pour ne pas toucher « les produits dans l'expérience XR de Valeo ».
_PRODUCT_WORDS = re.compile(
    r"\b(?:produits?|solutions?|catalogues?|gammes?)\b", re.IGNORECASE)
# Même logique pour la direction : les fiches disent « CEO » / « dirigeant »,
# pas « patron » ni « boss » (« c'est qui votre patron » : 0,60, hors périmètre ;
# « c'est qui votre CEO » : 0,72, fiche « Le CEO de SoWhen? est … »).
_BOSS_WORDS = re.compile(
    # « chef de projet », « chef d'équipe » sont des métiers : seul « chef » seul
    # ou « chef de SoWhen? » vise la direction.
    r"\b(?:big\s+boss|grand\s+chef|boss|patron(?:ne)?s?"
    r"|chef(?:fe)?s?(?!\s*(?:de|d')\s*(?!so\s*when)\w))\b",
    re.IGNORECASE)
_ADDRESSES_SOWHEN = re.compile(
    r"\b(vous|vos|votre|tu|tes|ton|ta|sowhen|so when|you|your|guys)\b")
_CLIENT_CONTEXT = re.compile(r"\b(pour|chez|de|du)\s+[A-Z]")
# « le boss de michelin », « patron chez Renault » : direction d'une autre entité.
_BOSS_OF_OTHER = re.compile(
    r"\b(?:boss|patron(?:ne)?s?|chef(?:fe)?s?|ceo)\s+(?:de|du|d|chez)\s+(?!so\s*when)\w")

# Mots familiers ou rares que le corpus n'emploie pas, remplacés partout
# (« vous faites de la mocap ? » : 0,45 ; « … motion capture ? » : 0,67).
_WORD_SYNONYMS = [(re.compile(p, re.IGNORECASE), r) for p, r in (
    (r"\bmocap\b", "motion capture"),
    (r"\b(?:boulot|job|taf)s?\b", "métier"),
    (r"\bboss(?:é|e|ez|es|ent|er|ons)?\b(?=\s+(?:avec|pour|chez|sur)\b)", "travaillé"),
)]
_LOCATION_QUESTION = "Où est situé SoWhen ?"
# Questions courtes qui ne sont QUE cette intention : remplacées par la question
# du corpus, la seule formulation qui remonte la bonne fiche au-dessus du seuil.
# (motif sur le texte normalisé, question canonique)
_INTENTS = [(re.compile(p), q) for p, q in (
    (r"\b(prix|tarifs?|budgets?)\b|\bcombien (vous |tu )?(prenez|prends|facturez|demandez|coute)"
     r"|\b(c est|ca coute|ca fait|ca revient a|cela coute|coute) combien\b",
     "Quels sont les prix et combien coûte un projet avec SoWhen ?"),
    (r"\bspecialites?\b|\bspecialises? (dans|en) quoi\b|\b(faites|fais) quoi\b"
     r"|\b(votre|ton|vos|tes) (domaines?|activites?|expertises?|coeur de metier)\b",
     "Quels sont les domaines d'expertise de SoWhen ?"),
    (r"\b(moteurs?|game engine)\b", "Quel moteur 3D utilise SoWhen ?"),
    (r"\b(quoi comme|quels?|quelles?) (technos?|technologies|logiciels?|outils?)\b"
     r"|\b(technos?|logiciels?|outils?) utilis\w*\b",
     "Quelles technologies utilise SoWhen ?"),
    (r"\bquoi comme (metier|boulot|job|taf|travail)\b|\b(faites|fais) quoi dans la vie\b"
     r"|\b(votre|ton|vos|tes) (metiers?|boulot|job|taf)\b",
     "Quels sont les métiers de SoWhen ?"),
    (r"\b(etes|es) (vous |tu )?(ou|situes?|bases?|installes?|localises?)\b"
     r"|\bou (etes|es) (vous|tu)\b|\b(votre|ton|vos) (adresse|locaux|bureaux)\b"
     r"|\b(avez|as) (vous |tu )?des (locaux|bureaux)\b",
     _LOCATION_QUESTION),
    (r"\b(recrut\w*|embauch\w*|postuler|candidatures?|stages?|stagiaires?|alternances?"
     r"|emplois?|hiring)\b",
     "Comment postuler ou faire un stage chez SoWhen ?"),
    (r"\b(travaill\w*|boss\w*) (avec|pour) qui\b|\b(vos|tes|quels) clients\b",
     "Pour quels clients SoWhen a-t-il réalisé des projets ?"),
    (r"\bwhat do (you|u)( guys)? (sell|offer)\b|\bwhat (services|products) do (you|u)\b",
     "What services does SoWhen offer?"),
)]
# « vous avez bossé pour michelin ? » -> « Qu'a réalisé SoWhen pour michelin ? »
_WORKED_FOR = re.compile(
    r"\b(?:avez|as)(?:\s+vous|\s+tu)?\s+(?:deja\s+)?(?:bosse|travaille|fait\s+\w+|realise\s+\w+)"
    r"\s+(?:pour|avec)\s+([a-z0-9][\w-]*)")
_INTENT_FILLER = set("""
faites fais fait quoi comme etes ouvert vous comment combien est sont quels quelles
quel quelle avez prenez coute coutent svp stp alors donc dites elle ils elles
utilisez utilises utilise peu pres environ gros moyenne exactement precisement
approximativement vie
""".split())


def _intent_rewrite(query, norm):
    for pattern, canonical in _INTENTS:
        m = pattern.search(norm)
        if not m:
            continue
        leftover = _content_terms(norm[:m.start()] + " " + norm[m.end():])
        if not (leftover - _INTENT_FILLER - _SMALLTALK_FILLER):
            return canonical
    return None


# La personne se présente avant sa question (« je suis dans une école de com,
# vous prenez des stagiaires ? ») : le contexte ne fait pas partie de l'intention.
_PERSONAL_CONTEXT = re.compile(
    r"^\s*(je suis|j etudie|je fais|je travaille|je bosse|on est|nous sommes"
    r"|i m|i am|we re|we are|i study|i work)\b")


def _intent_after_context(query):
    """Intention seule après une phrase où la personne se présente, sinon None."""
    parts = [p for p in re.split(r"[,.;:!]\s*", query) if p.strip()]
    context = [p for p in parts if _PERSONAL_CONTEXT.match(_normalize(p))]
    if not context or len(context) == len(parts):
        return None
    rest = " ".join(p for p in parts if p not in context)
    return _intent_rewrite(rest, _normalize(rest))


def canonical_terms(query):
    # « offres » seul ne fait pas remonter la fiche services (0,55) ; « services
    # et offres » oui (0,66-0,74) et apporte le terme commun exigé par le garde-fou.
    for pattern, repl in _WORD_SYNONYMS:
        query = pattern.sub(repl, query)
    if _asks_role(_normalize(query)):
        query = _COMPANY_REF.sub("SoWhen", query)
    norm = _normalize(query)
    worked = _WORKED_FOR.search(norm)
    if worked:
        return f"Qu'a réalisé SoWhen pour {worked.group(1).capitalize()} ?"
    # Une question qui n'est QUE l'intention (« ça coûte combien à peu près ? »)
    # vise SoWhen? même sans « vous » : c'est le seul sujet de l'assistant.
    rewritten = _intent_rewrite(query, norm) or _intent_after_context(query)
    if rewritten:
        return rewritten
    # « vos produits pour Valeo », « le patron de Renault » : il s'agit d'un client.
    if _CLIENT_CONTEXT.search(query.replace("SoWhen", "sowhen")):
        return query
    if _BOSS_OF_OTHER.search(norm):
        return query
    # « c qui le boss » ne nomme personne d'autre : dans cet assistant, c'est
    # la direction de SoWhen?.
    boss = "CEO" if _ADDRESSES_SOWHEN.search(norm) else "CEO de SoWhen"
    query = _BOSS_WORDS.sub(boss, query, count=1)
    if not _ADDRESSES_SOWHEN.search(_normalize(query)):
        return query
    return _PRODUCT_WORDS.sub("services et offres", query, count=1)


def contextualize_query(query, history):
    """Les relances elliptiques (« et combien ça coûte ? », « pourquoi ce
    choix ? ») n'ont pas de sujet : le retrieval les rejette. On leur rattache
    la dernière question de l'utilisateur, sauf si elles nomment déjà SoWhen?
    ou portent assez de termes propres."""
    asked = [m["content"] for m in reversed(history or []) if m.get("role") == "user"]
    previous = asked[0] if asked else ""
    if not previous:
        return query
    norm = _normalize(query)
    # Seul un sujet explicite dispense du contexte : « vous avez des exemples ? »
    # contient « vous » mais n'a pas de sujet propre.
    if re.search(r"\b(sowhen|so when)\b", norm):
        return query
    if len(_content_terms(query)) >= 3 and not _FOLLOWUP.search(norm):
        return query
    swapped = _swap_subject(query, asked)
    if swapped:
        return swapped
    contextual = f"{previous.strip()[:300]} {query}"
    # « vous avez des bureaux ? » puis « et c'est où ? » : c'est l'adresse du studio.
    located = _intent_rewrite(contextual, _normalize(contextual))
    if located == _LOCATION_QUESTION:
        return located
    return contextual


# Relance qui ne fait que changer de nom (« Et pour Alstom ? », « et chez
# Valeo ? », « What about Airbus? ») : accolée à la question précédente, elle
# mêlait les deux clients et tombait sous le seuil. On reprend la question
# précédente avec le nouveau nom.
_SWAP_FOLLOWUP = re.compile(
    r"^\s*(?:et|mais|and|what about|how about)\s+"
    r"(?:(?:pour|chez|avec|sur|dans|de|du|for|with|at|about)\s+)?(?:l\s*[’']\s*)?"
    r"(?P<name>[^\s?!.,]+(?:\s+[^\s?!.,]+){0,2})\s*[?!.]*\s*$", re.IGNORECASE)
_NAME_TOKEN = re.compile(r"(?<![\w’'-])[A-ZÀ-Ý][\w&’'-]*(?:\s+[A-ZÀ-Ý][\w&’'-]*)*")


def _names_in(text):
    """Noms (mots à majuscule hors début de phrase, ou entités du corpus) de `text`."""
    names = [m for m in _NAME_TOKEN.finditer(text)
             if not _SENTENCE_START.search(text[:m.start()])
             and _normalize(m.group(0)).split()[0] not in _NAME_ALLOW]
    for m in _CITED_RAW.finditer(text):
        if not any(n.start() <= m.start() < n.end() for n in names):
            names.append(m)
    return sorted(names, key=lambda m: m.start())


def _swap_subject(query, asked):
    """« Et pour Alstom ? » après « Qu'avez-vous réalisé pour Michelin ? » ->
    « Qu'avez-vous réalisé pour Alstom ? ». None si la relance n'est pas un nom
    seul ou si aucune question précédente ne nomme quelqu'un."""
    m = _SWAP_FOLLOWUP.match(query)
    if not m:
        return None
    name = m.group("name").strip()
    if not (name[:1].isupper() or _CITED.search(_normalize(name))):
        return None         # « et pour les tarifs ? » : pas un nom
    for previous in asked:
        if _SWAP_FOLLOWUP.match(previous):
            continue        # relance elle-même : on remonte à la vraie question
        names = _names_in(previous)
        if not names:
            return None
        last = names[-1]
        if _normalize(last.group(0)) == _normalize(name):
            return None
        return previous[:last.start()] + name + previous[last.end():]
    return None


# Questions par secteur (« vous avez déjà travaillé dans l'automobile ? ») :
# aucune fiche du corpus ne parle d'un secteur, la recherche plafonne vers 0,44
# et la question était refusée. On la relie aux clients du corpus qui en
# relèvent (relevés dans les fiches clients, pas supposés), et on va chercher
# leurs projets. Stellantis ou Renault, seulement cités, n'y figurent pas.
_SECTORS = [(re.compile(p), clients) for p, clients in (
    (r"\bautomobiles?\b|\bautomotive\b|\bvoitures?\b|\bvehicules?\b|\bequipementiers?\b"
     r"|\b(constructeurs?|secteur|salons?|monde|industrie|marques?) (de l )?auto\b"
     r"|\bdans l auto\b|\bcar ?makers?\b",
     ["Michelin", "Valeo", "Flexis"]),
    (r"\bferroviaires?\b|\btrains?\b|\brail\b|\brailways?\b|\btransports?\b|\blogistique\b",
     ["Alstom", "Flexis"]),
    (r"\bmobilites?\b|\bmobility\b",
     ["Alstom", "Flexis", "Valeo", "Michelin"]),
    (r"\baeronautiques?\b|\baviation\b|\baerospatial\w*\b|\baerospace\b|\baerien\w*\b|\bavions?\b",
     ["Airbus"]),
    (r"\benergie\w*\b|\benergetiques?\b|\belectricite\b|\bnucleaire\b|\benergy\b",
     ["EDF", "Enedis"]),
    (r"\bluxe\b|\bluxury\b|\b(la|de la|dans la|marques? de) mode\b|\bfashion\b"
     r"|\bcosmetiques?\b|\bparfums?\b|\bbeaute\b|\bcosmetics?\b|\bbeauty\b",
     ["LVMH"]),
    (r"\bagroalimentaires?\b|\balimentaires?\b|\bgrande consommation\b|\bsnacks?\b|\bfood\b",
     ["Pringles"]),
    (r"\bhigh tech\b|\binformatique\b|\b(la|dans la) tech\b|\bimprimantes?\b",
     ["HP"]),
    (r"\bdivertissement\b|\bentertainment\b|\bcinema\b|\baudiovisuel\b|\bstreaming\b",
     ["Disney"]),
    (r"\beducation\b|\benseignement\b|\becoles?\b|\buniversites?\b|\bcampus\b|\bschools?\b|\buniversit(y|ies)\b",
     ["Ynov"]),
    (r"\bindustri(e|el|elle|els|elles)\b|\bindustr(y|ies|ial)\b",
     ["Alstom", "Valeo", "Michelin", "Airbus", "EDF"]),
)]


# Le secteur ne compte que si la question porte sur le travail du studio :
# « la meilleure voiture du monde ? » reste hors périmètre.
_ABOUT_WORK = re.compile(
    r"\b(vous|vos|votre|tu|tes|ton|sowhen|so when|you|your|projets?|clients?|realis\w*"
    r"|experiences?|travaill\w*|secteurs?|references?|exemples?|cas clients?)\b")


# La personne qui parle d'elle (« je suis dans une école de com », « mon
# école », « I'm at a university ») ne demande pas les projets du secteur.
_SELF_DESCRIPTION = re.compile(
    r"\b(?:je suis|j etudie|je fais|j ai fait|mon|ma|notre|i m|i am|i study|my|our)\b"
    r"[^?.,;]{0,30}?\b(?:ecoles?|universites?|campus|universit(?:y|ies)|schools?)\b")


_SECTOR_CLIENTS = {_normalize(n) for _, names in _SECTORS for n in names}


def _sector_text(text):
    """Texte où chercher un secteur : sans les titres cités ni les noms propres
    (« le film New Energy for Czechia » n'est pas une question sur l'énergie),
    sauf ceux qui nomment un client d'un secteur (« Ynov Campus »)."""
    text = _QUOTED.sub(lambda m: m.group(0) if _names_client(m.group(0)) else " ", text)
    return _TITLE_SPAN.sub(
        lambda m: m.group(0) if (_SENTENCE_START.search(text[:m.start()])
                                 or _names_client(m.group(0))) else " ", text)


def _names_client(span):
    return bool(set(_normalize(span).split()) & _SECTOR_CLIENTS)


def sector_clients(norm, about=None):
    """Clients du corpus pour les secteurs cités dans `norm` (5 au plus).
    `about` : texte où chercher que la question porte sur le studio (la relance
    enrichie, pour « et dans l'énergie ? »)."""
    if not _ABOUT_WORK.search(about or norm):
        return []
    norm = _SELF_DESCRIPTION.sub(" ", norm)
    clients = []
    for pattern, names in _SECTORS:
        if pattern.search(norm):
            clients += [n for n in names if n not in clients]
    return clients[:5]


def sector_hits(clients, embedder, emb, docs, per_client=2):
    """Extraits sur les projets de chaque client : recherche « Qu'a réalisé
    SoWhen? pour X ? », en ne gardant que les extraits qui nomment X."""
    hits, found = [], []
    for name in clients:
        candidates = retrieve(f"Qu'a réalisé SoWhen? pour {name} ?", embedder, emb, docs,
                              top_k=10)
        own = [h for h in candidates if name.lower() in h["text"].lower()]
        # Les fiches « Qu'a réalisé SoWhen? pour X ? » d'abord (tri stable).
        own = sorted(own, key=_record_rank)[:per_client]
        if own:
            hits += own
            found.append(name)
    return hits, found


# Réponse qui nie avoir des projets alors que les fiches du secteur sont là
# (« je n'ai trouvé aucun projet de SoWhen? dans le secteur automobile »).
_SECTOR_DENIAL = re.compile(
    r"\baucun(e|s)? (projet|reference|realisation|experience|client)"
    r"|\bpas (de|d) (projet|reference|realisation|information)"
    r"|\bn (ai|a) (pas|jamais) (travaille|realise)")


_MADE_QUESTION = re.compile(r"\b(realise|fait(?! appel)|cree|concu|produit|developpe|presente)\b")


def _record_rank(hit):
    """0 : fiche « Qu'a réalisé SoWhen? pour X ? » ; 1 : autre question sur ce
    que SoWhen? a réalisé ; 2 : le reste (témoignage, détail technique)."""
    question = _normalize(hit["text"].split("Réponse / extrait :", 1)[0])
    if re.search(r"\bqu a (realise|fait) (sowhen|so when)", question):
        return 0
    return 1 if _MADE_QUESTION.search(question) else 2


def _record_answer(text, limit=260):
    """Première phrase de la réponse d'une fiche « Question associée / Réponse »."""
    body = text.split("Réponse / extrait :", 1)[-1].strip()
    sentence = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý])", body, maxsplit=1)[0].strip()
    if len(sentence) > limit:
        sentence = sentence[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return sentence


def sector_summary(records, clients):
    """Réponse sûre tirée des fiches : une phrase par client."""
    lines = []
    for name in clients:
        own = [h for h in records if name.lower() in h["text"].lower()]
        # De préférence la fiche « Qu'a réalisé SoWhen? pour X ? » plutôt
        # qu'un témoignage ou un détail technique.
        record = min(own, key=_record_rank) if own else None
        if record:
            lines.append(_record_answer(record["text"]))
    return "Oui. " + " ".join(lines)


def answer_one(q, embedder, emb, docs, args, history=None, collect=False, trace=None):
    """Répond. Renvoie le texte, ou {"answer", "sources"} si collect=True.
    trace : dict optionnel rempli avec le chemin suivi (route, requête envoyée,
    extraits, drapeaux), pour le jeu d'entraînement et l'évaluation."""
    print("\n" + "=" * 78)
    print("QUESTION :", q)
    full_history = history or []
    history = trim_history(history)

    def _trace(**kw):
        if trace is not None:
            trace.update(kw)

    def _result(text, sources=None, route=None):
        if route:
            _trace(route=route)
        _trace(final=text)
        if collect:
            return {"answer": text, "sources": sources or []}
        return text

    # Orthographe d'après le corpus (sowhen/vocab.py) : « Michlin » -> « Michelin »,
    # « sowhen » -> « SoWhen? », avant la recherche et le routage.
    vocab = vocabulary(docs)
    q, q_fixes = vocab.fix_question(q)
    spelled = []

    def _spell(text):
        """Réponse du modèle ramenée aux graphies du corpus. Les mots de la
        personne (question, historique) ne sont pas changés en nom du corpus."""
        keep = " ".join([q, q_work] + [m["content"] for m in full_history
                                        if m.get("role") == "user"])
        text, changes = vocab.fix_answer(text, keep_from=keep)
        if changes:
            print("(orthographe de la réponse :",
                  ", ".join(f"{a} -> {b}" for a, b in changes) + ")")
            spelled.extend(changes)
            _trace(vocab_fixed=list(spelled))
        return text

    lang = _language(q)
    out_of_scope = {"en": _OUT_OF_SCOPE_EN, "ja": _OUT_OF_SCOPE_JA}.get(
        lang, _OUT_OF_SCOPE)
    unknown = {"en": _UNKNOWN_PERSON_EN, "ja": _UNKNOWN_PERSON_JA}.get(
        lang, _UNKNOWN_PERSON)
    unconfirmed = {"en": _ENTITY_UNCONFIRMED_EN, "ja": _ENTITY_UNCONFIRMED_JA}.get(
        lang, _ENTITY_UNCONFIRMED)

    # Le japonais est cherché sur sa traduction française. En génération directe
    # (config.JA_DIRECT), le modèle répond en japonais et l'historique, japonais
    # lui aussi, lui est transmis. Sinon (génération en français puis réponse
    # traduite), l'historique mixte FR/JA n'est pas fiable : il est écarté.
    gen_history = [] if lang == "ja" and not config.JA_DIRECT else history
    q_work = q
    if lang == "ja":
        q_work = translate(q, "French", max_tokens=200) or q
        q_work, more = vocab.fix_question(q_work)
        q_fixes += more
        print("(question traduite :", q_work + ")")
    else:
        # Fautes, grammaire, écriture SMS : « te qui » -> « Tu es qui ? ». La
        # question corrigée sert au routage, à la recherche et au modèle.
        q_work, corrected = correct_question(q, lang, vocab.known)
        if corrected:
            # Le modèle peut perdre une graphie du corpus (« MetaHuman » -> « métahuman »).
            q_work, _ = vocab.fix_question(q_work)
            print("(question corrigée :", q_work + ")")
            _trace(question_corrected=q_work)
    if q_fixes:
        print("(orthographe de la question :",
              ", ".join(f"{a} -> {b}" for a, b in q_fixes) + ")")
        _trace(question_fixed=q_fixes)

    # Registre de la personne, sur sa question d'origine (le japonais n'en a pas).
    register = _register(q, full_history) if lang == "fr" else None
    conversational, query = classify(q_work)
    if lang == "ja" and not conversational and classify(q)[0]:
        # Politesse japonaise reconnue sur l'original (« ありがとうございます »),
        # quelle que soit sa traduction.
        conversational = True
    own_query = query
    if not conversational and lang != "ja":
        query = canonical_terms(query)
        own_query = query
        contextual = contextualize_query(query, gen_history)
        if contextual != query:
            print("(relance : requête enrichie :", contextual + ")")
            query = contextual
    # Japonais direct : le modèle lit la question d'origine et répond en japonais ;
    # la recherche, elle, reste faite sur la traduction française.
    q_model = q if lang == "ja" and config.JA_DIRECT else q_work
    _trace(lang=lang, register=register, q_work=q_work)
    if conversational:
        _trace(route="smalltalk", question=q_model, history=gen_history)
        answer, data = ask_conversation(q_model, history=gen_history, lang=lang,
                                        register=register)
        _trace(raw=answer)
        # L'adapter ajoute aussi « Sources : » aux réponses de politesse. Sans
        # extraits, seuls les chiffres de l'invite système sont autorisés.
        answer = _spell(_strip_meta(answer))
        _trace(generated=answer)
        answer, fixed = _guard_figures(answer, config.system_prompt(), lang,
                                       smalltalk=True)
        if not fixed:
            answer, fixed = _guard_names(answer, config.system_prompt(), docs, q_work,
                                         lang, register, smalltalk=True)
        _trace(checked=answer, fixed=fixed)
        if not fixed:
            answer = ensure_language(answer, lang)
        usage = data.get("usage", {})
        print(f"[{usage.get('completion_tokens', '?')} tokens]")
        print("RÉPONSE :", answer)
        return _result(answer)

    norm_query = _normalize(query)
    # Une identité n'est détaillée que si c'est l'équipe SoWhen?, une entité du
    # corpus, ou si la question nomme explicitement la société ; sinon le LoRA
    # brode. Un rôle (« CEO de X ») hors SoWhen? n'est jamais affirmé.
    entity = False
    if _WHO.search(norm_query):
        if _TEAM.search(norm_query):
            pass
        elif _asks_role(norm_query) and not _about_sowhen(norm_query):
            print("RÉPONSE :", unconfirmed)
            print("(rôle demandé sur une entité hors SoWhen? — pas de génération)")
            return _result(unconfirmed, route="fixed:role")
        elif _CITED.search(norm_query):
            entity = True
        elif not _about_sowhen(norm_query):
            print("RÉPONSE :", unknown)
            print("(identité hors équipe SoWhen? — réponse non générée)")
            return _result(unknown, route="fixed:unknown_person")
    elif _asks_role(norm_query) and not _about_sowhen(norm_query):
        print("RÉPONSE :", unconfirmed)
        print("(rôle demandé sur une entité hors SoWhen? — pas de génération)")
        return _result(unconfirmed, route="fixed:role")
    elif _CITED.search(norm_query):
        entity = True

    # Un nom seul (« Mélenchon », « Flexis ») est une question d'identité :
    # on la reformule pour retrouver la fiche dédiée.
    if entity and lang == "fr" and len(norm_query.split()) <= 3:
        query = f"Qui est {query.strip(' ?.!')} ?"
    elif (entity and lang == "ja" and len(norm_query.split()) <= 8
          and _DEF_LIKE.search(norm_query)):
        # La traduction peut produire « Qu'est-ce que l'Alstom ? », que
        # l'embedding pénalise ; la question canonique des fiches est « Qui est X ? ».
        cited = _CITED_RAW.search(query)
        if cited:
            query = f"Qui est {cited.group(0)} ?"
    if _GENERIC_ACTION.search(norm_query) and not _SOWHEN_MARK.search(norm_query):
        print("RÉPONSE :", out_of_scope)
        print("(question d'action hors périmètre — pas de génération)")
        return _result(out_of_scope, route="fixed:generic_action")

    # Pour une entité citée, la question seule retrouve mieux sa fiche : le
    # suffixe « de SoWhen ? » y fait remonter les questions sur le CEO.
    rag_query = query if entity else retrieval_query(query)
    hits = retrieve(rag_query, embedder, emb, docs, top_k=args.top_k)
    named = []
    if lang != "ja":
        hits, named = named_first(rag_query, hits, embedder, emb, docs)
        if named:
            print("(nom cité : fiches de", ", ".join(named), "en tête)")
    # Fiche exacte et secteur se reconnaissent sur le français (questions des
    # fiches, motifs des secteurs). Le japonais est déjà traduit ; l'anglais
    # l'est ici, pour ces deux contrôles seulement (la recherche reste anglaise).
    fr_own = own_query
    if lang == "en" and not entity:
        fr_own = translate(own_query, "French", max_tokens=200) or own_query
        print("(question traduite pour secteur / fiche exacte :", fr_own + ")")
    exact = exact_record(fr_own, hits) if not entity else None
    if exact:
        # La question est celle d'une fiche courte : le modèle ne reçoit qu'elle
        # (avec d'autres fiches, il résumait la plus longue et ignorait celle-ci,
        # corrigée à la main).
        print("(fiche exacte :", exact["id"] + ")")
        hits = [exact]
    sector, sector_records = [], []
    ask_history = gen_history
    if (not exact and not entity
            and not _CITED.search(_normalize(query))):
        # Le secteur de la question elle-même prime (« et dans l'énergie ? »
        # après l'automobile) ; à défaut, celui de la relance enrichie.
        # Un titre cité (« le film New Energy for Czechia ») ne désigne pas un
        # secteur : titres et noms propres sont écartés de la recherche du secteur.
        about = query if fr_own == own_query else f"{fr_own} {query}"
        own_sector = sector_clients(_normalize(_sector_text(fr_own)),
                                    about=_normalize(about))
        clients = own_sector or sector_clients(_normalize(_sector_text(query)))
        if clients:
            extra, sector = sector_hits(clients, embedder, emb, docs)
            if sector:
                print("(secteur : projets de", ", ".join(sector) + ")")
                # Fiches du secteur seules : les extraits génériques ajoutés à
                # côté faisaient attribuer à SoWhen? des projets d'autres
                # (« Hyundai » cité dans un article, « Turbo Killer » en énergie).
                hits = sector_records = extra
                names = ", ".join(sector)
                follow_up = bool(own_sector) and own_query != query
                if follow_up:
                    # Relance (« et dans l'énergie ? ») : la requête enrichie
                    # mêle l'ancien secteur ; on ne garde que le nouveau.
                    rag_query = (f"Quels projets SoWhen? a-t-il réalisés dans ce secteur "
                                 f"(« {own_query} ») ?" if lang == "fr" else
                                 f"Which projects has SoWhen? done in this sector "
                                 f"(“{own_query}”)?")
                if follow_up or len(sector) == 1:
                    # Sans consigne, le modèle 3B pioche l'extrait le plus
                    # générique (une liste de clients) au lieu de la fiche.
                    sector_note = (f" (Présente ce que SoWhen? a réalisé pour {names}, "
                                   "d'après les extraits.)" if lang == "fr" else
                                   f" (Present what SoWhen? has done for {names}, "
                                   "based on the excerpts.)")
                else:
                    # Plusieurs clients : la simple liste les fait tous citer
                    # (une consigne « présente » n'en fait citer qu'un).
                    sector_note = (f" (Projets de SoWhen? liés à ce secteur dans "
                                   f"les extraits : {names}.)" if lang == "fr" else
                                   f" (SoWhen? projects related to this sector in the "
                                   f"excerpts: {names}.)")
                rag_query += sector_note
                if own_sector and gen_history:
                    # Avec l'historique, le modèle 3B recopie la liste du secteur
                    # précédent : la question nomme son secteur, elle se suffit.
                    print("(secteur cité : génération sans historique)")
                    ask_history = []
    best = max((h["cos"] for h in hits), default=0.0)
    min_score = getattr(args, "min_score", config.MIN_RETRIEVAL_SCORE)
    soft_score = getattr(args, "soft_min_score", SOFT_MIN_SCORE)

    # Le score seul ne suffit pas : une question hors sujet (« c qui iheb »)
    # peut tomber à 0,566 sur un extrait sans rapport. On exige que la question
    # touche le périmètre SoWhen? ou partage un terme réel avec les extraits.
    # En japonais, le recouvrement lexical est impossible : le score cross-lingual
    # de l'embedder fait foi (pas de palier prudent).
    if lang == "ja":
        grounded = best >= min_score
        cautious = False
    else:
        # « Qui est le PDG ? », « who is the boss? » : une question de rôle qui ne
        # nomme personne d'autre porte sur SoWhen?, même si le mot (pdg, patron,
        # owner…) n'est ni dans _SCOPE ni dans les extraits (qui disent « CEO »).
        in_scope = bool(_SCOPE.search(norm_query)) or _about_sowhen(norm_query)
        overlap = _overlap(_content_terms(query), hits)
        grounded = best >= min_score and (in_scope or overlap)
        cautious = (not grounded) and best >= soft_score and in_scope and overlap
        if named and not grounded:
            # La question cite un nom du corpus et les extraits en tête le
            # contiennent (« Vous utilisez OptiTrack ? », 0,47) : l'embedder pèse
            # peu un nom rare, ce n'est pas une question hors sujet.
            cautious = True
    if sector or exact:
        # Les extraits viennent des fiches des clients du secteur, ou de la
        # fiche dont la question est celle posée.
        grounded, cautious = True, False

    if not grounded and not cautious:
        # Hors sujet ou extraits non probants : aucune génération (le LoRA
        # invente sinon), réponse fixe et honnête.
        print("RÉPONSE :", out_of_scope)
        print("(hors périmètre — pas de génération, aucune source)")
        return _result(out_of_scope, route="fixed:out_of_scope")

    if cautious:
        print(f"(extraits limites : similarité max {best:.3f} < {min_score:.2f} — "
              "réponse prudente)")

    history_chars = sum(len(m["content"]) for m in ask_history)
    budget = max(2500, CONTEXT_CHAR_BUDGET - history_chars)
    hits, dropped = fit_hits(hits, budget)
    if dropped:
        print(f"(contexte réduit : {dropped} source(s) écartée(s) pour tenir dans -c 4096)")

    question_model = q if lang == "ja" and config.JA_DIRECT else rag_query
    if sector and question_model is q:
        # Japonais direct : la question d'origine, avec la consigne du secteur.
        question_model = q + sector_note
    _trace(route=("exact" if exact else "sector" if sector else
                  "cautious" if cautious else "grounded"),
           question=question_model, rag_query=rag_query, history=ask_history,
           hits=[{"id": h["id"], "cos": round(h["cos"], 4)} for h in hits],
           cautious=cautious, entity=entity, sector=list(sector),
           exact=exact["id"] if exact else None)
    answer, data = ask(question_model, hits, max_tokens=args.max_tokens,
                       temperature=args.temperature, history=ask_history,
                       cautious=cautious, entity=entity, lang=lang, register=register)
    _trace(raw=answer)
    answer = _spell(_strip_meta(answer))
    generated = answer
    _trace(generated=generated)
    previous = [m["content"] for m in gen_history or [] if m.get("role") == "assistant"]
    before = _previous_sentences(previous)
    if previous:
        # Phrases déjà dites (la même liste d'exemples d'un tour à l'autre) :
        # retirées ; s'il ne reste rien, c'est toute la réponse qui est répétée.
        deduped, repeated = _drop_sentences(answer, lambda s: _said_before(s, before))
        if _repeats(answer, previous) or (repeated and not deduped):
            # On retire les extraits qui ont fourni la réponse précédente et on
            # régénère sans historique (sinon il est recopié).
            fresh = [h for h in hits if not _copied_from(h, previous)]
            print(f"(réponse déjà donnée : régénération avec {len(fresh)} extrait(s) non utilisés)")
            _trace(regenerated=True)
            retry = None
            if fresh:
                retry, data = ask(rag_query, fresh, max_tokens=args.max_tokens,
                                  temperature=args.temperature, history=None,
                                  cautious=cautious, entity=entity, lang=lang,
                                  register=register)
                retry, _ = _drop_sentences(_spell(_strip_meta(retry)),
                                           lambda s: _said_before(s, before))
            if retry and not _repeats(retry, previous):
                answer, hits = retry, fresh
            else:
                answer = (_ALREADY_SAID_EN if lang == "en"
                          else _ALREADY_SAID_TU if register == "tu" else _ALREADY_SAID)
        elif repeated:
            print(f"(phrase(s) déjà dite(s) retirée(s) : {len(repeated)})")
            _trace(dropped_repeats=len(repeated))
            answer = deduped
    if sector and (_SECTOR_DENIAL.search(_normalize(answer)) or not answer.strip()):
        # Le modèle 3B nie parfois tout projet malgré les fiches du secteur.
        print("(secteur : réponse niant les projets remplacée par les fiches)")
        _trace(sector_fallback=True)
        answer = sector_summary(sector_records, sector)
    if entity:
        # Le modèle ne doit attribuer que des rôles réellement présents dans les
        # extraits (ou l'invite système).
        evidence = _normalize(" ".join(h["text"] for h in hits) + " "
                              + config.system_prompt())
        claimed = sorted(set(_ROLE_WORDS.findall(_normalize(answer))))
        missing = [r for r in claimed if r not in evidence]
        if missing:
            print("VÉRIF : rôle(s) absent(s) des extraits ->", ", ".join(missing))
            _trace(role_unconfirmed=missing)
            answer = unconfirmed
    fixed = answer == unconfirmed
    if not fixed:
        # L'invite système fait partie des connaissances autorisées (« 3D temps
        # réel » n'apparaît pas dans tous les extraits mais vient d'elle). La
        # question n'en fait pas partie : un chiffre avancé par l'utilisateur
        # (« votre CA est de 5 M€ ? ») ne doit pas être confirmé.
        facts = " ".join(h["text"] for h in hits) + " " + config.system_prompt()
        unguarded = answer
        answer, fixed = _guard_figures(answer, facts, lang)
        if answer != unguarded:
            _trace(guard_figures=True)
    if not fixed:
        # Noms : extraits, invite système, et réponses précédentes de cette API
        # (signées, donc déjà passées par ce contrôle) pour suivre le fil.
        said = " ".join(m["content"] for m in gen_history or []
                        if m.get("role") == "assistant")
        unguarded = answer
        answer, fixed = _guard_names(answer, facts + " " + said, docs, q_work, lang,
                                     register)
        if answer != unguarded:
            _trace(guard_names=True)
    if exact and answer != generated:
        # Un contrôle a dû couper la reformulation (« UEFN » ajouté par le
        # modèle) : la réponse de la fiche, telle quelle, est plus sûre.
        print("(fiche exacte : reformulation retouchée, réponse de la fiche reprise)")
        answer = exact["text"].split("Réponse / extrait :", 1)[1].strip()
        fixed = False
        _trace(exact_fallback=True)
    _trace(checked=answer, fixed=fixed)
    if not fixed:
        answer = ensure_language(answer, lang)
    usage = data.get("usage", {})
    print(f"[{usage.get('completion_tokens', '?')} tokens]")
    print("RÉPONSE :", answer)
    print("SOURCES :", [(h["id"], round(h["score"], 3)) for h in hits])
    sources = [{"id": h["id"], "score": round(h["score"], 3)} for h in hits]
    return _result(answer, sources)


def main():
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(description="RAG + generation via llama-server 8091")
    ap.add_argument("question", nargs="*")
    ap.add_argument("--top-k", type=int, default=7)
    ap.add_argument("--max-tokens", type=int, default=350)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--min-score", type=float, default=config.MIN_RETRIEVAL_SCORE,
                    help="sous ce score, la réponse est prudente (0 = tout ancré)")
    ap.add_argument("--soft-min-score", type=float, default=SOFT_MIN_SCORE,
                    help="sous ce score, réponse libre honnête plutôt qu'ancrée "
                         "(0 = toujours ancré ou libre, jamais prudent)")
    ap.add_argument("--cite", action="store_true",
                    help="exiger la citation des identifiants (l'adapter v5 a été entraîné "
                         "sans citation)")
    ap.add_argument("--base", action="store_true", help="serveur sans LoRA")
    ap.add_argument("--no-start", action="store_true",
                    help="ne pas lancer llama-server s'il n'est pas déjà actif")
    args = ap.parse_args()

    config.set_cite_sources(args.cite)

    if not healthy(config.GGUF_PORT):
        if args.no_start:
            sys.exit(f"serveur absent sur http://127.0.0.1:{config.GGUF_PORT} "
                     f"(lancer start-llm.bat, ou retirer --no-start)")
        start_server(config.GGUF_PORT, None if args.base else config.LORA_GGUF)

    emb, docs = load_rag()
    embedder = get_embedder()

    if args.question:
        history = []
        for q in [" ".join(args.question)]:
            answer = answer_one(q, embedder, emb, docs, args, history)
            history += [{"role": "user", "content": q},
                        {"role": "assistant", "content": answer}]
        return

    print("\nMode interactif RAG + LLM prêt (tapez /q ou Ctrl+C pour quitter).")
    history = []
    while True:
        try:
            q = input("\nSoWhen? > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("/q", "/quit", "exit", "quit"):
            break
        try:
            answer = answer_one(q, embedder, emb, docs, args, history)
            history += [{"role": "user", "content": q},
                        {"role": "assistant", "content": answer}]
        except Exception as e:
            print(f"ERREUR : {e}")


if __name__ == "__main__":
    main()
