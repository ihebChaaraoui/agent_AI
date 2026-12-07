# Guide de rédaction des questions (graines du jeu v6)

Vous écrivez les questions que de vrais visiteurs poseraient à l'assistant du site de SoWhen?, studio français de 3D temps réel, XR, virtual production et expériences interactives (îles Fortnite, dispositifs phygitaux, motion capture). Ces questions sont ensuite passées dans le vrai pipeline RAG, puis d'autres rédacteurs écrivent les réponses.

Le corpus du studio est dans `sowhen-rag/documents.json` : une liste de fiches `{"id", "question", "text"}`. Cherchez-y (avec grep, ou un petit script Python) pour vérifier qu'un client ou un fait existe, ou n'existe pas.

## Format de sortie (une ligne JSON par graine)

```json
{"seed_id": "PA0001", "conv_id": "PA0001", "turns": [{"q": "…"}], "kind": "grounded",
 "lang": "fr", "register": null, "family": "qa_353_part_0", "origin": "paraphrase", "hint": null}
```

| Champ | Contenu |
|---|---|
| `seed_id` | Unique, avec le préfixe imposé par votre consigne et 4 chiffres |
| `conv_id` | Même valeur que `seed_id` |
| `turns` | Les messages successifs de la personne. Un seul pour une question isolée, 2 ou 3 pour une conversation. |
| `kind` | `grounded`, `history`, `exact`, `cautious`, `absent`, `sector`, `entity` ou `conversation` |
| `lang` | `fr` (sauf consigne contraire) |
| `register` | Toujours `null` : le pipeline déduit tu/vous du texte |
| `family` | Groupe de découpage : l'id de la fiche paraphrasée, ou le nom de thème imposé par votre consigne |
| `origin` | Imposé par votre consigne |
| `hint` | `null`, ou une courte note utile au rédacteur de la réponse (par exemple la fiche visée) |

Écrivez le fichier avec un script Python et `json.dumps(…, ensure_ascii=False)`.

## Comment les visiteurs écrivent

Variez vraiment les formulations. Le jeu actuel n'a presque que des questions recopiées des fiches.

- **Registre** : environ 70 % au vouvoiement ou neutres, 30 % au tutoiement (« tu peux me dire… », « t'as des exemples… »). Une salutation familière (« salut », « coucou ») compte comme du tutoiement.
- **Longueur** : de 2 mots (« tarifs motion capture ? ») à deux phrases avec du contexte (« Je bosse dans l'événementiel, on prépare un salon en mars. Vous faites des expériences en réalité augmentée ? »).
- **Ton** : formel, familier, pressé, hésitant. Questions sans majuscule ni point d'interrogation, quelques fautes de frappe réalistes (« réalitée virtuelle », « combien ca coute »), abréviations (« VR », « mocap », « UE5 »).
- **Point de vue** : prospect (marque, agence, institution), étudiant, journaliste, candidat, curieux.
- **Langue** : français uniquement, sauf consigne contraire. Pas d'anglicismes forcés.

## À éviter

- Recopier la question de la fiche, ou n'en changer qu'un mot.
- Les consignes de rédaction (« écris un article », « résume en trois phrases »).
- Les questions sur une personne extérieure à SoWhen? (« qui est le PDG de Renault ? ») : le pipeline y répond par un message fixe, sans rien apprendre au modèle.
- Les doublons, même reformulés de près.
