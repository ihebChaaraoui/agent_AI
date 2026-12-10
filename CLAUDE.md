# CLAUDE.md

@AGENTS.md

## Propre à Claude Code

- Le dépôt est indexé par graft : préférer `graft_find_code`, `graft_find_all`,
  `graft_trace_calls` et `graft_file_api` à la lecture de fichiers entiers.
- Lancer Python avec l'interpréteur d'Unsloth Studio (voir « Environnement ») et
  `PYTHONUTF8=1` ; les commandes de plus de 2 minutes (entraînement, capture,
  rejeu complet, évaluation) en arrière-plan.
- L'entraînement occupe tout le GPU : ne pas le lancer pendant que llama-server
  ou l'API tournent, et ne jamais arrêter ces services sans le demander.
- Committer seulement à la demande, ne jamais pousser sans demande explicite.
- Si une correction demande de modifier l'invite système, une consigne de
  `chat_gguf.py` ou `documents.json` : s'arrêter et expliquer pourquoi, avec ce
  que cela coûte (recapture et revalidation du jeu v6), au lieu de le faire.
