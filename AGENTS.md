# AGENTS.md — SoWhen? chatbot

Guide pour les agents de code (Claude Code, Codex, Cursor…). Lire en entier avant
toute modification. Langue du projet : français (code commenté, messages de
commit, documentation).

## Le projet en une phrase

Un chatbot RAG qui répond sur le studio SoWhen? en français, anglais et japonais :
Llama 3.2 3B Instruct (GGUF Q4_K_M) + adaptateur LoRA v6, servi par llama.cpp,
derrière une API FastAPI qui fait la recherche, le routage et les garde-fous, et
une interface Angular.

## Architecture

```
Navigateur (Angular, 4200)
  └─ proxy /api (web/proxy.conf.js) ajoute « Authorization: Bearer $API_TOKEN »
       └─ API FastAPI (deploy/api.py, 8000) : /chat, /transcribe (Whisper), /health
            └─ answer_one (sowhen/chat_gguf.py) : lexique, correction, routage,
               recherche RAG (sowhen/rag.py), génération, garde-fous
                 └─ chat_completion (sowhen/gguf_client.py) : LangChain ChatOpenAI,
                    ou HTTP direct (SOWHEN_LLM=http)
                      └─ llama-server (8091) : base Q4_K_M + LoRA v6
```

- Le navigateur ne parle qu'à l'API ; seule l'API parle au modèle.
- Un seul slot llama-server (`-np 1`) et un verrou dans `chat_gguf` : les appels
  au modèle sont séquentiels.
- Le LoRA est coupé (`/lora-adapters`) pour corriger ou traduire une question, et
  actif pour répondre.

## Carte du dépôt

| Chemin | Rôle |
| --- | --- |
| `sowhen/chat_gguf.py` | `answer_one` : tout le pipeline de réponse (≈ 2 000 lignes) |
| `sowhen/rag.py` | `load_rag`, `get_embedder`, `retrieve` (top 7, cosinus) |
| `sowhen/gguf_client.py` | Appels à llama-server (`chat_completion`, `post`) |
| `sowhen/config.py` | Chemins, ports, seuils, invite système, variables d'environnement |
| `sowhen/vocab.py` | Lexique déduit du corpus (orthographe des noms) |
| `sowhen/data.py` | Format SFT : `encode_example`, `check_encoding` (masque des labels) |
| `deploy/api.py` | API FastAPI (jeton, historique signé HMAC, Whisper) |
| `deploy/` | Dockerfile, Caddyfile, `requirements-api.txt` |
| `training/rag/` | Corpus et index : `prepare_corpus.py`, `build_index.py`, `rag_admin.py` |
| `training/sft/` | Jeu d'entraînement : `seeds`, `capture`, `validate`, `build`, `review`, `pipeline` |
| `training/train.py`, `model.py`, `export_gguf.py`, `evaluate.py`, `cli.py` | Entraînement LoRA, export GGUF, évaluation |
| `training/train-v6.bat` / `.sh` | Chaîne complète d'entraînement |
| `web/` | Interface Angular 22 |
| `tests/` | pytest |
| `sowhen-rag/` | `documents.json` (2 156 fiches, versionné) + `embeddings.npz` (2 × (2156, 384), à recalculer avec `build_index`) |
| `data/sft/` | Jeu v6 rendu (`train.jsonl`, `eval.jsonl`, `manifest.json`…) et consignes de rédaction |
| `docs/entrainement-v6.md` | Référence détaillée de l'entraînement v6 |
| `graft/` | Cache local de l'index de code graft (`graft build`) : ne pas éditer |

Non versionnés (`.gitignore`, à ne jamais committer) : `models/`, `sowhen-gguf/`,
`sowhen-lora-adapter*/`, `sowhen-rag/*.npz`, `sowhen-train-out/`, `runs/`,
`data/raw/`, `data/sft/tasks/`, `graft/`, `.env`, `*.log`, `web/node_modules/`,
`web/dist/`.

## Environnement

- Windows 10, GPU NVIDIA 4 Go (RTX 3050 Laptop). Shell : PowerShell ou Git Bash.
- **Python du projet** : celui d'Unsloth Studio,
  `%USERPROFILE%\.unsloth\studio\unsloth_studio\Scripts\python.exe`. Il a torch,
  unsloth, `sentence_transformers`, `fitz`. Le `python` du PATH ne les a pas :
  certains tests y échouent (`ModuleNotFoundError: sentence_transformers`), ce
  n'est pas une régression.
- Toujours `PYTHONUTF8=1` (sinon accents cassés sous Windows).
- Hub Hugging Face : télécharger une fois, puis `HF_HUB_OFFLINE=1` (l'antivirus
  intercepte le TLS).
- `gh` n'est pas installé.

## Commandes

```bash
# Lancer l'application (llama-server, API, web ; réutilise un service déjà actif)
start.bat                         # web http://localhost:4200, API http://127.0.0.1:8000/docs

# Seulement le modèle
start-llm.bat                     # http://127.0.0.1:8091/health -> {"status":"ok"}

# Tests (rapides, sans GPU ; ceux qui ont besoin du RAG se sautent s'il manque)
python -m pytest tests -q

# Corpus et index RAG
python training/rag/prepare_corpus.py data/raw/sources.jsonl sowhen-rag/documents.json
python -m training.rag.build_index
python -m training.rag.rag_admin check --query "Qui dirige SoWhen? ?"
python -m training.rag.rag_admin add --id mon_id --question "…" --content-file fiche.txt

# Jeu SFT
python -m training.sft.seeds pool                     # puis plan, puis assemble
python -m training.sft.capture tasks --round 0        # puis --round 1, --round 2
python -m training.sft.validate --dry-run data/sft/answers/<lot>.jsonl
python -m training.sft.build

# Entraînement, export, évaluation
training\train-v6.bat 8gb                              # tout : build, contrôle, essai, entraînement, export
python -m training.cli train --check-only              # masque des labels, sur CPU
python -m training.cli export-gguf --base models\Llama-3.2-3B-Instruct-config-only
python -m training.cli evaluate run --file data/sft/eval_questions.jsonl --tag v6   # adaptateur servi sur 8091
python -m training.cli evaluate compare v5 v6          # tableau dans runs/
```

## Règles à ne pas casser

1. **Empreinte du jeu v6 : `7f7a51687e5eb009`.** Elle est calculée
   (`training/sft/pipeline.py`, `fingerprint`) sur les `id` et `text` de
   `documents.json`, `SYSTEM_PROMPT` et les consignes de `chat_gguf.py`
   (`_STYLE*`, `_CAUTIOUS*`, `_ENTITY_RULE*`, `_LANG_RULE_*`, `_TONE*`,
   `_LANG_ONLY_*`, `_REGISTER_RULE`). Toute retouche de ces textes, de
   `rag_messages` ou de `documents.json` invalide les 1 835 réponses validées et
   `build` refuse d'assembler. **Si un correctif exige de toucher au prompt :
   s'arrêter et le signaler au lieu de le faire.**
2. **Routage et garde-fous** (`answer_one`) peuvent changer sans toucher au
   prompt, mais chaque changement de route se vérifie :
   - ajouter les cas dans `tests/test_routes.py` (une question qui doit répondre,
     une qui doit rester refusée) ;
   - rejouer le jeu : `python -m training.sft.validate --dry-run data\sft\answers\accepted.jsonl`
     doit donner 1 835 réponses inchangées.
3. **Seuils** : `MIN_RETRIEVAL_SCORE = 0.61` (grounded), `SOFT_MIN_SCORE = 0.52`
   (cautious), top 7. Une question n'est traitée que si le score passe **et**
   qu'elle touche le périmètre SoWhen? ou partage un mot avec les extraits.
4. **`documents.json` et `embeddings.npz` restent alignés** : la ligne i des
   vecteurs est la fiche i. Modifier une fiche passe par `rag_admin add|edit`
   (ajout en fin de liste, écriture atomique), jamais par une édition à la main.
5. **Appels au modèle** : toujours par `gguf_client.chat_completion` (jamais
   `requests`/`urllib` directement). Les bouchons SFT et l'évaluation remplacent
   `chat_completion` et `post` : une nouvelle fonction d'appel doit être bouchée
   aussi, sinon la capture appellerait le serveur.
6. **Le modèle ne répond jamais seul** : une question hors périmètre reçoit un
   message fixe, sans génération. Ne pas « simplifier » en laissant le modèle
   décider.
7. **Pas de rsLoRA** : le GGUF ne garde que `alpha`.

## Façon de travailler

- Chercher avec graft (`graft ask "…"`, `graft grep`, `graft callers <symbole>`)
  avant de lire de gros fichiers ; `chat_gguf.py` est long.
- Avant de modifier un symbole de `chat_gguf.py`, lister ses appelants : la
  capture SFT, l'évaluation et l'API l'utilisent.
- Après un changement de code Python : `python -m pytest tests -q`. Après un
  changement de routage : en plus, le rejeu du point 2.
- L'API en cours ne recharge pas le code : fermer la fenêtre « SoWhen? - API »
  puis relancer `start.bat` (sinon on teste l'ancien code).
- Ne jamais committer de secrets (`.env`, `API_TOKEN`, `HISTORY_SECRET`), ni de
  modèles, d'adaptateurs ou de journaux.
- Messages de commit en français, préfixés par la zone : `rag : …`, `llm : …`,
  `sft : …`, `web : …`, `docs : …`.

## Pièges connus

- llama-server tourne sur CPU s'il manque les DLL CUDA de torch dans le PATH :
  passer par `start-llm.bat`.
- `docker-compose.yml` et `.env.example` pointent encore `sowhen-lora-adapter-v5.gguf` :
  mettre `LORA_FILE=sowhen-lora-adapter-v6.gguf`.
- Chemins codés pour cette machine : `config.SERVER_EXE`, `config.CUDA_DLL_DIR`,
  `RAW_SOURCES` (`training/sft/seeds.py`).
- `validate` sans `--dry-run` retire de `accepted.jsonl` une ancienne réponse si
  sa correction est refusée : toujours `--dry-run` d'abord.
- `start.bat` met `API_TOKEN=test123` par défaut : valeur de développement seulement.

## Pour aller plus loin

- `docs/entrainement-v6.md` : données, réglages et résultats de v6.
- `data/sft/STYLE_GUIDE.md`, `WRITER_BRIEF.md`, `REVIEW_BRIEF.md` : règles de
  rédaction des réponses du jeu SFT (à suivre pour toute nouvelle réponse).
