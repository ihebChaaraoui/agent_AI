# Entraîner l'adaptateur v6

L'adaptateur v5 a été entraîné « à livre fermé » : une question, une réponse, sans extraits. Or l'API l'appelle toujours avec des extraits, un historique et des règles de style. v6 apprend sur le prompt exact de l'API : chaque exemple est rendu par `rag_messages` / `conversation_messages`, les fonctions de l'inférence.

Ce document explique comment lancer l'entraînement sur une machine équipée d'un GPU, puis comment servir et mesurer le résultat. Pour reconstruire le jeu de données lui-même, voir la dernière section.

## Ce qu'il faut sur la machine d'entraînement

- Un GPU NVIDIA : 12 Go et plus pour les réglages v6 (longueur 3072, LoRA r 16), 8 Go avec le préréglage `8gb`.
- Un environnement Python avec `unsloth`, `transformers`, `peft`, `trl`, `datasets` et `torch` (CUDA), par exemple celui d'Unsloth Studio. Versions testées : torch 2.6 cu124, unsloth 2026.11.3, transformers 5.5.0, peft 0.18.1, trl 0.23.1.
- Une copie de ce dépôt avec :
  - `data/sft/` (le jeu rendu est versionné) ;
  - `models/Llama-3.2-3B-Instruct-config-only/` (tokenizer et chat template, pour le contrôle CPU).
- Un accès au Hub Hugging Face au premier lancement :
  - le modèle de base `unsloth/Llama-3.2-3B-Instruct-bnb-4bit` (environ 2,2 Go) ;
  - la `config.json` de `unsloth/Llama-3.2-3B-Instruct`, pour l'export GGUF.

  Pour utiliser un modèle déjà téléchargé, définir `SOWHEN_BASE_MODEL` (chemin local ou identifiant du Hub).
- Un clone de llama.cpp pour `convert_lora_to_gguf.py`, trouvé dans `~/.unsloth/llama.cpp`, `~/llama.cpp`, ou indiqué par `LLAMA_CPP_DIR`.

## Lancer

Double-cliquer sur `train-v6.bat`, ou :

```powershell
.\train-v6.bat          # réglages choisis selon la VRAM (moins de 11 Go : préréglage 8gb)
.\train-v6.bat check    # jeu de données + contrôle CPU seulement
.\train-v6.bat full     # force les réglages complets ; 8gb force le préréglage 8 Go
.\train-v6.bat nobuild  # garde data\sft\train.jsonl tel quel
```

Python : la variable `PYTHON`, sinon l'environnement d'Unsloth Studio (`%USERPROFILE%\.unsloth\studio\…`), sinon `python` du PATH.

Sous Linux : `PYTHON=python3 ./train-v6.sh` (ou `./train-v6.sh 8gb`).

Le script reconstruit d'abord le jeu (`python -m sowhen.sft.build`, à partir de `data/sft/answers/accepted.jsonl`), puis enchaîne quatre étapes. Il s'arrête à la première erreur.

1. **Contrôle CPU** (`train --check-only`). Pour chaque exemple, il vérifie :
   - la longueur ;
   - un seul BOS ;
   - que les labels décodés valent exactement la réponse attendue suivie de `<|eot_id|>`. Tout le prompt (extraits, historique) est masqué.
2. **Essai à blanc** (`train --max-steps 2`) sur les exemples les plus longs. Il affiche le pic de VRAM, sauvegarde un adaptateur jetable dans `runs/smoke-adapter` et teste l'export GGUF.
3. **Entraînement** : l'adaptateur est écrit dans `sowhen-lora-adapter-v6/`, avec `sowhen_train.json` (réglages, pertes, pic de VRAM, meilleur checkpoint).
4. **Export GGUF** : écrit `sowhen-gguf/sowhen-lora-adapter-v6.gguf`.

Chaque étape existe aussi en commande séparée :

```powershell
python -m sowhen.cli train --help
python -m sowhen.cli export-gguf --help
```

## Réglages v6

| Réglage | v5 | v6 | Raison |
|---|---|---|---|
| Données | Questions/réponses sans extraits | Prompt exact de l'API (extraits, historique, règles) | Le modèle apprend la tâche qu'on lui donne |
| Longueur max | 1024, exemples trop longs écartés | 3072, aucun exemple coupé | Prompts réels : médiane ~1 400 tokens, max ~2 560 |
| LoRA | r 8, alpha 16, dropout 0 | r 16, alpha 32, dropout 0,05 | Plus de capacité, un peu de régularisation |
| rsLoRA | non | non | Le GGUF ne garde que alpha |
| Taux d'apprentissage | 5e-5, warmup 0,03 | 1e-4, cosinus, warmup 0,06 | 5e-5 bougeait peu sur peu de pas |
| Lot | 1 × 16 | 1 × 8 | Environ 200 pas par époque |
| Époques | 2 | 3 au plus, arrêt anticipé (patience 3) | |
| Évaluation | Découpage aléatoire 10 % | Tous les 50 pas, sur `eval.jsonl` | Le découpage aléatoire laissait des paraphrases des deux côtés |
| Perte | Toutes les réponses | Dernière réponse seulement | L'historique tronqué « […] » n'est pas appris |
| Sortie | `sowhen-lora-adapter/` (écrasé) | `sowhen-lora-adapter-v6/` | v5 reste intact |

Préréglage `8gb` :
- longueur 2048, r 8, alpha 16 ;
- fichiers `train.2048.jsonl` et `eval.2048.jsonl`. Les exemples trop longs y perdent leurs extraits non cités, les plus longs d'abord. `data/sft/manifest.json` compte ceux qui ont été raccourcis ou écartés.

Le chat template est celui du tokenizer Instruct, le même que llama.cpp applique au serveur (`/apply-template` le montre, lignes de date comprises).

## Servir v6

1. Copier `sowhen-lora-adapter-v6.gguf` dans `sowhen-gguf\` de la machine de service.
2. Relancer le serveur llama.cpp avec cet adaptateur :
   ```powershell
   $env:SOWHEN_LORA = "sowhen-lora-adapter-v6.gguf"; .\start-llm.bat
   ```
   Avec Docker : `LORA_FILE=sowhen-lora-adapter-v6.gguf` dans `.env`.
3. Japonais : v6 est entraîné à répondre directement en japonais. Une fois l'évaluation concluante, activer `SOWHEN_JA_DIRECT=1` (variable d'environnement de l'API, ou `.env` pour Docker). Sans elle, la réponse est générée en français puis traduite, comme avec v5.

Revenir à v5 : retirer `SOWHEN_LORA` (ou `LORA_FILE`) et relancer.

Le jeu v6 suppose le routage corrigé de `sowhen/chat_gguf.py` : les questions anglaises et japonaises atteignent les routes secteur et fiche exacte, et le japonais direct reçoit l'historique. Une question anglaise coûte donc un appel de traduction court de plus. Tests hors ligne : `python -m pytest tests/test_routes.py`.

## Mesurer

L'évaluation passe par le vrai pipeline (`answer_one`). Elle note la sortie brute du modèle, avant les garde-fous : fuite « Sources », chiffres et noms absents des extraits, « je/nous » parlant pour le studio, erreur tu/vous, répétition de l'historique, copie d'extraits, langue. Elle note aussi les interventions du pipeline : message fixe, réponse retouchée, régénération.

```powershell
python -m sowhen.evaluate run --file data\sft\eval_questions.jsonl --tag v5 --ja-arm both   # avec v5 servi
python -m sowhen.evaluate run --file data\sft\eval_questions.jsonl --tag v6 --ja-arm both   # avec v6 servi
python -m sowhen.evaluate run --file data\sft\eval_questions.jsonl --tag base --no-lora     # modèle de base
python -m sowhen.evaluate compare v5 v6 base
```

`compare` écrit `runs/compare_v5_v6_base.md` : un tableau par langue, puis les réponses côte à côte. `--ja-arm both` mesure le japonais par les deux chemins (traduction et direct). Le chemin direct ne devient le défaut que s'il fait au moins aussi bien. Une mesure interrompue reprend avec `--resume`.

Garder v6 si sa sortie brute fait mieux que v5 et que le modèle de base sur les fuites, les chiffres, les noms, le registre et la répétition, sans perdre en bonne langue ni en fiche retrouvée.

## Reconstruire le jeu de données

Le jeu dépend de `documents.json` et des consignes de l'invite (`_STYLE`, invite système…). `build.py` vérifie leur empreinte et refuse d'assembler si l'une a changé : il faut alors recapturer les prompts et revalider les réponses.

```powershell
python -m sowhen.sft.seeds pool        # anciens fichiers -> data/sft/pool.jsonl
python -m sowhen.sft.seeds plan        # anciennes questions retenues, fiches à paraphraser
python -m sowhen.sft.seeds assemble    # data/sft/questions/*.jsonl -> seeds.jsonl
python -m sowhen.sft.capture tasks --round 0     # puis --round 1, 2 pour les conversations
# rédaction des réponses dans data/sft/answers/ (guide : data/sft/STYLE_GUIDE.md)
python -m sowhen.sft.validate data\sft\answers\batch_*.jsonl
# versions anglaises et japonaises
python -m sowhen.sft.seeds xlate                 # questions françaises validées -> data/sft/qwork/xlate_*.jsonl
# traduction des questions dans data/sft/questions/ (brief : data/sft/XLATE_BRIEF.md), puis assemble
python -m sowhen.sft.capture tasks --round 0 --lang en ja   # puis --round 1, 2 ; rédaction et validation comme en français
# seconde lecture (brief : data/sft/REVIEW_BRIEF.md)
python -m sowhen.sft.build
python -m sowhen.sft.review prepare              # lots data/sft/review/review_NN.jsonl
python -m sowhen.sft.review apply                # ou : apply review_18 pour un seul lot
python -m sowhen.sft.validate --dry-run data\sft\answers\review_fixes.jsonl   # puis sans --dry-run
python -m sowhen.sft.build
```

Les briefs des agents rédacteurs, traducteurs et relecteurs sont dans `data/sft/WRITER_BRIEF.md`, `XLATE_BRIEF.md` et `REVIEW_BRIEF.md`.

- **Capture** : `answer_one` tourne sans modèle. Chaque tâche contient le prompt exact qu'il enverrait. Les questions qui reçoivent un message fixe (hors périmètre, rôle, personne inconnue) sont écartées dans `fixed.jsonl`.
- **Validation** : chaque réponse est réinjectée comme sortie du modèle. Le texte final doit sortir inchangé de tous les garde-fous. S'y ajoutent des contrôles de forme : phrases, longueur, copie, registre, langue.
- **Assemblage** : découpage par famille (fiche, conversation, thème), sans aucune famille des deux côtés. Rendu par les fonctions de l'API, contrôle du masque, variante 2048, `manifest.json`.
- **Seconde lecture** : tout le jeu d'évaluation, toutes les réponses japonaises et 20 % du reste. Une correction rejetée par `validate` retire aussi l'ancienne réponse de `accepted.jsonl` : toujours passer `--dry-run` d'abord. `apply` sans argument réécrit `review_fixes.jsonl` et efface les corrections retouchées à la main.
- **Après un changement du pipeline** (routage, garde-fous) : recapturer les tâches dont le prompt change, avec les tours suivants de la même conversation. Les retirer d'abord de `accepted.jsonl`, puis :
  ```powershell
  python -m sowhen.sft.capture tasks --round 0 --retake runs\pre-routing\retake.txt   # puis --round 1, 2
  ```
  `--retake` lit un `task_id` par ligne. Les nouveaux lots, numérotés après les anciens, remplacent leurs tâches dans `validate`. Pour vérifier qu'aucune autre réponse n'a bougé : `python -m sowhen.sft.validate --dry-run data\sft\answers\accepted.jsonl`.
