# SoWhen? — interface de chat (Angular 22)

Page de chat aux couleurs de sowhen.fr, branchée sur l'API `POST /chat` (RAG + LoRA), avec dictée vocale.

## Lancer en local

1. Serveur llama.cpp sur `:8091` puis l'API sur `:8000` (`..\start.bat`).
2. Dans ce dossier :

```powershell
npm install        # une seule fois
npm start          # http://localhost:4200
```

Le serveur de dev proxifie `/api/*` vers `http://127.0.0.1:8000` (`proxy.conf.js`) et y ajoute
l'en-tête `Authorization: Bearer …`. Le jeton n'est donc jamais dans le code du navigateur et
il n'y a pas de CORS à configurer.

| Variable | Défaut | Rôle |
|---|---|---|
| `API_TOKEN` | `test123` | jeton envoyé à l'API (le même que celui de l'API) |
| `API_TARGET` | `http://127.0.0.1:8000` | adresse de l'API |

```powershell
$env:API_TOKEN = "mon-jeton"; npm start
```

## Dictée vocale

Bouton micro = Web Speech API du navigateur (fr-FR) : le texte dicté remplit le champ, tu relis puis tu envoies.
Chrome et Edge (connexion internet requise, l'audio est traité par le navigateur), Safari ; pas Firefox.

## Production

`npm run build` produit `dist/web/browser`. Il faut servir ces fichiers et faire suivre `/api/*` vers l'API
en ajoutant le jeton côté serveur, par exemple dans `deploy/Caddyfile`
(`handle_path /api/* { reverse_proxy api:8000 { header_up Authorization "Bearer {env.API_TOKEN}" } }`
et `file_server` pour le reste). Non configuré ici.
