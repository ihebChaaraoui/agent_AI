// Proxy de dev : /api/* -> API FastAPI locale.
// Le jeton est ajouté ici, côté serveur de dev, jamais dans le code du navigateur.
// Pas de CORS non plus : le navigateur ne parle qu'à localhost:4200.
const token = process.env.API_TOKEN || 'test123';

module.exports = {
  '/api': {
    target: process.env.API_TARGET || 'http://127.0.0.1:8000',
    changeOrigin: true,
    pathRewrite: { '^/api': '' },
    // Une réponse met ~45 s (pas de streaming) : on laisse de la marge.
    timeout: 180000,
    proxyTimeout: 180000,
    headers: { Authorization: `Bearer ${token}` },
    logLevel: 'warn',
  },
};
