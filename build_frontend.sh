#!/usr/bin/env bash
# Vercel build step — injects API_BASE from env into static/config.js.
# Set API_BASE in the Vercel project env, e.g. https://scholargraph-api.onrender.com
set -euo pipefail

API_BASE="${API_BASE:-}"
cat > static/config.js <<EOF
window.API_BASE = "${API_BASE}";
window.API = (path) => (window.API_BASE || "") + path;
EOF

echo "Wrote static/config.js with API_BASE='${API_BASE}'"
