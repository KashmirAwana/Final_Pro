// Override this on Vercel by setting VITE/NEXT-style env in build,
// or by editing this file before deploy. Default: same-origin (local FastAPI).
window.API_BASE = "";
window.API = (path) => (window.API_BASE || "") + path;
