# The Next.js web UI for myLLM lives in the parent project.

This directory is a placeholder. The interactive chat UI is part of the
parent Next.js app (see the project root). The FastAPI server in
``scripts/serve.py`` exposes a JSON + SSE API that the UI talks to.

If you want a standalone HTML UI, you can drop a static ``index.html``
here and serve it with any static file server, e.g.:

    python -m http.server --directory web/static 8080

Then point it at the API by setting ``VITE_API_URL=http://localhost:8000``
(or equivalent).
