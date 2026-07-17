# MemoryLens

**Know exactly why your AI remembered what it did.**

MemoryLens is an observability, testing, and safety dashboard built on top of [Supermemory](https://supermemory.ai) Local. It turns your memory layer from a black box into something you can trace, test, and trust.

Built for the Supermemory Local hackathon.

---

## The problem

AI apps built on a memory layer usually give you zero visibility into what's actually happening under the hood:

- **Why** did a query retrieve *this* memory and not another?
- Is retrieval quality quietly **degrading** as you add more data?
- Do you have **duplicate or conflicting** memories competing with each other?
- Is **personal data** — emails, phone numbers, card numbers — silently sitting inside your memory store, unprotected?

MemoryLens answers all four, live, against a real running Supermemory instance.

## What it does

| Module | What it's for |
|---|---|
| **Dashboard** | Health Score + Trust Score at a glance — retrieval accuracy, duplicates, PII exposure |
| **Retrieval Inspector** | Full trace of any query — memories retrieved, similarity scores, the exact context sent to the LLM, and a simulated response |
| **Memory Explorer** | Every memory stored, with live "synced to Supermemory" status |
| **Memory QA** | Write test cases (`query X should retrieve memory Y above similarity Z`) and run them like unit tests |
| **Regression Detection** | Compares your last two QA runs and flags anything that got worse |
| **Duplicate Detector** | Finds near-duplicate memories fighting each other for the same query |
| **PII Guard** | Scans every memory for emails, phones, card numbers, SSNs, and API keys — masked in the UI, redactable with one click, re-synced to Supermemory live |

## Real Supermemory integration — not a mock

Every memory added through MemoryLens is written to Supermemory Local via `POST /v3/documents`, tagged with a per-user `containerTag` for isolation. Every retrieval, QA test, and regression check calls Supermemory's real `POST /v4/search`. A live connectivity check drives a real-time **connected / offline** badge in the header — and if Supermemory ever goes unreachable, MemoryLens transparently falls back to a built-in TF-IDF engine so the demo never breaks, with every response tagged by which engine actually served it.

## Tech stack

- **Backend:** FastAPI + SQLite (MemoryLens's own metadata: users, QA tests, logs), JWT auth with bcrypt password hashing
- **Frontend:** Single-file vanilla JS + Tailwind CSS, Chart.js for the regression graph
- **Memory engine:** Supermemory Local

---

## Setup

### 1. Start Supermemory Local
```bash
npx supermemory local
```
This boots on `http://localhost:6767` and prints an API key on first run.

### 2. Configure the backend
Create a `.env` file inside `backend/`:
```env
SUPERMEMORY_BASE_URL=http://localhost:6767
SUPERMEMORY_API_KEY=sm_your_key_here
```

### 3. Install dependencies and run
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 4. Serve the frontend
```bash
python3 -m http.server 5500
```
Open `http://localhost:5500/index.html` in your browser.

> Note: don't use a live-reload dev server (like VS Code's Live Server) for the frontend — it watches the whole workspace including the backend's SQLite file, and will reload the page mid-use. A plain static server avoids this.

### 5. Try it out
1. Sign up for an account
2. Click **"+ load demo data"** to seed 8 sample memories (including two intentional PII exposures)
3. Explore each module from the sidebar

---

## Notes

- Auth is MemoryLens's own layer (JWT, 7-day expiry, bcrypt password hashing) — separate from the Supermemory API key, which authenticates the backend to Supermemory itself.
- Duplicate detection runs on MemoryLens's own TF-IDF engine over locally-cached memory content, since Supermemory doesn't expose a pairwise-duplicate endpoint — an intentional value-add layer on top, not a gap in the integration.
- `JWT_SECRET` is auto-generated on first run and persisted to `.jwt_secret` so backend restarts don't invalidate active sessions.
- CORS is wide open (`allow_origins=["*"]`) for hackathon convenience — tighten before shipping this anywhere real.

---