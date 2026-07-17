"""
MemoryLens Backend — Observability, Testing & Optimization Platform for Supermemory Local
Single-file FastAPI app. SQLite storage (for MemoryLens's own metadata: users, QA tests,
retrieval logs, regression/duplicate history) + real Supermemory Local as the memory/retrieval
engine being observed.

Setup:
    1. Start Supermemory Local (in a separate terminal):
         npx supermemory local
       It boots on http://localhost:6767 and prints an API key on first boot.

    2. Point MemoryLens at it — create a .env file next to this one:
         SUPERMEMORY_BASE_URL=http://localhost:6767
         SUPERMEMORY_API_KEY=sm_...      # the key printed by `supermemory local`

    3. Run the backend:
         pip install -r requirements.txt
         uvicorn main:app --reload --port 8000

How the integration works:
    - Every memory added through MemoryLens (POST /api/memories, or the demo seeder) is
      written to Supermemory via POST /v3/documents, tagged with a per-user containerTag
      so each MemoryLens account has its own isolated memory space in Supermemory.
    - Every retrieval traced in the Retrieval Inspector, every Memory QA test run, and
      every regression check calls Supermemory's real POST /v4/search endpoint — so what
      you see in MemoryLens is exactly what Supermemory Local would return to your app.
    - If Supermemory Local isn't reachable (e.g. you're just poking at the UI), MemoryLens
      transparently falls back to a small built-in TF-IDF similarity engine so the demo
      still works end-to-end. Every response includes which engine served it.

Env vars (read from the environment, or from a .env file in this folder):
    SUPERMEMORY_BASE_URL   default: http://localhost:6767  (Supermemory Local's default port)
    SUPERMEMORY_API_KEY    required to talk to Supermemory (printed on `supermemory local` boot)
    JWT_SECRET              secret used to sign auth tokens. If not set, one is generated on
                             first run and saved to .jwt_secret next to this file, so it
                             survives `uvicorn --reload` restarts and doesn't silently log
                             everyone out.
"""

import os
import re
import math
import time
import sqlite3
import secrets
import string
from datetime import datetime, timedelta
from typing import Optional, List

# Load variables from a .env file in this folder into the process environment.
# Without this, values written to .env are NEVER picked up by os.environ —
# FastAPI/uvicorn do not read .env files on their own.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed — env vars still work if exported in the shell

import bcrypt
import jwt
from fastapi import FastAPI, Depends, HTTPException, status, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field

try:
    import requests
except ImportError:  # requests is optional, only needed for real Supermemory calls
    requests = None

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

DB_PATH = os.path.join(os.path.dirname(__file__), "memorylens.db")

# JWT_SECRET must stay stable across restarts, or every `uvicorn --reload` reload
# (which happens on every file save) silently invalidates every logged-in session.
# If it's not set via env/`.env`, generate one ONCE and persist it to disk.
_JWT_SECRET_FILE = os.path.join(os.path.dirname(__file__), ".jwt_secret")


def _load_or_create_jwt_secret() -> str:
    env_secret = os.environ.get("JWT_SECRET")
    if env_secret:
        return env_secret
    if os.path.exists(_JWT_SECRET_FILE):
        with open(_JWT_SECRET_FILE, "r") as f:
            existing = f.read().strip()
            if existing:
                return existing
    new_secret = secrets.token_hex(32)
    try:
        with open(_JWT_SECRET_FILE, "w") as f:
            f.write(new_secret)
    except OSError:
        pass  # if we can't persist it, at least this process instance stays consistent
    return new_secret


JWT_SECRET = _load_or_create_jwt_secret()
JWT_ALGO = "HS256"
JWT_EXP_HOURS = 24 * 7

SUPERMEMORY_BASE_URL = os.environ.get("SUPERMEMORY_BASE_URL", "http://localhost:6767").rstrip("/")
SUPERMEMORY_API_KEY = os.environ.get("SUPERMEMORY_API_KEY", "")
SUPERMEMORY_SEARCH_MODE = os.environ.get("SUPERMEMORY_SEARCH_MODE", "hybrid")  # "hybrid" or "memories"

DUPLICATE_THRESHOLD = 0.75  # cosine similarity above which two memories are flagged

# --------------------------------------------------------------------------
# App setup
# --------------------------------------------------------------------------

app = FastAPI(title="MemoryLens API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    conn = get_db()
    c = conn.cursor()
    c.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            org TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            source TEXT,
            tags TEXT,
            supermemory_id TEXT,
            supermemory_status TEXT DEFAULT 'not_synced',
            created_at TEXT NOT NULL,
            last_retrieved_at TEXT,
            retrieval_count INTEGER DEFAULT 0,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS retrieval_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            query TEXT NOT NULL,
            results_json TEXT NOT NULL,
            latency_ms INTEGER,
            engine TEXT DEFAULT 'supermemory',
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS qa_tests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            query TEXT NOT NULL,
            expected_title TEXT NOT NULL,
            min_similarity REAL NOT NULL DEFAULT 0.7,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS qa_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            results_json TEXT NOT NULL,
            passed INTEGER NOT NULL,
            failed INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS duplicate_pairs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            memory_id_a INTEGER NOT NULL,
            memory_id_b INTEGER NOT NULL,
            similarity REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS pii_flags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            memory_id INTEGER NOT NULL,
            pii_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            masked_value TEXT NOT NULL,
            match_start INTEGER NOT NULL,
            match_end INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id),
            FOREIGN KEY (memory_id) REFERENCES memories(id)
        );
        """
    )
    conn.commit()
    conn.close()


def migrate_db():
    """Adds new columns/tables to pre-existing memorylens.db files without wiping data."""
    conn = get_db()
    cols = [r["name"] for r in conn.execute("PRAGMA table_info(memories)").fetchall()]
    if "supermemory_id" not in cols:
        conn.execute("ALTER TABLE memories ADD COLUMN supermemory_id TEXT")
    if "supermemory_status" not in cols:
        conn.execute("ALTER TABLE memories ADD COLUMN supermemory_status TEXT DEFAULT 'not_synced'")
    log_cols = [r["name"] for r in conn.execute("PRAGMA table_info(retrieval_logs)").fetchall()]
    if "engine" not in log_cols:
        conn.execute("ALTER TABLE retrieval_logs ADD COLUMN engine TEXT DEFAULT 'supermemory'")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS pii_flags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            memory_id INTEGER NOT NULL,
            pii_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            masked_value TEXT NOT NULL,
            match_start INTEGER NOT NULL,
            match_end INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id),
            FOREIGN KEY (memory_id) REFERENCES memories(id)
        )
        """
    )
    conn.commit()
    conn.close()


init_db()
migrate_db()

# --------------------------------------------------------------------------
# Auth helpers
# --------------------------------------------------------------------------


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), password_hash.encode())
    except ValueError:
        return False


def create_token(user_id: int, email: str) -> str:
    payload = {
        "sub": str(user_id),
        "email": email,
        "exp": datetime.utcnow() + timedelta(hours=JWT_EXP_HOURS),
        "iat": datetime.utcnow(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGO)


def get_current_user(authorization: Optional[str] = Header(None)) -> sqlite3.Row:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
    token = authorization.split(" ", 1)[1]
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGO])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired, please log in again")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE id = ?", (int(payload["sub"]),)).fetchone()
    conn.close()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user


# --------------------------------------------------------------------------
# Supermemory Local client
# Real integration against the Memory API: POST /v3/documents to ingest,
# POST /v4/search to retrieve. Docs: https://supermemory.ai/docs
# --------------------------------------------------------------------------


def container_tag(user_id: int) -> str:
    """Every MemoryLens account gets its own isolated space in Supermemory."""
    return f"memorylens_user_{user_id}"


def _supermemory_headers() -> dict:
    headers = {"Content-Type": "application/json"}
    if SUPERMEMORY_API_KEY:
        headers["Authorization"] = f"Bearer {SUPERMEMORY_API_KEY}"
    return headers


def supermemory_available() -> bool:
    """True if Supermemory is *configured* (base URL set, requests installed).
    This does NOT mean it's actually reachable — use is_supermemory_reachable() for that."""
    return bool(SUPERMEMORY_BASE_URL) and requests is not None


def is_supermemory_reachable(timeout: float = 3.0) -> bool:
    """Real connectivity probe. A 2xx/4xx response still proves the server is up
    (some builds reject GET on this route, or require auth) — only a connection
    failure or 5xx means it's actually unreachable."""
    if not supermemory_available():
        return False
    try:
        resp = requests.get(f"{SUPERMEMORY_BASE_URL}/v3/documents/list", headers=_supermemory_headers(), timeout=timeout)
        return resp.status_code < 500
    except Exception:
        return False


def supermemory_add_document(user_id: int, memory_id: int, title: str, content: str, source: str, tags: str):
    """Pushes a memory into Supermemory Local as a document (POST /v3/documents).
    Supermemory automatically chunks it into searchable memories. Returns the
    Supermemory document id, or None if the call failed / Supermemory is offline.
    """
    if not supermemory_available():
        return None, "supermemory_unreachable"
    try:
        resp = requests.post(
            f"{SUPERMEMORY_BASE_URL}/v3/documents",
            json={
                "content": f"{title}\n\n{content}",
                "customId": f"memorylens_mem_{memory_id}",
                "containerTags": [container_tag(user_id)],
                "metadata": {
                    "title": title,
                    "source": source or "manual",
                    "tags": tags or "",
                    "memorylens_id": memory_id,
                },
            },
            headers=_supermemory_headers(),
            timeout=8,
        )
        if resp.ok:
            data = resp.json()
            return data.get("id") or data.get("documentId"), "synced"
        return None, f"supermemory_error_{resp.status_code}"
    except Exception:
        return None, "supermemory_unreachable"


def supermemory_delete_document(supermemory_id: str):
    if not supermemory_id or not supermemory_available():
        return
    try:
        requests.delete(
            f"{SUPERMEMORY_BASE_URL}/v3/documents/{supermemory_id}",
            headers=_supermemory_headers(),
            timeout=8,
        )
    except Exception:
        pass  # best-effort cleanup; local record is deleted regardless


def supermemory_remote_search(query: str, user_id: int, top_k: int = 5, threshold: float = 0.1):
    """Calls Supermemory Local's real POST /v4/search endpoint.
    Returns (results, engine) where engine is "supermemory" on success, or
    None on failure so the caller can fall back to the local engine.
    """
    if not supermemory_available():
        return None
    try:
        resp = requests.post(
            f"{SUPERMEMORY_BASE_URL}/v4/search",
            json={
                "q": query,
                "containerTag": container_tag(user_id),
                "searchMode": SUPERMEMORY_SEARCH_MODE,
                "limit": top_k,
                "threshold": threshold,
            },
            headers=_supermemory_headers(),
            timeout=8,
        )
        if not resp.ok:
            return None
        data = resp.json()
        results = []
        for r in data.get("results", []):
            metadata = r.get("metadata") or {}
            text = r.get("memory") or r.get("chunk") or ""
            results.append(
                {
                    "memory_id": metadata.get("memorylens_id"),
                    "supermemory_id": r.get("id"),
                    "title": metadata.get("title", "untitled memory"),
                    "source": metadata.get("source", "supermemory"),
                    "snippet": text[:220] + ("…" if len(text) > 220 else ""),
                    "similarity": round(float(r.get("similarity", 0)), 4),
                }
            )
        return results
    except Exception:
        return None


# --------------------------------------------------------------------------
# Offline fallback engine — a transparent TF-IDF + cosine similarity
# implementation, used ONLY when Supermemory Local isn't reachable, so the
# UI still has something to show. Every response marks which engine served it.
# --------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> List[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def term_freq(tokens: List[str]) -> dict:
    tf = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    return tf


def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    common = set(vec_a.keys()) & set(vec_b.keys())
    dot = sum(vec_a[t] * vec_b[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def local_search(query: str, memories: List[sqlite3.Row], top_k: int = 5) -> List[dict]:
    """Offline stand-in for Supermemory, used only when it's unreachable."""
    query_tf = term_freq(tokenize(query))
    scored = []
    for m in memories:
        doc_tf = term_freq(tokenize(m["title"] + " " + m["content"]))
        score = cosine_similarity(query_tf, doc_tf)
        scored.append(
            {
                "memory_id": m["id"],
                "supermemory_id": m["supermemory_id"],
                "title": m["title"],
                "source": m["source"],
                "snippet": (m["content"][:220] + "…") if len(m["content"]) > 220 else m["content"],
                "similarity": round(score, 4),
            }
        )
    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored[:top_k]


def supermemory_search(query: str, user_id: int, top_k: int = 5):
    """Search Supermemory Local; transparently fall back to the offline engine
    if it's not reachable. Returns (results, engine_used)."""
    remote = supermemory_remote_search(query, user_id, top_k)
    if remote is not None:
        return remote, "supermemory"

    conn = get_db()
    memories = conn.execute("SELECT * FROM memories WHERE user_id = ?", (user_id,)).fetchall()
    conn.close()
    return local_search(query, memories, top_k), "offline_fallback"


# --------------------------------------------------------------------------
# PII Guard — scans memory content for personal data before/after it lands
# in Supermemory, so sensitive values don't silently get stored and recalled
# without anyone noticing. Pattern-based on purpose (no third-party NER
# service needed, keeps everything local and dependency-free).
# --------------------------------------------------------------------------

PII_PATTERNS = [
    # (type, severity, compiled regex)
    ("email", "medium", re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")),
    ("credit_card", "high", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("ssn", "high", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("api_key", "high", re.compile(r"\b(sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,})\b")),
    ("phone", "medium", re.compile(
        r"(?<!\d)(\+?91[-.\s]?)?[6-9]\d{4}[-.\s]?\d{5}(?!\d)"          # Indian mobile: +91 98765 43210
        r"|(?<!\d)(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)"  # US-style: (555) 123-4567
    )),
    ("ip_address", "low", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]


def mask_value(pii_type: str, value: str) -> str:
    """Never surface the full sensitive value, even in MemoryLens's own UI —
    show just enough to identify it."""
    if pii_type == "email":
        name, _, domain = value.partition("@")
        return (name[:2] if len(name) > 2 else name[:1]) + "***@" + domain
    if pii_type == "credit_card":
        digits = re.sub(r"\D", "", value)
        return "•••• •••• •••• " + digits[-4:] if len(digits) >= 4 else "••••"
    if pii_type == "ssn":
        return "***-**-" + value[-4:]
    if pii_type == "api_key":
        return value[:6] + "…" + value[-4:]
    if pii_type == "phone":
        digits = re.sub(r"\D", "", value)
        return "(***) ***-" + digits[-4:] if len(digits) >= 4 else "***"
    return value[:3] + "***"


def scan_text_for_pii(text: str):
    """Returns a list of {type, severity, masked_value, start, end} matches."""
    findings = []
    for pii_type, severity, pattern in PII_PATTERNS:
        for m in pattern.finditer(text or ""):
            findings.append(
                {
                    "type": pii_type,
                    "severity": severity,
                    "masked_value": mask_value(pii_type, m.group(0)),
                    "start": m.start(),
                    "end": m.end(),
                }
            )
    return findings


def run_pii_scan_for_memory(conn: sqlite3.Connection, user_id: int, memory_id: int, title: str, content: str):
    """Scans one memory and inserts fresh flags. Clears any previously open
    flags for this memory first so re-scanning after an edit doesn't duplicate."""
    conn.execute("DELETE FROM pii_flags WHERE memory_id = ? AND status = 'open'", (memory_id,))
    findings = scan_text_for_pii(title + " " + content)
    for f in findings:
        conn.execute(
            "INSERT INTO pii_flags (user_id, memory_id, pii_type, severity, masked_value, match_start, match_end, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)",
            (user_id, memory_id, f["type"], f["severity"], f["masked_value"], f["start"], f["end"], datetime.utcnow().isoformat()),
        )
    return len(findings)


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------


class SignupRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)
    org: Optional[str] = None


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class MemoryCreate(BaseModel):
    title: str
    content: str
    source: Optional[str] = "manual"
    tags: Optional[str] = ""


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 5


class QATestCreate(BaseModel):
    query: str
    expected_title: str
    min_similarity: float = 0.7


class DuplicateResolve(BaseModel):
    action: str  # "merge" | "ignore" | "delete"


class PIIResolve(BaseModel):
    action: str  # "redact" | "acknowledge" | "delete_memory"


# --------------------------------------------------------------------------
# Auth routes
# --------------------------------------------------------------------------


@app.post("/api/auth/signup")
def signup(body: SignupRequest):
    conn = get_db()
    existing = conn.execute("SELECT id FROM users WHERE email = ?", (body.email,)).fetchone()
    if existing:
        conn.close()
        raise HTTPException(status_code=400, detail="An account with this email already exists")

    cur = conn.execute(
        "INSERT INTO users (name, email, password_hash, org, created_at) VALUES (?, ?, ?, ?, ?)",
        (body.name, body.email, hash_password(body.password), body.org, datetime.utcnow().isoformat()),
    )
    conn.commit()
    user_id = cur.lastrowid
    conn.close()

    token = create_token(user_id, body.email)
    return {"token": token, "user": {"id": user_id, "name": body.name, "email": body.email, "org": body.org}}


@app.post("/api/auth/login")
def login(body: LoginRequest):
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE email = ?", (body.email,)).fetchone()
    conn.close()
    if not user or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect email or password")

    token = create_token(user["id"], user["email"])
    return {
        "token": token,
        "user": {"id": user["id"], "name": user["name"], "email": user["email"], "org": user["org"]},
    }


@app.get("/api/me")
def me(user: sqlite3.Row = Depends(get_current_user)):
    return {"id": user["id"], "name": user["name"], "email": user["email"], "org": user["org"]}


# --------------------------------------------------------------------------
# Memories
# --------------------------------------------------------------------------


@app.get("/api/memories")
def list_memories(user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM memories WHERE user_id = ? ORDER BY created_at DESC", (user["id"],)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/api/memories")
def create_memory(body: MemoryCreate, user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO memories (user_id, title, content, source, tags, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user["id"], body.title, body.content, body.source, body.tags, datetime.utcnow().isoformat()),
    )
    conn.commit()
    mem_id = cur.lastrowid

    supermemory_id, status_ = supermemory_add_document(user["id"], mem_id, body.title, body.content, body.source, body.tags)
    conn.execute("UPDATE memories SET supermemory_id = ?, supermemory_status = ? WHERE id = ?", (supermemory_id, status_, mem_id))
    pii_count = run_pii_scan_for_memory(conn, user["id"], mem_id, body.title, body.content)
    conn.commit()
    conn.close()

    return {"id": mem_id, "supermemory_id": supermemory_id, "supermemory_status": status_, "pii_flags_found": pii_count, **body.model_dump()}


@app.delete("/api/memories/{memory_id}")
def delete_memory(memory_id: int, user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    row = conn.execute("SELECT supermemory_id FROM memories WHERE id = ? AND user_id = ?", (memory_id, user["id"])).fetchone()
    if row and row["supermemory_id"]:
        supermemory_delete_document(row["supermemory_id"])
    conn.execute("DELETE FROM memories WHERE id = ? AND user_id = ?", (memory_id, user["id"]))
    conn.execute("DELETE FROM pii_flags WHERE memory_id = ?", (memory_id,))
    conn.commit()
    conn.close()
    return {"deleted": memory_id}


@app.post("/api/memories/seed")
def seed_demo_memories(user: sqlite3.Row = Depends(get_current_user)):
    """Loads a small demo corpus into both MemoryLens and Supermemory Local so
    the dashboard isn't empty on first login. Includes a couple of memories
    with realistic-looking PII so the PII Guard module has something to catch."""
    demo = [
        ("RefundPolicy.pdf", "Our refund policy allows customers to request a full refund within 30 days of purchase, provided the product is unused and in original packaging. Refunds are processed within 5-7 business days.", "policy"),
        ("OldRefundPolicy.pdf", "Refunds are only available within 14 days of purchase. Store credit is issued instead of cash refunds for opened items.", "policy"),
        ("EmployeeHandbook.pdf", "This handbook covers company policies including leave, code of conduct, refund escalation procedures, and workplace safety.", "hr"),
        ("EmployeeGuide.pdf", "This guide covers company policies including leave, conduct, escalation of customer refund requests, and workplace safety rules.", "hr"),
        ("OnboardingSteps.md", "New engineers should set up their dev environment, request repo access, and complete the security training module in week one.", "engineering"),
        ("APIRateLimits.md", "The public API allows 100 requests per minute per API key. Exceeding this returns a 429 status with a Retry-After header.", "engineering"),
        ("SupportChat_4521.txt", "Customer said their order never arrived. Contact them at priya.sharma@example.com or +91 98765 43210 to arrange a reshipment.", "support"),
        ("PaymentIssue_Ticket882.txt", "Customer reported a duplicate charge on card 4539 1488 0343 6467. Refund was issued to the same card within 3 business days.", "support"),
    ]
    conn = get_db()
    synced = 0
    for title, content, source in demo:
        cur = conn.execute(
            "INSERT INTO memories (user_id, title, content, source, tags, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (user["id"], title, content, source, source, datetime.utcnow().isoformat()),
        )
        mem_id = cur.lastrowid
        supermemory_id, status_ = supermemory_add_document(user["id"], mem_id, title, content, source, source)
        conn.execute("UPDATE memories SET supermemory_id = ?, supermemory_status = ? WHERE id = ?", (supermemory_id, status_, mem_id))
        run_pii_scan_for_memory(conn, user["id"], mem_id, title, content)
        if status_ == "synced":
            synced += 1
    conn.commit()
    conn.close()
    return {"seeded": len(demo), "synced_to_supermemory": synced, "supermemory_reachable": is_supermemory_reachable()}


# --------------------------------------------------------------------------
# Retrieval Inspector
# --------------------------------------------------------------------------


@app.post("/api/retrieve")
def retrieve(body: RetrieveRequest, user: sqlite3.Row = Depends(get_current_user)):
    start = time.time()
    results, engine = supermemory_search(body.query, user["id"], body.top_k)
    latency_ms = int((time.time() - start) * 1000)

    conn = get_db()
    for r in results:
        if r.get("memory_id"):
            conn.execute(
                "UPDATE memories SET retrieval_count = retrieval_count + 1, last_retrieved_at = ? WHERE id = ?",
                (datetime.utcnow().isoformat(), r["memory_id"]),
            )
    import json as _json

    conn.execute(
        "INSERT INTO retrieval_logs (user_id, query, results_json, latency_ms, engine, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user["id"], body.query, _json.dumps(results), latency_ms, engine, datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()

    context = "\n\n".join(f"[{r['title']}] {r['snippet']}" for r in results if r["similarity"] > 0.05)
    simulated_answer = (
        f"Based on {len([r for r in results if r['similarity'] > 0.3])} relevant memories, "
        f"here is what I found for: \"{body.query}\""
        if results and results[0]["similarity"] > 0.3
        else "No sufficiently similar memory was found for this query."
    )

    return {
        "query": body.query,
        "results": results,
        "context_sent_to_llm": context,
        "simulated_response": simulated_answer,
        "latency_ms": latency_ms,
        "engine": engine,  # "supermemory" or "offline_fallback"
    }


@app.get("/api/retrieval-logs")
def retrieval_logs(user: sqlite3.Row = Depends(get_current_user), limit: int = 25):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM retrieval_logs WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
        (user["id"], limit),
    ).fetchall()
    conn.close()
    import json as _json

    return [
        {
            "id": r["id"],
            "query": r["query"],
            "results": _json.loads(r["results_json"]),
            "latency_ms": r["latency_ms"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


# --------------------------------------------------------------------------
# Memory QA
# --------------------------------------------------------------------------


@app.get("/api/qa/tests")
def list_qa_tests(user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    rows = conn.execute("SELECT * FROM qa_tests WHERE user_id = ? ORDER BY created_at DESC", (user["id"],)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/api/qa/tests")
def create_qa_test(body: QATestCreate, user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO qa_tests (user_id, query, expected_title, min_similarity, created_at) VALUES (?, ?, ?, ?, ?)",
        (user["id"], body.query, body.expected_title, body.min_similarity, datetime.utcnow().isoformat()),
    )
    conn.commit()
    test_id = cur.lastrowid
    conn.close()
    return {"id": test_id, **body.model_dump()}


@app.delete("/api/qa/tests/{test_id}")
def delete_qa_test(test_id: int, user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    conn.execute("DELETE FROM qa_tests WHERE id = ? AND user_id = ?", (test_id, user["id"]))
    conn.commit()
    conn.close()
    return {"deleted": test_id}


@app.post("/api/qa/run")
def run_qa(user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    tests = conn.execute("SELECT * FROM qa_tests WHERE user_id = ?", (user["id"],)).fetchall()
    conn.close()

    results = []
    passed = 0
    for t in tests:
        retrieved, engine = supermemory_search(t["query"], user["id"], top_k=1)
        top = retrieved[0] if retrieved else None
        ok = bool(top) and top["title"] == t["expected_title"] and top["similarity"] >= t["min_similarity"]
        if ok:
            passed += 1
        results.append(
            {
                "test_id": t["id"],
                "query": t["query"],
                "expected_title": t["expected_title"],
                "min_similarity": t["min_similarity"],
                "retrieved_title": top["title"] if top else None,
                "retrieved_similarity": top["similarity"] if top else 0,
                "engine": engine,
                "passed": ok,
                "failure_reason": None
                if ok
                else (
                    "No memory retrieved"
                    if not top
                    else "Wrong memory retrieved"
                    if top["title"] != t["expected_title"]
                    else "Similarity below threshold"
                ),
            }
        )

    import json as _json

    conn = get_db()
    conn.execute(
        "INSERT INTO qa_runs (user_id, results_json, passed, failed, created_at) VALUES (?, ?, ?, ?, ?)",
        (user["id"], _json.dumps(results), passed, len(tests) - passed, datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()

    return {"total": len(tests), "passed": passed, "failed": len(tests) - passed, "results": results}


@app.get("/api/qa/runs")
def qa_runs(user: sqlite3.Row = Depends(get_current_user), limit: int = 10):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM qa_runs WHERE user_id = ? ORDER BY created_at DESC LIMIT ?", (user["id"], limit)
    ).fetchall()
    conn.close()
    import json as _json

    return [
        {
            "id": r["id"],
            "passed": r["passed"],
            "failed": r["failed"],
            "results": _json.loads(r["results_json"]),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


# --------------------------------------------------------------------------
# Regression Detection
# --------------------------------------------------------------------------


@app.post("/api/regression/check")
def check_regression(user: sqlite3.Row = Depends(get_current_user)):
    import json as _json

    conn = get_db()
    runs = conn.execute(
        "SELECT * FROM qa_runs WHERE user_id = ? ORDER BY created_at DESC LIMIT 2", (user["id"],)
    ).fetchall()
    conn.close()

    if len(runs) < 2:
        return {"has_previous_run": False, "regressions": []}

    current = _json.loads(runs[0]["results_json"])
    previous = _json.loads(runs[1]["results_json"])
    prev_by_query = {r["query"]: r for r in previous}

    regressions = []
    for cur in current:
        prev = prev_by_query.get(cur["query"])
        if not prev:
            continue
        similarity_dropped = cur["retrieved_similarity"] < prev["retrieved_similarity"] - 0.05
        result_changed = cur["retrieved_title"] != prev["retrieved_title"]
        newly_failing = prev["passed"] and not cur["passed"]
        if newly_failing or (result_changed and cur["retrieved_title"]):
            regressions.append(
                {
                    "query": cur["query"],
                    "previous_title": prev["retrieved_title"],
                    "previous_similarity": prev["retrieved_similarity"],
                    "current_title": cur["retrieved_title"],
                    "current_similarity": cur["retrieved_similarity"],
                    "similarity_dropped": similarity_dropped,
                    "result_changed": result_changed,
                    "reason": (
                        f'"{cur["retrieved_title"]}" is now outranking "{prev["retrieved_title"]}"'
                        if result_changed and cur["retrieved_title"] and prev["retrieved_title"]
                        else "Retrieval similarity dropped below the previous run"
                    ),
                }
            )

    return {
        "has_previous_run": True,
        "previous_run_at": runs[1]["created_at"],
        "current_run_at": runs[0]["created_at"],
        "regressions": regressions,
    }


@app.get("/api/regression/history")
def regression_history(user: sqlite3.Row = Depends(get_current_user)):
    import json as _json

    conn = get_db()
    runs = conn.execute(
        "SELECT * FROM qa_runs WHERE user_id = ? ORDER BY created_at ASC", (user["id"],)
    ).fetchall()
    conn.close()
    return [
        {"id": r["id"], "passed": r["passed"], "failed": r["failed"], "created_at": r["created_at"]}
        for r in runs
    ]


# --------------------------------------------------------------------------
# Duplicate Detector
# --------------------------------------------------------------------------


@app.post("/api/duplicates/scan")
def scan_duplicates(user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    memories = conn.execute("SELECT * FROM memories WHERE user_id = ?", (user["id"],)).fetchall()
    conn.execute("DELETE FROM duplicate_pairs WHERE user_id = ? AND status = 'open'", (user["id"],))

    vectors = {m["id"]: term_freq(tokenize(m["title"] + " " + m["content"])) for m in memories}
    found = []
    ids = list(vectors.keys())
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            sim = cosine_similarity(vectors[ids[i]], vectors[ids[j]])
            if sim >= DUPLICATE_THRESHOLD:
                conn.execute(
                    "INSERT INTO duplicate_pairs (user_id, memory_id_a, memory_id_b, similarity, status, created_at) VALUES (?, ?, ?, ?, 'open', ?)",
                    (user["id"], ids[i], ids[j], round(sim, 4), datetime.utcnow().isoformat()),
                )
                found.append({"memory_id_a": ids[i], "memory_id_b": ids[j], "similarity": round(sim, 4)})
    conn.commit()
    conn.close()
    return {"pairs_found": len(found), "pairs": found}


@app.get("/api/duplicates")
def list_duplicates(user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    rows = conn.execute(
        """
        SELECT dp.*, ma.title as title_a, mb.title as title_b
        FROM duplicate_pairs dp
        JOIN memories ma ON ma.id = dp.memory_id_a
        JOIN memories mb ON mb.id = dp.memory_id_b
        WHERE dp.user_id = ?
        ORDER BY dp.similarity DESC
        """,
        (user["id"],),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/api/duplicates/{pair_id}/resolve")
def resolve_duplicate(pair_id: int, body: DuplicateResolve, user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    pair = conn.execute(
        "SELECT * FROM duplicate_pairs WHERE id = ? AND user_id = ?", (pair_id, user["id"])
    ).fetchone()
    if not pair:
        conn.close()
        raise HTTPException(status_code=404, detail="Duplicate pair not found")

    if body.action == "delete":
        conn.execute("DELETE FROM memories WHERE id = ?", (pair["memory_id_b"],))
        conn.execute("UPDATE duplicate_pairs SET status = 'resolved' WHERE id = ?", (pair_id,))
    elif body.action == "merge":
        a = conn.execute("SELECT * FROM memories WHERE id = ?", (pair["memory_id_a"],)).fetchone()
        b = conn.execute("SELECT * FROM memories WHERE id = ?", (pair["memory_id_b"],)).fetchone()
        if a and b:
            merged_content = a["content"] + "\n\n" + b["content"]
            conn.execute("UPDATE memories SET content = ? WHERE id = ?", (merged_content, a["id"]))
            conn.execute("DELETE FROM memories WHERE id = ?", (b["id"],))
        conn.execute("UPDATE duplicate_pairs SET status = 'resolved' WHERE id = ?", (pair_id,))
    else:  # ignore
        conn.execute("UPDATE duplicate_pairs SET status = 'ignored' WHERE id = ?", (pair_id,))

    conn.commit()
    conn.close()
    return {"pair_id": pair_id, "action": body.action}


# --------------------------------------------------------------------------
# PII Guard
# --------------------------------------------------------------------------


@app.post("/api/pii/scan")
def scan_all_pii(user: sqlite3.Row = Depends(get_current_user)):
    """Re-scans every stored memory for PII and refreshes open flags."""
    conn = get_db()
    memories = conn.execute("SELECT * FROM memories WHERE user_id = ?", (user["id"],)).fetchall()
    total_findings = 0
    memories_flagged = 0
    for m in memories:
        count = run_pii_scan_for_memory(conn, user["id"], m["id"], m["title"], m["content"])
        total_findings += count
        if count > 0:
            memories_flagged += 1
    conn.commit()
    conn.close()
    return {"memories_scanned": len(memories), "memories_flagged": memories_flagged, "flags_found": total_findings}


@app.get("/api/pii/flags")
def list_pii_flags(user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    rows = conn.execute(
        """
        SELECT pf.*, m.title as memory_title
        FROM pii_flags pf
        JOIN memories m ON m.id = pf.memory_id
        WHERE pf.user_id = ? AND pf.status = 'open'
        ORDER BY
            CASE pf.severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END,
            pf.created_at DESC
        """,
        (user["id"],),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/api/pii/flags/{flag_id}/resolve")
def resolve_pii_flag(flag_id: int, body: PIIResolve, user: sqlite3.Row = Depends(get_current_user)):
    conn = get_db()
    flag = conn.execute("SELECT * FROM pii_flags WHERE id = ? AND user_id = ?", (flag_id, user["id"])).fetchone()
    if not flag:
        conn.close()
        raise HTTPException(status_code=404, detail="PII flag not found")

    if body.action == "acknowledge":
        conn.execute("UPDATE pii_flags SET status = 'acknowledged' WHERE id = ?", (flag_id,))

    elif body.action == "delete_memory":
        mem = conn.execute("SELECT * FROM memories WHERE id = ?", (flag["memory_id"],)).fetchone()
        if mem and mem["supermemory_id"]:
            supermemory_delete_document(mem["supermemory_id"])
        conn.execute("DELETE FROM memories WHERE id = ?", (flag["memory_id"],))
        conn.execute("UPDATE pii_flags SET status = 'resolved' WHERE memory_id = ?", (flag["memory_id"],))

    elif body.action == "redact":
        mem = conn.execute("SELECT * FROM memories WHERE id = ?", (flag["memory_id"],)).fetchone()
        if mem:
            content = mem["content"]
            # Re-locate the exact span in the *current* content (title+content was
            # scanned together, so offsets are relative to that combined string).
            combined = mem["title"] + " " + content
            start, end = flag["match_start"], flag["match_end"]
            redacted_combined = combined[:start] + f"[REDACTED_{flag['pii_type'].upper()}]" + combined[end:]
            new_content = redacted_combined[len(mem["title"]) + 1:]
            conn.execute("UPDATE memories SET content = ? WHERE id = ?", (new_content, mem["id"]))

            # Keep Supermemory in sync: the underlying document changed, so
            # delete the old one and re-ingest the redacted version.
            if mem["supermemory_id"]:
                supermemory_delete_document(mem["supermemory_id"])
            new_sm_id, status_ = supermemory_add_document(user["id"], mem["id"], mem["title"], new_content, mem["source"], mem["tags"])
            conn.execute("UPDATE memories SET supermemory_id = ?, supermemory_status = ? WHERE id = ?", (new_sm_id, status_, mem["id"]))

            conn.execute("UPDATE pii_flags SET status = 'resolved' WHERE id = ?", (flag_id,))
            # Remaining open flags on this memory may now point at stale offsets — rescan.
            run_pii_scan_for_memory(conn, user["id"], mem["id"], mem["title"], new_content)
    else:
        conn.close()
        raise HTTPException(status_code=400, detail="Unknown action")

    conn.commit()
    conn.close()
    return {"flag_id": flag_id, "action": body.action}


# --------------------------------------------------------------------------
# Dashboard
# --------------------------------------------------------------------------


@app.get("/api/dashboard/stats")
def dashboard_stats(user: sqlite3.Row = Depends(get_current_user)):
    import json as _json

    conn = get_db()
    total_memories = conn.execute(
        "SELECT COUNT(*) c FROM memories WHERE user_id = ?", (user["id"],)
    ).fetchone()["c"]

    latest_run = conn.execute(
        "SELECT * FROM qa_runs WHERE user_id = ? ORDER BY created_at DESC LIMIT 1", (user["id"],)
    ).fetchone()

    open_duplicates = conn.execute(
        "SELECT COUNT(*) c FROM duplicate_pairs WHERE user_id = ? AND status = 'open'", (user["id"],)
    ).fetchone()["c"]

    pii_rows = conn.execute(
        "SELECT severity, COUNT(*) c FROM pii_flags WHERE user_id = ? AND status = 'open' GROUP BY severity", (user["id"],)
    ).fetchall()
    pii_counts = {"high": 0, "medium": 0, "low": 0}
    for r in pii_rows:
        pii_counts[r["severity"]] = r["c"]
    open_pii_flags = sum(pii_counts.values())

    recent_logs = conn.execute(
        "SELECT * FROM retrieval_logs WHERE user_id = ? ORDER BY created_at DESC LIMIT 10", (user["id"],)
    ).fetchall()

    avg_latency = 0
    avg_similarity = 0.0
    if recent_logs:
        avg_latency = sum(r["latency_ms"] or 0 for r in recent_logs) // len(recent_logs)
        sims = []
        for r in recent_logs:
            results = _json.loads(r["results_json"])
            if results:
                sims.append(results[0]["similarity"])
        avg_similarity = round(sum(sims) / len(sims), 3) if sims else 0.0

    accuracy = None
    if latest_run:
        total = latest_run["passed"] + latest_run["failed"]
        accuracy = round(latest_run["passed"] / total, 3) if total else None

    health_score = 100
    if accuracy is not None:
        health_score -= int((1 - accuracy) * 40)
    health_score -= min(open_duplicates * 5, 20)
    health_score = max(0, min(100, health_score))

    trust_score = 100 - (pii_counts["high"] * 15) - (pii_counts["medium"] * 7) - (pii_counts["low"] * 2)
    trust_score = max(0, min(100, trust_score))

    conn.close()

    return {
        "health_score": health_score,
        "trust_score": trust_score,
        "total_memories": total_memories,
        "retrieval_accuracy": accuracy,
        "avg_similarity": avg_similarity,
        "avg_latency_ms": avg_latency,
        "open_duplicates": open_duplicates,
        "open_pii_flags": open_pii_flags,
        "pii_by_severity": pii_counts,
        "latest_qa_run": {
            "passed": latest_run["passed"] if latest_run else 0,
            "failed": latest_run["failed"] if latest_run else 0,
            "created_at": latest_run["created_at"] if latest_run else None,
        },
        "recent_queries": [
            {"query": r["query"], "created_at": r["created_at"], "latency_ms": r["latency_ms"]}
            for r in recent_logs
        ],
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "supermemory_base_url": SUPERMEMORY_BASE_URL}


@app.get("/api/supermemory/status")
def supermemory_status():
    """Live connectivity check against Supermemory Local, so the frontend can
    show a real connected/offline badge instead of guessing."""
    if not supermemory_available():
        return {"connected": False, "base_url": SUPERMEMORY_BASE_URL, "reason": "requests library unavailable"}
    reachable = is_supermemory_reachable()
    return {"connected": reachable, "base_url": SUPERMEMORY_BASE_URL}