#!/usr/bin/env python3
"""
SQLite-FTS5 RAG + Sandboxed Tool-Calling CLI for Jakob Lorber (lrb.txt) with q4b (llama-server).

Features:
  - Indexes all 91,086 verses of lrb.txt into SQLite FTS5 (BM25 + umlaut-tolerant unicode61).
  - Strictly grounded Q&A against q4b (http://127.0.0.1:8080/v1/chat/completions) with OpenAI tool calls:
      1. search_lrb(query, work="", limit=12)  -> BM25 full-text search across all 25 works
      2. get_passage(ref, radius=3)            -> Exact verse + surrounding context
      3. run_sandbox(lang, code)               -> Isolated Python/JS execution via bwrap (or Docker sbx)
  - Zero external Python dependencies (stdlib only).
"""
import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_LRB = Path(os.environ.get("LRB_TXT", "lrb.txt"))
DEFAULT_DB = Path(os.environ.get("LRB_DB", str(Path.home() / ".cache" / "lrb-rag" / "lrb_fts5.sqlite")))
DEFAULT_API = os.environ.get("LRB_API", "http://127.0.0.1:8080/v1/chat/completions")

SYSTEM_PROMPT = """Du bist ein präziser, quellentreuer Forschungsassistent für die Schriften Jakob Lorbers (lrb.txt) sowie für Mathematik und Programmierung.

STRIKTE ANTI-HALLUZINATIONS-REGELN:
1. Bei Fragen zu Lorber-Inhalten MUSST du zuerst `search_lrb` (und bei Bedarf `get_passage`) aufrufen.
2. Zitiere und belege JEDE inhaltliche Aussage mit der exakten Stellenangabe aus dem Tool-Output (z. B. `HG/1/3/12`).
3. Erfinde NIEMALS Stellenangaben oder Zitate. Wenn die Suche nichts Passendes liefert, sage klar: „In den gefundenen Stellen nicht belegt.“
4. Bei numerischen Rechnungen, Primzahlen, Modularechnung oder Code-Checks MUSST du `run_sandbox` nutzen statt im Kopf zu rechnen.
"""

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_lrb",
            "description": "Durchsucht alle 91.086 Verse von Jakob Lorber (lrb.txt) per SQLite-FTS5 BM25-Volltextsuche. Nutze einfache Stichwörter (z. B. 'Zentralsonne Sonne' oder '\"heiliger Vater\"').",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Suchbegriffe (FTS5-Syntax, z. B. 'Zentralsonne Planeten')"},
                    "work": {"type": "string", "description": "Optionales Werkkürzel zum Filtern, z. B. HG, GEJ, GS, ER, SA, HIM, UT"},
                    "limit": {"type": "integer", "description": "Anzahl Treffer (1-30, Standard 12)", "default": 12},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_passage",
            "description": "Lädt eine exakte Lorber-Stelle (z. B. 'HG/1/3/12') samt umgebenden Versen (±radius).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "description": "Exakte Stellenangabe, z. B. 'HG/1/3/12'"},
                    "radius": {"type": "integer", "description": "Anzahl Nachbarverse davor/danach (0-10, Standard 3)", "default": 3},
                },
                "required": ["ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sandbox",
            "description": "Führt Python- oder JavaScript-Code isoliert in einer Sandbox ohne Netzwerk/Dateizugriff aus (Timeout 10s). Pflicht für exakte Rechnungen.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lang": {"type": "string", "enum": ["python", "js"], "description": "Programmiersprache"},
                    "code": {"type": "string", "description": "Auszuführender Quellcode (print/console.log für Ausgabe)"},
                },
                "required": ["lang", "code"],
            },
        },
    },
]


def build_index(lrb_path: Path, db_path: Path, force: bool = False) -> sqlite3.Connection:
    if db_path.exists() and not force:
        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT COUNT(*) FROM verses").fetchone()
        if row and row[0] > 0:
            return conn
        conn.close()

    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    conn.executescript(
        """
        CREATE TABLE verses (
            id INTEGER PRIMARY KEY,
            ref TEXT UNIQUE NOT NULL,
            work TEXT NOT NULL,
            text TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE verses_fts USING fts5(
            ref,
            work,
            text,
            content='verses',
            content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );
        """
    )
    batch = []
    with lrb_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            parts = s.split(" ", 1)
            if len(parts) != 2:
                continue
            ref, text = parts[0], parts[1]
            work = ref.split("/", 1)[0]
            batch.append((idx, ref, work, text))
            if len(batch) >= 10000:
                conn.executemany("INSERT INTO verses(id, ref, work, text) VALUES (?, ?, ?, ?)", batch)
                batch.clear()
    if batch:
        conn.executemany("INSERT INTO verses(id, ref, work, text) VALUES (?, ?, ?, ?)", batch)
    conn.execute("INSERT INTO verses_fts(verses_fts) VALUES ('rebuild')")
    conn.commit()
    n = conn.execute("SELECT COUNT(*) FROM verses").fetchone()[0]
    print(f"[lrb-rag] Indexed {n:,} verses -> {db_path} in {time.time()-t0:.2f}s", file=sys.stderr)
    return conn


def sanitize_fts_query(q: str) -> str:
    # Keep quoted phrases intact, strip stray FTS5 operators that could cause syntax errors
    q = q.strip()
    if not q:
        return ""
    tokens = re.findall(r'"[^"]+"|[^\s]+', q)
    cleaned = []
    for tok in tokens:
        if tok.startswith('"') and tok.endswith('"') and len(tok) > 2:
            cleaned.append(tok)
        elif tok.upper() in ("AND", "OR", "NOT"):
            cleaned.append(tok.upper())
        else:
            t = re.sub(r"[^\w\*äöüÄÖÜß-]", "", tok)
            if t:
                cleaned.append(f'"{t}"' if "-" in t else t)
    return " ".join(cleaned)


def search_lrb(conn: sqlite3.Connection, query: str, work: str = "", limit: int = 12) -> str:
    limit = max(1, min(30, int(limit or 12)))
    fts_q = sanitize_fts_query(query)
    if not fts_q:
        return "Leere Suchanfrage."
    sql = (
        "SELECT v.ref, v.text, bm25(verses_fts) AS score "
        "FROM verses_fts JOIN verses v ON verses_fts.rowid = v.id "
        "WHERE verses_fts MATCH ? "
    )
    params: list = [fts_q]
    if work:
        sql += "AND v.work = ? "
        params.append(work.strip().upper())
    sql += "ORDER BY score LIMIT ?"
    params.append(limit)
    def _run(q_str: str):
        p = [q_str, *params[1:]]
        try:
            return conn.execute(sql, p).fetchall()
        except sqlite3.OperationalError:
            return []

    rows = _run(fts_q)
    if not rows:
        # German inflection fallback: prefix match on content words (e.g. Vulkan -> Vulkan*)
        words = [w for w in re.findall(r"[A-Za-zÄÖÜäöüß0-9]+", query) if len(w) >= 3]
        if words:
            rows = _run(" ".join(f"{w}*" for w in words))
        if not rows and len(words) > 1:
            rows = _run(" OR ".join(f"{w}*" for w in words))
    if not rows:
        return f"Keine Treffer für '{query}'" + (f" in Werk {work}" if work else "") + "."
    out = [f"Treffer ({len(rows)}) für '{query}':"]
    for ref, text, _ in rows:
        snippet = text if len(text) <= 500 else text[:497] + "..."
        out.append(f"[{ref}] {snippet}")
    return "\n".join(out)


def get_passage(conn: sqlite3.Connection, ref: str, radius: int = 3) -> str:
    radius = max(0, min(10, int(radius if radius is not None else 3)))
    row = conn.execute("SELECT id FROM verses WHERE ref = ?", (ref.strip(),)).fetchone()
    if not row:
        return f"Stelle '{ref}' nicht gefunden."
    vid = row[0]
    rows = conn.execute(
        "SELECT ref, text FROM verses WHERE id BETWEEN ? AND ? ORDER BY id",
        (vid - radius, vid + radius),
    ).fetchall()
    return "\n".join(f"[{r}] {t}" for r, t in rows)


def run_sandbox(lang: str, code: str, sandbox_mode: str = "bwrap", timeout: int = 10) -> str:
    if lang not in ("python", "js"):
        return f"Unsupported lang: {lang}"
    if sandbox_mode.startswith("sbx:"):
        sbx_name = sandbox_mode.split(":", 1)[1]
        interp = ["python3", "-c", code] if lang == "python" else ["node", "-e", code]
        cmd = ["/usr/bin/sbx", "exec", sbx_name, "--", *interp]
    elif sandbox_mode == "bwrap" and shutil.which("bwrap"):
        bwrap_base = [
            "bwrap",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/lib", "/lib",
            "--ro-bind", "/lib64", "/lib64",
            "--ro-bind", "/etc/alternatives", "/etc/alternatives",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--unshare-all",
            "--die-with-parent",
            "--chdir", "/tmp",
        ]
        if lang == "python":
            cmd = [*bwrap_base, "/usr/bin/python3", "-I", "-c", code]
        else:
            node_bin = shutil.which("node") or "/usr/bin/node"
            node_dir = str(Path(node_bin).resolve().parent.parent)
            cmd = [*bwrap_base, "--ro-bind", node_dir, node_dir, node_bin, "-e", code]
    else:
        return "Kein Sandbox-Backend verfügbar (weder bwrap noch sbx:<name>)."

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = (res.stdout or "") + (("\n[stderr]\n" + res.stderr) if res.stderr else "")
        out = out.strip()
        if len(out) > 4000:
            out = out[:4000] + "\n...[truncated]"
        return out or f"(exit {res.returncode}, keine Ausgabe)"
    except subprocess.TimeoutExpired:
        return f"Timeout nach {timeout}s."
    except Exception as e:
        return f"Sandbox-Fehler: {e}"


def call_llm(api_url: str, messages: list, use_tools: bool = True) -> dict:
    payload = {
        "model": "q4b",
        "messages": messages,
        "temperature": 0.3,
        "top_p": 0.9,
        "max_tokens": 4096,
    }
    if use_tools:
        payload["tools"] = TOOLS_SCHEMA
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ask_q4b(conn: sqlite3.Connection, api_url: str, question: str, sandbox_mode: str, work: str = "", pre_rag: int = 8) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Optional fast initial FTS5 grounding right in the first turn
    user_content = question
    if pre_rag > 0:
        hits = search_lrb(conn, question, work=work, limit=pre_rag)
        if not hits.startswith("Keine Treffer"):
            user_content = f"Frage: {question}\n\nVorab-Suchtreffer aus lrb.txt (du kannst weitere Suchen per `search_lrb`/`get_passage` ausführen):\n{hits}"
    messages.append({"role": "user", "content": user_content})

    for _ in range(4):
        data = call_llm(api_url, messages, use_tools=True)
        msg = data["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return msg.get("content") or ""
        messages.append(msg)
        for tc in tool_calls:
            fn = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            print(f"[tool] {fn}({json.dumps(args, ensure_ascii=False)})", file=sys.stderr)
            if fn == "search_lrb":
                res = search_lrb(conn, args.get("query", ""), args.get("work", work), args.get("limit", 12))
            elif fn == "get_passage":
                res = get_passage(conn, args.get("ref", ""), args.get("radius", 3))
            elif fn == "run_sandbox":
                res = run_sandbox(args.get("lang", "python"), args.get("code", ""), sandbox_mode=sandbox_mode)
            else:
                res = f"Unbekanntes Tool: {fn}"
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
    # Force final grounded synthesis with all collected passages (no further tool calls)
    messages.append({
        "role": "user",
        "content": "Fasse deine Antwort jetzt abschließend und präzise anhand der bereits gefundenen Stellen (mit exakten Stellenangaben) zusammen.",
    })
    data = call_llm(api_url, messages, use_tools=False)
    return data["choices"][0]["message"].get("content") or "(keine Antwort)"


def serve_mcp(conn: sqlite3.Connection, sandbox_mode: str = "bwrap"):
    """Minimal MCP stdio server (NDJSON JSON-RPC 2.0) for llama-server --mcp-servers-config."""
    mcp_tools = [
        {
            "name": t["function"]["name"],
            "description": t["function"]["description"],
            "inputSchema": t["function"]["parameters"],
        }
        for t in TOOLS_SCHEMA
    ]
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            proto = params.get("protocolVersion") or "2024-11-05"
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "lrb-rag", "version": "1.0.0"},
                },
            }
        elif method in ("notifications/initialized", "notifications/cancelled"):
            continue
        elif method == "ping":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": mcp_tools}}
        elif method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            is_error = False
            if name == "search_lrb":
                text = search_lrb(conn, args.get("query", ""), args.get("work", ""), args.get("limit", 12))
            elif name == "get_passage":
                text = get_passage(conn, args.get("ref", ""), args.get("radius", 3))
            elif name == "run_sandbox":
                text = run_sandbox(args.get("lang", "python"), args.get("code", ""), sandbox_mode=sandbox_mode)
            else:
                text = f"Unknown tool: {name}"
                is_error = True
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_error,
                },
            }
        elif req_id is not None:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        else:
            continue
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()

def main():
    ap = argparse.ArgumentParser(description="SQLite-FTS5 RAG + Sandboxed Tool-Calling for lrb.txt with q4b")
    ap.add_argument("question", nargs="*", help="Frage an q4b (leer = interaktiver Modus)")
    ap.add_argument("--lrb", type=Path, default=DEFAULT_LRB)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--api", default=DEFAULT_API, help="llama-server OpenAI endpoint (default: http://127.0.0.1:8080/v1/chat/completions)")
    ap.add_argument("--reindex", action="store_true", help="FTS5-Index neu bauen")
    ap.add_argument("--search", metavar="QUERY", help="Nur FTS5-Suche ohne LLM (0 VRAM, <20ms)")
    ap.add_argument("--passage", metavar="REF", help="Exakte Stelle + Kontext anzeigen (z. B. HG/1/3/12)")
    ap.add_argument("--work", default="", help="Auf Werk filtern (z. B. HG, GEJ, GS, ER)")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--sandbox", default="bwrap", help="Sandbox-Backend: 'bwrap' (default) oder 'sbx:<name>' (Docker Sandbox)")
    ap.add_argument("--test-sandbox", action="store_true", help="Sandbox-Selbsttest (Python + JS) ausführen")
    ap.add_argument("--mcp", action="store_true", help="Als stdio-MCP-Server für llama-server (--mcp-servers-config) laufen")
    args = ap.parse_args()

    if args.test_sandbox:
        print("Python:", run_sandbox("python", "print(2**256 - 2**32 - 977)", args.sandbox))
        print("JS:    ", run_sandbox("js", "console.log((2n**256n - 2n**32n - 977n).toString(16))", args.sandbox))
        return

    conn = build_index(args.lrb, args.db, force=args.reindex)
    if args.mcp:
        serve_mcp(conn, sandbox_mode=args.sandbox)
        return
    if args.search:
        print(search_lrb(conn, args.search, work=args.work, limit=args.limit))
        return
    if args.passage:
        print(get_passage(conn, args.passage))
        return

    if args.question:
        q = " ".join(args.question)
        print(ask_q4b(conn, args.api, q, sandbox_mode=args.sandbox, work=args.work))
        return

    print("lrb-rag interaktiv (q4b @", args.api, "| sandbox:", args.sandbox, ") — Ctrl+D zum Beenden.")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if not q:
            continue
        try:
            print("\n" + ask_q4b(conn, args.api, q, sandbox_mode=args.sandbox, work=args.work))
        except urllib.error.URLError as e:
            print(f"[Fehler] q4b nicht erreichbar ({args.api}): {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
