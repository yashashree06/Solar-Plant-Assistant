"""
Code_Solar_Query.py  (routing version: exact numbers from SQLite, the rest from search)
Takes a question and answers it in one of two ways:

  1. EXACT LOOKUP (SQLite, no LLM, instant): questions about the numbers in the daily
     brief, e.g. "What was the peak output on 5 October?", "What is wrong with INV 91?",
     "Show the P1 actions", "Which reports were blank?", "Average specific yield last
     7 days". The answer is built straight from the stored rows, so it cannot be mis-read
     or invented by the model.
  2. SEARCH + LLM (as before): everything else, e.g. "What is a Buchholz relay?" or
     "Explain work order WO-02". Hybrid search (embeddings + BM25) feeds the best chunks
     to the Ollama model. When the question names a day (or several briefs exist), the
     search is limited to that day's brief plus the reference documents, so figures from
     different days are never mixed.

Dates understood: "5 October", "Oct 5th", "5 October 2026", "2026-10-05", "05-10-2026",
"latest" / "today" / "current" (= the latest stored brief), "yesterday" (= the day before
the latest brief), "last 7 days", "this week", "this month".

Timing: for every question it prints how long retrieval, the LLM and the whole answer
took, and appends the numbers to query_timing_log.csv (the "model" column says SQLite
for exact lookups).
"""

import csv
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime, timedelta

import chromadb
import ollama

from Code_Solar_brief import DB_FILE as SQL_DB   # the SQLite file written by the ingest

DB_DIR = "chroma_db"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
TOP_K = 4              # chunks sent to the model
CANDIDATES = 12        # chunks taken from each search before merging
MAX_CHUNK_CHARS = 1000
NUM_CTX = 4096
NUM_PREDICT = 250
KEEP_ALIVE = "30m"
LOG_FILE = "query_timing_log.csv"
NO_ANSWER = "I don't have that information in the solar plant data."

SYSTEM_PROMPT = f"""You are an assistant that answers questions ONLY about solar power plants,
using ONLY the context provided below.
Rules:
- Read the context carefully. Tables appear as rows with cells separated by "|".
- Each context block starts with [file | date | section]. When figures from different dates
  appear, always say which date a figure belongs to.
- Give the figure exactly as written, with its unit, and the time or date if the context gives it.
- If the answer is really not contained in the context, say: "{NO_ANSWER}"
- Do not answer questions unrelated to solar plants, even if you know the answer generally.
- Be concise and factual: one to three sentences.
"""


# ================================================================ keyword search (BM25)

STOPWORDS = set("""a an the is are was were be been of on in at to for from by with and or as
what which who whom how many much does do did has have had it its this that these those
there their then than into about during over under per give tell me please show""".split())

TOKEN = re.compile(r"[a-z0-9]+(?:[.,:][0-9]+)*")


def tokenize(text):
    words = []
    for t in TOKEN.findall(text.lower()):
        if t in STOPWORDS:
            continue
        if len(t) > 3 and t.endswith("s") and not t[-2].isdigit():
            t = t[:-1]                     # crude plural handling: alarms -> alarm
        words.append(t)
    return words


class Bm25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(c.values()) or 1 for c in self.tf]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def top(self, query, k, allowed=None):
        q = set(tokenize(query))
        scores = []
        for i, tf in enumerate(self.tf):
            if allowed is not None and i not in allowed:
                continue
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [i for _, i in scores[:k]]


# ================================================================ search store

class Store:
    """Loads the whole collection once (it is small) so keyword search is instant."""

    def __init__(self, collection):
        self.collection = collection
        data = collection.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.docs = data["documents"]
        metas = data["metadatas"]
        self.sources = [m["source"] for m in metas]
        self.types = [m.get("doc_type", "") for m in metas]
        self.dates = [m.get("date", "") for m in metas]
        self.id_to_idx = {i: n for n, i in enumerate(self.ids)}
        self.bm25 = Bm25(self.docs)

    def brief_dates(self):
        """The days that have a daily brief in the search database, oldest first."""
        return sorted({d for d, t in zip(self.dates, self.types) if t == "daily_brief" and d})

    def retrieve(self, question, top_k=TOP_K, date=None):
        """Best chunks for the question. With `date`, other days' briefs are left out;
        the brief of that day and all reference documents (plans, PDFs, pages) stay in."""
        emb = ollama.embeddings(model=EMBED_MODEL, prompt=question,
                                keep_alive="5m")["embedding"]
        allowed, where = None, None
        if date:
            allowed = {i for i in range(len(self.docs))
                       if self.types[i] != "daily_brief" or self.dates[i] == date}
            where = {"$or": [{"date": date}, {"doc_type": {"$ne": "daily_brief"}}]}
        try:
            if where:
                res = self.collection.query(query_embeddings=[emb], n_results=CANDIDATES,
                                            where=where)
            else:
                res = self.collection.query(query_embeddings=[emb], n_results=CANDIDATES)
        except Exception:     # filter not supported by this ChromaDB version: filter ourselves
            res = self.collection.query(query_embeddings=[emb], n_results=CANDIDATES * 5)
        vector_rank = [self.id_to_idx[i] for i in res["ids"][0]
                       if i in self.id_to_idx and (allowed is None or self.id_to_idx[i] in allowed)]
        keyword_rank = self.bm25.top(question, CANDIDATES, allowed)

        score = Counter()                  # reciprocal rank fusion; keywords weigh a bit more
        for r, idx in enumerate(vector_rank):
            score[idx] += 1.0 / (60 + r)
        for r, idx in enumerate(keyword_rank):
            score[idx] += 1.5 / (60 + r)
        best = [idx for idx, _ in score.most_common(top_k)]
        chunks = [self.docs[i][:MAX_CHUNK_CHARS] for i in best]
        sources = list(dict.fromkeys(self.sources[i] for i in best))
        return chunks, sources


# ================================================================ understanding the question

MONTH_NAMES = {}
for _i, _m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                         "august", "september", "october", "november", "december"], 1):
    MONTH_NAMES[_m] = _i
    MONTH_NAMES[_m[:3]] = _i
MONTH_NAMES["sept"] = 9

_MON = r"([a-z]{3,9})"
DATE_PATTERNS = [
    ("iso", re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")),
    ("dmy", re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b")),
    ("d_mon", re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}\.?(?:,?\s+(\d{{4}}))?\b")),
    ("mon_d", re.compile(rf"\b{_MON}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b")),
]

_LIST = r"\d{1,3}(?:\s*(?:,|and|&|/)\s*\d{1,3})*"
INV_RE = re.compile(rf"\binv(?:erter)?s?\.?\s*(?:no\.?\s*|#\s*)?({_LIST})", re.I)
BLOCK_RE = re.compile(rf"\bblocks?\.?\s*(?:no\.?\s*|#\s*)?({_LIST})", re.I)

REFERENCE_WORDS = ["work order", "wo-", "maintenance", "procedure", "safety", "spare", "permit",
                   "loto", "explain", "definition", "define", "difference between", "how to ",
                   "how do ", "what is a ", "what is an "]
DEFINITION_START = re.compile(
    r"^\s*(what is|what's|what are|what does|what do|define|explain|meaning of)\s+"
    r"(?!the\b|today\b|yesterday\b|my\b|our\b)")
HISTORY_WORDS = ["history", "trend", "over time", "every day", "each day", "all days", "daily",
                 "per day", "day by day", "by day", "compare", "comparison", "versus", " vs ",
                 "how often", "recurring", "repeated"]

KPI_TERMS = {
    "generation_inverter_ac": ["generation", "generated", "energy produced", "mwh"],
    "peak_output": ["peak output", "peak power", "peak generation", "maximum output",
                    "max output", "peak"],
    "specific_yield": ["specific yield", "yield"],
    "inverter_availability": ["availability", "available"],
    "recoverable_loss": ["recoverable", "energy lost", "lost per day", "kwh lost", "losing", "loss"],
    "block_meters_reporting": ["block meters", "meters reporting", "mfm reporting",
                               "meters report"],
}
QUALITY_WORDS = ["trust", "data quality", "reliable", "blank", "partial", "unusable", "reports",
                 "report files", "exports", "cumulative", "wms", "weather station",
                 "soiling meter", "trivector"]
QUALITY_ENTITIES = {"wms": "weather", "weather": "weather", "soiling": "soiling",
                    "trivector": "trivector", "mfm": "mfm", "energy meter": "mfm", "scb": "scb",
                    "string combiner": "scb", "cumulative": "cumulative",
                    "inverter minute": "inverter minute"}
ALARM_WORDS = ["alarm", "di4", "pre-charge", "precharge"]
ALARM_FILTERS = {"di4": "di4", "pre-charge": "pre-charge", "precharge": "pre-charge",
                 "flood": "flood", "short fault": "short"}
ATTENTION_WORDS = ["need attention", "needs attention", "needing attention", "below fleet",
                   "underperform", "under-perform", "worst inverter", "hottest",
                   "highest temperature", "lowest efficiency", "least efficient",
                   "which inverters", "inverter league", "problem inverters", "faulty inverters"]
ACTION_WORDS = ["what should", "to do", "todo", "actions", "action list", "what action",
                "priorit", "do these today", "fix first", "most urgent", "urgent",
                "recommend", "what needs to be done", "what needs fixing"]
SUMMARY_WORDS = ["summary", "summarise", "summarize", "overview", "30 seconds",
                 "how did the day go", "how was the day", "how did the plant", "day in brief"]
AGG_WORDS = [("avg", r"\b(average|mean|avg)\b"), ("sum", r"\b(total|sum|combined|altogether)\b"),
             ("max", r"\b(highest|maximum|max|best|largest|biggest)\b"),
             ("min", r"\b(lowest|minimum|min|worst|smallest)\b")]
LIST_WORDS = ["each day", "every day", "per day", "daily", "trend", "history", "all days",
              "over time", "day by day", "by day"]


def _valid_date(year, month, day):
    try:
        return datetime(int(year), int(month), int(day)).strftime("%Y-%m-%d")
    except ValueError:
        return None


def _resolve_without_year(month, day, stored):
    """'5 October' with no year: use the stored brief with that month and day."""
    hits = [d for d in stored if d[5:7] == f"{month:02d}" and d[8:10] == f"{day:02d}"]
    if hits:
        return hits[-1]
    year = stored[-1][:4] if stored else str(datetime.now().year)
    return _valid_date(year, month, day)


def find_dates(q, stored):
    """All dates written in the question (as YYYY-MM-DD), in the order they appear."""
    found, taken = [], []
    for kind, rx in DATE_PATTERNS:
        for m in rx.finditer(q):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue                                  # overlaps a date already found
            g = m.groups()
            if kind == "iso":
                iso = _valid_date(g[0], g[1], g[2])
            elif kind == "dmy":
                iso = _valid_date(g[2], g[1], g[0])        # day-month-year (India)
            else:
                name, day = (g[1], g[0]) if kind == "d_mon" else (g[0], g[1])
                month = MONTH_NAMES.get(name)
                if not month:
                    continue
                iso = _valid_date(g[2], month, day) if g[2] else _resolve_without_year(month, int(day), stored)
            if iso:
                found.append((m.start(), iso))
                taken.append((m.start(), m.end()))
    found.sort()
    return list(dict.fromkeys(iso for _, iso in found))


def numbers_in(text, rx):
    out = []
    for m in rx.finditer(text or ""):
        out += [int(n) for n in re.findall(r"\d+", m.group(1))]
    return out


def analyse(question, stored):
    """Everything the router needs to know about a question."""
    q = question.lower().strip()
    explicit = find_dates(q, stored)
    window = None
    m = re.search(r"\b(?:last|past|previous)\s+(\d+)\s+days?\b", q)
    if m:
        window = int(m.group(1))
    elif re.search(r"\b(this|past|last)\s+week\b|\bweekly\b", q):
        window = 7
    elif re.search(r"\b(this|past|last)\s+month\b|\bmonthly\b", q):
        window = 30
    mode = next((name for name, rx in AGG_WORDS if re.search(rx, q)), None)
    if mode is None and any(w in q for w in LIST_WORDS):
        mode = "list"
    has_entity = bool(numbers_in(q, INV_RE) or numbers_in(q, BLOCK_RE))
    reference = any(w in q for w in REFERENCE_WORDS) or bool(
        DEFINITION_START.match(q) and not explicit and not has_entity)
    return {"q": q, "explicit": explicit, "window": window, "mode": mode,
            "yesterday": "yesterday" in q,
            "latest": bool(re.search(r"\b(latest|today|current|currently|most recent|newest|now)\b", q)),
            "history": any(w in q for w in HISTORY_WORDS), "reference": reference}


def decide_scope(question, stored):
    """Which single day's brief the search should be limited to (None = no limit)."""
    if len(stored) < 2:
        return None                     # nothing to mix up
    info = analyse(question, stored)
    if info["explicit"]:
        known = [d for d in info["explicit"] if d in stored]
        return known[0] if len(info["explicit"]) == 1 and len(known) == 1 else None
    if info["history"] or info["window"]:
        return None
    if info["yesterday"]:
        prev = (datetime.strptime(stored[-1], "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        return prev if prev in stored else None
    return stored[-1]


# ================================================================ exact answers from SQLite

def fmt_date(iso):
    d = datetime.strptime(iso, "%Y-%m-%d")
    return f"{d.day} {d.strftime('%B %Y')}"


def fmt_num(x, decimals=2):
    s = f"{x:,.{decimals}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def val(x, decimals, suffix=""):
    return f"{fmt_num(x, decimals)}{suffix}" if x is not None else "n/a"


class Facts:
    """Read-only access to solar_data.db (written by Code_Solar_ingest.py)."""

    def __init__(self, db_file=SQL_DB):
        self.db_file = db_file

    def available(self):
        return os.path.exists(self.db_file)

    def rows(self, sql, args=()):
        try:
            conn = sqlite3.connect(self.db_file)
        except sqlite3.Error:
            return []
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, args)]
        except sqlite3.Error:
            return []
        finally:
            conn.close()

    def briefs(self):
        return self.rows("SELECT date, source_file, summary FROM briefs ORDER BY date")

    def table(self, name, date):
        return self.rows(f"SELECT * FROM {name} WHERE date = ? ORDER BY id", (date,))


def mentions(asset_text, inv_numbers, block_numbers):
    """Does an asset such as 'Block 22 · INV 91' or 'INV 22, 23, 16' name these units?"""
    return bool(set(numbers_in(asset_text, INV_RE)) & set(inv_numbers)
                or set(numbers_in(asset_text, BLOCK_RE)) & set(block_numbers))


def pick_targets(info, stored, intent):
    """The day(s) to answer for. Returns (dates, used_default_latest)."""
    latest = stored[-1]
    if info["explicit"]:
        return info["explicit"], False
    if info["yesterday"]:
        return [(datetime.strptime(latest, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")], False
    if info["window"]:
        lo = (datetime.strptime(latest, "%Y-%m-%d") - timedelta(days=info["window"] - 1)).strftime("%Y-%m-%d")
        return [d for d in stored if lo <= d <= latest], False
    if intent == "kpi" and (info["mode"] or info["history"]):
        return list(stored), False
    return [latest], True


def kpi_fields(q):
    q = q.replace("peak report", "")
    return [f for f, terms in KPI_TERMS.items() if any(t in q for t in terms)]


def detect_intent(info):
    q = info["q"]
    if numbers_in(q, INV_RE) or numbers_in(q, BLOCK_RE):
        return "entity", None
    if any(w in q for w in QUALITY_WORDS):
        return "quality", None
    fields = kpi_fields(q)
    if fields:
        return "kpi", fields
    if any(w in q for w in ALARM_WORDS):
        return "alarms", None
    if any(w in q for w in ATTENTION_WORDS):
        return "attention", None
    if any(w in q for w in ACTION_WORDS) or re.search(r"\bp[12]\b", q):
        return "actions", None
    if any(w in q for w in SUMMARY_WORDS):
        return "summary", None
    return None, None


# ---- one builder per kind of question; each returns a list of text lines

def kpi_lines(facts, fields, targets, mode):
    all_rows = {d: {r["field"]: r for r in facts.table("kpis", d)} for d in targets}
    lines = []
    for f in fields:
        have = [(d, all_rows[d][f]) for d in targets if f in all_rows.get(d, {})]
        if not have:
            continue
        label = have[0][1]["label"]
        if mode in ("avg", "sum", "max", "min") and len(targets) > 1:
            nums = [(d, r["value_num"]) for d, r in have if r["value_num"] is not None]
            if not nums:
                continue
            unit = have[0][1]["unit"] or ""
            span = f"{fmt_date(nums[0][0])} to {fmt_date(nums[-1][0])}" if len(nums) > 1 else fmt_date(nums[0][0])
            if mode == "avg":
                lines.append(f"Average {label.lower()} over {len(nums)} brief(s), {span}: "
                             f"{fmt_num(sum(v for _, v in nums) / len(nums))} {unit}.".replace(" .", "."))
            elif mode == "sum":
                lines.append(f"Total {label.lower()} over {len(nums)} brief(s), {span}: "
                             f"{fmt_num(sum(v for _, v in nums))} {unit}.".replace(" .", "."))
            else:
                best = max(nums, key=lambda x: x[1]) if mode == "max" else min(nums, key=lambda x: x[1])
                word = "Highest" if mode == "max" else "Lowest"
                lines.append(f"{word} {label.lower()}: {fmt_num(best[1])} {unit} on {fmt_date(best[0])} "
                             f"(out of {len(nums)} brief(s)).".replace(" (", " (", 1))
            if len(nums) <= 7:
                lines.append("   " + "; ".join(f"{fmt_date(d)}: {fmt_num(v)}" for d, v in nums))
        elif len(have) > 1:
            lines.append(f"{label}:")
            for d, r in have:
                lines.append(f"- {fmt_date(d)}: {r['value_text']}" + (f" ({r['note']})" if r["note"] else ""))
        else:
            d, r = have[0]
            lines.append(f"{label} on {fmt_date(d)}: {r['value_text']}"
                         + (f" ({r['note']})" if r["note"] else "") + ".")
    return lines


def attention_line(r):
    s = (f"{r['inverter_label']}: {val(r['kwh_today'], 0)} kWh, {val(r['vs_fleet_pct'], 1)}% of fleet, "
         f"efficiency {val(r['efficiency_pct'], 2)}%, max {val(r['max_temp_c'], 0)} °C.")
    return s + (f" {r['note']}." if r["note"] else "")


def action_line(r):
    s = f"#{r['rank']} [{r['priority']}] {r['asset']}: {r['issue']}"
    if r["evidence"]:
        s += f" ({r['evidence']})"
    s += "."
    if r["kwh_per_day"] is not None:
        s += f" Recoverable: {fmt_num(r['kwh_per_day'], 0)} kWh/day."
    return s + f" Action: {r['action']}."


def alarm_line(r):
    s = f"{r['issue']} ({r['assets']}): {val(r['alarm_rows'], 0)} alarm rows"
    if r["minutes"] is not None:
        s += f", {fmt_num(r['minutes'], 0)} min"
    return s + f". {r['verdict']}"


def quality_line(r):
    return f"{r['report']}: {r['state']}. {r['finding']}. Meaning: {r['meaning']}."


def entity_lines(facts, d, invs, blocks):
    att = [r for r in facts.table("attention_inverters", d)
           if r["inverter"] in invs or r["block"] in blocks]
    act = [r for r in facts.table("actions", d) if mentions(r["asset"], invs, blocks)]
    alr = [r for r in facts.table("alarm_issues", d) if mentions(r["assets"], invs, blocks)]
    lines = []
    if att:
        lines += ["Inverter table:"] + [f"- {attention_line(r)}" for r in att]
    if act:
        lines += ["Actions:"] + [f"- {action_line(r)}" for r in act]
    if alr:
        lines += ["Alarm issues:"] + [f"- {alarm_line(r)}" for r in alr]
    return lines


def attention_lines(facts, d, q):
    rows = facts.table("attention_inverters", d)
    if not rows:
        return []
    if "hottest" in q or "highest temperature" in q:
        r = max((r for r in rows if r["max_temp_c"] is not None), key=lambda r: r["max_temp_c"])
        return ["Hottest inverter listed in the brief:", f"- {attention_line(r)}"]
    if "lowest efficiency" in q or "least efficient" in q:
        r = min((r for r in rows if r["efficiency_pct"] is not None), key=lambda r: r["efficiency_pct"])
        return ["Lowest-efficiency inverter listed in the brief:", f"- {attention_line(r)}"]
    if "worst inverter" in q:
        r = min((r for r in rows if r["vs_fleet_pct"] is not None), key=lambda r: r["vs_fleet_pct"])
        return ["Furthest below the fleet among the listed inverters:", f"- {attention_line(r)}"]
    return [f"{len(rows)} inverters need attention:"] + [f"- {attention_line(r)}" for r in rows]


def action_lines(facts, d, q):
    rows = facts.table("actions", d)
    m = re.search(r"\bp([12])\b", q)
    if m:
        rows = [r for r in rows if r["priority"].upper() == f"P{m.group(1)}"]
    limit = None
    m = re.search(r"\btop\s+(\d+)\b", q)
    if m:
        limit = int(m.group(1))
    elif any(w in q for w in ("most urgent", "fix first", "highest priority", "top priority")):
        limit = 3
    if limit:
        rows = rows[:limit]
    return [f"{len(rows)} action(s):"] + [f"- {action_line(r)}" for r in rows] if rows else []


def alarm_lines(facts, d, q):
    rows = facts.table("alarm_issues", d)
    keys = {v for k, v in ALARM_FILTERS.items() if k in q}
    if keys:
        rows = [r for r in rows if any(k in r["issue"].lower() for k in keys)]
    if not rows:
        return []
    total = sum(r["alarm_rows"] or 0 for r in rows)
    return [f"{len(rows)} alarm issue(s), {total} alarm rows in total:"] + [f"- {alarm_line(r)}" for r in rows]


def quality_lines(facts, d, q):
    rows = facts.table("data_quality", d)
    for state in ("blank", "partial", "good"):
        if re.search(rf"\b{state}\b", q):
            rows = [r for r in rows if r["state"].lower() == state]
    keys = {v for k, v in QUALITY_ENTITIES.items() if k in q}
    if keys:
        rows = [r for r in rows if any(k in r["report"].lower() for k in keys)]
    return [f"{len(rows)} report type(s):"] + [f"- {quality_line(r)}" for r in rows] if rows else []


def answer_from_facts(question, facts):
    """Try to answer from the SQLite tables. Returns (text, sources) or None when the
    question is not about the brief's numbers (then the search + LLM route is used)."""
    briefs = facts.briefs()
    if not briefs:
        return None
    stored = [b["date"] for b in briefs]
    source_of = {b["date"]: b["source_file"] for b in briefs}
    info = analyse(question, stored)
    if info["reference"]:
        return None
    intent, fields = detect_intent(info)
    if intent is None:
        return None

    q = info["q"]
    targets, defaulted = pick_targets(info, stored, intent)
    invs, blocks = numbers_in(q, INV_RE), numbers_in(q, BLOCK_RE)
    out, used = [], []

    if intent == "kpi" and len(targets) > 1 and info["mode"] in ("avg", "sum", "max", "min", "list", None):
        present = [d for d in targets if d in source_of]
        lines = kpi_lines(facts, fields, present, info["mode"]) if present else []
        used = present
        out += lines
        for d in targets:
            if d not in source_of:
                out.append(f"No brief is stored for {fmt_date(d)}.")
    else:
        for d in targets[:5]:
            if d not in source_of:
                out.append(f"No daily brief is stored for {fmt_date(d)}. "
                           f"Stored briefs: {', '.join(fmt_date(x) for x in stored)}.")
                continue
            if intent == "kpi":
                lines = kpi_lines(facts, fields, [d], None)
            elif intent == "entity":
                lines = entity_lines(facts, d, invs, blocks)
            elif intent == "attention":
                lines = attention_lines(facts, d, q)
            elif intent == "actions":
                lines = action_lines(facts, d, q)
            elif intent == "alarms":
                lines = alarm_lines(facts, d, q)
            elif intent == "quality":
                lines = quality_lines(facts, d, q)
            else:
                lines = [next(b["summary"] for b in briefs if b["date"] == d)]
            if not lines:
                continue
            used.append(d)
            if intent != "kpi" or len(targets) > 1:
                out.append(f"Brief of {fmt_date(d)}:")
            out += lines

    if not used and not any(l.startswith("No ") for l in out):
        return None            # nothing found in the tables: let the search try instead
    if defaulted and len(stored) > 1 and used:
        out.append(f"(Latest brief, {fmt_date(used[0])}. Name a date to ask about another day.)")
    return "\n".join(out), [source_of[d] for d in used]


# ================================================================ asking

def _metric(response, key):
    """Read a metric from an Ollama response (works for dict or object style)."""
    try:
        return response[key]
    except (KeyError, TypeError):
        return getattr(response, key, None)


def ask(question, store, facts=None):
    """Returns (answer, sources, timing). Pass `facts` to enable exact lookups; without it
    this behaves like the earlier version (search + LLM only)."""
    start_total = time.perf_counter()

    if facts is not None and facts.available():
        hit = answer_from_facts(question, facts)
        if hit:
            text, sources = hit
            took = time.perf_counter() - start_total
            return text, sources, {"retrieval_s": took, "llm_s": 0.0, "total_s": took,
                                   "tokens": 0, "tokens_per_s": 0.0, "load_s": 0.0,
                                   "route": "sql", "scope": None}

    start = time.perf_counter()
    scope = decide_scope(question, store.brief_dates())
    chunks, sources = store.retrieve(question, date=scope)
    retrieval_s = time.perf_counter() - start

    context = "\n\n---\n\n".join(chunks)
    prompt = f"""{SYSTEM_PROMPT}

Context:
{context}

Question: {question}
Answer:"""

    start = time.perf_counter()
    response = ollama.generate(model=CHAT_MODEL, prompt=prompt, stream=False,
                               keep_alive=KEEP_ALIVE,
                               options={"temperature": 0.1, "num_ctx": NUM_CTX,
                                        "num_predict": NUM_PREDICT})
    llm_s = time.perf_counter() - start
    total_s = time.perf_counter() - start_total

    tokens = _metric(response, "eval_count") or 0
    eval_ns = _metric(response, "eval_duration") or 0
    load_ns = _metric(response, "load_duration") or 0
    timing = {
        "retrieval_s": retrieval_s, "llm_s": llm_s, "total_s": total_s,
        "tokens": tokens, "tokens_per_s": tokens / (eval_ns / 1e9) if eval_ns else 0.0,
        "load_s": load_ns / 1e9, "route": "search", "scope": scope,
    }
    return response["response"].strip(), sources, timing


def log_to_csv(question, timing):
    """Append one row per question so you can compare runs later."""
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "model", "question", "retrieval_s", "llm_s",
                             "total_s", "tokens", "tokens_per_s", "model_load_s"])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            "SQLite" if timing.get("route") == "sql" else CHAT_MODEL, question,
            f"{timing['retrieval_s']:.2f}", f"{timing['llm_s']:.2f}", f"{timing['total_s']:.2f}",
            timing["tokens"], f"{timing['tokens_per_s']:.1f}", f"{timing['load_s']:.2f}",
        ])


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # for °C, ≈ in the terminal
    except Exception:
        pass
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        collection = client.get_collection("solar_data")
    except Exception:
        print("No data found. Run Code_Solar_ingest.py first after adding files to the data/ folder.")
        return
    store = Store(collection)
    facts = Facts()

    days = [b["date"] for b in facts.briefs()] if facts.available() else []
    print(f"Solar Plant Assistant - model: {CHAT_MODEL} (type 'exit' to quit)")
    if days:
        print(f"Exact numbers: {len(days)} daily brief(s) in {SQL_DB}, latest {fmt_date(days[-1])}\n")
    else:
        print(f"No daily briefs found in {SQL_DB}: all questions will use search + LLM.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        answer, sources, t = ask(question, store, facts)

        print(f"\nAssistant: {answer}")
        if sources and not answer.startswith(NO_ANSWER[:25]):   # no sources when nothing was answered
            print(f"(sources: {', '.join(sources)})")
        if t["route"] == "sql":
            print(f"[route] exact lookup in SQLite (no LLM) | {t['total_s'] * 1000:.0f} ms\n")
        else:
            scope = f" | search limited to brief {t['scope']} + reference documents" if t["scope"] else ""
            print(f"[route] search + LLM{scope}")
            print(f"[time] retrieval: {t['retrieval_s']:.2f}s | LLM: {t['llm_s']:.2f}s | total: {t['total_s']:.2f}s")
            print(f"[LLM]  {t['tokens']} tokens at {t['tokens_per_s']:.1f} tokens/s "
                  f"(model load: {t['load_s']:.2f}s)\n")

        log_to_csv(question, t)


if __name__ == "__main__":
    main()