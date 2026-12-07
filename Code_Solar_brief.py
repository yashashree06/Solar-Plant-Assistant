"""
Code_Solar_brief.py
Reads the SP100 Daily Plant Brief (.docx) into structured rows and stores them in a
local SQLite database (solar_data.db). The ingest script calls this automatically,
so you normally do not run it yourself.

Why: the brief's numbers (KPIs, inverter table, alarm table ...) are exact facts. A
database table answers "what was the peak output on 5 October?" with one exact lookup,
instead of hoping the LLM reads the right chunk correctly.

Tables created in solar_data.db (every row carries the operating day in `date`):
  briefs               one row per daily brief (date, source file, summary text)
  kpis                 the 6 headline figures (generation, peak output, yield ...)
  actions              "Do these today" table
  attention_inverters  "Inverters that need attention" table
  alarm_issues         "Alarms, grouped into issues" table
  data_quality         "Can you trust today's numbers" table

Storing a brief is safe to repeat: the rows of that date are replaced, never duplicated.

Check a brief by hand (nothing is saved unless you add --save):
  python Code_Solar_brief.py data/SP100_Daily_Plant_Brief_2026-10-05.docx
  python Code_Solar_brief.py data/SP100_Daily_Plant_Brief_2026-10-05.docx --save
"""

import os
import re
import sqlite3
import sys
from datetime import datetime

DB_FILE = "solar_data.db"
PARSER_VERSION = 1     # raise this when the parsing rules change; briefs are then re-read once

MONTHS = {}
for _i, _name in enumerate(["january", "february", "march", "april", "may", "june", "july",
                            "august", "september", "october", "november", "december"], 1):
    MONTHS[_name] = _i
    MONTHS[_name[:3]] = _i

OPERATING_DAY = re.compile(
    r"Operating\s+day:\s*(?:[A-Za-z]+\s*,?\s+)?(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", re.I)
FILENAME_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")
VALUE_SPLIT = re.compile(r"^\s*(-?\d[\d,]*\.?\d*)\s*(.*)$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS briefs (
    date TEXT PRIMARY KEY, source_file TEXT, summary TEXT,
    ingested_at TEXT, parser_version INTEGER);
CREATE TABLE IF NOT EXISTS kpis (
    date TEXT, field TEXT, label TEXT, value_text TEXT, value_num REAL, unit TEXT, note TEXT,
    PRIMARY KEY (date, field));
CREATE TABLE IF NOT EXISTS actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, rank INTEGER, priority TEXT,
    asset TEXT, issue TEXT, evidence TEXT, kwh_per_day REAL, action TEXT);
CREATE TABLE IF NOT EXISTS attention_inverters (
    id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, inverter_label TEXT, block INTEGER,
    inverter INTEGER, kwh_today REAL, vs_fleet_pct REAL, efficiency_pct REAL,
    max_temp_c REAL, note TEXT);
CREATE TABLE IF NOT EXISTS alarm_issues (
    id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, issue TEXT, assets TEXT,
    alarm_rows INTEGER, minutes REAL, verdict TEXT);
CREATE TABLE IF NOT EXISTS data_quality (
    id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, report TEXT, files INTEGER,
    state TEXT, finding TEXT, meaning TEXT);
CREATE INDEX IF NOT EXISTS idx_actions_date ON actions(date);
CREATE INDEX IF NOT EXISTS idx_attention_date ON attention_inverters(date);
CREATE INDEX IF NOT EXISTS idx_alarms_date ON alarm_issues(date);
CREATE INDEX IF NOT EXISTS idx_quality_date ON data_quality(date);
"""

DATA_TABLES = ["kpis", "actions", "attention_inverters", "alarm_issues", "data_quality"]

EXPECTED = {   # what a normal brief contains; a missing one produces a warning
    "kpis": "headline figures",
    "actions": "Do these today",
    "attention": "Inverters that need attention",
    "alarms": "Alarms, grouped into issues",
    "quality": "Can you trust today's numbers",
}


# ---------------------------------------------------------------- small helpers

def norm(text):
    """Lower-case letters and digits only: "kWh/day" -> "kwh day"."""
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")


def to_num(text):
    """'4,616' -> 4616.0, '89.2%' -> 89.2, '—' -> None."""
    if not text:
        return None
    m = NUMBER.search(text.replace("\u2212", "-"))      # also accept the unicode minus sign
    if not m:
        return None
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return None


def to_int(text):
    n = to_num(text)
    return int(n) if n is not None else None


def split_value(text):
    """'197.5 MWh' -> (197.5, 'MWh');  '9 of 29' -> (9.0, 'of 29')."""
    m = VALUE_SPLIT.match((text or "").replace("\u2212", "-"))
    if not m:
        return None, text or ""
    return float(m.group(1).replace(",", "")), m.group(2).strip()


def cell_parts(cell):
    """The non-empty paragraphs of a table cell (a cell can hold several lines)."""
    return [p.text.strip() for p in cell.paragraphs if p.text.strip()]


def cell_text(cell):
    return " ".join(" ".join(cell_parts(cell)).split())


def pick(texts, idx):
    return texts[idx] if idx is not None and idx < len(texts) else ""


# ---------------------------------------------------------------- date

def _valid_date(year, month, day):
    try:
        return datetime(int(year), int(month), int(day)).strftime("%Y-%m-%d")
    except ValueError:
        return None


def date_from_text(text):
    """Reads the 'Operating day: Monday 5 October 2026' line."""
    m = OPERATING_DAY.search(text or "")
    if not m:
        return None
    month = MONTHS.get(m.group(2).lower()) or MONTHS.get(m.group(2)[:3].lower())
    return _valid_date(m.group(3), month, m.group(1)) if month else None


def date_from_filename(name):
    m = FILENAME_DATE.search(name or "")
    return _valid_date(*m.groups()) if m else None


def is_brief_text(text):
    """A daily brief is recognised by its 'Operating day:' line. Other documents (such as
    the Maintenance Plan, which only mentions dates inside sentences) are not briefs."""
    return bool(re.search(r"Operating\s+day\s*:", text or "", re.I))


def find_date(text, filename=""):
    """The date inside the document wins; the filename is only a fallback."""
    return date_from_text(text) or date_from_filename(filename)


# ---------------------------------------------------------------- table layouts

def classify(table):
    """Recognise a table by its header words, not by its position in the document."""
    if not table.rows:
        return None
    header = [norm(c.text) for c in table.rows[0].cells]
    joined = " | ".join(header)
    if "kwh day" in joined and "priority" in joined:
        return "actions"
    if "kwh today" in joined and "inverter" in joined:
        return "attention"
    if "alarm rows" in joined and "issue" in joined:
        return "alarms"
    if header and "report" in header[0] and "state" in joined:
        return "quality"
    if all(len(cell_parts(c)) >= 2 for c in table.rows[0].cells):
        return "kpis"                  # headline figures: label / value / note in each cell
    return None


def columns(table, spec):
    """Find each column by header words; fall back to its usual position."""
    header = [norm(c.text) for c in table.rows[0].cells]
    result, used = {}, set()
    for name, (keywords, default) in spec.items():
        idx = None
        for i, h in enumerate(header):
            if i not in used and any(k in h for k in keywords):
                idx = i
                break
        if idx is None and default < len(header):
            idx = default
        if idx is not None:
            used.add(idx)
        result[name] = idx
    return result


def data_rows(table):
    """Yield (cells, texts) for each non-empty row after the header."""
    for row in table.rows[1:]:
        cells = list(row.cells)
        texts = [cell_text(c) for c in cells]
        if any(texts):
            yield cells, texts


def parse_kpis(table):
    out = []
    for row in table.rows:
        for cell in row.cells:
            parts = cell_parts(cell)
            if len(parts) < 2:
                continue
            num, unit = split_value(parts[1])
            out.append({"field": slug(parts[0]), "label": parts[0], "value_text": parts[1],
                        "value_num": num, "unit": unit, "note": " ".join(parts[2:])})
    return out


def parse_actions(table):
    c = columns(table, {"rank": (["rank"], 0), "priority": (["priority"], 1),
                        "asset": (["asset"], 2), "issue": (["wrong", "evidence"], 3),
                        "kwh": (["kwh"], 4), "action": (["action"], 5)})
    out = []
    for n, (cells, texts) in enumerate(data_rows(table), 1):
        parts = cell_parts(cells[c["issue"]]) if c["issue"] is not None else []
        asset = pick(texts, c["asset"])
        if not asset and not parts:
            continue
        out.append({"rank": to_int(pick(texts, c["rank"])) or n,
                    "priority": pick(texts, c["priority"]), "asset": asset,
                    "issue": parts[0] if parts else "", "evidence": " ".join(parts[1:]),
                    "kwh_per_day": to_num(pick(texts, c["kwh"])),
                    "action": pick(texts, c["action"])})
    return out


def parse_attention(table):
    c = columns(table, {"inverter": (["inverter"], 0), "kwh": (["kwh"], 1),
                        "fleet": (["fleet"], 2), "eff": (["effic"], 3),
                        "temp": (["max"], 4), "note": (["note"], 5)})
    out = []
    for cells, texts in data_rows(table):
        label = pick(texts, c["inverter"])
        if not label:
            continue
        block = re.search(r"Block\s+(\d+)", label, re.I)
        inv = re.search(r"INV\s*(\d+)", label, re.I)
        out.append({"inverter_label": label,
                    "block": int(block.group(1)) if block else None,
                    "inverter": int(inv.group(1)) if inv else None,
                    "kwh_today": to_num(pick(texts, c["kwh"])),
                    "vs_fleet_pct": to_num(pick(texts, c["fleet"])),
                    "efficiency_pct": to_num(pick(texts, c["eff"])),
                    "max_temp_c": to_num(pick(texts, c["temp"])),
                    "note": pick(texts, c["note"])})
    return out


def parse_alarms(table):
    c = columns(table, {"issue": (["issue"], 0), "assets": (["asset"], 1),
                        "rows": (["alarm rows", "rows"], 2), "minutes": (["minute"], 3),
                        "verdict": (["verdict"], 4)})
    out = []
    for cells, texts in data_rows(table):
        issue = pick(texts, c["issue"])
        if not issue:
            continue
        out.append({"issue": issue, "assets": pick(texts, c["assets"]),
                    "alarm_rows": to_int(pick(texts, c["rows"])),
                    "minutes": to_num(pick(texts, c["minutes"])),
                    "verdict": pick(texts, c["verdict"])})
    return out


def parse_quality(table):
    c = columns(table, {"report": (["report"], 0), "files": (["file"], 1),
                        "state": (["state"], 2), "finding": (["finding"], 3),
                        "meaning": (["mean"], 4)})
    out = []
    for cells, texts in data_rows(table):
        report = pick(texts, c["report"])
        if not report:
            continue
        out.append({"report": report, "files": to_int(pick(texts, c["files"])),
                    "state": pick(texts, c["state"]), "finding": pick(texts, c["finding"]),
                    "meaning": pick(texts, c["meaning"])})
    return out


PARSERS = {"kpis": parse_kpis, "actions": parse_actions, "attention": parse_attention,
           "alarms": parse_alarms, "quality": parse_quality}


# ---------------------------------------------------------------- parse a brief

def parse_brief(path):
    """Read one daily brief into a dict of rows. Raises ValueError if it is not a brief."""
    from docx import Document

    doc = Document(path)
    filename = os.path.basename(path)
    body_text = "\n".join(p.text.strip() for p in doc.paragraphs)

    if not is_brief_text(body_text):
        raise ValueError("no 'Operating day:' line found, so this is not a daily brief")
    date_in_doc, date_in_name = date_from_text(body_text), date_from_filename(filename)
    date = date_in_doc or date_in_name
    if not date:
        raise ValueError("could not read the operating day")

    warnings = []
    if date_in_doc and date_in_name and date_in_doc != date_in_name:
        warnings.append(f"the filename says {date_in_name} but the document says "
                        f"{date_in_doc}; using the document date")

    summary, in_summary = [], False        # text under the "Today in 30 seconds" heading
    for p in doc.paragraphs:
        style = p.style.name if p.style is not None else ""
        text = p.text.strip()
        if style.startswith(("Heading", "Title")):
            in_summary = "30 seconds" in text.lower()
        elif in_summary and text:
            summary.append(text)

    result = {"kpis": [], "actions": [], "attention": [], "alarms": [], "quality": []}
    seen = set()
    for table in doc.tables:
        kind = classify(table)
        if kind is None:
            warnings.append("a table with an unknown layout was not stored in SQLite "
                            "(its text is still searchable)")
            continue
        seen.add(kind)
        result[kind].extend(PARSERS[kind](table))

    for kind, label in EXPECTED.items():
        if kind not in seen:
            warnings.append(f"no '{label}' table found; has the template changed?")

    return {"date": date, "source_file": filename, "summary": "\n".join(summary),
            "warnings": warnings, **result}


# ---------------------------------------------------------------- SQLite

def connect(db_file=DB_FILE):
    conn = sqlite3.connect(db_file)
    conn.executescript(SCHEMA)
    return conn


def _delete_rows(conn, date):
    for table in DATA_TABLES + ["briefs"]:
        conn.execute(f"DELETE FROM {table} WHERE date = ?", (date,))


def save_brief(data, db_file=DB_FILE):
    """Store a parsed brief. The rows already stored for that date are replaced."""
    conn, d = connect(db_file), data["date"]
    try:
        with conn:                                          # one transaction: all or nothing
            _delete_rows(conn, d)
            conn.execute("INSERT INTO briefs VALUES (?,?,?,?,?)",
                         (d, data["source_file"], data["summary"],
                          datetime.now().isoformat(timespec="seconds"), PARSER_VERSION))
            conn.executemany(
                "INSERT OR REPLACE INTO kpis VALUES (?,?,?,?,?,?,?)",
                [(d, r["field"], r["label"], r["value_text"], r["value_num"], r["unit"],
                  r["note"]) for r in data["kpis"]])
            conn.executemany(
                "INSERT INTO actions (date,rank,priority,asset,issue,evidence,kwh_per_day,action)"
                " VALUES (?,?,?,?,?,?,?,?)",
                [(d, r["rank"], r["priority"], r["asset"], r["issue"], r["evidence"],
                  r["kwh_per_day"], r["action"]) for r in data["actions"]])
            conn.executemany(
                "INSERT INTO attention_inverters (date,inverter_label,block,inverter,kwh_today,"
                "vs_fleet_pct,efficiency_pct,max_temp_c,note) VALUES (?,?,?,?,?,?,?,?,?)",
                [(d, r["inverter_label"], r["block"], r["inverter"], r["kwh_today"],
                  r["vs_fleet_pct"], r["efficiency_pct"], r["max_temp_c"], r["note"])
                 for r in data["attention"]])
            conn.executemany(
                "INSERT INTO alarm_issues (date,issue,assets,alarm_rows,minutes,verdict)"
                " VALUES (?,?,?,?,?,?)",
                [(d, r["issue"], r["assets"], r["alarm_rows"], r["minutes"], r["verdict"])
                 for r in data["alarms"]])
            conn.executemany(
                "INSERT INTO data_quality (date,report,files,state,finding,meaning)"
                " VALUES (?,?,?,?,?,?)",
                [(d, r["report"], r["files"], r["state"], r["finding"], r["meaning"])
                 for r in data["quality"]])
    finally:
        conn.close()


def delete_brief(date, source_file=None, db_file=DB_FILE):
    """Delete one day. If source_file is given, only delete when that file stored the day."""
    if not os.path.exists(db_file):
        return False
    conn = connect(db_file)
    try:
        row = conn.execute("SELECT source_file FROM briefs WHERE date = ?", (date,)).fetchone()
        if row is None or (source_file and row[0] != source_file):
            return False
        with conn:
            _delete_rows(conn, date)
        return True
    finally:
        conn.close()


def stored_source(date, db_file=DB_FILE):
    """The file that stored this day, or None if the day is not in the database."""
    if not os.path.exists(db_file):
        return None
    conn = connect(db_file)
    try:
        row = conn.execute("SELECT source_file FROM briefs WHERE date = ?", (date,)).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def count_briefs(db_file=DB_FILE):
    if not os.path.exists(db_file):
        return 0
    conn = connect(db_file)
    try:
        return conn.execute("SELECT COUNT(*) FROM briefs").fetchone()[0]
    finally:
        conn.close()


# ---------------------------------------------------------------- command line check

def _show(data):
    print(f"Operating day: {data['date']}   (file: {data['source_file']})")
    print(f"Summary: {data['summary'][:110]}...\n")
    for kind, title in [("kpis", "KPIs"), ("actions", "Actions"),
                        ("attention", "Inverters needing attention"),
                        ("alarms", "Alarm issues"), ("quality", "Data quality")]:
        print(f"{title}: {len(data[kind])} rows")
        for r in data[kind]:
            print("   ", {k: (v if not isinstance(v, str) or len(v) < 45 else v[:42] + "...")
                          for k, v in r.items()})
    for w in data["warnings"]:
        print("WARNING:", w)


if __name__ == "__main__":
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not paths:
        print("Usage: python Code_Solar_brief.py path/to/brief.docx [--save]")
        sys.exit(1)
    parsed = parse_brief(paths[0])
    _show(parsed)
    if "--save" in sys.argv:
        save_brief(parsed)
        print(f"\nSaved to {DB_FILE}")