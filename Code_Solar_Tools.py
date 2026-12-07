"""
Code_Solar_Tools.py  -  SolarCore tool contract (v1, FROZEN)

The single source of truth for the tools the model can call. Used by:
  - generate_dataset.py  (step 3): writes TOOL_SCHEMAS into every training example
                                   and uses the mock tools for realistic responses
  - the orchestrator     (step 5): validates the model's calls and runs them

Once you start generating training data, DO NOT rename tools or arguments.
Add a new tool or optional argument only with a new dataset version (v2).
"""

import hashlib
import json
import random
import re
from datetime import date, timedelta

from jsonschema import Draft7Validator

TOOLS_VERSION = "v1"

# Placeholder plant config. Moves to the company YAML in the orchestrator step.
PLANTS = {
    "P1": {"name": "Plant 1", "capacity_kwp": 50000, "inverters": 20},
    "P2": {"name": "Plant 2", "capacity_kwp": 30000, "inverters": 12},
}
INVERTER_ID = r"^INV-\d{2}$"
DATE = r"^\d{4}-\d{2}-\d{2}$"
MAX_RANGE_DAYS = 31
DOC_CATEGORIES = ["sops", "manuals", "alarms", "incidents", "reports", "standards"]




def _fn(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False}}}

_plant = {"type": "string", "enum": list(PLANTS), "description": "Plant ID."}
_date_from = {"type": "string", "pattern": DATE, "description": "Start date, YYYY-MM-DD."}
_date_to = {"type": "string", "pattern": DATE,
            "description": f"End date, YYYY-MM-DD. Defaults to date_from. Max {MAX_RANGE_DAYS} days."}

TOOL_SCHEMAS = [
    _fn("search_docs",
        "Search plant documents (SOPs, O&M manuals, alarm code lists, incident reports, "
        "standards). Use for procedures, specifications, alarm meanings and past incidents.",
        {"query": {"type": "string", "minLength": 3, "description": "What to look for."},
         "category": {"type": "string", "enum": DOC_CATEGORIES,
                      "description": "Optional: restrict to one document category."},
         "top_k": {"type": "integer", "minimum": 1, "maximum": 8,
                   "description": "Number of passages, default 4."}},
        ["query"]),
    _fn("get_generation",
        "Energy generation and plane-of-array irradiation for a plant, per day. "
        "Use level='inverter' to find which inverters underperformed.",
        {"plant": _plant, "date_from": _date_from, "date_to": _date_to,
         "level": {"type": "string", "enum": ["plant", "inverter"],
                   "description": "Aggregate for the plant or break down per inverter."},
         "inverter_id": {"type": "string", "pattern": INVERTER_ID,
                         "description": "Optional: one inverter, e.g. INV-07."}},
        ["plant", "date_from", "level"]),
    _fn("get_alarms",
        "Alarms and fault events raised by plant equipment in a date range.",
        {"plant": _plant, "date_from": _date_from, "date_to": _date_to,
         "device_id": {"type": "string", "description": "Optional: e.g. INV-07."},
         "severity": {"type": "string", "enum": ["critical", "major", "minor", "all"],
                      "description": "Default 'all'."},
         "active_only": {"type": "boolean", "description": "Only alarms not yet cleared."}},
        ["plant", "date_from"]),
    _fn("get_work_orders",
        "Maintenance work orders: open jobs, history of repairs on a device.",
        {"plant": _plant,
         "status": {"type": "string", "enum": ["open", "in_progress", "closed", "all"],
                    "description": "Default 'open'."},
         "device_id": {"type": "string", "description": "Optional: e.g. INV-07."},
         "date_from": _date_from, "date_to": _date_to},
        ["plant"]),
    _fn("calc_pr",
        "Performance ratio = AC energy / (DC capacity x POA irradiation / 1 kW/m2). "
        "Use values returned by get_generation; never estimate PR mentally.",
        {"energy_kwh": {"type": "number", "exclusiveMinimum": 0},
         "irradiation_kwh_m2": {"type": "number", "exclusiveMinimum": 0,
                                "description": "Plane-of-array irradiation for the same period."},
         "capacity_kwp": {"type": "number", "exclusiveMinimum": 0,
                          "description": "DC capacity at STC."}},
        ["energy_kwh", "irradiation_kwh_m2", "capacity_kwp"]),
]

_SCHEMA_BY_NAME = {t["function"]["name"]: t["function"]["parameters"] for t in TOOL_SCHEMAS}



def validate_call(name, args):
    """Return a list of error strings; empty list = valid call."""
    if name not in _SCHEMA_BY_NAME:
        return [f"unknown tool '{name}'"]
    if not isinstance(args, dict):
        return ["arguments must be a JSON object, not a string"]
    errors = [e.message for e in Draft7Validator(_SCHEMA_BY_NAME[name]).iter_errors(args)]
    if errors:
        return errors
    # checks JSON Schema can't express
    for key in ("date_from", "date_to"):
        if key in args:
            try:
                date.fromisoformat(args[key])
            except ValueError:
                errors.append(f"{key} is not a real date: {args[key]}")
    if not errors and "date_from" in args and "date_to" in args:
        span = (date.fromisoformat(args["date_to"]) - date.fromisoformat(args["date_from"])).days
        if span < 0:
            errors.append("date_to is before date_from")
        elif span >= MAX_RANGE_DAYS:
            errors.append(f"range is {span + 1} days; max {MAX_RANGE_DAYS}")
    if "inverter_id" in args and "plant" in args:
        n = int(args["inverter_id"][4:])
        if not 1 <= n <= PLANTS[args["plant"]]["inverters"]:
            errors.append(f"{args['inverter_id']} does not exist in {args['plant']}")
    return errors


def calc_pr(energy_kwh, irradiation_kwh_m2, capacity_kwp):
    reference_yield = capacity_kwp * irradiation_kwh_m2 / 1.0   # kWh at STC efficiency
    pr = energy_kwh / reference_yield
    return {"pr": round(pr, 4), "pr_percent": round(pr * 100, 1),
            "reference_yield_kwh": round(reference_yield, 1),
            "note": "PR above 100% usually means wrong capacity or irradiation input" if pr > 1 else ""}


def search_docs(query, category=None, top_k=4):
    """Real implementation over the ChromaDB index built by ingest.py."""
    import chromadb, ollama
    col = chromadb.PersistentClient(path="chroma_db").get_collection("solar_data")
    emb = ollama.embed(model="nomic-embed-text", input=["search_query: " + query])["embeddings"][0]
    res = col.query(query_embeddings=[emb], n_results=top_k * 3 if category else top_k)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if category and not meta["source"].startswith(category + "/"):
            continue
        hits.append({"source": meta["source"], "page": meta.get("page"),
                     "score": round(1 - dist, 3), "text": doc})
        if len(hits) == top_k:
            break
    return {"results": hits}


# --- Mock data tools: deterministic fake-but-realistic data for training examples.
# The orchestrator will swap these for read-only SQL queries (step 5).

def _rng(*parts):
    return random.Random(int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest(), 16))

def _days(date_from, date_to):
    d0 = date.fromisoformat(date_from)
    d1 = date.fromisoformat(date_to or date_from)
    return [(d0 + timedelta(i)).isoformat() for i in range((d1 - d0).days + 1)]

def mock_get_generation(plant, date_from, level, date_to=None, inverter_id=None, fault_inverter=None):
    cfg, out = PLANTS[plant], []
    per_inv_kwp = cfg["capacity_kwp"] / cfg["inverters"]
    for day in _days(date_from, date_to):
        r = _rng(plant, day)
        irr = round(r.uniform(4.2, 6.4), 2)            # kWh/m2/day, typical for South India
        pr = r.uniform(0.74, 0.82)
        invs = {}
        for i in range(1, cfg["inverters"] + 1):
            inv = f"INV-{i:02d}"
            e = per_inv_kwp * irr * pr * _rng(plant, day, inv).uniform(0.97, 1.03)
            invs[inv] = 0.0 if inv == fault_inverter else round(e, 1)
        if level == "plant":
            out.append({"date": day, "energy_kwh": round(sum(invs.values()), 1),
                        "poa_irradiation_kwh_m2": irr})
        else:
            keep = {inverter_id: invs[inverter_id]} if inverter_id else invs
            out.append({"date": day, "poa_irradiation_kwh_m2": irr, "inverters_kwh": keep})
    return {"plant": plant, "capacity_kwp": cfg["capacity_kwp"], "data": out}

ALARM_CODES = [("critical", "Grid overvoltage trip"), ("critical", "Isolation fault (Riso low)"),
               ("major", "IGBT over-temperature"), ("major", "DC string current zero"),
               ("minor", "Fan speed low"), ("minor", "Communication timeout")]

def mock_get_alarms(plant, date_from, date_to=None, device_id=None, severity="all",
                    active_only=False, force=None):
    alarms = []
    for day in _days(date_from, date_to):
        r = _rng("alarm", plant, day)
        for _ in range(r.randint(0, 3)):
            sev, text = r.choice(ALARM_CODES)
            alarms.append({"time": f"{day}T{r.randint(6, 18):02d}:{r.randint(0, 59):02d}",
                           "device": f"INV-{r.randint(1, PLANTS[plant]['inverters']):02d}",
                           "severity": sev, "message": text, "active": r.random() < 0.2})
    if force:                                           # e.g. {"device": "INV-07", ...}
        alarms.append(force)
    alarms = [a for a in alarms if (not device_id or a["device"] == device_id)
              and (severity == "all" or a["severity"] == severity)
              and (not active_only or a["active"])]
    return {"plant": plant, "count": len(alarms), "alarms": alarms[:20]}

def mock_get_work_orders(plant, status="open", device_id=None, date_from=None, date_to=None):
    r = _rng("wo", plant, status, device_id)
    jobs = ["Module cleaning block {}", "Replace string fuse", "IR thermography scan",
            "Inverter fan replacement", "Tighten DC connectors", "SCB inspection"]
    orders = [{"id": f"WO-{r.randint(1000, 9999)}", "device": device_id or f"INV-{r.randint(1, PLANTS[plant]['inverters']):02d}",
               "task": r.choice(jobs).format(r.randint(1, 9)),
               "status": status if status != "all" else r.choice(["open", "in_progress", "closed"])}
              for _ in range(r.randint(0, 4))]
    return {"plant": plant, "count": len(orders), "work_orders": orders}


IMPLEMENTATIONS = {"search_docs": search_docs, "get_generation": mock_get_generation,
                   "get_alarms": mock_get_alarms, "get_work_orders": mock_get_work_orders,
                   "calc_pr": calc_pr}

def execute_tool(name, args):
    """Validate, run, and return a JSON string (what goes into the 'tool' message)."""
    errors = validate_call(name, args)
    if errors:
        return json.dumps({"error": "; ".join(errors)})
    try:
        return json.dumps(IMPLEMENTATIONS[name](**args))
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})



if __name__ == "__main__":
    good = [("get_generation", {"plant": "P2", "date_from": "2026-09-26", "level": "inverter"}),
            ("get_alarms", {"plant": "P1", "date_from": "2026-09-20", "date_to": "2026-09-26",
                            "severity": "critical"}),
            ("get_work_orders", {"plant": "P1", "device_id": "INV-03"}),
            ("calc_pr", {"energy_kwh": 205000, "irradiation_kwh_m2": 5.4, "capacity_kwp": 50000})]
    bad = [("get_generation", '{"plant": "P2"}'),                               # string args
           ("get_generation", {"plant": "P9", "date_from": "2026-09-26", "level": "plant"}),
           ("get_alarms", {"plant": "P1", "date_from": "2026-02-30"}),
           ("get_generation", {"plant": "P2", "date_from": "2026-01-01", "date_to": "2026-03-01",
                               "level": "plant"}),
           ("get_generation", {"plant": "P2", "date_from": "2026-09-26", "level": "inverter",
                               "inverter_id": "INV-15"}),
           ("get_plant_status", {"plant": "P1"})]
    print(f"Tools {TOOLS_VERSION}: {[t['function']['name'] for t in TOOL_SCHEMAS]}\n")
    for name, args in good:
        errs = validate_call(name, args)
        assert not errs, (name, errs)
        print(f"OK   {name}: {execute_tool(name, args)[:110]}...")
    print()
    for name, args in bad:
        errs = validate_call(name, args)
        assert errs, (name, args)
        print(f"REJ  {name}: {errs[0]}")
    print("\nAll checks passed.")