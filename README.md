<h1 align="center">☀️ SolarCore</h1>

<p align="center">
  <b>An offline assistant that answers questions about solar power plants, and nothing else.</b><br>
  Runs fully on your machine with Ollama. No plant data leaves your computer.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue">
  <img alt="Ollama" src="https://img.shields.io/badge/LLM-Ollama-black">
  <img alt="ChromaDB" src="https://img.shields.io/badge/Vector%20DB-ChromaDB-orange">
  <img alt="SQLite" src="https://img.shields.io/badge/Exact%20data-SQLite-lightgrey">
</p>

---

## ✨ Features

- **Exact answers for numbers.** Questions like *"What was the peak output on 5 October?"* are answered straight from SQLite. No LLM is involved, so the answer cannot be misread or invented.
- **Hybrid search for everything else.** ChromaDB embeddings and BM25 keyword search find the best passages, and a local model answers only from them.
- **Solar-only.** Unrelated questions are refused, and missing information gets an honest "I don't have that information".
- **Incremental ingestion.** New daily data is added on top of the old data. Nothing is deleted, nothing is duplicated.
- **Tool calling (experimental).** A plain `llama3.2` model chooses from a fixed set of plant tools.

---

## 🧭 How it works

```mermaid
flowchart TD
    A["data/ folder<br>.docx .pdf .txt .csv .md + urls.txt"] --> B["Code_Solar_ingest.py"]
    B --> C[("ChromaDB<br>chunks + embeddings")]
    B --> D["Code_Solar_brief.py"]
    D --> E[("SQLite<br>exact daily numbers")]

    Q["Your question"] --> R{"Code_Solar_Query.py"}
    R -->|"numbers in the daily brief"| E
    R -->|"everything else"| C
    C --> L["Ollama LLM"]
    E --> ANS["Answer"]
    L --> ANS
```

---

## 📁 Files

| File | Purpose |
|---|---|
| `Code_Solar_ingest.py` | Reads documents and web pages, chunks and embeds them into ChromaDB. Only new or changed sources are processed. |
| `Code_Solar_brief.py` | Parses the Daily Plant Brief (.docx) into exact rows in SQLite. Called automatically by ingest. |
| `Code_Solar_Query.py` | The assistant. Routes each question to an exact lookup or to search + LLM, and logs timings. |
| `Code_Solar_Tools.py` | Tool contract: schemas, argument validation and tool implementations. |
| `Code_Solar_orchestrator.py` | A basic tool-calling loop using `llama3.2`. |

---

## 🚀 Quick start

**1. Install requirements**

```bash
pip install ollama chromadb python-docx pypdf requests beautifulsoup4 jsonschema
ollama pull llama3.2
ollama pull nomic-embed-text
```

**2. Add your data**

Put files in the `data/` folder (`.docx`, `.pdf`, `.txt`, `.csv`, `.md`). To include web pages, add one URL per line in `data/urls.txt`.

**3. Build the databases**

```bash
python Code_Solar_ingest.py
```

**4. Ask questions**

```bash
python Code_Solar_Query.py
```

---

## 💬 Example questions

| Answered from | Examples |
|---|---|
| **SQLite** (exact, instant) | "What was the peak output on 5 October?"<br>"What is wrong with INV 91?"<br>"Show the P1 actions"<br>"Average specific yield last 7 days" |
| **Search + LLM** | "What is a Buchholz relay?"<br>"Explain work order WO-02" |

**Dates understood:** `5 October`, `Oct 5th`, `2026-10-05`, `05-10-2026`, `latest`, `today`, `yesterday`, `last 7 days`, `this week`, `this month`.

When a question names a day, search is limited to that day's brief plus the reference documents, so figures from different days are never mixed.

---

## 📥 Managing data

```bash
python Code_Solar_ingest.py                       # add new or changed data only
python Code_Solar_ingest.py --rebuild             # rebuild the search database
python Code_Solar_ingest.py --remove "file.docx"  # remove one source
```

- A daily brief is recognised by its `Operating day:` line and tagged with that date.
- If two files claim the same day, the second is skipped and nothing is overwritten.
- `ingested.json` remembers what was processed, so interrupted runs can simply be re-run.

<details>
<summary><b>SQLite tables</b></summary>

| Table | Content |
|---|---|
| `briefs` | One row per daily brief |
| `kpis` | Headline figures (generation, peak output, yield ...) |
| `actions` | "Do these today" |
| `attention_inverters` | Inverters that need attention |
| `alarm_issues` | Alarms grouped into issues |
| `data_quality` | "Can you trust today's numbers" |

Check one brief by hand:

```bash
python Code_Solar_brief.py data/SP100_Daily_Plant_Brief_2026-10-05.docx
python Code_Solar_brief.py data/SP100_Daily_Plant_Brief_2026-10-05.docx --save
```

</details>

---

## 🛠️ Tool calling (experimental)

`Code_Solar_Tools.py` defines five tools. Every call is validated before it runs (valid plant, real dates, maximum 31-day range, inverter must exist).

| Tool | Purpose |
|---|---|
| `search_docs` | Search SOPs, manuals, alarm lists, incident reports, standards |
| `get_generation` | Energy and irradiation per day, per plant or per inverter |
| `get_alarms` | Alarms and faults in a date range |
| `get_work_orders` | Open jobs and repair history |
| `calc_pr` | Performance ratio = AC energy / (DC capacity × POA irradiation / 1 kW/m²) |

```bash
python Code_Solar_Tools.py          # test the tool layer without a model
python Code_Solar_orchestrator.py   # run the tool-calling loop
```

> **Note:** the tool contract is **v1 (frozen)**. Do not rename tools or arguments once training data is generated. Add changes only in v2.

---

## ⚙️ Configuration

| Setting | File | Default |
|---|---|---|
| Chat model | `Code_Solar_Query.py`, `Code_Solar_orchestrator.py` | `llama3.2` |
| Embedding model | `Code_Solar_ingest.py`, `Code_Solar_Query.py` | `nomic-embed-text` |
| Chunk size / overlap | `Code_Solar_ingest.py` | 500 / 50 characters |
| Chunks sent to model | `Code_Solar_Query.py` | 4 |

Use the same embedding model for ingest and query. If chunk or embedding settings change, ingest rebuilds the search database once automatically.

---

## 🚧 Status and known limitations

- [x] Exact lookups from daily briefs (SQLite)
- [x] Hybrid search + local LLM
- [x] Incremental ingestion
- [ ] Tool data is mock data for placeholder plants `P1` and `P2`; replace with real read-only queries
- [ ] `search_docs` category filter expects folder-style source names, but ingest stores plain file names
- [ ] `search_docs` embeds queries with a `search_query:` prefix that ingest does not use; keep them consistent
- [ ] Fine-tune a small model for tool calling
- [ ] Read SCADA export files (such as `.arx`)

---

<details>
<summary><b>Folder layout</b></summary>

```text
.
├── data/                    input files and urls.txt
├── chroma_db/               search database (created by ingest)
├── solar_data.db            exact numbers (created by ingest)
├── ingested.json            manifest of processed sources
├── query_timing_log.csv     timing log
├── Code_Solar_ingest.py
├── Code_Solar_brief.py
├── Code_Solar_Query.py
├── Code_Solar_Tools.py
└── Code_Solar_orchestrator.py
```

</details>
