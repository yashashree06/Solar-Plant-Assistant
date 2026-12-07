SolarCore: Solar Plant Assistant

A local, offline assistant that answers questions only about solar power plants. It runs on Ollama, so no plant data leaves the machine.

It combines three ideas:

Exact lookups for numbers (SQLite). Questions such as "What was the peak output on 5 October?" are answered straight from stored rows, with no LLM involved, so the answer cannot be misread or invented.
Hybrid search + LLM for everything else (ChromaDB embeddings + BM25 keyword search). The best chunks are given to a local model, which answers only from that context.
Tool calling (experimental). A plain llama3.2 model picks from a fixed set of plant tools (generation, alarms, work orders, document search, PR calculator). This is a stepping stone before fine-tuning a small model.
How it works
data/ (.docx .pdf .txt .csv .md + urls.txt)
        │
        ▼
Code_Solar_ingest.py ──► ChromaDB (chroma_db/)   chunks + embeddings, tagged with source and date
        │
        └─ Code_Solar_brief.py ──► SQLite (solar_data.db)   exact rows from each Daily Plant Brief

Code_Solar_Query.py     question ─► exact lookup (SQLite)  ─► answer      (no LLM, instant)
                                  └► hybrid search + Ollama ─► answer      (everything else)

Code_Solar_orchestrator.py + Code_Solar_Tools.py     question ─► model picks a tool ─► tool runs ─► answer
Files
File	What it does
Code_Solar_ingest.py	Reads documents and web pages, splits them into chunks, embeds them and stores them in ChromaDB. Incremental: only new or changed sources are processed.
Code_Solar_brief.py	Parses the Daily Plant Brief (.docx) into structured rows in SQLite. Called automatically by the ingest script.
Code_Solar_Query.py	The question-answering assistant. Routes each question to an exact SQLite lookup or to search + LLM, and logs timings.
Code_Solar_Tools.py	Tool contract: JSON schemas, argument validation and tool implementations.
Code_Solar_orchestrator.py	A basic tool-calling loop with llama3.2 that uses the tools above.
Requirements
Python 3.10+
Ollama installed and running
Python packages:
bash
pip install ollama chromadb python-docx pypdf requests beautifulsoup4 jsonschema
Models:
bash
ollama pull llama3.2
ollama pull nomic-embed-text
Quick start
Put your files in the data/ folder. Supported types: .docx, .pdf, .txt, .csv, .md. To include web pages, list one URL per line in data/urls.txt.
Build the databases:
bash
python Code_Solar_ingest.py
Ask questions:
bash
python Code_Solar_Query.py
(Optional) Try the tool-calling loop:
bash
python Code_Solar_orchestrator.py
Ingesting data
bash
python Code_Solar_ingest.py                       # add new or changed data only
python Code_Solar_ingest.py --rebuild             # rebuild the search database from data/
python Code_Solar_ingest.py --remove "file.docx"  # delete one source from the databases
Nothing is deleted on a normal run. New data is added every day on top of the old data.
Every chunk has a stable ID and is written with upsert, so running the script twice never creates duplicates.
A manifest (ingested.json) stores a fingerprint of each source. Unchanged sources are skipped; if a source changed, only its own old chunks are replaced.
A daily brief is recognised by its Operating day: line. Its chunks are tagged with that date and doc_type = daily_brief, and its tables are also stored as exact rows in SQLite.
If two files claim the same operating day, the second is skipped and nothing is overwritten. Use --remove on the old file first if the new one is a corrected version.
What goes into SQLite

solar_data.db has one row set per operating day:

Table	Content
briefs	One row per daily brief (date, source file, summary)
kpis	The headline figures (generation, peak output, yield ...)
actions	"Do these today" table
attention_inverters	Inverters that need attention
alarm_issues	Alarms, grouped into issues
data_quality	"Can you trust today's numbers" table

To check a brief by hand without saving anything:

bash
python Code_Solar_brief.py data/SP100_Daily_Plant_Brief_2026-10-05.docx
python Code_Solar_brief.py data/SP100_Daily_Plant_Brief_2026-10-05.docx --save
Asking questions

Code_Solar_Query.py tries an exact lookup first and falls back to search + LLM.

Exact lookup examples (SQLite, no LLM):

"What was the peak output on 5 October?"
"What is wrong with INV 91?"
"Show the P1 actions"
"Which reports were blank?"
"Average specific yield last 7 days"

Search + LLM examples:

"What is a Buchholz relay?"
"Explain work order WO-02"

Dates understood: 5 October, Oct 5th, 5 October 2026, 2026-10-05, 05-10-2026, latest / today / current, yesterday, last 7 days, this week, this month.

When a question names a day, the search is limited to that day's brief plus the reference documents, so figures from different days are never mixed.

If the answer is not in the data, the assistant says: "I don't have that information in the solar plant data." Unrelated questions are refused.

Every question prints its route and timing, and is appended to query_timing_log.csv so different models and settings can be compared.

Tools (tool-calling experiment)

Code_Solar_Tools.py defines the tools the model can call:

Tool	Purpose
search_docs	Search plant documents (SOPs, manuals, alarm lists, incident reports, standards)
get_generation	Energy generation and irradiation per day, at plant or inverter level
get_alarms	Alarms and fault events in a date range
get_work_orders	Open jobs and repair history for a device
calc_pr	Performance ratio = AC energy / (DC capacity × POA irradiation / 1 kW/m²)

Every call is validated against its JSON schema before it runs (valid plant ID, real dates, maximum 31-day range, inverter must exist). Invalid calls return an error message instead of crashing.

Code_Solar_orchestrator.py runs the loop: send the question and tool schemas to llama3.2, execute any tool calls, feed results back, and repeat for up to 3 rounds.

You can test the tool layer without a model:

bash
python Code_Solar_Tools.py

Note: the tool contract is marked v1 (frozen). Do not rename tools or arguments once training data is generated from them. Add new tools or optional arguments only in a new version (v2).

Configuration

Main settings sit at the top of each script:

Setting	Where	Default
Chat model	Code_Solar_Query.py, Code_Solar_orchestrator.py	llama3.2
Embedding model	Code_Solar_ingest.py, Code_Solar_Query.py	nomic-embed-text
Chunk size / overlap	Code_Solar_ingest.py	500 / 50 characters
Chunks sent to the model	Code_Solar_Query.py	4
Context window / max answer tokens	Code_Solar_Query.py	4096 / 250

The embedding model must be the same for ingest and query. If chunk or embedding settings change, the ingest script rebuilds the search database once automatically.

Project status and known limitations
Tool data (get_generation, get_alarms, get_work_orders) currently comes from mock functions with placeholder plants P1 and P2. They are meant to be replaced with read-only queries on the real database.
search_docs filters by document category using the source path prefix (for example sops/). The ingest script currently stores plain file names, so category filtering needs the documents to be organised accordingly.
search_docs adds a search_query: prefix to the query before embedding, while the ingest script embeds chunks without a prefix. Keep the two consistent for best retrieval.
The orchestrator uses a plain llama3.2 model. Fine-tuning a small model on tool-calling examples is a planned next step.
Plant data from SCADA software (for example .arx files) is not read yet. Supported inputs are .docx, .pdf, .txt, .csv, .md and web pages.
Folder layout
.
├── data/                       # input files (+ urls.txt)
├── chroma_db/                  # search database (created by ingest)
├── solar_data.db               # exact numbers (created by ingest)
├── ingested.json               # manifest of processed sources
├── query_timing_log.csv        # timing log (created on first question)
├── Code_Solar_ingest.py
├── Code_Solar_brief.py
├── Code_Solar_Query.py
├── Code_Solar_Tools.py
└── Code_Solar_orchestrator.py
