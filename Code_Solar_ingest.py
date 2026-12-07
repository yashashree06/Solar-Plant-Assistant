"""
Code_Solar_ingest.py  (incremental version + dates + SQLite)
Reads solar plant data from ./data (.docx, .pdf, .txt, .csv, .md) AND from web pages
listed in ./data/urls.txt (one URL per line). Splits everything into chunks, generates
embeddings with Ollama, and stores them in a local ChromaDB collection.

Incremental behaviour:
  - The database is NEVER deleted. New data is added to what is already there.
  - Every chunk gets a stable ID and is stored with upsert, so running the script twice
    never creates duplicates.
  - A manifest file (ingested.json) remembers a fingerprint of every source already
    processed. Unchanged sources are skipped, so only NEW or CHANGED sources are embedded.
  - If a source changed, only that source's old chunks are replaced.

Dates and exact numbers:
  - A Daily Plant Brief is recognised by its "Operating day:" line. Every chunk of a brief
    is tagged with that date (metadata "date" and "date_num", e.g. 20261005) and with
    doc_type "daily_brief". Other files (maintenance plan, PDFs) get no date.
  - The numbers in the brief's tables are also stored as exact rows in solar_data.db
    (SQLite) by Code_Solar_brief.py. Nothing extra to run: it happens during ingest.

Usage:
  python Code_Solar_ingest.py            -> add new / changed data only
  python Code_Solar_ingest.py --rebuild  -> rebuild the search database from the files in data/
  python Code_Solar_ingest.py --remove "file.docx"  -> delete one source from the databases

Keep Code_Solar_brief.py in the same folder as this file.
"""

import glob
import hashlib
import json
import os
import sys
import time

import chromadb
import ollama
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

import Code_Solar_brief as briefs

DATA_DIR = "data"
DB_DIR = "chroma_db"
MANIFEST_FILE = "ingested.json"    # remembers what was already ingested
EMBED_MODEL = "nomic-embed-text"   # query and report scripts must use the same model
CHUNK_SIZE = 500        # characters per chunk
CHUNK_OVERLAP = 50      # characters repeated between neighbouring chunks
METADATA_VERSION = 2    # raise when the chunk metadata or label format changes
URLS_FILE = "urls.txt"
BATCH_SIZE = 64         # chunks written to the database per call


# ---------------------------------------------------------------- readers
# Every reader returns plain text. Lines that start with "#" are headings.

def read_docx(path):
    """Read a Word file: headings, paragraphs and tables, in document order.
    Each table row becomes one line:  cell | cell | cell"""
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError:
        raise RuntimeError("python-docx is not installed (pip install python-docx)")

    doc, parts = Document(path), []
    for el in doc.element.body.iterchildren():
        if el.tag.endswith("}p"):
            para = Paragraph(el, doc)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "") if para.style is not None else ""
            parts.append(f"# {text}" if style.startswith(("Heading", "Title")) else text)
        elif el.tag.endswith("}tbl"):
            for row in Table(el, doc).rows:
                cells = []
                for cell in row.cells:
                    t = " ".join(cell.text.split())          # also flattens line breaks
                    if t and (not cells or t != cells[-1]):  # merged cells repeat
                        cells.append(t)
                if cells:
                    parts.append(" | ".join(cells))
    return "\n".join(parts)


def read_pdf(path):
    """Extract all text from a PDF file, page by page."""
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def fetch_url_text(url):
    """Fetch a webpage and extract its readable text, stripping scripts/nav/etc."""
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "form"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def read_urls(data_dir):
    """Read urls.txt (one URL per line) and fetch each page's text.
    Returns (url, text, None); the None means there is no local file."""
    docs = []
    urls_path = os.path.join(data_dir, URLS_FILE)
    if not os.path.exists(urls_path):
        return docs
    with open(urls_path, "r", encoding="utf-8") as f:
        urls = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    for url in urls:
        try:
            text = fetch_url_text(url)
            if text.strip():
                docs.append((url, text, None))
            else:
                print(f"Warning: no extractable text at {url}")
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
    return docs


def read_files(data_dir):
    """Read all supported files in data_dir. Returns a list of (filename, text, path)."""
    docs = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*"))):
        filename = os.path.basename(path)
        lower = filename.lower()

        if filename == URLS_FILE or filename.startswith("~$"):
            continue   # urls handled separately; ~$ files are Word lock files

        try:
            if lower.endswith((".txt", ".csv", ".md")):
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            elif lower.endswith(".docx"):
                text = read_docx(path)
            elif lower.endswith(".pdf"):
                text = read_pdf(path)
            else:
                continue
        except Exception as e:
            print(f"Failed to read {filename}: {e}")
            continue

        if text.strip():
            docs.append((filename, text, path))
        else:
            print(f"Warning: no extractable text in {filename} (likely a scanned PDF)")
    return docs


# ---------------------------------------------------------------- chunking

def chunk_text(text, source, date=None, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into chunks at line boundaries. Each chunk starts with
    '[source | date | section heading]' so figures stay linked to their document, day and section."""
    chunks, buf, size, heading = [], [], 0, ""

    def flush(keep_overlap):
        nonlocal buf, size
        if buf:
            label = " | ".join(x for x in (source, f"date {date}" if date else "", heading) if x)
            chunks.append(f"[{label}]\n" + "\n".join(buf))
        tail, total = [], 0
        if keep_overlap:
            for line in reversed(buf):           # repeat the last few lines in the next chunk
                if total + len(line) > overlap:
                    break
                tail.insert(0, line)
                total += len(line)
        buf, size = tail, total

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):                  # a new section starts a new chunk
            flush(keep_overlap=False)
            buf, size = [], 0
            heading = line.lstrip("#").strip()
            continue
        for i in range(0, len(line), chunk_size):  # very long lines are cut into pieces
            piece = line[i:i + chunk_size]
            if size + len(piece) > chunk_size and buf:
                flush(keep_overlap=True)
            buf.append(piece)
            size += len(piece)
    flush(keep_overlap=False)
    return chunks


# ---------------------------------------------------------------- manifest + ids

def sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def settings_signature():
    """If the embedding model, chunk settings or metadata format change, old chunks are no
    longer comparable, so the search database must be rebuilt."""
    return f"{EMBED_MODEL}|{CHUNK_SIZE}|{CHUNK_OVERLAP}|meta{METADATA_VERSION}"


def load_manifest():
    if os.path.exists(MANIFEST_FILE):
        try:
            with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            print("Warning: manifest unreadable, starting a fresh one.")
    # No manifest = database from an older script (or no database at all).
    # settings=None forces a one-time clean rebuild so old IDs and metadata are gone.
    return {"settings": None, "sources": {}}


def save_manifest(manifest):
    tmp = MANIFEST_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, MANIFEST_FILE)       # atomic: never leaves a half-written file


def make_chunk_id(source, index, chunk):
    """Stable ID: same source + same position + same text = same ID every run."""
    return f"{sha1(source)[:10]}-{index:05d}-{sha1(chunk)[:12]}"


# ---------------------------------------------------------------- daily briefs -> SQLite

class DateConflict(Exception):
    """Two different files claim the same operating day."""


def store_brief_rows(path, source, old_date):
    """Parse a daily brief into SQLite. Returns the brief's date, or None if it failed.
    Raises DateConflict if another file already stored that day (nothing is overwritten)."""
    try:
        data = briefs.parse_brief(path)
        owner = briefs.stored_source(data["date"])
        if owner and owner != source:
            raise DateConflict(
                f"the 'Operating day' is {data['date']}, but that day is already stored from "
                f"'{owner}'. Nothing was overwritten. If this file is a corrected version, run: "
                f'python Code_Solar_ingest.py --remove "{owner}"  and then ingest again. '
                f"If its 'Operating day' line is wrong, fix the date inside the document.")
        if old_date and old_date != data["date"]:
            briefs.delete_brief(old_date, source_file=source)   # the file's day has changed
        briefs.save_brief(data)
    except DateConflict:
        raise
    except Exception as e:
        print(f"  Warning: could not store the numbers of {source} in SQLite: {e}")
        return None
    print(f"  SQLite: {data['date']} -> {len(data['kpis'])} KPIs, {len(data['actions'])} actions, "
          f"{len(data['attention'])} inverters, {len(data['alarms'])} alarm issues, "
          f"{len(data['quality'])} data-quality rows")
    for w in data["warnings"]:
        print(f"  Warning: {w}")
    return data["date"]


# ---------------------------------------------------------------- remove

def remove_sources(names):
    """Delete the given sources (filenames or URLs) from the databases and manifest."""
    manifest = load_manifest()
    if manifest.get("settings") is None:
        print("No ingested.json found. Run the ingest once before removing anything.")
        return
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        collection = client.get_collection("solar_data")
    except Exception:
        print("No database found.")
        return

    for name in names:
        entry = manifest["sources"].get(name)
        if entry is None:
            print(f"Not found: {name}")
            print("Sources in the database:")
            for known in sorted(manifest["sources"]):
                print(f"  {known}")
            continue
        collection.delete(where={"source": name})
        if entry.get("doc_type") == "daily_brief" and entry.get("date"):
            if briefs.delete_brief(entry["date"], source_file=name):
                print(f"Removed SQLite rows for {entry['date']}")
        del manifest["sources"][name]
        save_manifest(manifest)
        print(f"Removed: {name}")

    print(f"\nChunks left in database: {collection.count()}")
    print("Note: if the file is still in the data/ folder, the next ingest will add it again. "
          "Move or delete it from data/ too.")


# ---------------------------------------------------------------- main

def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    if "--remove" in sys.argv:
        names = [a for a in sys.argv[sys.argv.index("--remove") + 1:] if not a.startswith("--")]
        if not names:
            print('Usage: python Code_Solar_ingest.py --remove "filename.docx" ["other.pdf" ...]')
        else:
            remove_sources(names)
        return

    rebuild = "--rebuild" in sys.argv

    docs = read_files(DATA_DIR) + read_urls(DATA_DIR)
    if not docs:
        print(f"No files found in '{DATA_DIR}/' and no urls.txt with links. Add solar plant data first.")
        return

    client = chromadb.PersistentClient(path=DB_DIR)
    manifest = load_manifest()

    # Wipe the search database only when explicitly asked, or when settings changed.
    # (The SQLite numbers are never wiped here; each brief's rows are replaced when it is read.)
    if rebuild or manifest.get("settings") != settings_signature():
        if not rebuild:
            print("First run of this version, or embedding/chunk settings changed: "
                  "rebuilding everything once.")
        try:
            client.delete_collection("solar_data")
        except Exception:
            pass
        manifest = {"settings": settings_signature(), "sources": {}}

    collection = client.get_or_create_collection("solar_data")

    started = time.perf_counter()
    added = skipped = updated = 0

    for source, text, path in docs:
        fingerprint = sha1(text)
        previous = manifest["sources"].get(source)
        is_brief = path is not None and briefs.is_brief_text(text)

        reason = "changed"
        if previous and previous["hash"] == fingerprint:
            # Same content. A brief is only re-read if the SQLite parser rules were updated.
            if not is_brief or previous.get("sql") == briefs.PARSER_VERSION:
                skipped += 1
                print(f"{source}: unchanged, skipped")
                continue
            reason = "parser updated"

        try:
            sql_date = store_brief_rows(path, source, (previous or {}).get("date")) if is_brief else None
        except DateConflict as e:
            skipped += 1
            print(f"{source}: SKIPPED, {e}")
            continue
        doc_date = sql_date or (briefs.find_date(text, source) if is_brief else None)
        doc_type = "daily_brief" if is_brief else ("web" if path is None else "reference")

        chunks = [c for c in chunk_text(text, source, doc_date) if c.strip()]
        if not chunks:
            continue

        # Source existed but changed: remove only ITS old chunks.
        if previous:
            collection.delete(where={"source": source})
            updated += 1
            print(f"{source}: {reason}, replacing {previous['chunks']} old chunks with {len(chunks)} new")
        else:
            added += 1
            print(f"{source}: new, {len(chunks)} chunks"
                  + (f" (daily brief, {doc_date})" if is_brief and doc_date else ""))

        metadata = {"source": source, "doc_type": doc_type}
        if doc_date:
            metadata["date"] = doc_date
            metadata["date_num"] = int(doc_date.replace("-", ""))   # for range filters

        ids, embeddings, documents, metadatas = [], [], [], []
        for i, chunk in enumerate(chunks):
            ids.append(make_chunk_id(source, i, chunk))
            embeddings.append(ollama.embeddings(model=EMBED_MODEL, prompt=chunk)["embedding"])
            documents.append(chunk)
            metadatas.append(dict(metadata))

            if len(ids) >= BATCH_SIZE:
                collection.upsert(ids=ids, embeddings=embeddings,
                                  documents=documents, metadatas=metadatas)
                ids, embeddings, documents, metadatas = [], [], [], []
        if ids:
            collection.upsert(ids=ids, embeddings=embeddings,
                              documents=documents, metadatas=metadatas)

        # Save progress after every source, so an interrupted run can simply be re-run.
        manifest["sources"][source] = {
            "hash": fingerprint, "chunks": len(chunks), "doc_type": doc_type,
            "date": doc_date, "sql": briefs.PARSER_VERSION if sql_date else None}
        save_manifest(manifest)

    save_manifest(manifest)
    print(f"\nDone in {time.perf_counter() - started:.0f} s | "
          f"new: {added}, updated: {updated}, skipped: {skipped} | "
          f"total chunks in database: {collection.count()} | "
          f"daily briefs in SQLite: {briefs.count_briefs()}")


if __name__ == "__main__":
    main()