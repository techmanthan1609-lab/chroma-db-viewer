# ChromaDB Viewer

Local Streamlit app for inspecting the persisted ChromaDB in this repository.

## What it shows

- Collections, dimensions, embedding count, and SQLite table overview
- Documents with IDs, source file metadata, page labels, and document IDs
- Expandable full document text and metadata JSON
- Current-page filtering across text, IDs, and metadata
- Raw metadata table and CSV export for the visible records

## Run

```
Add chroma_db folder in root folder
```

```powershell
uv venv or python -m venv .venv
.\.venv\Scripts\activate
uv pip install -r requirements.txt or pip install -r requirements.txt
streamlit run app.py
```

The app defaults to `./chroma_db`. Use the sidebar field to point it at another
persisted Chroma directory if needed.
