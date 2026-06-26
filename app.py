from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import chromadb
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_DIR = ROOT_DIR / "chroma_db"
DOCUMENT_KEYS = ("document", "chroma:document", "#document")


st.set_page_config(
    page_title="ChromaDB Viewer",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


def first_present(values: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = values.get(key)
        if value not in (None, ""):
            return value
    return ""


def metadata_value(row: dict[str, Any]) -> Any:
    for key in ("string_value", "str_value", "int_value", "float_value", "bool_value"):
        value = row.get(key)
        if value is not None:
            return bool(value) if key == "bool_value" else value
    return None


def normalize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {}

    normalized = dict(metadata)
    node_content = normalized.get("_node_content")
    if isinstance(node_content, str):
        try:
            parsed = json.loads(node_content)
            if isinstance(parsed, dict):
                normalized["_node_content"] = parsed
        except json.JSONDecodeError:
            pass
    return normalized


def short_text(value: Any, limit: int = 220) -> str:
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    return text if len(text) <= limit else f"{text[:limit].rstrip()}..."


@st.cache_data(show_spinner=False)
def sqlite_overview(db_dir: str) -> dict[str, Any]:
    sqlite_file = Path(db_dir) / "chroma.sqlite3"
    if not sqlite_file.exists():
        return {"exists": False, "tables": [], "collections": [], "embedding_count": 0}

    with sqlite3.connect(sqlite_file) as con:
        con.row_factory = sqlite3.Row
        tables = [
            row["name"]
            for row in con.execute(
                "select name from sqlite_master where type='table' order by name"
            )
        ]
        collections = [
            dict(row)
            for row in con.execute(
                "select id, name, dimension from collections order by name"
            )
        ]
        embedding_count = con.execute("select count(*) from embeddings").fetchone()[0]

    return {
        "exists": True,
        "tables": tables,
        "collections": collections,
        "embedding_count": embedding_count,
    }


@st.cache_resource(show_spinner=False)
def chroma_client(db_dir: str) -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=db_dir)


@st.cache_data(show_spinner=False)
def collection_names(db_dir: str) -> list[str]:
    client = chroma_client(db_dir)
    return [collection.name for collection in client.list_collections()]


@st.cache_data(show_spinner=False)
def collection_records(
    db_dir: str, collection_name: str, limit: int, offset: int
) -> tuple[list[dict[str, Any]], int]:
    collection = chroma_client(db_dir).get_collection(collection_name)
    total = collection.count()
    data = collection.get(
        limit=limit,
        offset=offset,
        include=["documents", "metadatas"],
    )

    records: list[dict[str, Any]] = []
    for index, item_id in enumerate(data.get("ids", [])):
        metadata = normalize_metadata((data.get("metadatas") or [None])[index])
        document = (data.get("documents") or [None])[index]
        if not document:
            document = first_present(metadata, DOCUMENT_KEYS)

        records.append(
            {
                "id": item_id,
                "document": document or "",
                "metadata": metadata,
                "source_file": metadata.get("source_file") or metadata.get("file_name") or "",
                "page_label": metadata.get("page_label", ""),
                "document_id": metadata.get("document_id") or metadata.get("doc_id") or "",
                "ref_doc_id": metadata.get("ref_doc_id", ""),
                "file_type": metadata.get("file_type", ""),
                "file_size": metadata.get("file_size", ""),
            }
        )

    return records, total


@st.cache_data(show_spinner=False)
def raw_metadata_rows(db_dir: str, collection_name: str, limit: int = 500) -> pd.DataFrame:
    sqlite_file = Path(db_dir) / "chroma.sqlite3"
    if not sqlite_file.exists():
        return pd.DataFrame()

    query = """
        select
            c.name as collection,
            e.embedding_id,
            e.created_at,
            m.key,
            coalesce(
                m.string_value,
                cast(m.int_value as text),
                cast(m.float_value as text),
                cast(m.bool_value as text)
            ) as value
        from collections c
        join segments s on s.collection = c.id and s.scope = 'METADATA'
        join embeddings e on e.segment_id = s.id
        left join embedding_metadata m on m.id = e.id
        where c.name = ?
        order by e.id, m.key
        limit ?
    """
    with sqlite3.connect(sqlite_file) as con:
        return pd.read_sql_query(query, con, params=(collection_name, limit))


def records_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in records:
        rows.append(
            {
                "id": record["id"],
                "source_file": record["source_file"],
                "page": record["page_label"],
                "document_id": record["document_id"],
                "file_type": record["file_type"],
                "text": short_text(record["document"], 360),
            }
        )
    return pd.DataFrame(rows)


def filter_records(records: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    if not query:
        return records
    needle = query.casefold()
    filtered = []
    for record in records:
        haystack = " ".join(
            [
                str(record.get("id", "")),
                str(record.get("document", "")),
                json.dumps(record.get("metadata", {}), default=str),
            ]
        ).casefold()
        if needle in haystack:
            filtered.append(record)
    return filtered


def render_record(record: dict[str, Any]) -> None:
    title = record["source_file"] or record["id"]
    page = f" · page {record['page_label']}" if record["page_label"] else ""
    with st.expander(f"{title}{page}", expanded=False):
        left, right = st.columns([1.4, 1])
        with left:
            st.caption(record["id"])
            st.markdown("#### Document")
            st.text_area(
                "Document text",
                value=str(record["document"]),
                height=260,
                label_visibility="collapsed",
                key=f"text-{record['id']}",
            )
        with right:
            st.markdown("#### Metadata")
            st.json(record["metadata"], expanded=False)


def main() -> None:
    st.title("ChromaDB Viewer")

    with st.sidebar:
        st.header("Database")
        db_dir = st.text_input("Persist directory", value=str(DEFAULT_DB_DIR))
        db_path = Path(db_dir).expanduser()
        st.caption(str(db_path))

        if st.button("Refresh data", use_container_width=True):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    if not db_path.exists():
        st.error(f"Database directory not found: {db_path}")
        return

    overview = sqlite_overview(str(db_path))
    if not overview["exists"]:
        st.error(f"No chroma.sqlite3 file found in {db_path}")
        return

    try:
        names = collection_names(str(db_path))
    except Exception as exc:
        st.error(f"Could not open Chroma database: {exc}")
        return

    metric_cols = st.columns(3)
    metric_cols[0].metric("Collections", len(names))
    metric_cols[1].metric("Embeddings", overview["embedding_count"])
    metric_cols[2].metric("SQLite tables", len(overview["tables"]))

    if not names:
        st.info("No collections found in this Chroma database.")
        return

    collection_name = st.sidebar.selectbox("Collection", names)
    page_size = st.sidebar.slider("Rows per page", 5, 200, 50, step=5)

    selected_collection = next(
        (
            collection
            for collection in overview["collections"]
            if collection["name"] == collection_name
        ),
        {},
    )
    st.subheader(collection_name)
    st.caption(
        f"Collection ID: {selected_collection.get('id', 'unknown')} · "
        f"Dimension: {selected_collection.get('dimension') or 'unknown'}"
    )

    first_page_records, total = collection_records(str(db_path), collection_name, 1, 0)
    page_count = max((total + page_size - 1) // page_size, 1)
    page = st.sidebar.number_input("Page", min_value=1, max_value=page_count, value=1)
    offset = (page - 1) * page_size

    records, total = collection_records(str(db_path), collection_name, page_size, offset)
    st.caption(f"Showing {offset + 1 if total else 0}-{min(offset + page_size, total)} of {total}")

    query = st.text_input("Filter current page", placeholder="Search text, IDs, and metadata")
    visible_records = filter_records(records, query.strip())
    frame = records_to_frame(visible_records)

    tabs = st.tabs(["Records", "Details", "Raw metadata", "Schema"])

    with tabs[0]:
        st.dataframe(frame, use_container_width=True, hide_index=True)
        if not frame.empty:
            st.download_button(
                "Download current view as CSV",
                data=frame.to_csv(index=False).encode("utf-8"),
                file_name=f"{collection_name}-page-{page}.csv",
                mime="text/csv",
            )

    with tabs[1]:
        if not visible_records:
            st.info("No records match the current filter.")
        for record in visible_records:
            render_record(record)

    with tabs[2]:
        raw = raw_metadata_rows(str(db_path), collection_name)
        st.dataframe(raw, use_container_width=True, hide_index=True)

    with tabs[3]:
        st.markdown("#### Collections")
        st.dataframe(pd.DataFrame(overview["collections"]), use_container_width=True, hide_index=True)
        st.markdown("#### Tables")
        st.code("\n".join(overview["tables"]))

    if first_page_records and not records:
        st.warning("This page is empty. Choose an earlier page.")


if __name__ == "__main__":
    main()
