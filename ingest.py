"""
ingest.py — Ingestion with hash-based refresh + sharded ChromaDB indexes
─────────────────────────────────────────────────────────────────────────
Run on terminal:
    python ingest.py

What it does:
    1. Discovers all folders under job_aid_bucket/job_aid_docs/
    2. Assigns each folder to a shard (30 folders per shard → 3 shards)
    3. For each folder — computes MD5 hash of page_context_with_images.json
    4. Compares hash against stored hash in BigQuery
       - Hash SAME    → skip folder entirely (nothing changed)
       - Hash DIFFERS → delete old chunks from ChromaDB + BQ, re-embed fresh
       - Hash MISSING → new folder, embed and insert
    5. Saves each shard as its own ChromaDB collection in GCS:
         gs://job_aid_bucket/chromadb_index/shard_0/   (folders 1-30)
         gs://job_aid_bucket/chromadb_index/shard_1/   (folders 31-60)
         gs://job_aid_bucket/chromadb_index/shard_2/   (folders 61-81)

Re-run behaviour:
    - Unchanged folders  → skipped (hash match)
    - Changed folders    → old chunks deleted, new chunks inserted (surgical)
    - New folders        → inserted into correct shard
    - Only affected shard is re-uploaded to GCS after changes
"""

import hashlib
import json
import os
import shutil
import sys
from datetime import datetime

import chromadb
import vertexai
from google.cloud import bigquery, storage
from vertexai.language_models import TextEmbeddingModel

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
PROJECT_ID        = "innovationlab-sandbox"
REGION            = "us-central1"
TABLE_ID          = "innovationlab-sandbox.job_aid_vectors.rag_testing"

BUCKET_NAME       = "job_aid_bucket"
DATA_PREFIX       = "job_aid_docs/"
JSON_FILENAME     = "page_context_with_images.json"
CHROMA_GCS_PREFIX = "chromadb_index/"
CHROMA_LOCAL_DIR  = "./chromadb_index"

EMBED_MODEL_NAME  = "text-embedding-004"
EMBED_BATCH_SIZE  = 50

# Sharding — 30 folders per shard
FOLDERS_PER_SHARD = 30

# HNSW parameters
HNSW_M            = 16
HNSW_EF_CONSTRUCT = 100
HNSW_EF_SEARCH    = 50

# ─────────────────────────────────────────────
#  CLIENTS
# ─────────────────────────────────────────────
gcs_client = storage.Client()
bq_client  = bigquery.Client()


# ─────────────────────────────────────────────
#  SHARDING HELPERS
# ─────────────────────────────────────────────
def assign_shards(folders: list[str]) -> dict[int, list[str]]:
    """
    Split folders into shards of FOLDERS_PER_SHARD each.
    Returns {shard_id: [folder1, folder2, ...]}

    Example with 81 folders, 30 per shard:
        shard_0 → folders[0:30]   (30 folders)
        shard_1 → folders[30:60]  (30 folders)
        shard_2 → folders[60:81]  (21 folders)
    """
    shards = {}
    for i in range(0, len(folders), FOLDERS_PER_SHARD):
        shard_id          = i // FOLDERS_PER_SHARD
        shards[shard_id]  = folders[i : i + FOLDERS_PER_SHARD]
    print(f"\n[shards] {len(shards)} shards created:")
    for sid, flist in shards.items():
        print(f"         shard_{sid} → {len(flist)} folders "
              f"({flist[0]}  …  {flist[-1]})")
    return shards


def shard_local_dir(shard_id: int) -> str:
    return os.path.join(CHROMA_LOCAL_DIR, f"shard_{shard_id}")


def shard_gcs_prefix(shard_id: int) -> str:
    return f"{CHROMA_GCS_PREFIX}shard_{shard_id}/"


def collection_name(shard_id: int) -> str:
    return f"job_aid_docs_shard_{shard_id}"


# ─────────────────────────────────────────────
#  STEP 1 — DISCOVER ALL FOLDERS
# ─────────────────────────────────────────────
def discover_folders() -> list[str]:
    bucket  = gcs_client.bucket(BUCKET_NAME)
    blobs   = bucket.list_blobs(prefix=DATA_PREFIX)
    folders = set()

    for blob in blobs:
        relative = blob.name[len(DATA_PREFIX):]
        parts    = relative.split("/")
        if len(parts) == 2 and parts[1] == JSON_FILENAME:
            folders.add(parts[0])

    folders = sorted(folders)
    print(f"\n[discover] Found {len(folders)} folders under {DATA_PREFIX}")
    return folders


# ─────────────────────────────────────────────
#  STEP 2 — HASH HELPERS
# ─────────────────────────────────────────────
def compute_folder_hash(folder: str) -> str | None:
    """
    Download page_context_with_images.json and compute MD5 hash of its content.
    If the JSON content changes, the hash changes → triggers refresh.
    Returns None if file cannot be read.
    """
    blob_path = f"{DATA_PREFIX}{folder}/{JSON_FILENAME}"
    try:
        content = gcs_client.bucket(BUCKET_NAME).blob(blob_path).download_as_bytes()
        return hashlib.md5(content).hexdigest()
    except Exception as e:
        print(f"  [hash] ERROR reading {blob_path}: {e}")
        return None


def get_stored_hashes_from_bq() -> dict[str, str]:
    """
    Fetch the stored hash for each folder from BigQuery.
    Returns {folder_name: hash_string}

    We store one hash row per folder in a separate BQ table:
        innovationlab-sandbox.job_aid_vectors.folder_hashes
    """
    hash_table = TABLE_ID.rsplit(".", 1)[0] + ".folder_hashes"
    try:
        result = bq_client.query(
            f"SELECT folder, content_hash FROM `{hash_table}`"
        ).result()
        hashes = {row.folder: row.content_hash for row in result}
        print(f"\n[hash] {len(hashes)} stored folder hashes found in BigQuery")
        return hashes
    except Exception as e:
        print(f"[hash] Could not fetch stored hashes (will process all): {e}")
        return {}


def upsert_folder_hash(folder: str, new_hash: str) -> None:
    """
    Store or update the hash for a folder in BigQuery.
    Uses MERGE so re-runs are safe.
    """
    hash_table = TABLE_ID.rsplit(".", 1)[0] + ".folder_hashes"

    # Ensure the hash table exists
    _ensure_hash_table(hash_table)

    # Delete old hash row if exists, then insert new one
    try:
        bq_client.query(
            f"DELETE FROM `{hash_table}` WHERE folder = '{folder}'"
        ).result()
        errors = bq_client.insert_rows_json(hash_table, [{
            "folder":       folder,
            "content_hash": new_hash,
            "updated_at":   datetime.utcnow().isoformat() + "Z",
        }])
        if errors:
            print(f"  [hash] WARNING: could not store hash for {folder}: {errors}")
    except Exception as e:
        print(f"  [hash] WARNING: hash upsert failed (non-fatal): {e}")


def _ensure_hash_table(hash_table: str) -> None:
    """Create folder_hashes table in BigQuery if it doesn't exist."""
    try:
        bq_client.get_table(hash_table)
    except Exception:
        from google.cloud.bigquery import SchemaField, Table
        project, dataset, table = hash_table.split(".")
        schema = [
            SchemaField("folder",       "STRING",    mode="REQUIRED"),
            SchemaField("content_hash", "STRING",    mode="REQUIRED"),
            SchemaField("updated_at",   "TIMESTAMP", mode="REQUIRED"),
        ]
        tbl = Table(f"{project}.{dataset}.{table}", schema=schema)
        bq_client.create_table(tbl)
        print(f"[hash] Created hash table: {hash_table}")


# ─────────────────────────────────────────────
#  STEP 3 — DELETE STALE FOLDER DATA
# ─────────────────────────────────────────────
def delete_folder_from_chroma(collection: chromadb.Collection, folder: str) -> int:
    """
    Delete all chunks belonging to a folder from ChromaDB.
    Chunks are identified by metadata source_folder = folder.
    Returns count of deleted chunks.
    """
    try:
        existing = collection.get(where={"source_folder": folder}, include=[])
        ids_to_delete = existing["ids"]
        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
            print(f"  [chroma] Deleted {len(ids_to_delete)} stale chunks for {folder}")
        return len(ids_to_delete)
    except Exception as e:
        print(f"  [chroma] WARNING: could not delete stale chunks: {e}")
        return 0


def delete_folder_from_bq(folder: str) -> None:
    """
    Delete all rows for a folder from BigQuery.
    """
    try:
        bq_client.query(
            f"DELETE FROM `{TABLE_ID}` WHERE source_folder = '{folder}'"
        ).result()
        print(f"  [bq] Deleted stale rows for {folder}")
    except Exception as e:
        print(f"  [bq] WARNING: could not delete stale rows: {e}")


# ─────────────────────────────────────────────
#  STEP 4 — LOAD JSON FROM ONE FOLDER
# ─────────────────────────────────────────────
def load_folder(folder: str) -> tuple[list[str], list[str], list[dict], str | None]:
    """
    Load page_context_with_images.json and return chunks + raw content for hashing.
    Returns: (ids, texts, metadatas, raw_content_bytes_as_hex)
    """
    blob_path = f"{DATA_PREFIX}{folder}/{JSON_FILENAME}"
    try:
        blob    = gcs_client.bucket(BUCKET_NAME).blob(blob_path)
        content = blob.download_as_bytes()
        data    = json.loads(content)
    except Exception as e:
        print(f"  [load] ERROR reading {blob_path}: {e}")
        return [], [], [], None

    ids, texts, metadatas = [], [], []
    for key, item in data.items():
        if not item.get("context"):
            continue
        chunk_id = f"{folder}__{key}"
        ids.append(chunk_id)
        texts.append(item["context"])
        metadatas.append({
            "source_folder": folder,
            "chunk_key":     key,
            "page":          int(item.get("page", 0)),
            "image_index":   int(item.get("image_index", 0)),
            "image":         str(item.get("image") or ""),
        })

    # Compute hash from raw bytes so any character change is detected
    content_hash = hashlib.md5(content).hexdigest()
    print(f"  [load] {len(ids)} chunks found  |  hash: {content_hash[:8]}...")
    return ids, texts, metadatas, content_hash


# ─────────────────────────────────────────────
#  STEP 5 — BATCH EMBED
# ─────────────────────────────────────────────
def embed_texts(model: TextEmbeddingModel, texts: list[str]) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch   = texts[i : i + EMBED_BATCH_SIZE]
        results = model.get_embeddings(batch)
        vectors.extend(e.values for e in results)
        print(f"  [embed] Batch {i // EMBED_BATCH_SIZE + 1} done ({len(batch)} items)")
    return vectors


# ─────────────────────────────────────────────
#  STEP 6 — BIGQUERY INSERT
# ─────────────────────────────────────────────
def insert_to_bigquery(
    ids: list[str], texts: list[str],
    vectors: list[list[float]], metadatas: list[dict],
) -> None:
    rows = [
        {
            "id":                chunk_id,
            "content":           text,
            "source_folder":     meta["source_folder"],
            "chunk_key":         meta["chunk_key"],
            "image":             meta["image"],
            "page":              meta["page"],
            "image_index":       meta["image_index"],
            "embedding":         [float(x) for x in vector],
            "feature_timestamp": datetime.utcnow().isoformat() + "Z",
        }
        for chunk_id, text, vector, meta in zip(ids, texts, vectors, metadatas)
    ]
    if not rows:
        return
    errors = bq_client.insert_rows_json(TABLE_ID, rows)
    if errors:
        print(f"  [bq] Insert errors: {errors}")
    else:
        print(f"  [bq] {len(rows)} rows inserted successfully")


# ─────────────────────────────────────────────
#  GCS — PER SHARD DOWNLOAD / UPLOAD
# ─────────────────────────────────────────────
def download_shard(shard_id: int) -> bool:
    """Download a single shard's ChromaDB index from GCS."""
    prefix = shard_gcs_prefix(shard_id)
    bucket = gcs_client.bucket(BUCKET_NAME)
    blobs  = [b for b in bucket.list_blobs(prefix=prefix) if not b.name.endswith("/")]

    if not blobs:
        print(f"  [gcs] No existing index for shard_{shard_id} — will build fresh")
        return False

    local_dir = shard_local_dir(shard_id)
    os.makedirs(local_dir, exist_ok=True)

    for blob in blobs:
        relative   = blob.name[len(prefix):]
        local_path = os.path.join(local_dir, relative)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        blob.download_to_filename(local_path)

    print(f"  [gcs] shard_{shard_id} downloaded ({len(blobs)} files)")
    return True


def upload_shard(shard_id: int) -> None:
    """Upload a single shard's ChromaDB index to GCS."""
    local_dir = shard_local_dir(shard_id)
    prefix    = shard_gcs_prefix(shard_id)
    bucket    = gcs_client.bucket(BUCKET_NAME)
    count     = 0

    for root, _, files in os.walk(local_dir):
        for filename in files:
            local_path = os.path.join(root, filename)
            relative   = os.path.relpath(local_path, local_dir)
            gcs_name   = prefix + relative.replace(os.sep, "/")
            bucket.blob(gcs_name).upload_from_filename(local_path)
            count += 1

    print(f"  [gcs] shard_{shard_id} uploaded ({count} files) "
          f"→ gs://{BUCKET_NAME}/{prefix}")


def get_or_create_shard_collection(
    chroma: chromadb.PersistentClient, shard_id: int
) -> chromadb.Collection:
    name = collection_name(shard_id)
    try:
        col = chroma.get_collection(name)
        print(f"  [chroma] Loaded shard_{shard_id} collection ({col.count()} docs)")
    except Exception:
        col = chroma.create_collection(
            name     = name,
            metadata = {
                "hnsw:space":           "cosine",
                "hnsw:M":               HNSW_M,
                "hnsw:construction_ef": HNSW_EF_CONSTRUCT,
                "hnsw:search_ef":       HNSW_EF_SEARCH,
            },
        )
        print(f"  [chroma] Created new HNSW collection for shard_{shard_id}")
    return col


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  RAG Ingestion — Sharded ChromaDB + Hash Refresh")
    print("=" * 60)

    # ── Init Vertex AI ──
    print("\n[init] Initializing Vertex AI...")
    vertexai.init(project=PROJECT_ID, location=REGION)
    embed_model = TextEmbeddingModel.from_pretrained(EMBED_MODEL_NAME)
    print("[init] Ready")

    # ── Discover folders and assign to shards ──
    all_folders = discover_folders()
    if not all_folders:
        print("\n[ERROR] No folders found.")
        sys.exit(1)

    shards = assign_shards(all_folders)

    # ── Fetch stored hashes from BigQuery ──
    stored_hashes = get_stored_hashes_from_bq()

    # ── Summary counters ──
    total_new      = 0
    total_refreshed = 0
    total_skipped  = 0
    failed_folders = []

    # ── Process each shard independently ──
    for shard_id, shard_folders in shards.items():
        print(f"\n{'='*60}")
        print(f"  SHARD {shard_id}  ({len(shard_folders)} folders)")
        print(f"{'='*60}")

        # Download this shard's index from GCS
        download_shard(shard_id)
        local_dir  = shard_local_dir(shard_id)
        os.makedirs(local_dir, exist_ok=True)
        chroma     = chromadb.PersistentClient(path=local_dir)
        collection = get_or_create_shard_collection(chroma, shard_id)

        shard_dirty = False   # tracks if this shard needs re-uploading to GCS

        for i, folder in enumerate(shard_folders, 1):
            print(f"\n  [{i}/{len(shard_folders)}] {folder}")

            # ── Load JSON + compute current hash ──
            ids, texts, metadatas, current_hash = load_folder(folder)
            if not ids or current_hash is None:
                print(f"  [skip] Could not load folder")
                failed_folders.append(folder)
                continue

            stored_hash = stored_hashes.get(folder)

            # ── Decide action based on hash comparison ──
            if stored_hash is None:
                # New folder — never seen before
                action = "INSERT"
                print(f"  [hash] New folder — inserting fresh")

            elif stored_hash == current_hash:
                # Content unchanged — skip entirely
                action = "SKIP"
                print(f"  [hash] Unchanged — skipping")
                total_skipped += 1
                continue

            else:
                # Content changed — delete old, insert new
                action = "REFRESH"
                print(f"  [hash] Content changed — refreshing")
                print(f"         old hash: {stored_hash[:8]}...")
                print(f"         new hash: {current_hash[:8]}...")

            # ── For REFRESH: delete stale data first ──
            if action == "REFRESH":
                delete_folder_from_chroma(collection, folder)
                delete_folder_from_bq(folder)
                total_refreshed += 1

            # ── Embed chunks ──
            try:
                vectors = embed_texts(embed_model, texts)
            except Exception as e:
                print(f"  [embed] ERROR: {e} — skipping folder")
                failed_folders.append(folder)
                continue

            # ── Insert into ChromaDB ──
            try:
                collection.add(
                    documents  = texts,
                    embeddings = vectors,
                    ids        = ids,
                    metadatas  = metadatas,
                )
                print(f"  [chroma] Added {len(ids)} chunks "
                      f"(shard total: {collection.count()})")
                shard_dirty = True
            except Exception as e:
                print(f"  [chroma] ERROR: {e} — skipping folder")
                failed_folders.append(folder)
                continue

            # ── Insert into BigQuery ──
            try:
                insert_to_bigquery(ids, texts, vectors, metadatas)
                total_new += len(ids)
            except Exception as e:
                print(f"  [bq] WARNING: insert failed (non-fatal): {e}")

            # ── Store updated hash in BigQuery ──
            upsert_folder_hash(folder, current_hash)
            stored_hashes[folder] = current_hash

        # ── Flush shard to disk and upload to GCS only if changed ──
        del collection
        del chroma

        if shard_dirty:
            print(f"\n[shard_{shard_id}] Changes detected — uploading to GCS...")
            upload_shard(shard_id)
        else:
            print(f"\n[shard_{shard_id}] No changes — skipping GCS upload")

    # ── Final summary ──
    print("\n" + "=" * 60)
    print("  INGESTION COMPLETE")
    print("=" * 60)
    print(f"  Total folders      : {len(all_folders)}")
    print(f"  Shards             : {len(shards)} × {FOLDERS_PER_SHARD} folders")
    print(f"  New chunks added   : {total_new}")
    print(f"  Folders refreshed  : {total_refreshed} (content changed)")
    print(f"  Folders skipped    : {total_skipped} (unchanged)")
    if failed_folders:
        print(f"\n  Failed ({len(failed_folders)}) — re-run to retry:")
        for f in failed_folders:
            print(f"    • {f}")
    print("=" * 60)


if __name__ == "__main__":
    main()