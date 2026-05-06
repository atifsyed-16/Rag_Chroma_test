from fastapi import FastAPI, Query, HTTPException, Depends, Security
from fastapi.responses import JSONResponse
from fastapi.security.api_key import APIKeyHeader 
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import Optional
from google.cloud import storage, firestore
import chromadb
import os
import datetime
from contextlib import asynccontextmanager
from threading import Lock

import vertexai
from vertexai.language_models import TextEmbeddingModel
# GenerativeModel removed — agent handles LLM calls now

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
PROJECT_ID        = "innovationlab-sandbox"
REGION            = "us-central1"

BUCKET_NAME       = "job_aid_bucket"
CHROMA_GCS_PREFIX = "chromadb_index/"
CHROMA_LOCAL_DIR  = "/tmp/chromadb_index"

EMBED_MODEL_NAME  = "text-embedding-004"
TOP_K_RESULTS     = 4
FOLDERS_PER_SHARD = 30
NUM_SHARDS        = 3    # shard_0, shard_1, shard_2

# Signed URL expiry for images (minutes)
SIGNED_URL_EXPIRY = 15

# ────────────────────────────────────────────
# API Key Auth
# ────────────────────────────────────────────

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

BEARER_SCHEME = HTTPBearer(auto_error=False)  

def get_api_key_from_firestore() -> str:
    try:
        db  = firestore.Client(project=PROJECT_ID)
        doc = db.collection("serviceKeys").document("Chroma-API-service").get()
        if doc.exists:
            key = doc.to_dict().get("api_key", "")

            print("[startup] API key loaded from Firestore serviceKeys/Chroma-API-service")
            return key
        
        print("[startup] WARNING: serviceKeys/Chroma-API-service document not found")
        return ""
    
    except Exception as e:
        print(f"[startup] ERROR fetching API key from Firestore: {e}")
        return ""

API_KEY = get_api_key_from_firestore()

def verify_api_key(
    api_key_header: Optional[str] = Security(API_KEY_HEADER),

    bearer: Optional[HTTPAuthorizationCredentials] = Security(BEARER_SCHEME),
):
    """
    Supports BOTH:
      - X-API-Key: xxx
      - Authorization: Bearer xxx
    """

    # Fetch latest key dynamically from Firestore
    #current_api_key = get_api_key_from_firestore()

    if not API_KEY:
        raise HTTPException(
            status_code=500,
            detail="API key could not be loaded from Firestore"
        )

    provided_key = None

    if api_key_header:
        provided_key = api_key_header.strip()
        print(f"[auth] Using X-API-Key header")
    elif bearer:
        provided_key = bearer.credentials.strip()
        print(f"[auth] Using Bearer token")


    # ─────────────────────────────
    # Validation
    # ─────────────────────────────
    if not provided_key or provided_key != API_KEY:
        print("[auth] Authentication FAILED")
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API Key."
        )

    print("[auth] Authentication SUCCESS")


# ─────────────────────────────────────────────
#  SINGLETONS
# ─────────────────────────────────────────────
gcs_client   = storage.Client()
embed_model  = None
collections  = []     # one ChromaDB collection per shard
init_lock    = Lock()


# ─────────────────────────────────────────────
#  GCS → LOCAL index download
# ─────────────────────────────────────────────
def download_chroma_index_from_gcs() -> bool:
    """Download all shard indexes from GCS. Returns True if at least one shard found."""
    bucket = gcs_client.bucket(BUCKET_NAME)
    found  = False

    for shard_id in range(NUM_SHARDS):
        prefix    = f"{CHROMA_GCS_PREFIX}shard_{shard_id}/"
        blobs     = [b for b in bucket.list_blobs(prefix=prefix)
                     if not b.name.endswith("/")]

        if not blobs:
            print(f"[chroma-gcs] No index found for shard_{shard_id}")
            continue

        local_dir = os.path.join(CHROMA_LOCAL_DIR, f"shard_{shard_id}")
        os.makedirs(local_dir, exist_ok=True)

        for blob in blobs:
            relative   = blob.name[len(prefix):]
            local_path = os.path.join(local_dir, relative)
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            blob.download_to_filename(local_path)

        print(f"[chroma-gcs] shard_{shard_id} downloaded ({len(blobs)} files)")
        found = True

    return found


# ─────────────────────────────────────────────
#  SIGNED URL — gs:// → https://
# ─────────────────────────────────────────────
def gs_to_signed_url(gs_uri: str) -> str | None:
    """
    Convert gs:// URI to a public HTTPS URL.
    Requires job_aid_images/ folder to be publicly readable in GCS.
    gs://job_aid_bucket/job_aid_images/folder/img.png
    → https://storage.googleapis.com/job_aid_bucket/job_aid_images/folder/img.png
    """
    if not gs_uri or not gs_uri.startswith("gs://"):
        return None
    try:
        from urllib.parse import quote
        path = gs_uri[5:]   # remove gs://
        # encode spaces and special chars but keep slashes and dots
        encoded = quote(path, safe="/:.")
        return f"https://storage.googleapis.com/{encoded}"
    except Exception as e:
        print(f"[url] Failed for {gs_uri}: {e}")
        return None

# ─────────────────────────────────────────────
#  STARTUP
# ─────────────────────────────────────────────
def initialize_rag() -> None:
    """
    Download pre-built HNSW index from GCS and load into memory.
    No embedding happens here — run ingest.py first.
    """
    global embed_model, collections

    with init_lock:
        if collections:
            return

        print("[startup] Initializing Vertex AI...")
        vertexai.init(project=PROJECT_ID, location=REGION)
        embed_model = TextEmbeddingModel.from_pretrained(EMBED_MODEL_NAME)
        index_found = download_chroma_index_from_gcs()
        if not index_found:
            raise RuntimeError(
                "ChromaDB index not found in GCS. "
                "Run  python ingest.py  first to build the index."
            )

        total_docs = 0
        for shard_id in range(NUM_SHARDS):
            local_dir = os.path.join(CHROMA_LOCAL_DIR, f"shard_{shard_id}")
            if not os.path.exists(local_dir):
                print(f"[startup] shard_{shard_id} not found locally — skipping")
                continue
            chroma = chromadb.PersistentClient(path=local_dir)
            col    = chroma.get_collection(f"job_aid_docs_shard_{shard_id}")
            collections.append(col)
            total_docs += col.count()
            print(f"[startup] shard_{shard_id} loaded ({col.count()} docs)")

        print(f"[startup] RAG ready ✓  ({total_docs} total docs across {len(collections)} shards)")


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_rag()
    yield


# ─────────────────────────────────────────────
#  APP
# ─────────────────────────────────────────────
app = FastAPI(lifespan=lifespan)


# ─────────────────────────────────────────────
#  ANSWER GENERATION — removed
#  The agent (agent.py) now handles Gemini calls.
#  /query returns raw context + sources + images
#  for the agent's bes_job_aid_retriever tool.
# ─────────────────────────────────────────────


# ─────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────
@app.get("/query")
def query(
    q:                  str   = Query(..., min_length=2, max_length=1000),
    top_k:              int   = Query(default=4,   ge=1, le=20),
    distance_threshold: float = Query(default=0.5, ge=0.0, le=2.0),
    _:                  None  = Depends(verify_api_key),
):
    """
    Embed query → search across ALL shards → merge top-k → apply distance threshold → return raw context.
    Returns JSON: { context, sources, images, total_found, filtered_count }
    Requires X-API-Key header.

    Args:
        q:                  Search query
        top_k:              Max results to return (default 4, max 20)
        distance_threshold: Only return chunks with distance <= this value (default 0.5)
                            Lower = more similar. 0.0 = exact match, 2.0 = include everything.
    """
    print(f"[query] q={q!r}  top_k={top_k}  threshold={distance_threshold}")
    query_vector = embed_model.get_embeddings([q])[0].values

    # ── Query every shard — fetch more than top_k so threshold filtering works ──
    fetch_k       = max(top_k * 3, 20)   # fetch extra to allow for threshold filtering
    all_docs      = []
    all_metadatas = []
    all_distances = []

    for col in collections:
        try:
            results = col.query(
                query_embeddings = [query_vector],
                n_results        = min(fetch_k, col.count()),
                include          = ["documents", "metadatas", "distances"],
            )
            all_docs.extend(results["documents"][0])
            all_metadatas.extend(results["metadatas"][0])
            all_distances.extend(results["distances"][0])
        except Exception as e:
            print(f"[query] shard error: {e}")
            continue

    # ── Sort by distance (closest first) ──
    combined = sorted(zip(all_distances, all_docs, all_metadatas), key=lambda x: x[0])

    # ── Apply distance threshold — keep only chunks within threshold ──
    total_found = len(combined)
    combined    = [c for c in combined if c[0] <= distance_threshold]
    print(f"[query] {total_found} total → {len(combined)} after threshold={distance_threshold}")

    # ── Apply top_k limit ──
    combined    = combined[:top_k]

    docs      = [c[1] for c in combined]
    metadatas = [c[2] for c in combined]

    metadatas = [m if m is not None else {} for m in metadatas]
    sources = [m.get("source_folder", "") for m in metadatas]
    images = []
    seen_urls = set()

    for meta in metadatas:
        gs_uri = meta.get("image", "")
        if not gs_uri or gs_uri == "None" or gs_uri in seen_urls:
            continue

        signed_url = gs_to_signed_url(gs_uri)
        if signed_url:
            images.append({
                "url":    signed_url,
                "source": meta.get("source_folder", ""),
                "page":   meta.get("page", 0),
            })
            seen_urls.add(gs_uri)

    return JSONResponse(content={
        "context":        docs,
        "sources":        sources,
        "images":         images,
        "total_found":    total_found,      # total before threshold filter
        "returned_count": len(docs),        # actual count returned
        "top_k":          top_k,
        "threshold":      distance_threshold,
    })


@app.get("/health")
def health(_: None = Depends(verify_api_key)):
    shard_counts = {f"shard_{i}": col.count() for i, col in enumerate(collections)}
    return {
        "status":      "ok",
        "total_docs":  sum(shard_counts.values()),
        "shards":      shard_counts,
        "index":       "HNSW · cosine · sharded",
        "persistence": f"gs://{BUCKET_NAME}/{CHROMA_GCS_PREFIX}",
    }