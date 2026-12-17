"""ChromaDB, embeddings and indexing."""
import hashlib
import math

import chromadb
import pandas as pd
from chromadb.config import Settings

import config
from textutils import words

_minilm = None


def load_data():
    """Read the three CSV files. Everything is kept as text except numbers we calculate with."""
    claims = pd.read_csv(config.CLAIMS_CSV, dtype=str).fillna("")
    claims["claim_date"] = pd.to_datetime(claims["claim_date"], format="%Y-%m-%d")
    claims["claim_cost_inr"] = pd.to_numeric(claims["claim_cost_inr"])
    tsbs = pd.read_csv(config.TSB_CSV, dtype=str).fillna("")
    parts = pd.read_csv(config.PARTS_CSV, dtype=str).fillna("")
    return claims, tsbs, parts


def hash_embedding(text, size=384):
    """Very simple offline embedding based on shared words. Only for testing."""
    vector = [0.0] * size
    for word in words(text):
        slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % size
        vector[slot] += 1.0
    length = math.sqrt(sum(v * v for v in vector))
    if length == 0:
        vector[0] = 1.0
        return vector
    return [v / length for v in vector]


def embed(texts):
    global _minilm
    if config.MODES["embeddings"] == "hash":
        return [hash_embedding(t) for t in texts]

    if _minilm is None:
        try:
            from sentence_transformers import SentenceTransformer
            _minilm = SentenceTransformer(config.EMBEDDING_MODEL)
        except Exception as error:
            raise RuntimeError(
                f"Could not load the embedding model '{config.EMBEDDING_MODEL}': {error}\n"
                "Install sentence-transformers and check your internet, or use --hash-embeddings"
            ) from error
    return _minilm.encode(texts, normalize_embeddings=True).tolist()


def build_collection(name, ids, texts):
    """Create the collection, or reuse it if the data has not changed."""
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR),
                                       settings=Settings(anonymized_telemetry=False))
    mode = config.MODES["embeddings"]
    full_name = f"{name}_{mode}"
    fingerprint = hashlib.md5(
        (config.EMBEDDING_MODEL + "".join(ids) + "".join(texts)).encode()).hexdigest()

    collection = client.get_or_create_collection(
        full_name, embedding_function=None,
        metadata={"hnsw:space": "cosine", "fingerprint": fingerprint})

    if collection.metadata.get("fingerprint") != fingerprint:
        client.delete_collection(full_name)
        collection = client.create_collection(
            full_name, embedding_function=None,
            metadata={"hnsw:space": "cosine", "fingerprint": fingerprint})

    if collection.count() != len(ids):
        collection.upsert(ids=ids, documents=texts, embeddings=embed(texts))
    return collection


def claim_text(row):
    return f"{row['complaint']}. {row['technician_finding']}. {row['dtc_codes']}"


def tsb_text(row):
    return f"{row['title']}. {row['symptoms']}. {row['root_cause']}. {row['dtc_codes']}"


def index_all():
    claims, tsbs, _ = load_data()
    claim_index = build_collection("claims", claims["claim_id"].tolist(),
                                   [claim_text(r) for _, r in claims.iterrows()])
    tsb_index = build_collection("tsbs", tsbs["tsb_id"].tolist(),
                                 [tsb_text(r) for _, r in tsbs.iterrows()])
    return claim_index, tsb_index


def similarities(collection, query):
    """Return {id: similarity} for every item. The demo data is small enough for this."""
    result = collection.query(query_embeddings=embed([query]), n_results=collection.count())
    return {i: round(1 - d, 3) for i, d in zip(result["ids"][0], result["distances"][0])}


if __name__ == "__main__":
    from graph import read_flags
    read_flags("Build the vector index")
    claim_index, tsb_index = index_all()
    print(f"Indexed {claim_index.count()} claims and {tsb_index.count()} TSBs "
          f"using '{config.MODES['embeddings']}' embeddings")
