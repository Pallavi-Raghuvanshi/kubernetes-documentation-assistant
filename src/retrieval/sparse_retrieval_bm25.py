# src/retrieval/sparse_retrieval_bm25.py
#----------------------------------------------------
import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi
import bm25s

from src.utils.helpers import load_chunks


ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "data" / "index" / "bm25_index.pkl"


def build_index() -> None:
    """Build and persist a BM25 index from processed chunks."""
    chunks = load_chunks()

    texts = [chunk["text"] for chunk in chunks]
    tokenized_chunks = bm25s.tokenize(
        texts,
        stopwords="en",
        return_ids=False,
        show_progress=True,
    )

    bm25 = BM25Okapi(tokenized_chunks)

    chunk_tokens_dict = {
        chunk["chunk_id"]: tokens
        for chunk, tokens in zip(chunks, tokenized_chunks)
    }

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    with INDEX_PATH.open("wb") as file:
        pickle.dump(
            {
                "chunks": chunks,
                "chunk_tokens_dict": chunk_tokens_dict,
                "bm25": bm25,
            },
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )


    print(f"Indexed {len(chunks)} chunks.")
    print(f"BM25 index saved to: {INDEX_PATH}")


def load_sparse_index() -> tuple[list[dict], BM25Okapi, list[list[str]]]:
    """Load the persisted BM25 index."""
    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"BM25 index not found at {INDEX_PATH}. Run build_index() first.")

    with INDEX_PATH.open("rb") as file:
        data = pickle.load(file)

    return data["chunks"], data["bm25"], data["chunk_tokens_dict"]


def sparse_search(
    query: str,
    gt_context: str,
    chunks: list[dict],
    sparse_model: BM25Okapi,
    chunk_tokens: dict[str, list[str]],
    top_k: int,
) -> tuple[list[dict], list[str], list[list[str]]]:
    
    query_tokens = bm25s.tokenize(
        [query],
        stopwords="en",
        return_ids=False,
        show_progress=True,
    )[0]

    gt_context_tokens = bm25s.tokenize(
        [gt_context],
        stopwords="en",
        return_ids=False,
        show_progress=True,
    )[0]

    scores = sparse_model.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )[:top_k]

    results = []

    for rank, index in enumerate(ranked_indices, start=1):
        chunk = chunks[index]

        results.append({
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "score": float(scores[index]),
            "text": chunk["text"],
            "chunk_tokens": chunk_tokens[chunk["chunk_id"]],
        })

    return results, query_tokens, gt_context_tokens

if __name__ == "__main__":
    build_index()