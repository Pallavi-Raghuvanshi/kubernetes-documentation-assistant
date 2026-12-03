# src/rag_pipeline.py
import time
from pathlib import Path

from src.retrieval.sparse_retrieval_bm25 import sparse_search, load_sparse_index
from src.retrieval.dense_retrieval_minilm import dense_search, load_dense_index
from src.retrieval.hybrid_retrieval_rrf import hybrid_search

from src.generation._6llm_inference import generate_answer
from src.reranker.cross_encoder import CrossEncoderReranker
from src.utils.helpers import get_queries, load_config

from src.evaluation.utils import CUDAMemoryMonitor

def load_retrieval_resources(config: dict):
    """Load the resources required by the configured retriever."""
    retriever = config["retrieval"]["retriever"].lower()

    if retriever == "bm25":
        chunks, bm25, chunk_tokens = load_sparse_index()
        return chunks, bm25, chunk_tokens

    elif retriever == "dense":
        from sentence_transformers import SentenceTransformer

        collection = load_dense_index()
        model = SentenceTransformer(config["retrieval"]["model"])
        return collection, model

    elif retriever == "hybrid":
        from sentence_transformers import SentenceTransformer

        chunks, bm25, chunk_tokens = load_sparse_index()
        collection = load_dense_index()
        model = SentenceTransformer(config["retrieval"]["model"])

        return chunks, bm25, chunk_tokens, collection, model

    else:
        raise ValueError(f"Unsupported retriever: {retriever}")
    
def run_pipeline(
    question: str,
    gt_context: str, 
    config: dict,
    index=None,
    memory_monitor_factory=None,
) -> dict:

    retrieval_memory_monitor = (
        memory_monitor_factory()
        if memory_monitor_factory is not None
        else None
    )

    if retrieval_memory_monitor:
        retrieval_memory_monitor.start()
    
    retrieval_start = time.perf_counter()
    retrieval_config = config["retrieval"]
    retriever = retrieval_config["retriever"].lower()
    top_k = retrieval_config["top_k"]
    rerank_enabled = retrieval_config["rerank"]
    reranker = None

    if rerank_enabled:
        reranker = CrossEncoderReranker()

    if retriever == "bm25":
        chunks, bm25, chunk_tokens = index
        results, query_tokens, gt_context_tokens = sparse_search(
            question,
            gt_context,
            chunks,
            bm25,
            chunk_tokens,
            top_k=(
                retrieval_config["candidate_k"]
                if rerank_enabled
                else top_k
            ),
        )

    elif retriever == "dense":
        collection, model = index
        results, query_tokens, gt_context_tokens = dense_search(
            query=question,
            gt_context=gt_context,
            collection=collection,
            dense_model=model,
            top_k=(
                retrieval_config["candidate_k"]
                if rerank_enabled
                else top_k
            ),
        )

    elif retriever == "hybrid":
        chunks, bm25, chunk_tokens, collection, model = index

        bm25_results, bm25_query_tokens, gt_context_tokens = sparse_search(
            question,
            gt_context,
            chunks,
            bm25,
            chunk_tokens,
            top_k=(
                retrieval_config["candidate_k"]
                if rerank_enabled
                else top_k
            ),
        )

        dense_results, _, _ = dense_search(
            query=question,
            gt_context=gt_context,
            collection=collection,
            dense_model=model,
            top_k=(
                retrieval_config["candidate_k"]
                if rerank_enabled
                else top_k
            ),
        )

        results, query_tokens = hybrid_search(
            bm25_results,
            chunk_tokens,
            bm25_query_tokens,
            dense_results,
            top_k,
            rrf_k=retrieval_config.get("rrf_k", 60),
        )

    else:
        raise ValueError(f"Unsupported retriever: {retriever}")

    if reranker is not None:
        results = reranker.rerank(
            query=question,
            candidates=results,
            top_k=top_k,
            text_key="text",
        )

        for rank, result in enumerate(results, start=1):
            result["rank"] = rank
            
    retrieval_latency = time.perf_counter() - retrieval_start

    retrieval_peak_memory_mb = (
        retrieval_memory_monitor.stop()
        if retrieval_memory_monitor
        else None
    )

    context_parts = []

    for result in results:
        context_parts.append(
            f"[Source {result['rank']}] {result['source']}\n"
            f"{result['text']}"
        )

    context = "\n\n".join(context_parts)
    run_generation = config["generation"]["run_generation"]

    if not run_generation:
        return {
            "results": results,
            "context": context,
            "gt_context_tokens": gt_context_tokens,
            "generation_result": None,
            "retrieval_latency_seconds": retrieval_latency,
            "retrieval_peak_memory_mb": retrieval_peak_memory_mb,
            "generation_peak_memory_mb": None,
            "query_tokens": query_tokens,
        }

    generation_memory_monitor = (
        memory_monitor_factory()
        if memory_monitor_factory is not None
        else None
    )

    generation_gpu_memory_monitor = CUDAMemoryMonitor()

    if generation_memory_monitor:
        generation_memory_monitor.start()

    generation_gpu_memory_monitor.start()

    generation_result = generate_answer(
        question=question,
        context=context,
        max_new_tokens=config["generation"]["max_new_tokens"],
        use_cache=config["generation"]["use_cache"],
    )

    generation_gpu_peak_memory_mb = (
        generation_gpu_memory_monitor.stop()
    )

    generation_peak_memory_mb = (
        generation_memory_monitor.stop()
        if generation_memory_monitor
        else None
    )

    generation_peak_memory_mb = (
        generation_memory_monitor.stop()
        if generation_memory_monitor
        else None
    )

    return {
        "results": results,
        "context": context,
        "gt_context_tokens": gt_context_tokens,
        "generation_result": generation_result,
        "retrieval_latency_seconds": retrieval_latency,
        "retrieval_peak_memory_mb": retrieval_peak_memory_mb,
        "generation_peak_memory_mb": generation_peak_memory_mb,
        "generation_peak_gpu_memory_mb": generation_gpu_peak_memory_mb,
        "query_tokens": query_tokens,
    }



def main():
    queries, start, end = get_queries()
    config = load_config()

    # Limit queries using evaluation.num_queries.
    index = load_retrieval_resources(config)

    # Limit queries only when a positive limit is configured.
    for query_item in queries:
        query_id = query_item["query_id"]
        question = query_item["query"]

        pipeline_result = run_pipeline(
            question=question,
            gt_context=query_item["ground_truth_context"],
            config=config,
            index=index,
        )
        print(f"\n{'=' * 60}")
        print(f"Query ID: {query_id}")
        print(f"Question: {question}")

        results = pipeline_result["results"]
        if config["generation"]["run_generation"]:  
            generation_result = pipeline_result["generation_result"]
            print("\n--- Answer ---")
            print(generation_result["answer"])
        else:
            generation_result = None
        print("\n--- Retrieved Sources ---")
        seen_sources = set()

        for result in results:
            if result["source"] not in seen_sources:
                seen_sources.add(result["source"])
                print(f"- {result['source']}")

        print("\n--- Latency ---")
        print(
            f"Retrieval: "
            f"{pipeline_result['retrieval_latency_seconds']:.4f} seconds"
        )
        if generation_result is not None:
            print(
                f"Generation: "
                f"{generation_result['generation_latency_seconds']:.3f} seconds"
            )
        else:
            print(f"Generation: None")

if __name__ == "__main__":
    main()