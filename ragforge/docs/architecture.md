# Architecture

## Offline

1. Source documents enter a routing layer.
2. The router selects a loader based on file type and source characteristics.
3. PDF uses a MinerU-compatible loader path.
4. Loaded documents are normalized into a common record format.
5. A configurable chunker splits content into sliding-window chunks or alternate chunking strategies.
6. Chunks are embedded and written to the vector store with metadata.

## Online

1. The user question enters an intent router.
2. Simple questions go to a lightweight model path.
3. Complex questions go to a higher-throughput model path.
4. The question is rewritten for retrieval.
5. Hybrid retrieval merges semantic and keyword recall.
6. A reranker reorders candidates.
7. Memory from mem0 is consulted as a separate contextual signal.
8. The prompt template feeds evidence into the answer model.

## Runtime and CLI

1. A single factory builds the runtime stack.
2. Offline ingestion uses the shared document router, so PDFs and markdown can use specialized loaders later.
3. The `ragforge ingest <path>` command ingests a document.
4. The `ragforge ask <question>` command runs the online pipeline against the current in-memory demo stack.
