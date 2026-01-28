
# rag.py
import os
import re
import json
import time
import pickle
from dataclasses import dataclass
from typing import List, Dict, Optional, Callable, Tuple, Any

import numpy as np
from rank_bm25 import BM25Okapi

# ---- Optional PDF backend ----
try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

# ---- Optional FAISS ----
try:
    import faiss  # faiss-cpu
except Exception:
    faiss = None

# ---- Optional Embedding backends ----
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

# ✅ Optional (recommended) for TRUE BGE-M3 multi-functionality:
# dense + sparse lexical weights + multi-vector (ColBERT)
try:
    from FlagEmbedding import BGEM3FlagModel
except Exception:
    BGEM3FlagModel = None


SCHEMA_VERSION = 4  # keep stable for backward compatibility


@dataclass
class RagChunk:
    chunk_id: int
    doc_name: str
    page: int
    record_id: int
    text: str


class _EmbedderBackend:
    """
    Wrapper to support:
    - FlagEmbedding BGEM3FlagModel (preferred for BGE-M3: dense + sparse + colbert)
    - SentenceTransformer fallback (dense only)
    """

    def __init__(
        self,
        model_name: str,
        prefer_flag_bge_m3: bool = True,
        use_fp16: bool = True,
        st_normalize: bool = True,
        st_batch_size: int = 32,
        bge_batch_size: int = 32,
        max_length: int = 2048,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.prefer_flag_bge_m3 = prefer_flag_bge_m3
        self.use_fp16 = use_fp16
        self.st_normalize = st_normalize
        self.st_batch_size = st_batch_size
        self.bge_batch_size = bge_batch_size
        self.max_length = max_length
        self.device = device

        self.kind: Optional[str] = None
        self.model = None

        if prefer_flag_bge_m3 and BGEM3FlagModel is not None:
            kwargs = {"use_fp16": bool(use_fp16)}
            if device is not None:
                kwargs["device"] = device
            self.model = BGEM3FlagModel(model_name, **kwargs)
            self.kind = "flagembedding_bge_m3"
        else:
            if SentenceTransformer is None:
                raise RuntimeError("No embedding backend available. Install sentence-transformers or FlagEmbedding.")
            self.model = SentenceTransformer(model_name)
            self.kind = "sentence_transformers"

    def supports_colbert(self) -> bool:
        return self.kind == "flagembedding_bge_m3"

    def encode_dense(self, texts: List[str], normalize_embeddings: bool = True) -> np.ndarray:
        texts = list(texts or [])
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        if self.kind == "flagembedding_bge_m3":
            out = self.model.encode(
                texts,
                batch_size=self.bge_batch_size,
                max_length=self.max_length,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            vecs = np.asarray(out["dense_vecs"], dtype=np.float32)
            if normalize_embeddings:
                norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
                vecs = vecs / norms
            return vecs.astype(np.float32)

        vecs = self.model.encode(
            texts,
            batch_size=self.st_batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=bool(normalize_embeddings),
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_colbert(self, texts: List[str]) -> List[Any]:
        if not self.supports_colbert():
            raise RuntimeError("ColBERT vectors require FlagEmbedding BGEM3FlagModel.")
        out = self.model.encode(
            list(texts),
            batch_size=self.bge_batch_size,
            max_length=self.max_length,
            return_dense=False,
            return_sparse=False,
            return_colbert_vecs=True,
        )
        return out["colbert_vecs"]

    def colbert_score(self, q_colbert_vecs, p_colbert_vecs) -> float:
        if not self.supports_colbert():
            raise RuntimeError("ColBERT score requires FlagEmbedding BGEM3FlagModel.")
        return float(self.model.colbert_score(q_colbert_vecs, p_colbert_vecs))


class HybridRAG:
    """
    Hybrid RAG optimized for:
    - long technical docs, lists/tables
    - high recall for entity lookup
    - set-complete answers (list all matches) when requested

    ✅ Features:
    - sparse(primary) + dense_context(expansion)
    - optional ColBERT rerank for dense_context if FlagEmbedding BGEM3FlagModel is available
    - deterministic overview fallback for broad/generic queries

    ✅ Supported docs:
    - .txt, .pdf, .md / .markdown
    """

    def __init__(
        self,
        project_dir: str,
        store_dir_name: str = "rag_store",
        embedding_model_name: str = "BAAI/bge-m3",
    ):
        self.project_dir = project_dir
        self.store_dir = os.path.join(project_dir, store_dir_name)
        os.makedirs(self.store_dir, exist_ok=True)

        self.embedding_model_name = embedding_model_name

        # embedder backend (lazy)
        self._embedder: Optional[_EmbedderBackend] = None

        self.faiss_index = None
        self.chunks: List[RagChunk] = []
        self.bm25 = None
        self.bm25_corpus_tokens: List[List[str]] = []

        # fast search helpers
        self.token_index: Dict[str, List[int]] = {}     # token -> chunk_ids
        self.record_index: Dict[int, List[int]] = {}    # record_id -> chunk_ids
        self._search_texts: List[str] = []              # lower text per chunk

        # doc/page ordering helpers (for overview + neighbor expansion)
        self._doc_to_chunk_ids: Dict[str, List[int]] = {}
        self._page_to_chunk_ids: Dict[Tuple[str, int], List[int]] = {}
        self._chunk_to_pagepos: Dict[int, Tuple[Tuple[str, int], int]] = {}

        # persistence
        self._meta_path = os.path.join(self.store_dir, "meta.json")
        self._chunks_path = os.path.join(self.store_dir, "chunks.pkl")
        self._bm25_path = os.path.join(self.store_dir, "bm25.pkl")
        self._faiss_path = os.path.join(self.store_dir, "index.faiss")
        self._token_index_path = os.path.join(self.store_dir, "token_index.pkl")

        # caching for exhaustive entity scans
        self._entity_cache: Dict[str, List[int]] = {}

    # ------------------- Public API -------------------

    def has_index(self) -> bool:
        return (
            os.path.exists(self._meta_path)
            and os.path.exists(self._chunks_path)
            and os.path.exists(self._bm25_path)
            and os.path.exists(self._faiss_path)
        )

    def delete_index(self):
        for fn in [self._meta_path, self._chunks_path, self._bm25_path, self._faiss_path, self._token_index_path]:
            try:
                if os.path.exists(fn):
                    os.remove(fn)
            except Exception:
                pass

        self.faiss_index = None
        self.chunks = []
        self.bm25 = None
        self.bm25_corpus_tokens = []
        self.token_index = {}
        self.record_index = {}
        self._search_texts = []
        self._entity_cache = {}

        self._doc_to_chunk_ids = {}
        self._page_to_chunk_ids = {}
        self._chunk_to_pagepos = {}

    def _ensure_embedder(self):
        if self._embedder is not None:
            return

        self._embedder = _EmbedderBackend(
            model_name=self.embedding_model_name,
            prefer_flag_bge_m3=True,
            use_fp16=True,
            st_normalize=True,
            st_batch_size=32,
            bge_batch_size=32,
            max_length=2048,
            device=None,
        )

    def load(self) -> bool:
        if not self.has_index():
            return False
        if faiss is None:
            raise RuntimeError("faiss is not installed. Please install faiss-cpu.")

        meta = {}
        try:
            with open(self._meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}

        schema_ver = int(meta.get("schema_version", 1))

        with open(self._chunks_path, "rb") as f:
            loaded_chunks = pickle.load(f)

        self.chunks = self._migrate_chunks_if_needed(loaded_chunks, schema_ver)

        # SAFETY: chunk_id must align with list index for BM25/FAISS id semantics
        for idx, c in enumerate(self.chunks):
            if int(getattr(c, "chunk_id", -1)) != idx:
                raise RuntimeError(
                    "RAG index chunk ordering mismatch (chunk_id != list index). "
                    "Please delete and recreate the RAG index."
                )

        with open(self._bm25_path, "rb") as f:
            payload = pickle.load(f)
            self.bm25_corpus_tokens = payload["tokenized_corpus"]
        self.bm25 = BM25Okapi(self.bm25_corpus_tokens)

        self.faiss_index = faiss.read_index(self._faiss_path)

        if os.path.exists(self._token_index_path):
            try:
                with open(self._token_index_path, "rb") as f:
                    self.token_index = pickle.load(f)
            except Exception:
                self.token_index = self._build_token_index(self.chunks)
        else:
            self.token_index = self._build_token_index(self.chunks)

        self._rebuild_aux()

        if schema_ver != SCHEMA_VERSION:
            # best-effort update meta + persist migrated
            try:
                meta["schema_version"] = SCHEMA_VERSION
                meta["migrated_at"] = time.time()
                with open(self._meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2, ensure_ascii=False)
                with open(self._chunks_path, "wb") as f:
                    pickle.dump(self.chunks, f)
                with open(self._token_index_path, "wb") as f:
                    pickle.dump(self.token_index, f)
            except Exception:
                pass

        self._entity_cache = {}
        return True

    def _rebuild_aux(self):
        self.record_index = {}
        for c in self.chunks:
            self.record_index.setdefault(c.record_id, []).append(c.chunk_id)
        self._search_texts = [c.text.lower() for c in self.chunks]

        self._doc_to_chunk_ids = {}
        self._page_to_chunk_ids = {}
        self._chunk_to_pagepos = {}

        for c in self.chunks:
            self._doc_to_chunk_ids.setdefault(c.doc_name, []).append(c.chunk_id)
            key = (c.doc_name, int(c.page))
            self._page_to_chunk_ids.setdefault(key, []).append(c.chunk_id)

        for key, ids in self._page_to_chunk_ids.items():
            for pos, cid in enumerate(ids):
                self._chunk_to_pagepos[cid] = (key, pos)

    def create(
        self,
        doc_paths: List[str],
        progress_cb: Optional[Callable[[int, str], None]] = None,
        record_max_chars: int = 1400,
        normalize_embeddings: bool = True,
    ):
        if faiss is None:
            raise RuntimeError("faiss is not installed. Please install faiss-cpu.")

        self.delete_index()

        def p(step: int, msg: str):
            if callable(progress_cb):
                progress_cb(int(step), msg)

        p(0, "Loading embedding model...")
        self._ensure_embedder()

        p(5, "Reading documents...")
        all_pages: List[Tuple[str, int, str]] = []
        for path in doc_paths:
            doc_name = os.path.basename(path)
            ext = os.path.splitext(path)[1].lower()

            if ext == ".txt":
                text = self._read_text_file(path)
                all_pages.append((doc_name, 1, text))

            elif ext in (".md", ".markdown"):
                text = self._read_text_file(path)
                text = self._normalize_markdown_text(text)
                all_pages.append((doc_name, 1, text))

            elif ext == ".pdf":
                all_pages.extend(self._read_pdf_pages(path, doc_name))

            else:
                continue

        if not all_pages:
            raise RuntimeError("No supported documents (.txt/.pdf/.md) selected.")

        p(15, "Chunking (record-aware, high recall)...")
        chunks: List[RagChunk] = []
        chunk_id = 0
        record_id = 0

        total_pages = len(all_pages)
        for i, (doc_name, page, text) in enumerate(all_pages):
            record_texts = self._chunk_records_structure_aware(
                text,
                record_max_chars=record_max_chars
            )

            for rec_text in record_texts:
                rec_text = (rec_text or "").strip()
                if not rec_text:
                    continue
                chunks.append(RagChunk(
                    chunk_id=chunk_id,
                    doc_name=doc_name,
                    page=page,
                    record_id=record_id,
                    text=rec_text
                ))
                chunk_id += 1
                record_id += 1

            p(15 + int((i + 1) / max(1, total_pages) * 25), f"Chunking {doc_name} (page {page})...")

        self.chunks = chunks
        if not self.chunks:
            raise RuntimeError("Chunking produced 0 chunks (document extraction might be empty).")

        p(45, "Building BM25 index...")
        tokenized_corpus = [self._bm25_tokenize(c.text) for c in self.chunks]
        self.bm25_corpus_tokens = tokenized_corpus
        self.bm25 = BM25Okapi(tokenized_corpus)

        p(55, "Embedding chunks (dense)...")
        texts = [c.text for c in self.chunks]
        emb = self._embedder.encode_dense(texts, normalize_embeddings=normalize_embeddings).astype(np.float32)

        p(85, "Building FAISS index (dense)...")
        dim = emb.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb)
        self.faiss_index = index

        p(90, "Building token index (exact sparse helper)...")
        self.token_index = self._build_token_index(self.chunks)

        self._rebuild_aux()
        self._entity_cache = {}

        p(95, "Saving index...")
        meta = {
            "schema_version": SCHEMA_VERSION,
            "created_at": time.time(),
            "embedding_model": self.embedding_model_name,
            "embedding_backend": (self._embedder.kind if self._embedder else "unknown"),
            "num_chunks": len(self.chunks),
            "source_documents": [os.path.basename(x) for x in doc_paths],
            "chunking": {
                "record_max_chars": record_max_chars,
                "mode": "record-aware (record boundaries + fallback paragraphs)",
            }
        }
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        with open(self._chunks_path, "wb") as f:
            pickle.dump(self.chunks, f)

        with open(self._bm25_path, "wb") as f:
            pickle.dump({"tokenized_corpus": self.bm25_corpus_tokens}, f)

        with open(self._token_index_path, "wb") as f:
            pickle.dump(self.token_index, f)

        faiss.write_index(self.faiss_index, self._faiss_path)

        p(100, "RAG created successfully.")

    # ------------------- Query Modes -------------------

    def is_exhaustive_query(self, query_text: str) -> bool:
        q = (query_text or "").lower().strip()
        triggers = [
            "tutti", "tutte", "elenca", "lista", "quali", "mostra tutti", "dammi tutti",
            "all", "list", "show all", "enumerate"
        ]
        if any(t in q for t in triggers):
            return True

        if len(q.split()) <= 3 and any(ch.isalpha() for ch in q):
            ents = self.extract_entities(query_text)
            if ents and len(ents[0]) >= 6:
                return True

        return False

    def extract_entities(self, query_text: str) -> List[str]:
        """
        ✅ No domain-specific stop-words.
        """
        q = query_text or ""
        entities: List[str] = []

        for m in re.finditer(r"['\"]([^'\"]{2,80})['\"]", q):
            entities.append(m.group(1).strip())

        m = re.search(r"\bbrand\s+([A-Za-z0-9][A-Za-z0-9_\-]{2,})", q, flags=re.I)
        if m:
            entities.append(m.group(1).strip())

        for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b", q):
            entities.append(m.group(1).strip())

        toks = re.findall(r"[A-Za-z0-9_\-]{3,}", q)
        for t in toks:
            if any(ch.isupper() for ch in t) or re.search(r"\d", t) or "-" in t:
                entities.append(t.strip())

        uniq = []
        seen = set()
        for e in sorted(entities, key=lambda x: len(x), reverse=True):
            k = e.lower()
            if k not in seen and e:
                seen.add(k)
                uniq.append(e)
        return uniq[:6]

    def retrieve(
        self,
        query_text: str,
        # normal sparse/dense hybrid
        max_records: int = 10,
        dense_k: int = 120,
        bm25_k: int = 200,
        rrf_k: int = 60,
        candidate_k: int = 200,
        final_seed_k: int = 16,
        # exhaustive
        exhaustive_max_records: int = 2000,
        force_exhaustive: bool = False,
        # ✅ dense context expansion (broad)
        context_dense_k: int = 400,
        context_bm25_k: int = 0,             # keep 0 by default: "do not alter sparse"
        context_max_records: int = 300,
        context_expand_window: int = 1,
        colbert_rerank_top_m: int = 0,       # 0 disables; suggested 40–80 if FlagEmbedding is installed
        dense_min_score: float = 0.14,       # if top dense sim is below, fall back to overview
        overview_per_doc: int = 8,
    ) -> Dict:
        """
        Returns a dict:
          {
            "mode": "normal" | "exhaustive" | "overview",
            "entities": [...],
            "chunks": [RagChunk ...],          # combined, ordered (sparse first, then context)
            "chunks_sparse": [RagChunk ...],   # sparse-primary result
            "chunks_dense": [RagChunk ...],    # dense-context expansion result
          }
        """
        if self.faiss_index is None or self.bm25 is None or not self.chunks:
            raise RuntimeError("RAG index not loaded. Create or load an index first.")

        self._ensure_embedder()

        entities = self.extract_entities(query_text)
        mode_exh = force_exhaustive or self.is_exhaustive_query(query_text)

        # 1) SPARSE-PRIMARY
        if mode_exh:
            sparse_chunks = self._retrieve_exhaustive(
                query_text,
                entities,
                max_records=exhaustive_max_records
            )
            mode = "exhaustive"
        else:
            sparse_chunks = self._retrieve_normal(
                query_text,
                entities,
                max_records=max_records,
                dense_k=dense_k,
                bm25_k=bm25_k,
                rrf_k=rrf_k,
                candidate_k=candidate_k,
                final_seed_k=final_seed_k,
            )
            mode = "normal"

        # 2) DENSE CONTEXT EXPANSION
        dense_chunks = self._retrieve_dense_context(
            query_text=query_text,
            dense_k=context_dense_k,
            bm25_k=context_bm25_k,
            max_records=context_max_records,
            expand_window=context_expand_window,
            colbert_rerank_top_m=colbert_rerank_top_m,
            dense_min_score=dense_min_score,
            overview_per_doc=overview_per_doc,
        )

        # 3) Merge (sparse first, then add dense-only chunks)
        merged = self._merge_chunks_preserve_order(sparse_chunks, dense_chunks)

        # If even merged is empty -> overview fallback (rare)
        if not merged:
            mode = "overview"
            merged = self._overview_chunks(per_doc=overview_per_doc)

        return {
            "mode": mode,
            "entities": entities,
            "chunks": merged,
            "chunks_sparse": sparse_chunks,
            "chunks_dense": dense_chunks,
        }

    # ------------------- Dense context expansion -------------------

    def _retrieve_dense_context(
        self,
        query_text: str,
        dense_k: int,
        bm25_k: int,
        max_records: int,
        expand_window: int,
        colbert_rerank_top_m: int,
        dense_min_score: float,
        overview_per_doc: int,
    ) -> List[RagChunk]:
        if dense_k <= 0 and bm25_k <= 0:
            return []

        dense_scored = self._dense_search_with_scores(query_text, top_k=max(1, int(dense_k)))
        if not dense_scored:
            return self._overview_chunks(per_doc=overview_per_doc)

        top_score = float(dense_scored[0][0]) if dense_scored else 0.0

        if top_score < float(dense_min_score):
            return self._overview_chunks(per_doc=overview_per_doc)

        dense_ids = [cid for _, cid in dense_scored]

        bm25_ids = []
        if bm25_k and bm25_k > 0:
            bm25_ids = self._bm25_search(query_text, top_k=int(bm25_k))

        candidates = []
        seen = set()
        for cid in dense_ids:
            if cid not in seen:
                seen.add(cid)
                candidates.append(cid)
        for cid in bm25_ids:
            if cid not in seen:
                seen.add(cid)
                candidates.append(cid)

        if colbert_rerank_top_m and colbert_rerank_top_m > 0 and self._embedder.supports_colbert():
            candidates = self._colbert_rerank(query_text, candidates, top_m=int(colbert_rerank_top_m))

        expanded = self._expand_by_page_neighbors(candidates, window=int(expand_window), max_total=max_records * 3)

        out = [self.chunks[cid] for cid in expanded[:max_records]]
        return out

    def _dense_search_with_scores(self, query_text: str, top_k: int) -> List[Tuple[float, int]]:
        q = self._embedder.encode_dense([query_text], normalize_embeddings=True).astype(np.float32)
        scores, ids = self.faiss_index.search(q, top_k)
        ids = ids[0].tolist()
        scores = scores[0].tolist()
        out: List[Tuple[float, int]] = []
        for s, i in zip(scores, ids):
            if i is None or i < 0:
                continue
            out.append((float(s), int(i)))
        out.sort(key=lambda x: x[0], reverse=True)
        return out

    def _colbert_rerank(self, query_text: str, candidate_ids: List[int], top_m: int) -> List[int]:
        top_m = max(1, min(int(top_m), len(candidate_ids)))
        head = candidate_ids[:top_m]
        tail = candidate_ids[top_m:]

        try:
            qv = self._embedder.encode_colbert([query_text])[0]
            doc_texts = [self.chunks[cid].text for cid in head]
            dvs = self._embedder.encode_colbert(doc_texts)
            scored = []
            for cid, dv in zip(head, dvs):
                s = self._embedder.colbert_score(qv, dv)
                scored.append((float(s), int(cid)))
            scored.sort(key=lambda x: x[0], reverse=True)
            reranked = [cid for _, cid in scored]
            return reranked + tail
        except Exception:
            return candidate_ids

    def _expand_by_page_neighbors(self, chunk_ids: List[int], window: int, max_total: int) -> List[int]:
        window = max(0, int(window))
        max_total = max(1, int(max_total))

        out: List[int] = []
        seen = set()

        for cid in chunk_ids:
            if cid not in self._chunk_to_pagepos:
                if cid not in seen:
                    seen.add(cid)
                    out.append(cid)
                if len(out) >= max_total:
                    break
                continue

            (doc_page, pos) = self._chunk_to_pagepos[cid]
            page_list = self._page_to_chunk_ids.get(doc_page, [])
            if not page_list:
                continue

            start = max(0, pos - window)
            end = min(len(page_list) - 1, pos + window)

            for j in range(start, end + 1):
                nid = page_list[j]
                if nid not in seen:
                    seen.add(nid)
                    out.append(nid)
                if len(out) >= max_total:
                    break

            if len(out) >= max_total:
                break

        return out

    def _overview_chunks(self, per_doc: int = 8) -> List[RagChunk]:
        per_doc = max(1, int(per_doc))
        out_ids: List[int] = []
        seen = set()

        for doc, ids in sorted(self._doc_to_chunk_ids.items(), key=lambda x: x[0].lower()):
            if not ids:
                continue
            n = len(ids)
            if n <= per_doc:
                pick = ids
            else:
                step = max(1, n // per_doc)
                pick = [ids[i] for i in range(0, n, step)][:per_doc]

            for cid in pick:
                if cid not in seen:
                    seen.add(cid)
                    out_ids.append(cid)

        return [self.chunks[cid] for cid in out_ids]

    def _merge_chunks_preserve_order(self, a: List[RagChunk], b: List[RagChunk]) -> List[RagChunk]:
        seen = set()
        out: List[RagChunk] = []
        for c in (a or []):
            key = (c.doc_name, c.page, c.chunk_id)
            if key not in seen:
                seen.add(key)
                out.append(c)
        for c in (b or []):
            key = (c.doc_name, c.page, c.chunk_id)
            if key not in seen:
                seen.add(key)
                out.append(c)
        return out

    # ------------------- Normal Retrieval (original logic) -------------------

    def _retrieve_normal(
        self,
        query_text: str,
        entities: List[str],
        max_records: int,
        dense_k: int,
        bm25_k: int,
        rrf_k: int,
        candidate_k: int,
        final_seed_k: int,
    ) -> List[RagChunk]:

        entity_chunk_ids = self._entity_hits(entities, limit=120)

        dense_ids = self._dense_search(query_text, top_k=dense_k)
        bm25_ids = self._bm25_search(query_text, top_k=bm25_k)

        fused = self._rrf_fuse([dense_ids, bm25_ids], rrf_k=rrf_k, max_items=candidate_k)

        candidates: List[int] = []
        seen = set()
        for cid in entity_chunk_ids:
            if cid not in seen:
                seen.add(cid)
                candidates.append(cid)
        for cid in fused:
            if cid not in seen:
                seen.add(cid)
                candidates.append(cid)

        ranked = self._rerank_candidates_by_entity_match(candidates, entities)

        seed_ids = ranked[: min(final_seed_k, len(ranked))]
        record_ids = self._expand_seed_chunks_to_record_ids(seed_ids)

        selected_records = self._select_records_diverse(record_ids, query_text, max_records=max_records)

        out: List[RagChunk] = []
        for rid in selected_records:
            cids = self.record_index.get(rid, [])
            if not cids:
                continue
            out.append(self.chunks[cids[0]])

        return out

    # ------------------- Exhaustive Retrieval -------------------

    def _retrieve_exhaustive(self, query_text: str, entities: List[str], max_records: int) -> List[RagChunk]:
        anchor = self._choose_anchor_entity(query_text, entities)
        if not anchor:
            return self._retrieve_normal(
                query_text,
                entities,
                max_records=min(30, max_records),
                dense_k=250,
                bm25_k=400,
                rrf_k=60,
                candidate_k=400,
                final_seed_k=40,
            )

        record_ids = self._all_record_ids_containing(anchor)

        if not record_ids:
            return self._overview_chunks(per_doc=8)[: min(30, max_records)]

        record_ids = record_ids[:max_records]

        out: List[RagChunk] = []
        for rid in record_ids:
            cids = self.record_index.get(rid, [])
            if not cids:
                continue
            out.append(self.chunks[cids[0]])
        return out

    def _choose_anchor_entity(self, query_text: str, entities: List[str]) -> str:
        if entities:
            return entities[0]
        toks = re.findall(r"[A-Za-z0-9_\-]{3,}", query_text or "")
        toks = sorted(toks, key=len, reverse=True)
        return toks[0] if toks else ""

    def _all_record_ids_containing(self, entity: str) -> List[int]:
        key = entity.lower().strip()
        if key in self._entity_cache:
            chunk_ids = self._entity_cache[key]
        else:
            chunk_ids = self._all_chunk_ids_containing(entity)
            self._entity_cache[key] = chunk_ids

        recs: List[int] = []
        seen = set()
        for cid in sorted(chunk_ids):
            rid = self.chunks[cid].record_id
            if rid not in seen:
                seen.add(rid)
                recs.append(rid)
        return recs

    def _all_chunk_ids_containing(self, entity: str) -> List[int]:
        ent = (entity or "").strip()
        if not ent:
            return []

        ent_l = ent.lower()

        if re.fullmatch(r"[A-Za-z0-9_\-]{3,}", ent):
            token = ent_l.replace("-", "_") if "-" in ent_l else ent_l
            seed = list(self.token_index.get(token, []))
            pat = re.compile(rf"\b{re.escape(ent_l)}\b", flags=re.I)
            out: List[int] = []
            for cid in seed:
                if pat.search(self._search_texts[cid]):
                    out.append(cid)
            if out:
                return out

        pat = (
            re.compile(rf"\b{re.escape(ent_l)}\b", flags=re.I)
            if " " not in ent_l
            else re.compile(re.escape(ent_l), flags=re.I)
        )
        out = []
        for cid, t in enumerate(self._search_texts):
            if pat.search(t):
                out.append(cid)
        return out

    # ------------------- Rerank / Diversity -------------------

    def _rerank_candidates_by_entity_match(self, candidates: List[int], entities: List[str]) -> List[int]:
        if not entities:
            return candidates

        pats = []
        for e in entities[:3]:
            el = e.lower().strip()
            if not el:
                continue
            if " " in el:
                pats.append(re.compile(re.escape(el), flags=re.I))
            else:
                pats.append(re.compile(rf"\b{re.escape(el)}\b", flags=re.I))

        scored: List[Tuple[int, int]] = []
        for cid in candidates:
            txt = self._search_texts[cid]
            score = 0
            for p in pats:
                hits = len(p.findall(txt))
                if hits > 0:
                    score += 3 + min(3, hits)
            scored.append((score, cid))

        scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
        return [cid for _, cid in scored]

    def _expand_seed_chunks_to_record_ids(self, seed_chunk_ids: List[int]) -> List[int]:
        recs: List[int] = []
        seen = set()
        for cid in seed_chunk_ids:
            rid = self.chunks[cid].record_id
            if rid not in seen:
                seen.add(rid)
                recs.append(rid)
        return recs

    def _select_records_diverse(self, record_ids: List[int], query_text: str, max_records: int) -> List[int]:
        if not record_ids:
            return []

        q_tokens = set(self._bm25_tokenize(query_text))
        record_token_sets: Dict[int, set] = {}
        record_scores: Dict[int, int] = {}

        for rid in record_ids:
            cids = self.record_index.get(rid, [])
            if not cids:
                continue
            text = self.chunks[cids[0]].text
            toks = set(self._bm25_tokenize(text))
            record_token_sets[rid] = toks
            record_scores[rid] = len(q_tokens.intersection(toks))

        sorted_rids = sorted(record_ids, key=lambda r: record_scores.get(r, 0), reverse=True)

        selected: List[int] = []
        selected_sets: List[set] = []

        def jacc(a: set, b: set) -> float:
            if not a or not b:
                return 0.0
            return len(a & b) / max(1, len(a | b))

        for rid in sorted_rids:
            toks = record_token_sets.get(rid, set())
            if selected_sets:
                sim = max(jacc(toks, s) for s in selected_sets)
                if sim > 0.85 and len(selected) >= 2:
                    continue
            selected.append(rid)
            selected_sets.append(toks)
            if len(selected) >= max_records:
                break

        return selected

    # ------------------- Entity Hits (high recall) -------------------

    def _entity_hits(self, entities: List[str], limit: int = 120) -> List[int]:
        if not entities:
            return []
        out: List[int] = []
        seen = set()

        for e in entities[:4]:
            e = (e or "").strip()
            if not e:
                continue
            cids = self._all_chunk_ids_containing(e)
            for cid in cids:
                if cid not in seen:
                    seen.add(cid)
                    out.append(cid)
                if len(out) >= limit:
                    return out

        return out

    # ------------------- Retrieval internals -------------------

    def _dense_search(self, query_text: str, top_k: int) -> List[int]:
        q = self._embedder.encode_dense([query_text], normalize_embeddings=True).astype(np.float32)
        _, ids = self.faiss_index.search(q, int(top_k))
        ids = ids[0].tolist()
        return [i for i in ids if i >= 0]

    def _bm25_search(self, query_text: str, top_k: int) -> List[int]:
        tokens = self._bm25_tokenize(query_text)
        scores = self.bm25.get_scores(tokens)
        idx = np.argsort(scores)[::-1][: int(top_k)].tolist()
        return idx

    def _rrf_fuse(self, rankings: List[List[int]], rrf_k: int, max_items: int) -> List[int]:
        scores: Dict[int, float] = {}
        for rank_list in rankings:
            for rank, doc_id in enumerate(rank_list, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (float(rrf_k) + float(rank))
        fused = [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]
        return fused[: int(max_items)]

    # ------------------- Migration -------------------

    def _migrate_chunks_if_needed(self, loaded_chunks, schema_ver: int) -> List[RagChunk]:
        try:
            if loaded_chunks and hasattr(loaded_chunks[0], "record_id"):
                return loaded_chunks
        except Exception:
            pass

        migrated: List[RagChunk] = []
        record_counter = 0

        for idx, old in enumerate(loaded_chunks or []):
            doc_name = getattr(old, "doc_name", "unknown")
            page = getattr(old, "page", 1)
            text = getattr(old, "text", "")
            chunk_id = getattr(old, "chunk_id", idx)

            record_counter += 1
            migrated.append(RagChunk(
                chunk_id=int(chunk_id),
                doc_name=str(doc_name),
                page=int(page),
                record_id=int(record_counter),
                text=str(text),
            ))

        return migrated

    # ------------------- Parsing / chunking -------------------

    def _read_text_file(self, path: str) -> str:
        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                with open(path, "r", encoding=enc, errors="ignore") as f:
                    return f.read()
            except Exception:
                continue
        return ""

    def _read_pdf_pages(self, path: str, doc_name: str) -> List[Tuple[str, int, str]]:
        if PdfReader is None:
            raise RuntimeError("pypdf is not installed. Install it to read PDF documents.")
        reader = PdfReader(path)
        out: List[Tuple[str, int, str]] = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            text = self._normalize_pdf_text(text)
            out.append((doc_name, i, text))
        return out

    def _normalize_pdf_text(self, text: str) -> str:
        if not text:
            return ""
        text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]{3,}", "  ", text)
        return text

    def _normalize_markdown_text(self, text: str) -> str:
        """
        Keep markdown structure useful for chunking:
        - preserve headings as record boundaries
        - keep bullets/numbered lists
        - remove code fences markers but keep code content
        """
        if not text:
            return ""
        t = text.replace("\r\n", "\n").replace("\r", "\n")
        # Normalize fenced code: keep content, drop fence markers
        t = re.sub(r"```[a-zA-Z0-9_\-]*\n", "\n", t)
        t = t.replace("```", "\n")
        # Collapse excessive blank lines
        t = re.sub(r"\n{4,}", "\n\n\n", t)
        return t

    def _chunk_records_structure_aware(self, text: str, record_max_chars: int = 1400) -> List[str]:
        raw = (text or "").strip()
        if not raw:
            return []

        lines = [ln.rstrip("\n") for ln in raw.splitlines()]
        nonempty = [ln for ln in lines if ln.strip()]
        if not nonempty:
            return []

        def is_record_start(ln: str) -> bool:
            s = ln.strip()
            if len(s) < 2:
                return False

            # Markdown headings are strong boundaries
            if re.match(r"^#{1,6}\s+\S+", s):
                return True

            # tables or TSV
            if "|" in s or "\t" in s:
                return True

            # Key: value / Key - value
            if re.match(r"^[A-Za-z0-9][A-Za-z0-9 _\-]{1,60}\s*[-:]\s+.+", s):
                return True

            # bullet
            if re.match(r"^[-•]\s*[A-Za-z0-9][A-Za-z0-9 _\-]{1,60}", s):
                return True

            # simple domain hints (kept from your version)
            if re.search(r"\b(stand|booth|hall|padiglione|pavilion)\b", s, flags=re.I):
                return True

            return False

        starts = sum(1 for ln in nonempty if is_record_start(ln))
        ratio = starts / max(1, len(nonempty))

        if ratio >= 0.10:
            return self._record_grouping_by_starts(lines, is_record_start, record_max_chars)

        return self._paragraph_chunking(raw, max_chars=record_max_chars)

    def _record_grouping_by_starts(self, lines: List[str], is_record_start_fn, record_max_chars: int) -> List[str]:
        records: List[str] = []
        buf: List[str] = []

        def flush():
            nonlocal buf
            if buf:
                records.append("\n".join(buf).strip())
            buf = []

        for ln in lines:
            s = ln.rstrip()
            if not s.strip():
                flush()
                continue

            if is_record_start_fn(s) and buf:
                if not re.match(r"^\s{2,}", s):
                    flush()

            buf.append(s)

            if sum(len(x) for x in buf) > record_max_chars:
                flush()

        flush()
        return [r for r in records if r.strip()]

    def _paragraph_chunking(self, text: str, max_chars: int) -> List[str]:
        parts = re.split(r"\n\s*\n+", text.strip())
        chunks: List[str] = []
        buf = ""
        for p in parts:
            if not p.strip():
                continue
            if len(buf) + len(p) + 2 <= max_chars:
                buf = (buf + "\n\n" + p).strip() if buf else p.strip()
            else:
                if buf:
                    chunks.append(buf.strip())
                buf = p.strip()
        if buf:
            chunks.append(buf.strip())
        return chunks

    def _bm25_tokenize(self, text: str) -> List[str]:
        text = (text or "").lower()
        return re.findall(r"[a-z0-9_]+", text)

    def _build_token_index(self, chunks: List[RagChunk]) -> Dict[str, List[int]]:
        idx: Dict[str, List[int]] = {}
        for c in chunks:
            toks = set(self._bm25_tokenize(c.text))
            for tok in toks:
                if len(tok) < 3:
                    continue
                idx.setdefault(tok, []).append(c.chunk_id)
        return idx


# ------------------- Blocks for the LLM (helpers) -------------------

def _extract_record_title(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return "Record"

    first_line = t.splitlines()[0].strip()

    # markdown heading
    if re.match(r"^#{1,6}\s+", first_line):
        return re.sub(r"^#{1,6}\s+", "", first_line).strip()[:80]

    if "|" in first_line:
        col0 = first_line.split("|")[0].strip()
        if col0:
            return col0[:80]

    first_line = re.sub(r"^[-•]\s*", "", first_line).strip()

    m = re.match(r"^(.{2,80}?)(?:\s*[-:]\s+)", first_line)
    if m:
        return m.group(1).strip()[:80]

    m2 = re.match(r"^(.{2,80}?)(?:\s{2,}|\t+).+", first_line)
    if m2:
        return m2.group(1).strip()[:80]

    return first_line[:80]


def build_rag_sources_block(chunks: List[RagChunk], max_chars: int = 9000) -> str:
    parts = []
    used = 0
    for i, c in enumerate(chunks, start=1):
        header = f"[{i}] {c.doc_name} p.{c.page}\n"
        body = (c.text or "").strip()
        block = header + body

        if used + len(block) > max_chars:
            remaining = max(0, max_chars - used - len(header) - 30)
            body = body[:remaining].rstrip() + "\n...(truncated)"
            block = header + body

        parts.append(block)
        used += len(block)
        if used >= max_chars:
            break

    return (
        "SOURCES (use ONLY these to answer; if not present, say you cannot find it in the provided documents):\n\n"
        + "\n\n---\n\n".join(parts)
    )


def build_rag_evidence_block(
    chunks: List[RagChunk],
    entities: List[str],
    max_lines: int = 60,
    context_window: int = 1,
) -> str:
    ents = [e.strip() for e in (entities or []) if e.strip()]
    if not ents:
        return ""

    patterns = []
    for e in ents[:4]:
        el = e.lower()
        if " " in el:
            patterns.append(re.compile(re.escape(el), flags=re.I))
        else:
            patterns.append(re.compile(rf"\b{re.escape(el)}\b", flags=re.I))

    out_lines = []
    total = 0

    for idx, c in enumerate(chunks, start=1):
        lines = (c.text or "").splitlines()
        lower_lines = [ln.lower() for ln in lines]
        hits = []
        for i_ln, ln in enumerate(lower_lines):
            if any(p.search(ln) for p in patterns):
                hits.append(i_ln)

        if not hits:
            continue

        seen_ln = set()
        for h in hits[:3]:
            for j in range(max(0, h - context_window), min(len(lines), h + context_window + 1)):
                if j in seen_ln:
                    continue
                seen_ln.add(j)
                out_lines.append(f"[{idx}] {lines[j]}")
                total += 1
                if total >= max_lines:
                    break
            if total >= max_lines:
                break

        if total >= max_lines:
            break

    if not out_lines:
        return ""

    return "EVIDENCE (exact lines that match the entity; use these as primary proof):\n" + "\n".join(out_lines)


def build_rag_match_list_block(chunks: List[RagChunk], max_items: int = 400) -> str:
    items = []
    for i, c in enumerate(chunks, start=1):
        title = _extract_record_title(c.text)
        items.append(f"- {title} [{i}]")
        if len(items) >= max_items:
            items.append("...(more matches truncated)")
            break

    return "MATCH_LIST (deterministic list of retrieved records; for 'list all' questions, do not omit items):\n" + "\n".join(items)
