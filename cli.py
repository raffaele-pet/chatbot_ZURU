# cli.py
import os
import argparse

from rag import HybridRAG
from openai_engine import OpenAIEngine


def load_kb_docs_from_dir(kb_dir: str):
    exts = (".md", ".txt", ".pdf")
    out = []
    for root, _, files in os.walk(kb_dir):
        for fn in files:
            if fn.lower().endswith(exts):
                out.append(os.path.join(root, fn))
    return out


def main():
    ap = argparse.ArgumentParser(description="Company ChatGPT (CLI)")
    ap.add_argument("--kb-dir", type=str, required=True, help="Directory with company knowledge base files (.md/.txt/.pdf)")
    ap.add_argument("--rebuild-rag", action="store_true", help="Rebuild RAG index from kb-dir")
    ap.add_argument("--use-rag", action="store_true", help="Use RAG retrieval (recommended for large KB)")
    ap.add_argument("--web", action="store_true", help="Enable Internet Search (OpenAI web_search tool)")
    ap.add_argument("--model", type=str, default=os.getenv("OPENAI_MODEL", "gpt-5"), help="OpenAI model name")
    ap.add_argument("--api-key", type=str, default=os.getenv("OPENAI_API_KEY", ""), help="OpenAI API key (or env OPENAI_API_KEY)")
    args = ap.parse_args()

    if not args.api_key:
        raise SystemExit("Missing OpenAI API key. Provide --api-key or set OPENAI_API_KEY.")

    engine = OpenAIEngine(api_key=args.api_key, model=args.model)

    kb_docs = load_kb_docs_from_dir(args.kb_dir)
    if not kb_docs:
        raise SystemExit("No KB documents found in kb-dir.")

    rag = HybridRAG(project_dir=os.getcwd())

    if args.rebuild_rag or not rag.has_index():
        print("Building RAG index...")
        rag.create(doc_paths=kb_docs, record_max_chars=1400, normalize_embeddings=True)
        rag.load()
        print("RAG ready.")

    elif rag.has_index():
        rag.load()

    print("\nCompany ChatGPT (CLI). Type 'exit' to quit.\n")

    history = []

    while True:
        q = input("> ").strip()
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break

        allowed, reason = engine.check_allowed(q)
        if not allowed:
            print("Refused:", reason)
            continue

        instructions = """
You are a company assistant.
- Prefer company KB sources when available.
- If web search is enabled, you may use it for external/up-to-date info and cite sources.
- If unsure, ask a clarifying question.
""".strip()

        rag_sources = ""
        if args.use_rag:
            pack = rag.retrieve(q, force_exhaustive=rag.is_exhaustive_query(q), exhaustive_max_records=5000,
                                context_dense_k=600, context_max_records=400, context_expand_window=1)
            chunks = pack.get("chunks") or []
            # Build a compact sources block
            blocks = []
            for i, c in enumerate(chunks[:200], start=1):
                blocks.append(f"[{i}] {c.doc_name} p.{c.page}\n{(c.text or '').strip()}")
            rag_sources = "SOURCES:\n\n" + "\n\n---\n\n".join(blocks)

        if rag_sources:
            instructions = instructions + "\n\n" + rag_sources

        history.append({"role": "user", "content": q})

        def on_tok(t):
            print(t, end="", flush=True)

        print("\n", end="")
        engine.stream_response(
            instructions=instructions,
            messages=history,
            enable_web_search=bool(args.web),
            max_output_tokens=1200,
            on_token=on_tok,
        )
        print("\n")
        # NOTE: for simplicity we do not append the assistant text to history here (you can if you want)

    print("Bye.")


if __name__ == "__main__":
    main()
