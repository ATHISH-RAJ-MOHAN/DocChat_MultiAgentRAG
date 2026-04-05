import json
import sys
import time
from pathlib import Path


# Make repo root importable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Project imports

from document_processor.file_handler import DocumentProcessor
from retriever.builder import RetrieverBuilder
from agents.workflow import AgentWorkflow


# OpenAI baseline

from openai import OpenAI
client = OpenAI()


# Config

DOC_PATHS = {
    "google_report": [ROOT / "examples" / "google.pdf"],
    "deepseek_paper": [ROOT / "examples" / "DeepSeek_R1.pdf"],
}

CHUNKING_MODE = "recursive"   # change to "markdown" 
TOP_K_CONTEXT = 5             # chunks passed to GPT+RAG



# Local file wrapper so DocumentProcessor accepts local files

class LocalUpload:
    def __init__(self, path: Path):
        self.name = str(path)



# Load dataset
def load_dataset(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)



# Build retriever for one document
def build_retriever(doc_key, processor, builder):
    if doc_key not in DOC_PATHS:
        raise ValueError(f"Unknown document key: {doc_key}")

    uploads = [LocalUpload(p) for p in DOC_PATHS[doc_key]]

    for p in DOC_PATHS[doc_key]:
        if not p.exists():
            raise FileNotFoundError(f"Missing file: {p}")

    chunks = processor.process(uploads)
    print(f"[DEBUG] {doc_key} -> chunks: {len(chunks)}")

    retriever = builder.build_hybrid_retriever(chunks)
    return retriever



# DocChat
def run_docchat(question, retriever, workflow):
    start = time.perf_counter()

    docs = retriever.invoke(question)

    research_result = workflow.researcher.generate(question, docs)
    draft_answer = research_result["draft_answer"]

    verification_result = workflow.verifier.check(draft_answer, docs)
    verification_report = verification_result["verification_report"]

    latency = round(time.perf_counter() - start, 3)

    return {
        "answer": draft_answer,
        "verification_report": verification_report,
        "retrieved_docs": docs,
        "latency_sec": latency,
    }



# GPT baseline with no context

def run_gpt(question):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer the question concisely."},
            {"role": "user", "content": question},
        ],
        temperature=0,
    )
    return response.choices[0].message.content



# GPT baseline with same retrieved context (RAG baseline)

def run_gpt_rag(question, docs):
    context = "\n\n".join([d.page_content for d in docs[:TOP_K_CONTEXT]])

    prompt = f"""
You are given context from a document.

Context:
{context}

Question:
{question}

Answer ONLY using the context. If the answer is not in the context, say "Not found".
""".strip()

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content



# Main

def main():
    dataset_path = ROOT / "evaluation" / "dataset" / "evaluation_dataset.json"
    output_path = ROOT / "evaluation" / "results" / "results_raw.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = load_dataset(dataset_path)

    processor = DocumentProcessor(mode=CHUNKING_MODE)
    builder = RetrieverBuilder()
    workflow = AgentWorkflow()

    retriever_cache = {}
    results = []

    for item in data:
        qid = item["id"]
        question = item["question"]
        ground_truth = item["ground_truth"]
        doc_key = item["document"]

        if doc_key not in retriever_cache:
            retriever_cache[doc_key] = build_retriever(doc_key, processor, builder)

        retriever = retriever_cache[doc_key]

        # DocChat
        dc = run_docchat(question, retriever, workflow)
        docs = dc["retrieved_docs"]

        results.append({
            "id": qid,
            "system": "docchat",
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": dc["answer"],
            "verification_report": dc["verification_report"],
            "retrieved_chunks": [
                {
                    "content": d.page_content,
                    "metadata": d.metadata,
                }
                for d in docs
            ],
            "chunking_mode": CHUNKING_MODE,
            "latency_sec": dc["latency_sec"],
            "error": None,
        })
        print(f"[OK] docchat | {qid}")

        # GPT no context
        gpt_answer = run_gpt(question)
        results.append({
            "id": qid,
            "system": "gpt",
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": gpt_answer,
            "verification_report": "",
            "retrieved_chunks": [],
            "chunking_mode": CHUNKING_MODE,
            "latency_sec": None,
            "error": None,
        })
        print(f"[OK] gpt | {qid}")

        # GPT with same retrieved context
        gpt_rag_answer = run_gpt_rag(question, docs)
        results.append({
            "id": qid,
            "system": "gpt_rag",
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": gpt_rag_answer,
            "verification_report": "",
            "retrieved_chunks": [
                {
                    "content": d.page_content,
                    "metadata": d.metadata,
                }
                for d in docs
            ],
            "chunking_mode": CHUNKING_MODE,
            "latency_sec": None,
            "error": None,
        })
        print(f"[OK] gpt_rag | {qid}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()