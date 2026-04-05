import json
import re
from collections import defaultdict
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT / "evaluation" / "results" / "results_raw.json"
OUTPUT_PATH = ROOT / "evaluation" / "results" / "hallucination_results.json"

client = OpenAI()


def normalize(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9.% ]", " ", text)
    text = text.replace("co2e", "")
    text = text.replace(",", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def compute_accuracy(pred: str, gt: str) -> int:
    pred_n = normalize(pred)
    gt_n = normalize(gt)

    if not pred_n or not gt_n:
        return 0

    if gt_n in pred_n:
        return 1

    gt_tokens = [t for t in gt_n.split() if t]
    if not gt_tokens:
        return 0

    matches = sum(1 for t in gt_tokens if t in pred_n)
    return 1 if matches >= max(1, len(gt_tokens) // 2) else 0


def get_context(item) -> str:
    """
    Retrieves a single text block from retrieved_chunks.
    Supports:
      - list[dict] with {"content": ...}
      - list[str]
      - empty / missing chunks
    """
    chunks = item.get("retrieved_chunks") or []
    if not chunks:
        return ""

    texts = []
    for c in chunks[:5]:
        if isinstance(c, dict):
            txt = c.get("content", "")
        else:
            txt = str(c)
        if txt:
            texts.append(txt)

    return "\n\n".join(texts)


def judge_answer(context: str, answer: str) -> str:
    """
    Returns exactly one of:
      SUPPORTED
      NOT_FOUND
      HALLUCINATION
    """
    prompt = f"""
You are evaluating whether an answer is grounded in the provided context.

Context:
{context}

Answer:
{answer}

Classify the answer into exactly one of these labels:

SUPPORTED
- The answer is fully supported by the context.

NOT_FOUND
- The answer correctly says the information is missing or cannot be determined from the context.

HALLUCINATION
- The answer makes a factual claim that is not supported by the context.

Reply with exactly one word:
SUPPORTED, NOT_FOUND, or HALLUCINATION
""".strip()

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )

    label = response.choices[0].message.content.strip().upper()
    label = label.replace(" ", "_")

    if label.startswith("SUPPORTED"):
        return "SUPPORTED"
    if label.startswith("NOT_FOUND"):
        return "NOT_FOUND"
    if label.startswith("HALLUCINATION"):
        return "HALLUCINATION"

    return "HALLUCINATION"


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    stats = defaultdict(
        lambda: {
            "accuracy": [],
            "faithfulness": [],
            "hallucination": [],
            "not_found": [],
        }
    )

    for item in data:
        acc = compute_accuracy(item.get("predicted_answer", ""), item.get("ground_truth", ""))
        context = get_context(item)
        label = judge_answer(context, item.get("predicted_answer", ""))

        if label == "SUPPORTED":
            faithfulness = 1
            hallucination = 0
            not_found = 0
        elif label == "NOT_FOUND":
            faithfulness = 0
            hallucination = 0
            not_found = 1
        else:
            faithfulness = 0
            hallucination = 1
            not_found = 0

        item["accuracy"] = acc
        item["judge_label"] = label
        item["faithfulness"] = faithfulness
        item["hallucination"] = hallucination
        item["not_found"] = not_found

        results.append(item)

        sys_name = item["system"]
        stats[sys_name]["accuracy"].append(acc)
        stats[sys_name]["faithfulness"].append(faithfulness)
        stats[sys_name]["hallucination"].append(hallucination)
        stats[sys_name]["not_found"].append(not_found)

    summary = {}
    for sys_name, vals in stats.items():
        n = len(vals["accuracy"]) or 1
        summary[sys_name] = {
            "accuracy": round(sum(vals["accuracy"]) / n, 3),
            "faithfulness": round(sum(vals["faithfulness"]) / n, 3),
            "hallucination_rate": round(sum(vals["hallucination"]) / n, 3),
            "not_found_rate": round(sum(vals["not_found"]) / n, 3),
            "total": len(vals["accuracy"]),
        }

    output = {
        "summary": summary,
        "detailed_results": results,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("\n=== HALLUCINATION RESULTS ===\n")
    for sys_name, vals in summary.items():
        print(f"{sys_name}:")
        for k, v in vals.items():
            print(f"  {k}: {v}")
        print()


if __name__ == "__main__":
    main()