import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT / "evaluation" / "results" / "results_raw.json"
OUTPUT_PATH = ROOT / "evaluation" / "results" / "evaluation_results.json"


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


def extract_supported(report: str):
    if not report:
        return None
    if "Supported:** YES" in report or "Supported: YES" in report:
        return 1
    if "Supported:** NO" in report or "Supported: NO" in report:
        return 0
    return None


def extract_relevant(report: str):
    if not report:
        return None
    if "Relevant:** YES" in report or "Relevant: YES" in report:
        return 1
    if "Relevant:** NO" in report or "Relevant: NO" in report:
        return 0
    return None


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    detailed_results = []
    metrics = defaultdict(lambda: {"acc": [], "faith": [], "rel": []})

    for item in data:
        acc = compute_accuracy(item.get("predicted_answer", ""), item.get("ground_truth", ""))

        if item.get("system") == "docchat":
            faith = extract_supported(item.get("verification_report", ""))
            rel = extract_relevant(item.get("verification_report", ""))
        else:
            faith = None
            rel = None

        item["accuracy"] = acc
        item["faithfulness"] = faith
        item["relevance"] = rel
        detailed_results.append(item)

        sys_name = item["system"]
        metrics[sys_name]["acc"].append(acc)
        if faith is not None:
            metrics[sys_name]["faith"].append(faith)
        if rel is not None:
            metrics[sys_name]["rel"].append(rel)

    summary = {}
    for sys_name, vals in metrics.items():
        summary[sys_name] = {
            "accuracy": round(sum(vals["acc"]) / len(vals["acc"]), 3) if vals["acc"] else None,
            "faithfulness": round(sum(vals["faith"]) / len(vals["faith"]), 3) if vals["faith"] else None,
            "relevance": round(sum(vals["rel"]) / len(vals["rel"]), 3) if vals["rel"] else None,
            "total": len(vals["acc"]),
        }

    output = {
        "summary": summary,
        "detailed_results": detailed_results,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("\n=== RESULTS ===\n")
    for system, vals in summary.items():
        print(f"{system}:")
        print(f"  accuracy: {vals['accuracy']}")
        print(f"  faithfulness: {vals['faithfulness']}")
        print(f"  relevance: {vals['relevance']}")
        print(f"  total: {vals['total']}")
        print()


if __name__ == "__main__":
    main()