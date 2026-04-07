"""
Text-to-SQL 모델 평가 스크립트
Spider dev set 기반 Execution Accuracy (EX) 측정
"""

import json
import sys
import time

import sqlparse
import torch
from datasets import load_dataset
from tqdm import tqdm

from data_prep import load_config
from inference import load_model, generate_sql


def normalize_sql(sql: str) -> str:
    """SQL 정규화 (비교용)"""
    sql = sql.strip().rstrip(";").strip()
    sql = " ".join(sql.split())
    sql = sql.lower()
    parsed = sqlparse.format(sql, strip_comments=True, reindent=False)
    return parsed.strip()


def exact_match(pred_sql: str, gold_sql: str) -> bool:
    """정규화된 SQL 문자열 비교"""
    return normalize_sql(pred_sql) == normalize_sql(gold_sql)


def evaluate_on_gretel_val(model, tokenizer, config: dict,
                           max_samples: int = 100) -> dict:
    """gretel validation set에서 평가"""
    from data_prep import prepare_dataset

    _, val_ds = prepare_dataset(config)

    if max_samples and max_samples < len(val_ds):
        val_ds = val_ds.select(range(max_samples))

    correct = 0
    total = len(val_ds)
    results = []
    total_tokens = 0
    total_time = 0.0

    print(f"\nEvaluating on {total} samples...")

    for i, sample in enumerate(tqdm(val_ds)):
        text = sample["text"]

        # 프롬프트에서 schema, question, gold_sql 추출
        parts = text.split("### SQL:\n")
        if len(parts) != 2:
            continue
        prompt_part = parts[0]
        gold_sql = parts[1].strip()

        schema_start = prompt_part.find("### Schema:\n") + len("### Schema:\n")
        question_start = prompt_part.find("### Question:\n")
        schema = prompt_part[schema_start:question_start].strip()
        question = prompt_part[question_start + len("### Question:\n"):].strip()

        pred_sql, elapsed, tokens = generate_sql(
            model, tokenizer, schema, question, config
        )

        total_tokens += tokens
        total_time += elapsed

        is_correct = exact_match(pred_sql, gold_sql)
        if is_correct:
            correct += 1

        results.append({
            "question": question,
            "gold_sql": gold_sql,
            "pred_sql": pred_sql,
            "correct": is_correct,
            "tokens": tokens,
            "time": round(elapsed, 3),
        })

        # 틀린 경우 일부 출력
        if not is_correct and i < 10:
            print(f"\n[WRONG] Q: {question}")
            print(f"  Gold: {gold_sql}")
            print(f"  Pred: {pred_sql}")

    accuracy = correct / total if total > 0 else 0
    avg_tok_per_sec = total_tokens / total_time if total_time > 0 else 0

    report = {
        "total": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "avg_tokens_per_sec": round(avg_tok_per_sec, 1),
        "total_time_sec": round(total_time, 2),
    }

    print(f"\n{'=' * 50}")
    print(f"Evaluation Results")
    print(f"{'=' * 50}")
    print(f"Accuracy (Exact Match): {correct}/{total} = {accuracy:.2%}")
    print(f"Avg speed: {avg_tok_per_sec:.1f} tok/s")
    print(f"Total time: {total_time:.1f}s")

    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"Peak GPU memory: {peak_mem:.2f} GB")
        report["peak_gpu_memory_gb"] = round(peak_mem, 2)

    return report, results


def save_results(report: dict, results: list, output_path: str = "models/eval_results.json"):
    """평가 결과를 JSON으로 저장"""
    from pathlib import Path

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    output = {
        "report": report,
        "details": results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Text-to-SQL model")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--output", default="models/eval_results.json")
    args = parser.parse_args()

    config = load_config(args.config)
    model, tokenizer = load_model(config, args.adapter)

    report, results = evaluate_on_gretel_val(
        model, tokenizer, config, max_samples=args.max_samples
    )
    save_results(report, results, args.output)
