"""
vLLM API 기반 Text-to-SQL 평가 스크립트
OpenAI-compatible /v1/completions 엔드포인트를 사용하여 모델 성능 측정
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import sqlparse
import yaml
from datasets import load_dataset
from tqdm import tqdm

from data_prep import PROMPT_TEMPLATE_INFERENCE, convert_to_mariadb


def load_config(config_path: str = "configs/eval_config.yaml") -> dict:
    """평가 설정 로드"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_sql(sql: str) -> str:
    """SQL 정규화 (비교용): 소문자, 주석 제거, 세미콜론 제거, 공백 정리"""
    sql = sql.strip().rstrip(";").strip()
    sql = " ".join(sql.split())
    sql = sql.lower()
    parsed = sqlparse.format(sql, strip_comments=True, reindent=False)
    return parsed.strip()


def exact_match(pred_sql: str, gold_sql: str) -> bool:
    """정규화된 SQL 문자열 비교"""
    return normalize_sql(pred_sql) == normalize_sql(gold_sql)


def build_prompt(sample: dict) -> str:
    """gretel 데이터셋 샘플로부터 추론용 프롬프트 생성"""
    schema = sample.get("sql_context", "")
    question = sample.get("sql_prompt", "")
    return PROMPT_TEMPLATE_INFERENCE.format(
        schema=schema.strip(),
        question=question.strip(),
    )


def call_vllm(
    prompt: str,
    api_base: str,
    model_name: str,
    max_tokens: int = 512,
    temperature: float = 0.1,
    top_p: float = 0.95,
    timeout: float = 60.0,
) -> tuple[str, float, int]:
    """
    vLLM /v1/completions 호출.

    Returns:
        (generated_text, elapsed_seconds, completion_tokens)
    """
    url = f"{api_base}/completions"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stop": ["\n\n", "###"],
    }

    start = time.perf_counter()
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
    elapsed = time.perf_counter() - start

    data = resp.json()
    choice = data["choices"][0]
    text = choice["text"].strip()
    usage = data.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)

    return text, elapsed, completion_tokens


def extract_sql(text: str) -> str:
    """모델 출력에서 SQL 쿼리 추출 (첫 번째 유효한 문장)"""
    # 불필요한 접두사 제거
    text = text.strip()
    if text.upper().startswith("```SQL"):
        text = text[6:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    # 첫 번째 세미콜론까지만 추출 (여러 문장인 경우)
    if ";" in text:
        text = text[: text.index(";")]

    return text.strip()


def evaluate(config: dict, model_key: str) -> tuple[dict, list]:
    """지정된 모델로 평가 수행"""
    model_cfg = config["models"][model_key]
    eval_cfg = config["eval"]

    api_base = model_cfg["api_base"]
    model_name = model_cfg["name"]
    label = model_cfg["label"]
    max_tokens = eval_cfg.get("max_tokens", 512)
    temperature = eval_cfg.get("temperature", 0.1)
    top_p = eval_cfg.get("top_p", 0.95)
    max_samples = eval_cfg.get("max_samples", 200)

    # 데이터셋 로드
    dataset_name = eval_cfg.get("dataset", "gretelai/synthetic_text_to_sql")
    print(f"Loading dataset: {dataset_name} (test split)...")
    dataset = load_dataset(dataset_name, split="test")

    if max_samples and max_samples < len(dataset):
        dataset = dataset.select(range(max_samples))
    total = len(dataset)
    print(f"Evaluating {total} samples with model: {label} ({model_name})")
    print(f"API base: {api_base}")

    correct = 0
    errors = 0
    results = []
    total_tokens = 0
    total_time = 0.0

    for i, sample in enumerate(tqdm(dataset, desc=f"Eval [{label}]")):
        prompt = build_prompt(sample)
        gold_sql = sample.get("sql", "")
        gold_sql_mariadb = convert_to_mariadb(gold_sql)

        try:
            raw_output, elapsed, tokens = call_vllm(
                prompt=prompt,
                api_base=api_base,
                model_name=model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            pred_sql = extract_sql(raw_output)
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"\n[ERROR] Sample {i}: {e}")
            elif errors == 4:
                print("\n[ERROR] Suppressing further error messages...")
            results.append({
                "index": i,
                "question": sample.get("sql_prompt", ""),
                "gold_sql": gold_sql_mariadb,
                "pred_sql": "",
                "raw_output": "",
                "correct": False,
                "error": str(e),
                "tokens": 0,
                "time": 0.0,
            })
            continue

        total_tokens += tokens
        total_time += elapsed

        is_correct = exact_match(pred_sql, gold_sql_mariadb)
        if is_correct:
            correct += 1

        results.append({
            "index": i,
            "question": sample.get("sql_prompt", ""),
            "gold_sql": gold_sql_mariadb,
            "pred_sql": pred_sql,
            "raw_output": raw_output,
            "correct": is_correct,
            "tokens": tokens,
            "time": round(elapsed, 3),
        })

        # 처음 10개 중 틀린 경우 출력
        if not is_correct and i < 10:
            print(f"\n[WRONG] Q: {sample.get('sql_prompt', '')}")
            print(f"  Gold: {gold_sql_mariadb}")
            print(f"  Pred: {pred_sql}")

    evaluated = total - errors
    accuracy = correct / evaluated if evaluated > 0 else 0
    avg_tok_per_sec = total_tokens / total_time if total_time > 0 else 0

    report = {
        "model": model_name,
        "label": label,
        "model_key": model_key,
        "dataset": dataset_name,
        "total_samples": total,
        "evaluated": evaluated,
        "errors": errors,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "avg_tokens_per_sec": round(avg_tok_per_sec, 1),
        "total_tokens": total_tokens,
        "total_time_sec": round(total_time, 2),
        "config": {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    print(f"\n{'=' * 50}")
    print(f"Evaluation Results: {label}")
    print(f"{'=' * 50}")
    print(f"Accuracy (Exact Match): {correct}/{evaluated} = {accuracy:.2%}")
    if errors > 0:
        print(f"Errors: {errors}/{total}")
    print(f"Avg speed: {avg_tok_per_sec:.1f} tok/s")
    print(f"Total time: {total_time:.1f}s")

    return report, results


def save_results(report: dict, results: list, output_path: str) -> None:
    """평가 결과를 JSON으로 저장"""
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    output = {
        "report": report,
        "details": results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Text-to-SQL via vLLM API"
    )
    parser.add_argument(
        "--config",
        default="configs/eval_config.yaml",
        help="Path to eval config YAML (default: configs/eval_config.yaml)",
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["gemma4", "qwen35", "qwen35_finetuned"],
        help="Model to evaluate",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: results/eval_{model}_{timestamp}.json)",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if args.model not in config["models"]:
        print(f"Error: model '{args.model}' not found in config. "
              f"Available: {list(config['models'].keys())}")
        raise SystemExit(1)

    report, results = evaluate(config, args.model)

    if args.output:
        output_path = args.output
    else:
        results_dir = config.get("output", {}).get("results_dir", "./results")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"{results_dir}/eval_{args.model}_{timestamp}.json"

    save_results(report, results, output_path)


if __name__ == "__main__":
    main()
