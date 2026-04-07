"""
Text-to-SQL 추론 파이프라인
학습된 LoRA 어댑터를 로드하여 자연어 → SQL 변환 + MariaDB 실행
"""

import sys
import time
import yaml
import torch

from data_prep import PROMPT_TEMPLATE_INFERENCE, load_config


def load_model(config: dict, adapter_path: str = None):
    """모델 로드 (base + optional LoRA adapter)"""
    model_name = config["model"]["name"]

    if adapter_path is None:
        adapter_path = config["training"]["output_dir"]

    try:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=adapter_path,
            max_seq_length=config["model"]["max_seq_length"],
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)
    except (ImportError, Exception):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base_model, adapter_path)
        model.eval()

    return model, tokenizer


def generate_sql(model, tokenizer, schema: str, question: str,
                 config: dict) -> tuple[str, float, int]:
    """자연어 질문으로부터 SQL 생성. (sql, elapsed_sec, token_count) 반환"""
    prompt = PROMPT_TEMPLATE_INFERENCE.format(
        schema=schema.strip(),
        question=question.strip(),
    )

    inf_config = config["inference"]
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=inf_config["max_new_tokens"],
            temperature=inf_config["temperature"],
            top_p=inf_config["top_p"],
            repetition_penalty=inf_config["repetition_penalty"],
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - start

    generated_ids = outputs[0][input_len:]
    sql = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    token_count = len(generated_ids)

    # 후처리: SQL만 추출 (### 이후 텍스트 제거)
    if "###" in sql:
        sql = sql[:sql.index("###")].strip()
    if sql.endswith(";"):
        pass
    elif ";" in sql:
        sql = sql[:sql.index(";") + 1]

    return sql, elapsed, token_count


def execute_on_mariadb(sql: str, host: str = "localhost", port: int = 3306,
                       user: str = "root", password: str = "",
                       database: str = None) -> list | str:
    """생성된 SQL을 MariaDB에서 실행"""
    import pymysql

    try:
        conn = pymysql.connect(
            host=host, port=port, user=user, password=password,
            database=database, charset="utf8mb4",
        )
        with conn.cursor() as cur:
            cur.execute(sql)
            if cur.description:
                columns = [col[0] for col in cur.description]
                rows = cur.fetchall()
                return {"columns": columns, "rows": rows}
            return {"affected_rows": cur.rowcount}
    except Exception as e:
        return f"SQL Execution Error: {e}"
    finally:
        if "conn" in locals():
            conn.close()


def benchmark_speed(model, tokenizer, config: dict, n_runs: int = 5):
    """추론 속도 벤치마크"""
    test_schema = """CREATE TABLE employees (
  id INT PRIMARY KEY,
  name VARCHAR(100),
  department VARCHAR(50),
  salary DECIMAL(10,2),
  hire_date DATE
);"""

    test_questions = [
        "Show all employees with salary above 50000",
        "Count employees per department",
        "Find the highest paid employee in each department",
        "List employees hired in the last year ordered by name",
        "What is the average salary by department?",
    ]

    print("\n" + "=" * 60)
    print("Inference Speed Benchmark")
    print("=" * 60)

    total_tokens = 0
    total_time = 0.0

    for q in test_questions[:n_runs]:
        sql, elapsed, tokens = generate_sql(model, tokenizer, test_schema, q, config)
        tok_per_sec = tokens / elapsed if elapsed > 0 else 0
        total_tokens += tokens
        total_time += elapsed

        print(f"\nQ: {q}")
        print(f"SQL: {sql}")
        print(f"Tokens: {tokens}, Time: {elapsed:.2f}s, Speed: {tok_per_sec:.1f} tok/s")

    avg_tok_per_sec = total_tokens / total_time if total_time > 0 else 0
    print(f"\n{'=' * 60}")
    print(f"Average: {avg_tok_per_sec:.1f} tok/s")
    print(f"Total: {total_tokens} tokens in {total_time:.2f}s")

    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"Peak GPU memory: {peak_mem:.2f} GB")

    return avg_tok_per_sec


def interactive_mode(model, tokenizer, config: dict, schema: str = None):
    """대화형 SQL 생성 모드"""
    if schema is None:
        schema = """CREATE TABLE employees (
  id INT PRIMARY KEY,
  name VARCHAR(100),
  department VARCHAR(50),
  salary DECIMAL(10,2)
);"""

    print("\n" + "=" * 60)
    print("Interactive Text-to-SQL Mode")
    print("Type 'quit' to exit, 'schema' to change schema")
    print("=" * 60)
    print(f"\nCurrent schema:\n{schema}\n")

    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() == "quit":
            break
        if question.lower() == "schema":
            print("Enter new schema (end with empty line):")
            lines = []
            while True:
                line = input()
                if not line:
                    break
                lines.append(line)
            schema = "\n".join(lines)
            print(f"Schema updated.\n{schema}")
            continue

        sql, elapsed, tokens = generate_sql(model, tokenizer, schema, question, config)
        tok_per_sec = tokens / elapsed if elapsed > 0 else 0
        print(f"\nGenerated SQL:\n  {sql}")
        print(f"  ({tokens} tokens, {elapsed:.2f}s, {tok_per_sec:.1f} tok/s)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Text-to-SQL Inference")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--adapter", default=None, help="LoRA adapter path")
    parser.add_argument("--benchmark", action="store_true", help="Run speed benchmark")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    parser.add_argument("--question", type=str, help="Single question to answer")
    parser.add_argument("--schema", type=str, help="Schema string or file path")
    args = parser.parse_args()

    config = load_config(args.config)
    model, tokenizer = load_model(config, args.adapter)

    if args.benchmark:
        benchmark_speed(model, tokenizer, config)
    elif args.interactive:
        interactive_mode(model, tokenizer, config, args.schema)
    elif args.question:
        schema = args.schema or "CREATE TABLE t (id INT, name TEXT);"
        sql, elapsed, tokens = generate_sql(model, tokenizer, schema, args.question, config)
        print(f"SQL: {sql}")
        print(f"({tokens} tokens, {elapsed:.2f}s)")
    else:
        benchmark_speed(model, tokenizer, config)
