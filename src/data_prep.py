"""
Text-to-SQL 데이터 전처리 모듈
gretel/synthetic_text_to_sql 데이터셋을 QLoRA 학습 포맷으로 변환
SQL dialect을 MariaDB 호환으로 정규화
"""

import yaml
import sqlglot
from datasets import load_dataset, Dataset
from pathlib import Path


PROMPT_TEMPLATE = """### Task: Generate a MariaDB-compatible SQL query from the given natural language question.

### Schema:
{schema}

### Question:
{question}

### SQL:
{sql}"""

PROMPT_TEMPLATE_INFERENCE = """### Task: Generate a MariaDB-compatible SQL query from the given natural language question.

### Schema:
{schema}

### Question:
{question}

### SQL:
"""


def load_config(config_path: str = "configs/train_config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def convert_to_mariadb(sql: str) -> str:
    """SQL 쿼리를 MariaDB 호환 dialect으로 변환"""
    try:
        converted = sqlglot.transpile(sql, read="postgres", write="mysql")[0]
        return converted
    except Exception:
        # 변환 실패 시 원본 반환 (대부분의 SQL은 이미 호환됨)
        return sql


def format_sample(sample: dict) -> dict:
    """gretel 데이터셋 샘플을 학습 포맷으로 변환"""
    schema = sample.get("sql_context", sample.get("context", ""))
    question = sample.get("sql_prompt", sample.get("question", ""))
    sql = sample.get("sql", sample.get("answer", ""))

    sql = convert_to_mariadb(sql)

    text = PROMPT_TEMPLATE.format(
        schema=schema.strip(),
        question=question.strip(),
        sql=sql.strip(),
    )

    return {"text": text}


def prepare_dataset(config: dict) -> tuple[Dataset, Dataset]:
    """데이터셋 로드 및 전처리"""
    ds_config = config["dataset"]

    print(f"Loading dataset: {ds_config['name']}...")
    dataset = load_dataset(ds_config["name"], split=ds_config["split"])

    max_samples = ds_config.get("max_samples")
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        print(f"Using {len(dataset)} samples (limited)")

    print(f"Total samples: {len(dataset)}")
    print("Formatting to MariaDB training format...")

    dataset = dataset.map(format_sample, remove_columns=dataset.column_names)

    test_size = ds_config.get("test_size", 0.05)
    split = dataset.train_test_split(test_size=test_size, seed=config["training"]["seed"])

    print(f"Train: {len(split['train'])}, Validation: {len(split['test'])}")

    return split["train"], split["test"]


def save_sample_data(train_ds: Dataset, output_dir: str = "data"):
    """샘플 데이터를 파일로 저장 (확인용)"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / "sample_train.txt", "w", encoding="utf-8") as f:
        for i, sample in enumerate(train_ds.select(range(min(3, len(train_ds))))):
            f.write(f"=== Sample {i+1} ===\n")
            f.write(sample["text"])
            f.write("\n\n")

    print(f"Sample data saved to {output_path / 'sample_train.txt'}")


if __name__ == "__main__":
    config = load_config()
    train_ds, val_ds = prepare_dataset(config)
    save_sample_data(train_ds)
    print("Data preparation complete.")
