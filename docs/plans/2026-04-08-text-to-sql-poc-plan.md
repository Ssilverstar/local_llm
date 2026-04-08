# Text-to-SQL PoC Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Windows PC(RTX 5080 16GB)에서 vLLM 컨테이너 기반 text-to-SQL PoC를 실행하고, 모델별 비교 + 스키마 부분학습 검증을 수행한 뒤, K8s 배포 설계를 정리한다.

**Architecture:** 각 모델(Gemma4 E4B, Qwen3.5-4B)을 vLLM Docker 컨테이너로 서빙 → OpenAI-compatible API로 text-to-SQL 평가 → 샘플 스키마로 QLoRA 부분학습 → 재평가 → 결과 기반 K8s 배포 설계서 작성.

**Tech Stack:** Docker, vLLM, PyTorch nightly cu128, QLoRA(Unsloth/PEFT), gretel 데이터셋, MariaDB, Python 3.12

---

## Phase 0: PoC 프로젝트 구조 확장

### Task 1: 프로젝트 디렉토리 및 파일 구조 확장

**Files:**
- Create: `docker/vllm-gemma4/Dockerfile`
- Create: `docker/vllm-qwen35/Dockerfile`
- Create: `docker/docker-compose.yml`
- Create: `src/eval_vllm.py`
- Create: `src/schema_finetune.py`
- Create: `src/benchmark_report.py`
- Create: `configs/eval_config.yaml`
- Create: `configs/schema_finetune_config.yaml`
- Create: `sample_schemas/ecommerce.sql`

**Step 1: 디렉토리 생성**

```bash
mkdir -p docker/vllm-gemma4 docker/vllm-qwen35 sample_schemas tests
```

**Step 2: Commit**

```bash
git add -A && git commit -m "chore: add PoC directory structure"
```

---

## Phase 1: vLLM 컨테이너 구축

### Task 2: Gemma4 E4B vLLM Dockerfile 작성

**Files:**
- Create: `docker/vllm-gemma4/Dockerfile`

**Step 1: Dockerfile 작성**

```dockerfile
FROM vllm/vllm-openai:latest

ENV MODEL_NAME=google/gemma-4-E4B
ENV QUANTIZATION=awq
ENV MAX_MODEL_LEN=4096
ENV GPU_MEMORY_UTILIZATION=0.85

# HuggingFace token for gated model access
ARG HF_TOKEN
ENV HF_TOKEN=${HF_TOKEN}

ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server", \
    "--model", "${MODEL_NAME}", \
    "--quantization", "${QUANTIZATION}", \
    "--max-model-len", "${MAX_MODEL_LEN}", \
    "--gpu-memory-utilization", "${GPU_MEMORY_UTILIZATION}", \
    "--host", "0.0.0.0", \
    "--port", "8000"]
```

**Step 2: Commit**

```bash
git add docker/vllm-gemma4/Dockerfile
git commit -m "feat(docker): add Gemma4 E4B vLLM Dockerfile"
```

### Task 3: Qwen3.5-4B vLLM Dockerfile 작성

**Files:**
- Create: `docker/vllm-qwen35/Dockerfile`

**Step 1: Dockerfile 작성**

```dockerfile
FROM vllm/vllm-openai:latest

ENV MODEL_NAME=Qwen/Qwen3.5-4B
ENV MAX_MODEL_LEN=4096
ENV GPU_MEMORY_UTILIZATION=0.85

ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server", \
    "--model", "${MODEL_NAME}", \
    "--max-model-len", "${MAX_MODEL_LEN}", \
    "--gpu-memory-utilization", "${GPU_MEMORY_UTILIZATION}", \
    "--host", "0.0.0.0", \
    "--port", "8000"]
```

**Step 2: Commit**

```bash
git add docker/vllm-qwen35/Dockerfile
git commit -m "feat(docker): add Qwen3.5-4B vLLM Dockerfile"
```

### Task 4: docker-compose.yml 작성

**Files:**
- Create: `docker/docker-compose.yml`

**Step 1: docker-compose 작성**

vLLM은 한 번에 하나의 GPU를 점유하므로 서비스를 개별 실행한다.

```yaml
services:
  vllm-gemma4:
    build:
      context: ./vllm-gemma4
      args:
        HF_TOKEN: ${HF_TOKEN}
    ports:
      - "8001:8000"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    volumes:
      - ${HF_HOME:-~/.cache/huggingface}:/root/.cache/huggingface
    profiles: ["gemma4"]

  vllm-qwen35:
    build:
      context: ./vllm-qwen35
    ports:
      - "8002:8000"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    volumes:
      - ${HF_HOME:-~/.cache/huggingface}:/root/.cache/huggingface
    profiles: ["qwen35"]
```

**Step 2: Commit**

```bash
git add docker/docker-compose.yml
git commit -m "feat(docker): add docker-compose for vLLM services"
```

### Task 5: vLLM 컨테이너 빌드 및 실행 테스트

**Step 1: Docker 환경 확인**

```bash
docker --version
docker compose version
nvidia-smi
```

**Step 2: Qwen3.5 컨테이너 빌드 및 실행** (게이트 모델이 아니므로 먼저 테스트)

```bash
cd docker
docker compose --profile qwen35 up --build -d
```

**Step 3: 헬스체크**

```bash
curl http://localhost:8002/v1/models
```

Expected: Qwen3.5-4B 모델이 로드된 JSON 응답

**Step 4: 간단한 text-to-SQL 테스트**

```bash
curl http://localhost:8002/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-4B",
    "prompt": "### Task: Generate SQL\n### Schema:\nCREATE TABLE users (id INT, name TEXT);\n### Question:\nShow all users\n### SQL:\n",
    "max_tokens": 128,
    "temperature": 0.1
  }'
```

**Step 5: 중지**

```bash
docker compose --profile qwen35 down
```

**Step 6: Gemma4 컨테이너 빌드 및 실행** (HF_TOKEN 필요)

```bash
HF_TOKEN=<your-token> docker compose --profile gemma4 up --build -d
```

동일한 헬스체크 + 테스트 수행 (포트 8001).

**Step 7: Commit**

테스트 통과 확인 후 커밋 불필요 (인프라 검증 단계).

---

## Phase 2: Base Model Text-to-SQL 평가

### Task 6: 평가 설정 파일 작성

**Files:**
- Create: `configs/eval_config.yaml`

**Step 1: 설정 파일 작성**

```yaml
# vLLM API 기반 Text-to-SQL 평가 설정

models:
  gemma4:
    name: "google/gemma-4-E4B"
    api_base: "http://localhost:8001/v1"
    label: "Gemma4-E4B"
  qwen35:
    name: "Qwen/Qwen3.5-4B"
    api_base: "http://localhost:8002/v1"
    label: "Qwen3.5-4B"

eval:
  dataset: "gretelai/synthetic_text_to_sql"
  max_samples: 200          # PoC 평가용
  max_tokens: 512
  temperature: 0.1
  top_p: 0.95
  sql_dialect: "mariadb"

output:
  results_dir: "./results"
  report_path: "./results/poc_report.md"
```

**Step 2: Commit**

```bash
git add configs/eval_config.yaml
git commit -m "feat(config): add vLLM evaluation config"
```

### Task 7: vLLM API 기반 평가 스크립트 작성

**Files:**
- Create: `src/eval_vllm.py`

**Step 1: 평가 스크립트 작성**

vLLM의 OpenAI-compatible API(`/v1/completions`)를 호출하여 text-to-SQL 평가를 수행한다.

핵심 로직:
1. gretel 데이터셋에서 샘플 로드
2. 각 샘플마다 프롬프트 구성 → vLLM API 호출 → SQL 생성
3. gold SQL과 비교 (exact match + 정규화 비교)
4. 결과를 JSON으로 저장

```python
"""
vLLM API 기반 Text-to-SQL 평가
OpenAI-compatible /v1/completions 엔드포인트 사용
"""
import json, time, argparse, yaml, httpx, sqlparse
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
from data_prep import PROMPT_TEMPLATE_INFERENCE, convert_to_mariadb

def load_eval_config(path="configs/eval_config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def call_vllm(api_base, model_name, prompt, max_tokens, temperature, top_p):
    resp = httpx.post(
        f"{api_base}/completions",
        json={
            "model": model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop": ["###", "\n\n"],
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["text"].strip()
    tokens = data["usage"]["completion_tokens"]
    return text, tokens

def normalize_sql(sql):
    sql = sql.strip().rstrip(";").strip()
    sql = " ".join(sql.split()).lower()
    return sqlparse.format(sql, strip_comments=True, reindent=False).strip()

def evaluate_model(config, model_key):
    model_cfg = config["models"][model_key]
    eval_cfg = config["eval"]
    
    ds = load_dataset(eval_cfg["dataset"], split="test")
    max_samples = eval_cfg.get("max_samples", 200)
    ds = ds.select(range(min(max_samples, len(ds))))
    
    results = []
    correct = 0
    total_tokens = 0
    total_time = 0.0
    
    for sample in tqdm(ds, desc=f"Evaluating {model_cfg['label']}"):
        schema = sample.get("sql_context", "")
        question = sample.get("sql_prompt", "")
        gold_sql = convert_to_mariadb(sample.get("sql", ""))
        
        prompt = PROMPT_TEMPLATE_INFERENCE.format(
            schema=schema.strip(), question=question.strip()
        )
        
        start = time.perf_counter()
        try:
            pred_sql, tokens = call_vllm(
                model_cfg["api_base"], model_cfg["name"], prompt,
                eval_cfg["max_tokens"], eval_cfg["temperature"], eval_cfg["top_p"],
            )
        except Exception as e:
            pred_sql, tokens = f"ERROR: {e}", 0
        elapsed = time.perf_counter() - start
        
        is_correct = normalize_sql(pred_sql) == normalize_sql(gold_sql)
        if is_correct:
            correct += 1
        total_tokens += tokens
        total_time += elapsed
        
        results.append({
            "question": question, "gold_sql": gold_sql,
            "pred_sql": pred_sql, "correct": is_correct,
            "tokens": tokens, "time": round(elapsed, 3),
        })
    
    accuracy = correct / len(results) if results else 0
    avg_tps = total_tokens / total_time if total_time > 0 else 0
    
    report = {
        "model": model_cfg["label"],
        "total": len(results), "correct": correct,
        "accuracy": round(accuracy, 4),
        "avg_tokens_per_sec": round(avg_tps, 1),
        "total_time_sec": round(total_time, 2),
    }
    return report, results
```

**Step 2: 메인 실행부 추가**

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--model", required=True, choices=["gemma4", "qwen35"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    
    config = load_eval_config(args.config)
    report, results = evaluate_model(config, args.model)
    
    output_dir = Path(config["output"]["results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output or str(output_dir / f"eval_{args.model}_base.json")
    
    with open(output_path, "w") as f:
        json.dump({"report": report, "details": results}, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*50}")
    print(f"Model: {report['model']}")
    print(f"Accuracy: {report['correct']}/{report['total']} = {report['accuracy']:.2%}")
    print(f"Speed: {report['avg_tokens_per_sec']} tok/s")
    print(f"Results saved: {output_path}")
```

**Step 3: Commit**

```bash
git add src/eval_vllm.py
git commit -m "feat: add vLLM API-based text-to-SQL evaluation script"
```

### Task 8: Base model 평가 실행

**Step 1: Qwen3.5 컨테이너 실행**

```bash
cd docker && docker compose --profile qwen35 up -d
```

**Step 2: Qwen3.5 평가 실행**

```bash
cd src && python eval_vllm.py --model qwen35
```

Expected: `results/eval_qwen35_base.json` 생성 (accuracy, tok/s 포함)

**Step 3: Qwen3.5 컨테이너 중지 → Gemma4 실행**

```bash
cd docker && docker compose --profile qwen35 down
HF_TOKEN=<token> docker compose --profile gemma4 up -d
```

**Step 4: Gemma4 평가 실행**

```bash
cd src && python eval_vllm.py --model gemma4
```

Expected: `results/eval_gemma4_base.json` 생성

**Step 5: 양쪽 컨테이너 중지**

```bash
docker compose down
```

---

## Phase 3: 샘플 스키마 부분학습 (Schema Fine-tuning)

### Task 9: 샘플 스키마 작성

**Files:**
- Create: `sample_schemas/ecommerce.sql`

**Step 1: E-commerce 샘플 스키마 작성**

MariaDB DDL로 작성한 실제 업무 스키마 예시:

```sql
CREATE TABLE customers (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(150) UNIQUE NOT NULL,
    phone VARCHAR(20),
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE products (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(200) NOT NULL,
    category VARCHAR(100),
    price DECIMAL(10,2) NOT NULL,
    stock INT DEFAULT 0,
    is_active TINYINT(1) DEFAULT 1
);

CREATE TABLE orders (
    id INT AUTO_INCREMENT PRIMARY KEY,
    customer_id INT NOT NULL,
    order_date DATETIME DEFAULT CURRENT_TIMESTAMP,
    status ENUM('pending', 'confirmed', 'shipped', 'delivered', 'cancelled') DEFAULT 'pending',
    total_amount DECIMAL(12,2),
    FOREIGN KEY (customer_id) REFERENCES customers(id)
);

CREATE TABLE order_items (
    id INT AUTO_INCREMENT PRIMARY KEY,
    order_id INT NOT NULL,
    product_id INT NOT NULL,
    quantity INT NOT NULL,
    unit_price DECIMAL(10,2) NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(id),
    FOREIGN KEY (product_id) REFERENCES products(id)
);
```

**Step 2: Commit**

```bash
git add sample_schemas/ecommerce.sql
git commit -m "feat: add ecommerce sample schema for fine-tuning"
```

### Task 10: 스키마 부분학습 설정 및 스크립트 작성

**Files:**
- Create: `configs/schema_finetune_config.yaml`
- Create: `src/schema_finetune.py`

**Step 1: 설정 파일 작성**

```yaml
# 스키마 부분학습 (Schema Fine-tuning) 설정
# 특정 스키마에 대한 QLoRA 추가 학습

model:
  name: "Qwen/Qwen3.5-4B"    # Windows native에서 테스트 가능
  max_seq_length: 2048
  load_in_4bit: true

lora:
  rank: 8
  alpha: 16
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj]
  bias: "none"
  use_gradient_checkpointing: "unsloth"

training:
  output_dir: "./models/qwen35-ecommerce"
  num_train_epochs: 5
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 2
  learning_rate: 1.0e-4
  warmup_ratio: 0.05
  lr_scheduler_type: "cosine"
  logging_steps: 5
  save_steps: 50
  save_total_limit: 2
  fp16: false
  bf16: true
  optim: "adamw_8bit"
  seed: 42
  report_to: "none"

schema:
  path: "sample_schemas/ecommerce.sql"
  # 자연어-SQL 쌍을 자동 생성할 때의 설정
  num_synthetic_pairs: 200
  languages: ["en", "ko"]     # 영어 + 한국어 질문
```

**Step 2: 스키마 부분학습 스크립트 작성**

핵심 로직:
1. 샘플 스키마 로드
2. 스키마 기반 자연어-SQL 학습 데이터 생성 (사전 정의 템플릿)
3. QLoRA 부분학습 실행
4. 학습된 어댑터 저장

```python
"""
스키마 부분학습 (Schema Fine-tuning)
특정 MariaDB 스키마에 대한 QLoRA 추가 학습으로
해당 도메인의 text-to-SQL 정확도를 향상시킨다.
"""
import sys, yaml, torch, json
from pathlib import Path
from datasets import Dataset
from data_prep import PROMPT_TEMPLATE, load_config

# --- 스키마 기반 합성 학습 데이터 ---
SCHEMA_QA_PAIRS = [
    # English questions
    ("Show all customers", "SELECT * FROM customers;"),
    ("Count total orders", "SELECT COUNT(*) FROM orders;"),
    ("Find customers who placed orders in the last 30 days",
     "SELECT DISTINCT c.* FROM customers c JOIN orders o ON c.id = o.customer_id WHERE o.order_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY);"),
    ("Show top 10 products by revenue",
     "SELECT p.name, SUM(oi.quantity * oi.unit_price) AS revenue FROM products p JOIN order_items oi ON p.id = oi.product_id GROUP BY p.id, p.name ORDER BY revenue DESC LIMIT 10;"),
    ("Average order amount per customer",
     "SELECT c.name, AVG(o.total_amount) AS avg_amount FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name;"),
    ("Products that have never been ordered",
     "SELECT p.* FROM products p LEFT JOIN order_items oi ON p.id = oi.product_id WHERE oi.id IS NULL;"),
    ("Monthly revenue for this year",
     "SELECT DATE_FORMAT(o.order_date, '%Y-%m') AS month, SUM(o.total_amount) AS revenue FROM orders o WHERE YEAR(o.order_date) = YEAR(CURDATE()) GROUP BY month ORDER BY month;"),
    ("Cancelled orders with customer info",
     "SELECT o.id, c.name, c.email, o.order_date, o.total_amount FROM orders o JOIN customers c ON o.customer_id = c.id WHERE o.status = 'cancelled';"),
    ("Product categories with stock below 10",
     "SELECT category, COUNT(*) AS low_stock_count FROM products WHERE stock < 10 AND is_active = 1 GROUP BY category;"),
    ("Order details with item breakdown",
     "SELECT o.id AS order_id, c.name AS customer, p.name AS product, oi.quantity, oi.unit_price, (oi.quantity * oi.unit_price) AS subtotal FROM orders o JOIN customers c ON o.customer_id = c.id JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id;"),
    # Korean questions
    ("모든 고객 목록을 보여줘", "SELECT * FROM customers;"),
    ("전체 주문 수를 알려줘", "SELECT COUNT(*) FROM orders;"),
    ("최근 30일간 주문한 고객 목록",
     "SELECT DISTINCT c.* FROM customers c JOIN orders o ON c.id = o.customer_id WHERE o.order_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY);"),
    ("매출 상위 10개 상품",
     "SELECT p.name, SUM(oi.quantity * oi.unit_price) AS revenue FROM products p JOIN order_items oi ON p.id = oi.product_id GROUP BY p.id, p.name ORDER BY revenue DESC LIMIT 10;"),
    ("고객별 평균 주문 금액",
     "SELECT c.name, AVG(o.total_amount) AS avg_amount FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name;"),
    ("한 번도 주문되지 않은 상품",
     "SELECT p.* FROM products p LEFT JOIN order_items oi ON p.id = oi.product_id WHERE oi.id IS NULL;"),
    ("올해 월별 매출",
     "SELECT DATE_FORMAT(o.order_date, '%Y-%m') AS month, SUM(o.total_amount) AS revenue FROM orders o WHERE YEAR(o.order_date) = YEAR(CURDATE()) GROUP BY month ORDER BY month;"),
    ("취소된 주문과 고객 정보",
     "SELECT o.id, c.name, c.email, o.order_date, o.total_amount FROM orders o JOIN customers c ON o.customer_id = c.id WHERE o.status = 'cancelled';"),
    ("재고 10개 미만인 카테고리별 상품 수",
     "SELECT category, COUNT(*) AS low_stock_count FROM products WHERE stock < 10 AND is_active = 1 GROUP BY category;"),
    ("주문 상세 내역 (상품별 분류)",
     "SELECT o.id AS order_id, c.name AS customer, p.name AS product, oi.quantity, oi.unit_price, (oi.quantity * oi.unit_price) AS subtotal FROM orders o JOIN customers c ON o.customer_id = c.id JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id;"),
]

def load_schema(schema_path):
    with open(schema_path, "r") as f:
        return f.read()

def build_training_dataset(schema, qa_pairs):
    texts = []
    for question, sql in qa_pairs:
        text = PROMPT_TEMPLATE.format(
            schema=schema.strip(), question=question.strip(), sql=sql.strip()
        )
        texts.append({"text": text})
    return Dataset.from_list(texts)

def schema_finetune(config_path="configs/schema_finetune_config.yaml"):
    # ... QLoRA 학습 로직 (train.py와 동일 패턴) ...
    # load model → apply lora → build dataset → SFTTrainer → train → save
    pass

if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/schema_finetune_config.yaml"
    schema_finetune(config_path)
```

(실제 학습 로직은 `train.py`의 패턴을 재사용하되, 데이터셋만 스키마 QA 쌍으로 교체)

**Step 3: Commit**

```bash
git add configs/schema_finetune_config.yaml src/schema_finetune.py
git commit -m "feat: add schema-specific QLoRA fine-tuning script"
```

### Task 11: 스키마 부분학습 실행

**Step 1: 학습 실행 (Windows native, Qwen3.5-4B)**

```bash
cd src && python schema_finetune.py
```

Expected:
- `models/qwen35-ecommerce/` 에 LoRA 어댑터 저장
- Peak VRAM ~8-9GB
- 20개 QA 쌍 × 5 epoch → ~1-2분

**Step 2: 학습 로그 확인**

Training loss가 수렴하는지 확인 (0.5 이하 기대).

---

## Phase 4: 학습 후 재평가

### Task 12: Fine-tuned 모델 vLLM 서빙 및 재평가

**Step 1: LoRA 어댑터를 vLLM에 로드**

vLLM은 `--lora-modules` 옵션으로 LoRA 어댑터를 동적으로 로드할 수 있다:

```bash
docker run --gpus all -p 8003:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v $(pwd)/models/qwen35-ecommerce:/adapters/ecommerce \
  vllm/vllm-openai:latest \
  --model Qwen/Qwen3.5-4B \
  --enable-lora \
  --lora-modules ecommerce=/adapters/ecommerce \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85
```

**Step 2: 스키마 특화 평가 데이터 준비**

ecommerce 스키마에 대한 테스트 질문 세트 (학습에 사용하지 않은 질문):

```json
[
  {"question": "Show the 5 most recent orders", "expected_sql": "SELECT * FROM orders ORDER BY order_date DESC LIMIT 5;"},
  {"question": "Which customer spent the most?", "expected_sql": "SELECT c.name, SUM(o.total_amount) AS total_spent FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name ORDER BY total_spent DESC LIMIT 1;"},
  {"question": "가장 많이 팔린 상품 3개", "expected_sql": "SELECT p.name, SUM(oi.quantity) AS total_sold FROM products p JOIN order_items oi ON p.id = oi.product_id GROUP BY p.id, p.name ORDER BY total_sold DESC LIMIT 3;"}
]
```

**Step 3: base model vs fine-tuned model 비교 평가**

```bash
# Base model 평가 (ecommerce schema questions)
python eval_vllm.py --model qwen35 --output results/eval_qwen35_ecommerce_base.json

# Fine-tuned model 평가 (LoRA adapter loaded)
python eval_vllm.py --model qwen35 --output results/eval_qwen35_ecommerce_finetuned.json
```

**Step 4: Commit**

```bash
git add results/
git commit -m "feat: add base vs fine-tuned evaluation results"
```

### Task 13: 벤치마크 리포트 생성 스크립트

**Files:**
- Create: `src/benchmark_report.py`

**Step 1: 리포트 생성 스크립트 작성**

모든 평가 결과 JSON을 읽어 비교 리포트(Markdown) 생성:

```python
"""
PoC 벤치마크 리포트 생성
모든 평가 결과를 종합하여 비교 리포트를 Markdown으로 출력
"""
import json, glob
from pathlib import Path

def generate_report(results_dir="results", output="results/poc_report.md"):
    files = sorted(glob.glob(f"{results_dir}/eval_*.json"))
    
    rows = []
    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        r = data["report"]
        rows.append(r)
    
    md = "# Text-to-SQL PoC Benchmark Report\n\n"
    md += "| Model | Dataset | Accuracy | tok/s | Time |\n"
    md += "|-------|---------|----------|-------|------|\n"
    for r in rows:
        md += f"| {r['model']} | {r['total']} samples | {r['accuracy']:.2%} | {r['avg_tokens_per_sec']} | {r['total_time_sec']}s |\n"
    
    md += "\n## Conclusions\n\n"
    md += "- (자동 생성된 결과를 바탕으로 수동 분석 추가)\n"
    
    Path(output).write_text(md, encoding="utf-8")
    print(f"Report saved: {output}")
    print(md)

if __name__ == "__main__":
    generate_report()
```

**Step 2: 리포트 생성 실행**

```bash
python benchmark_report.py
```

**Step 3: Commit**

```bash
git add src/benchmark_report.py results/poc_report.md
git commit -m "feat: add benchmark report generator and PoC results"
```

---

## Phase 5: K8s 배포 설계 정리

### Task 14: K8s 배포 설계서 작성

**Files:**
- Create: `docs/plans/2026-04-08-k8s-deployment-design.md`

**Step 1: PoC 결과 기반 K8s 배포 설계서 작성**

아래 항목을 포함:

1. **모델 선정 결과** — PoC 비교 결과 기반 최종 모델 결정
2. **컨테이너 아키텍처** — vLLM 서빙 이미지 구성
3. **K8s 리소스 설계**
   - GPU node pool (L4 24GB)
   - vLLM Deployment + Service
   - HPA (Horizontal Pod Autoscaler) 설정
   - Model storage (PVC or S3/GCS)
4. **LoRA 어댑터 관리** — 스키마별 어댑터 동적 로드 전략
5. **스키마 부분학습 파이프라인** — 새 스키마 등록 시 자동 학습 플로우
6. **모니터링** — 추론 지연, 토큰 처리량, GPU 사용률
7. **CI/CD** — 모델 업데이트 배포 파이프라인

**Step 2: Commit**

```bash
git add docs/plans/2026-04-08-k8s-deployment-design.md
git commit -m "docs: add K8s deployment design based on PoC results"
```

### Task 15: 최종 커밋 및 Push

**Step 1: 전체 상태 확인**

```bash
git status
git log --oneline -10
```

**Step 2: Push**

```bash
git push origin main
```

---

## Summary: PoC 실행 순서

```
Phase 0: 디렉토리 구조 확장
  └─ Task 1: 파일/폴더 생성

Phase 1: vLLM 컨테이너
  ├─ Task 2: Gemma4 Dockerfile
  ├─ Task 3: Qwen3.5 Dockerfile
  ├─ Task 4: docker-compose.yml
  └─ Task 5: 빌드 및 실행 테스트

Phase 2: Base Model 평가
  ├─ Task 6: 평가 설정
  ├─ Task 7: eval_vllm.py 작성
  └─ Task 8: 평가 실행 (Qwen3.5 → Gemma4)

Phase 3: 스키마 부분학습
  ├─ Task 9: ecommerce 샘플 스키마
  ├─ Task 10: schema_finetune.py 작성
  └─ Task 11: 학습 실행

Phase 4: 재평가
  ├─ Task 12: fine-tuned 모델 평가
  └─ Task 13: 벤치마크 리포트

Phase 5: 배포 설계
  ├─ Task 14: K8s 설계서
  └─ Task 15: 최종 push
```
