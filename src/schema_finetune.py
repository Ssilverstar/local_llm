"""
Schema-specific QLoRA fine-tuning script
특정 MariaDB 스키마에 대한 하드코딩된 QA 쌍으로 모델을 fine-tuning

Usage:
    python src/schema_finetune.py configs/schema_finetune_config.yaml
"""

import sys
import yaml
import torch
from pathlib import Path
from datasets import Dataset

from data_prep import PROMPT_TEMPLATE


USE_UNSLOTH = False

# ---------------------------------------------------------------------------
# Hardcoded QA pairs for ecommerce schema (English + Korean)
# ---------------------------------------------------------------------------

ECOMMERCE_QA_PAIRS = [
    # --- English (10 pairs) ---
    {
        "question": "Show all customers",
        "sql": "SELECT * FROM customers;",
    },
    {
        "question": "Count the total number of orders",
        "sql": "SELECT COUNT(*) AS total_orders FROM orders;",
    },
    {
        "question": "List the top 10 products by revenue",
        "sql": (
            "SELECT p.id, p.name, SUM(oi.quantity * oi.unit_price) AS revenue "
            "FROM products p "
            "JOIN order_items oi ON p.id = oi.product_id "
            "GROUP BY p.id, p.name "
            "ORDER BY revenue DESC "
            "LIMIT 10;"
        ),
    },
    {
        "question": "Show monthly revenue for this year",
        "sql": (
            "SELECT DATE_FORMAT(o.order_date, '%Y-%m') AS month, "
            "SUM(o.total_amount) AS revenue "
            "FROM orders o "
            "WHERE YEAR(o.order_date) = YEAR(CURDATE()) "
            "GROUP BY month "
            "ORDER BY month;"
        ),
    },
    {
        "question": "Find customers who have never placed an order",
        "sql": (
            "SELECT c.id, c.name, c.email "
            "FROM customers c "
            "LEFT JOIN orders o ON c.id = o.customer_id "
            "WHERE o.id IS NULL;"
        ),
    },
    {
        "question": "What is the average order amount?",
        "sql": "SELECT AVG(total_amount) AS avg_order_amount FROM orders;",
    },
    {
        "question": "Show all products that are out of stock",
        "sql": "SELECT * FROM products WHERE stock = 0 AND is_active = 1;",
    },
    {
        "question": "List the top 5 customers by total spending",
        "sql": (
            "SELECT c.id, c.name, SUM(o.total_amount) AS total_spent "
            "FROM customers c "
            "JOIN orders o ON c.id = o.customer_id "
            "GROUP BY c.id, c.name "
            "ORDER BY total_spent DESC "
            "LIMIT 5;"
        ),
    },
    {
        "question": "Count orders by status",
        "sql": (
            "SELECT status, COUNT(*) AS cnt "
            "FROM orders "
            "GROUP BY status "
            "ORDER BY cnt DESC;"
        ),
    },
    {
        "question": "Show the most recent 10 orders with customer names",
        "sql": (
            "SELECT o.id, c.name AS customer_name, o.order_date, o.status, o.total_amount "
            "FROM orders o "
            "JOIN customers c ON o.customer_id = c.id "
            "ORDER BY o.order_date DESC "
            "LIMIT 10;"
        ),
    },
    # --- Korean (10 pairs) ---
    {
        "question": "모든 고객 목록을 보여줘",
        "sql": "SELECT * FROM customers;",
    },
    {
        "question": "전체 주문 건수를 알려줘",
        "sql": "SELECT COUNT(*) AS total_orders FROM orders;",
    },
    {
        "question": "매출 상위 10개 상품을 조회해줘",
        "sql": (
            "SELECT p.id, p.name, SUM(oi.quantity * oi.unit_price) AS revenue "
            "FROM products p "
            "JOIN order_items oi ON p.id = oi.product_id "
            "GROUP BY p.id, p.name "
            "ORDER BY revenue DESC "
            "LIMIT 10;"
        ),
    },
    {
        "question": "올해 월별 매출을 보여줘",
        "sql": (
            "SELECT DATE_FORMAT(o.order_date, '%Y-%m') AS month, "
            "SUM(o.total_amount) AS revenue "
            "FROM orders o "
            "WHERE YEAR(o.order_date) = YEAR(CURDATE()) "
            "GROUP BY month "
            "ORDER BY month;"
        ),
    },
    {
        "question": "주문을 한 번도 하지 않은 고객을 찾아줘",
        "sql": (
            "SELECT c.id, c.name, c.email "
            "FROM customers c "
            "LEFT JOIN orders o ON c.id = o.customer_id "
            "WHERE o.id IS NULL;"
        ),
    },
    {
        "question": "평균 주문 금액은 얼마야?",
        "sql": "SELECT AVG(total_amount) AS avg_order_amount FROM orders;",
    },
    {
        "question": "재고가 없는 상품을 보여줘",
        "sql": "SELECT * FROM products WHERE stock = 0 AND is_active = 1;",
    },
    {
        "question": "총 구매액 상위 5명의 고객을 보여줘",
        "sql": (
            "SELECT c.id, c.name, SUM(o.total_amount) AS total_spent "
            "FROM customers c "
            "JOIN orders o ON c.id = o.customer_id "
            "GROUP BY c.id, c.name "
            "ORDER BY total_spent DESC "
            "LIMIT 5;"
        ),
    },
    {
        "question": "주문 상태별 건수를 알려줘",
        "sql": (
            "SELECT status, COUNT(*) AS cnt "
            "FROM orders "
            "GROUP BY status "
            "ORDER BY cnt DESC;"
        ),
    },
    {
        "question": "최근 주문 10건을 고객 이름과 함께 보여줘",
        "sql": (
            "SELECT o.id, c.name AS customer_name, o.order_date, o.status, o.total_amount "
            "FROM orders o "
            "JOIN customers c ON o.customer_id = c.id "
            "ORDER BY o.order_date DESC "
            "LIMIT 10;"
        ),
    },
]


def load_config(config_path: str) -> dict:
    """YAML 설정 파일 로드"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_schema(schema_path: str) -> str:
    """MariaDB 스키마 DDL 파일 로드"""
    path = Path(schema_path)
    if not path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")
    return path.read_text(encoding="utf-8").strip()


def build_dataset(schema: str) -> Dataset:
    """하드코딩된 QA 쌍으로 학습 데이터셋 생성"""
    records = []
    for qa in ECOMMERCE_QA_PAIRS:
        text = PROMPT_TEMPLATE.format(
            schema=schema,
            question=qa["question"].strip(),
            sql=qa["sql"].strip(),
        )
        records.append({"text": text})

    dataset = Dataset.from_list(records)
    print(f"Built dataset with {len(dataset)} samples ({len(ECOMMERCE_QA_PAIRS)} QA pairs)")
    return dataset


def check_environment():
    """GPU 환경 확인 및 Unsloth 가용성 체크"""
    import platform

    print("=" * 50)
    print("Schema Fine-tuning Environment Check")
    print("=" * 50)
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Platform: {platform.system()} ({platform.release()})")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {gpu_name}")
        print(f"VRAM: {vram_gb:.1f} GB")
    else:
        print("WARNING: No GPU detected. Training will be extremely slow.")

    global USE_UNSLOTH
    try:
        from unsloth import FastLanguageModel  # noqa: F401
        USE_UNSLOTH = True
        print("Unsloth: available")
    except ImportError:
        USE_UNSLOTH = False
        print("Unsloth: not available (using transformers + PEFT fallback)")

    print("=" * 50)


def load_model_unsloth(model_name: str, max_seq_length: int,
                       load_in_4bit: bool, lora_config: dict, seed: int):
    """Unsloth로 모델 로드 (WSL2/Linux 권장)"""
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )

    print("Applying LoRA adapters via Unsloth...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_config["rank"],
        lora_alpha=lora_config["alpha"],
        lora_dropout=lora_config["dropout"],
        target_modules=lora_config["target_modules"],
        bias=lora_config["bias"],
        use_gradient_checkpointing=lora_config["use_gradient_checkpointing"],
        random_state=seed,
    )
    return model, tokenizer


def load_model_peft(model_name: str, lora_config: dict):
    """transformers + PEFT fallback (Windows native)"""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=lora_config["rank"],
        lora_alpha=lora_config["alpha"],
        lora_dropout=lora_config["dropout"],
        target_modules=lora_config["target_modules"],
        bias=lora_config["bias"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    return model, tokenizer


def create_trainer(model, tokenizer, dataset, train_config: dict):
    """TRL 0.24 호환 SFTTrainer 생성 (dataset_text_field는 SFTConfig에 지정)"""
    from trl import SFTTrainer

    try:
        from trl import SFTConfig
        sft_config = SFTConfig(
            output_dir=train_config["output_dir"],
            num_train_epochs=train_config["num_train_epochs"],
            per_device_train_batch_size=train_config["per_device_train_batch_size"],
            gradient_accumulation_steps=train_config["gradient_accumulation_steps"],
            learning_rate=train_config["learning_rate"],
            warmup_ratio=train_config["warmup_ratio"],
            lr_scheduler_type=train_config["lr_scheduler_type"],
            logging_steps=train_config["logging_steps"],
            save_steps=train_config["save_steps"],
            save_total_limit=train_config["save_total_limit"],
            fp16=train_config["fp16"],
            bf16=train_config["bf16"],
            optim=train_config["optim"],
            seed=train_config["seed"],
            report_to=train_config["report_to"],
            dataset_text_field="text",
            packing=False,
        )
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=dataset,
            args=sft_config,
        )
    except (TypeError, ImportError):
        # Older TRL fallback
        from transformers import TrainingArguments
        training_args = TrainingArguments(
            output_dir=train_config["output_dir"],
            num_train_epochs=train_config["num_train_epochs"],
            per_device_train_batch_size=train_config["per_device_train_batch_size"],
            gradient_accumulation_steps=train_config["gradient_accumulation_steps"],
            learning_rate=train_config["learning_rate"],
            warmup_ratio=train_config["warmup_ratio"],
            lr_scheduler_type=train_config["lr_scheduler_type"],
            logging_steps=train_config["logging_steps"],
            save_steps=train_config["save_steps"],
            save_total_limit=train_config["save_total_limit"],
            fp16=train_config["fp16"],
            bf16=train_config["bf16"],
            optim=train_config["optim"],
            seed=train_config["seed"],
            report_to=train_config["report_to"],
        )
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            args=training_args,
            dataset_text_field="text",
            packing=False,
        )

    return trainer


def train(config_path: str):
    """메인 학습 함수"""
    check_environment()

    config = load_config(config_path)
    model_name = config["model"]["name"]
    max_seq_length = config["model"]["max_seq_length"]
    lora_config = config["lora"]
    train_config = config["training"]
    schema_path = config["schema"]["path"]

    # 1. Load schema DDL
    print(f"\nLoading schema: {schema_path}")
    schema = load_schema(schema_path)
    print(f"Schema loaded ({len(schema)} chars)")

    # 2. Build dataset from hardcoded QA pairs
    print("\nBuilding training dataset...")
    dataset = build_dataset(schema)

    # Print a sample for verification
    print("\n--- Sample training example ---")
    print(dataset[0]["text"][:500])
    print("...\n")

    # 3. Load model
    print(f"Loading model: {model_name}")

    if USE_UNSLOTH:
        model, tokenizer = load_model_unsloth(
            model_name, max_seq_length,
            config["model"]["load_in_4bit"], lora_config, train_config["seed"],
        )
    else:
        if "gemma" in model_name.lower():
            print("WARNING: Gemma4 requires Unsloth (not available).")
            print("  Use WSL2/Linux for Gemma4, or switch to Qwen3.5 for Windows native.")
        model, tokenizer = load_model_peft(model_name, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    # 4. Train
    print("\nStarting training...")
    trainer = create_trainer(model, tokenizer, dataset, train_config)
    trainer_stats = trainer.train()

    # 5. Save LoRA adapter
    output_dir = train_config["output_dir"]
    print(f"\nSaving LoRA adapter to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\nTraining complete!")
    print(f"  Total steps: {trainer_stats.global_step}")
    print(f"  Training loss: {trainer_stats.training_loss:.4f}")

    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"  Peak GPU memory: {peak_mem:.2f} GB")

    return model, tokenizer


if __name__ == "__main__":
    if len(sys.argv) < 2:
        config_path = "configs/schema_finetune_config.yaml"
        print(f"No config path provided, using default: {config_path}")
    else:
        config_path = sys.argv[1]

    train(config_path)
