"""
Text-to-SQL QLoRA 학습 스크립트
Unsloth + PEFT를 사용하여 Gemma4/Qwen3.5 모델을 fine-tuning

실행 환경:
- WSL2/Linux: Unsloth (triton 네이티브) → Gemma4 + Qwen3.5 모두 지원
- Windows native: transformers + PEFT fallback → Qwen3.5만 지원 (Gemma4 커스텀 레이어 미지원)
"""

import sys
import torch
from pathlib import Path

from data_prep import prepare_dataset, load_config

USE_UNSLOTH = False


def check_environment():
    """GPU 환경 확인"""
    import platform

    print("=" * 50)
    print("Environment Check")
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

    # Check Unsloth availability
    global USE_UNSLOTH
    try:
        from unsloth import FastLanguageModel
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
    """transformers + PEFT fallback (Windows native)
    NOTE: Gemma4의 Gemma4ClippableLinear는 PEFT에서 미지원.
          Windows native에서는 Qwen3.5를 사용할 것.
    """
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


def create_trainer(model, tokenizer, train_ds, val_ds,
                   train_config: dict, max_seq_length: int):
    """TRL 버전 호환 SFTTrainer 생성"""
    from trl import SFTTrainer

    # SFTConfig vs TrainingArguments 호환성 처리
    try:
        from trl import SFTConfig
        sft_config = SFTConfig(
            output_dir=train_config["output_dir"],
            num_train_epochs=train_config["num_train_epochs"],
            per_device_train_batch_size=train_config["per_device_train_batch_size"],
            gradient_accumulation_steps=train_config["gradient_accumulation_steps"],
            learning_rate=train_config["learning_rate"],
            weight_decay=train_config["weight_decay"],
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
            eval_strategy="steps",
            eval_steps=train_config["save_steps"],
            dataset_text_field="text",
            packing=False,
        )
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            eval_dataset=val_ds,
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
            weight_decay=train_config["weight_decay"],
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
            eval_strategy="steps",
            eval_steps=train_config["save_steps"],
        )
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            args=training_args,
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            packing=False,
        )

    return trainer


def train(config_path: str = "configs/train_config.yaml"):
    check_environment()

    config = load_config(config_path)
    model_name = config["model"]["name"]
    max_seq_length = config["model"]["max_seq_length"]
    lora_config = config["lora"]
    train_config = config["training"]

    print(f"\nLoading model: {model_name}")

    if USE_UNSLOTH:
        model, tokenizer = load_model_unsloth(
            model_name, max_seq_length,
            config["model"]["load_in_4bit"], lora_config, train_config["seed"],
        )
    else:
        if "gemma" in model_name.lower():
            print("WARNING: Gemma4 requires Unsloth (not available).")
            print("  → Use WSL2/Linux for Gemma4, or switch to Qwen3.5 for Windows native.")
            print("  → Attempting anyway, but may fail on Gemma4ClippableLinear...")
        model, tokenizer = load_model_peft(model_name, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    print("\nPreparing dataset...")
    train_ds, val_ds = prepare_dataset(config)

    print("\nStarting training...")
    trainer = create_trainer(model, tokenizer, train_ds, val_ds,
                             train_config, max_seq_length)

    trainer_stats = trainer.train()

    output_dir = train_config["output_dir"]
    print(f"\nSaving LoRA adapter to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\nTraining complete!")
    print(f"  Total steps: {trainer_stats.global_step}")
    print(f"  Training loss: {trainer_stats.training_loss:.4f}")

    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"  Peak GPU memory: {peak_mem:.2f} GB")

    return model, tokenizer


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/train_config.yaml"
    train(config_path)
