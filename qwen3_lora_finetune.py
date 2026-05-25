#!/usr/bin/env python3
"""
Script for fine-tuning Qwen3-8B model using LoRA.
The dataset is defined as an array directly in the script.
"""

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)


# =============================================================================
# DATASET DEFINITION
# Define your training data here as a list of dictionaries.
# Each entry should have 'text' containing the full training example.
# =============================================================================
DATASET = [
    {
        "text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is Python?<|im_end|>\n<|im_start|>assistant\nPython is a high-level programming language known for its simplicity and readability.<|im_end|>"
    },
    {
        "text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nExplain machine learning.<|im_end|>\n<|im_start|>assistant\nMachine learning is a subset of AI that enables systems to learn from data and improve over time.<|im_end|>"
    },
    {
        "text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is LoRA?<|im_end|>\n<|im_start|>assistant\nLoRA (Low-Rank Adaptation) is a technique for efficient fine-tuning of large language models by updating only a small number of parameters.<|im_end|>"
    },
    {
        "text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHow do I install PyTorch?<|im_end|>\n<|im_start|>assistant\nYou can install PyTorch using pip: pip install torch. Visit pytorch.org for detailed instructions.<|im_end|>"
    },
    {
        "text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\nThe capital of France is Paris.<|im_end|>"
    },
]


def main():
    # Configuration
    MODEL_NAME = "Qwen/Qwen3-8B"
    OUTPUT_DIR = "./qwen3-lora-finetuned"
    
    # LoRA Configuration
    LORA_R = 16  # Rank
    LORA_ALPHA = 32  # Alpha scaling
    LORA_DROPOUT = 0.05
    TARGET_MODULES = [
        "q_proj",
        "k_proj", 
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    
    # Training Configuration
    BATCH_SIZE = 1
    GRADIENT_ACCUMULATION_STEPS = 4
    MAX_SEQ_LENGTH = 2048
    NUM_EPOCHS = 3
    LEARNING_RATE = 2e-4
    WARMUP_RATIO = 0.03
    LOGGING_STEPS = 10
    SAVE_STEPS = 100
    
    print("=" * 60)
    print("Qwen3-8B LoRA Fine-tuning Script")
    print("=" * 60)
    
    # Check CUDA availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    
    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available. Training will be very slow on CPU.")
        print("Consider using a GPU-enabled environment for fine-tuning.")
    
    # Load tokenizer
    print(f"\nLoading tokenizer from {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        padding_side="right",
    )
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"Set pad token to: {tokenizer.pad_token}")
    
    # Load model
    print(f"Loading model from {MODEL_NAME}...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        use_cache=False,  # Disable cache for training
    )
    
    # Configure LoRA
    print("\nConfiguring LoRA...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
    )
    
    # Apply LoRA to model
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Prepare dataset
    print("\nPreparing dataset...")
    dataset = Dataset.from_list(DATASET)
    
    # Tokenization function
    def tokenize_function(examples):
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding="max_length",
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized
    
    # Tokenize dataset
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )
    
    print(f"Dataset size: {len(tokenized_dataset)} samples")
    print(f"Max sequence length: {MAX_SEQ_LENGTH}")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Not using masked language modeling
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),  # Use mixed precision if CUDA available
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        report_to="none",  # Disable wandb/tensorboard reporting
        remove_unused_columns=False,
    )
    
    # Initialize trainer
    print("\nInitializing trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )
    
    # Start training
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    trainer.train()
    
    # Save the LoRA adapter
    print(f"\nSaving LoRA adapter to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print(f"Model saved to: {OUTPUT_DIR}")
    print("=" * 60)
    
    # Print usage instructions
    print("\nTo load and use the fine-tuned model:")
    print("""
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-8B"
adapter_path = "./qwen3-lora-finetuned"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()
    """)


if __name__ == "__main__":
    main()
