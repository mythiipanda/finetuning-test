import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import sys

MAX_SEQ_LENGTH = 4096
MODEL_NAME = "unsloth/Qwen3-4B"
OUTPUT_DIR = "qwen3-4b-diplomacy-lora"

def load_and_configure_model():
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=MODEL_NAME,
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=None,
            load_in_4bit=True,
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )
    return model, tokenizer

def load_and_format_datasets(tokenizer):
    train_dataset = load_dataset("json", data_files="data/train.json", split="train")
    val_dataset = load_dataset("json", data_files="data/validation.json", split="train")
    
    def formatting_func(examples):
        texts = []
        for messages in examples["messages"]:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(text)
        return {"text": texts}

    train_dataset = train_dataset.map(
        formatting_func,
        batched=True,
        remove_columns=train_dataset.column_names
    )
    val_dataset = val_dataset.map(
        formatting_func,
        batched=True,
        remove_columns=val_dataset.column_names
    )
    return train_dataset, val_dataset

def main():
    model, tokenizer = load_and_configure_model()
    train_dataset, val_dataset = load_and_format_datasets(tokenizer)
    
    print(f"Train size: {len(train_dataset)}, Validation size: {len(val_dataset)}")

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=20,
        num_train_epochs=10,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        logging_dir=f"{OUTPUT_DIR}/logs",
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=3407,
        save_strategy="steps",
        save_steps=100,
        eval_strategy="steps",
        eval_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        args=training_args,
        packing=False,
    )

    print("Starting training...")
    trainer.train()
    print("Training complete.")

    # Save models
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    model.save_pretrained_merged(f"{OUTPUT_DIR}-merged", tokenizer, save_method="merged_16bit")
    
    print(f"Model saved to {OUTPUT_DIR} and merged model saved to {OUTPUT_DIR}-merged.")

if __name__ == "__main__":
    main()