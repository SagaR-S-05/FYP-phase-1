import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def prepare_dataset_for_training(jsonl_path, tokenizer, prompt_key="prompt", code_key="code", max_length=1024):
    data = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            prompt = obj.get(prompt_key, "")
            code = obj.get(code_key, "")
            text = prompt + "\n\n" + code
            tokenized = tokenizer(text, truncation=True, max_length=max_length)
            data.append({
                "input_ids": tokenized["input_ids"],
                "attention_mask": tokenized.get("attention_mask", [1] * len(tokenized["input_ids"]))
            })
    return data

def train_lora(
    model_name="microsoft/phi-1_5",
    train_jsonl="data/train.jsonl",
    output_dir="outputs/fine_tuned_model",
    epochs=3,
    batch_size=1,
    learning_rate=1e-4,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05
):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, low_cpu_mem_usage=True)
    model = prepare_model_for_kbit_training(model)

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, config)
    train_data = prepare_dataset_for_training(train_jsonl, tokenizer)

    def collate_fn(batch):
        input_ids = [torch.tensor(x["input_ids"]) for x in batch]
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
        labels = input_ids.clone()
        attention_mask = (input_ids != tokenizer.pad_token_id).long()
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        logging_steps=10,
        save_total_limit=2
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        data_collator=collate_fn
    )

    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir

