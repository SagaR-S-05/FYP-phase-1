from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

DEFAULT_MODEL = "microsoft/phi-1_5"

def load_tokenizer_and_model(model_name_or_path=DEFAULT_MODEL, use_fast=True):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=use_fast)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, low_cpu_mem_usage=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model

def generate_code(tokenizer, model, prompt, max_new_tokens=256, temperature=0.2, top_p=0.95):
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id
        )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return decoded

