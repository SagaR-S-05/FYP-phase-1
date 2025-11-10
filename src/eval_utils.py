import csv
from pathlib import Path
from tqdm import tqdm
import evaluate
from src.model_utils import generate_code, load_tokenizer_and_model

bleu = evaluate.load("bleu")
rouge = evaluate.load("rouge")

def exact_match(ref, hyp):
    return 1.0 if ref.strip() == hyp.strip() else 0.0

def safe_tokenize_for_bleu(text):
    return text.split()

def score_pairings(pairs):
    results = []
    refs = []
    hyps = []
    for ref, hyp in pairs:
        refs.append([safe_tokenize_for_bleu(ref)])
        hyps.append(safe_tokenize_for_bleu(hyp))
    try:
        bleu_res = bleu.compute(predictions=hyps, references=refs)
        bleu_score = bleu_res.get("bleu", 0.0)
    except Exception:
        bleu_score = 0.0
    rouge_scores = []
    for ref, hyp in pairs:
        try:
            rouge_res = rouge.compute(predictions=[hyp], references=[ref])
            rouge_scores.append(rouge_res.get("rougeL", 0.0))
        except Exception:
            rouge_scores.append(0.0)
    for (ref, hyp), rscore in zip(pairs, rouge_scores):
        em = exact_match(ref, hyp)
        results.append({"exact_match": em, "bleu": bleu_score, "rouge_l": rscore})
    return results

def batch_generate_and_score(test_items, model_name_or_path=None, output_csv_path="outputs/eval_results.csv", prompt_key="prompt", code_key="code", max_items=None):
    tokenizer, model = load_tokenizer_and_model(model_name_or_path) if model_name_or_path else load_tokenizer_and_model()
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pairs = []
    it = test_items if max_items is None else test_items[:max_items]
    for item in tqdm(it, desc="Generating"):
        prompt = item.get(prompt_key, "")
        reference = item.get(code_key, "")
        generated = generate_code(tokenizer, model, prompt)
        pairs.append((reference, generated))
    scores = score_pairings(pairs)
    with output_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "exact_match", "bleu", "rouge_l", "reference", "generated"])
        writer.writeheader()
        for i, ((ref, gen), sc) in enumerate(zip(pairs, scores), start=1):
            row = {"id": i, "exact_match": sc["exact_match"], "bleu": sc["bleu"], "rouge_l": sc["rouge_l"], "reference": ref, "generated": gen}
            writer.writerow(row)
    return output_csv_path

