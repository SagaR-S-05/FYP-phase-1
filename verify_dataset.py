# verify_dataset.py
import json
import ast
import csv
import re
import io
import tokenize
from pathlib import Path

DATASET_PATH = Path("manim-dataset.jsonl")
REPORT_CSV = Path("validation_report.csv")
ERROR_LOG = Path("validation_errors.log")

REQUIRED_FIELDS = {"prompt", "code", "explanation", "topic", "difficulty"}

TOPIC_CLASSNAME_RE = re.compile(r"^Topic\d{1,3}$")

def get_base_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return "<unknown>"

def analyze_code_syntax(code_str):
    try:
        tree = ast.parse(code_str)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    except Exception as e:
        return False, f"ParseError: {e}"
    class_names = []
    bases = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            class_names.append(node.name)
            base_names = [get_base_name(b) for b in node.bases]
            bases.append((node.name, base_names))
    return True, {"class_names": class_names, "bases": bases}

def contains_manim_import(code_str):
    return bool(re.search(r"\bfrom\s+manim\s+import\b", code_str)) or bool(re.search(r"\bimport\s+manim\b", code_str))

def has_comments(code_str):
    try:
        tokens = tokenize.generate_tokens(io.StringIO(code_str).readline)
        for tok_type, tok_str, *_ in tokens:
            if tok_type == tokenize.COMMENT and tok_str.strip().startswith("#"):
                return True
    except Exception:
        # If tokenization fails, don't block on this rule; just return False
        return False
    return False

def has_scene_subclass(syntax_info):
    for cname, base_list in syntax_info.get("bases", []):
        for b in base_list:
            # Accept "Scene" or qualified "manim.Scene"
            if b.endswith("Scene"):
                return True
    return False

def main():
    if not DATASET_PATH.exists():
        print(f"Error: {DATASET_PATH} not found. Place manim-dataset.jsonl next to this script.")
        return

    lines = DATASET_PATH.read_text(encoding="utf-8").splitlines()
    results = []
    prompt_set = {}
    class_name_map = {}

    with ERROR_LOG.open("w", encoding="utf-8") as elog:
        for idx, raw in enumerate(lines, start=1):
            row = {
                "id": idx,
                "valid_json": False,
                "has_required_fields": False,
                "missing_fields": "",
                "difficulty_ok": False,
                "difficulty": None,
                "code_present": False,
                "code_syntax_ok": False,
                "code_syntax_info": "",
                "class_names": "",
                "class_name_conflicts": "",
                "class_name_style_ok": "",
                "has_scene_subclass": False,
                "manim_import": False,
                "has_comments": False,
                "prompt_duplicate": False,
                "prompt_text": "",
                "topic_present": False,
                "explanation_present": False,
                "code_len": 0
            }

            raw_strip = raw.strip()
            if raw_strip == "":
                elog.write(f"[Line {idx}] Empty line\n")
                results.append(row)
                continue

            try:
                obj = json.loads(raw_strip)
                row["valid_json"] = True
            except Exception as e:
                elog.write(f"[Line {idx}] JSON parse error: {e}\nRaw: {raw_strip[:200]}...\n\n")
                results.append(row)
                continue

            missing = REQUIRED_FIELDS - set(obj.keys())
            if not missing:
                row["has_required_fields"] = True
            else:
                row["missing_fields"] = ",".join(sorted(missing))

            prompt = obj.get("prompt")
            row["prompt_text"] = prompt if isinstance(prompt, str) else ""
            if isinstance(prompt, str) and prompt.strip():
                if prompt in prompt_set:
                    row["prompt_duplicate"] = True
                    prompt_set[prompt].append(idx)
                else:
                    prompt_set[prompt] = [idx]

            topic = obj.get("topic")
            row["topic_present"] = isinstance(topic, str) and bool(topic.strip())

            explanation = obj.get("explanation")
            row["explanation_present"] = isinstance(explanation, str) and bool(explanation.strip())

            diff = obj.get("difficulty")
            row["difficulty"] = diff
            if isinstance(diff, (int, float)) and 1 <= diff <= 5:
                row["difficulty_ok"] = True
            else:
                try:
                    difff = float(diff)
                    if 1 <= difff <= 5:
                        row["difficulty_ok"] = True
                        row["difficulty"] = difff
                except Exception:
                    pass

            code = obj.get("code")
            if isinstance(code, str) and code.strip():
                row["code_present"] = True
                row["code_len"] = len(code)
                row["manim_import"] = contains_manim_import(code)
                row["has_comments"] = has_comments(code)
                ok, info = analyze_code_syntax(code)
                row["code_syntax_ok"] = bool(ok)
                row["code_syntax_info"] = info if isinstance(info, str) else "OK"
                if ok and isinstance(info, dict):
                    class_list = info.get("class_names", []) or []
                    row["class_names"] = ",".join(class_list)
                    row["has_scene_subclass"] = has_scene_subclass(info)
                    # style check: flag TopicNN names
                    bad_style = [c for c in class_list if TOPIC_CLASSNAME_RE.match(c)]
                    row["class_name_style_ok"] = "no" if bad_style else "yes"
                    for cname in class_list:
                        class_name_map.setdefault(cname, []).append(idx)
                else:
                    elog.write(f"[Line {idx}] Code syntax failed: {info}\n")
            else:
                row["code_present"] = False

            results.append(row)

    # class name conflicts
    for r in results:
        cnames = r["class_names"].split(",") if r["class_names"] else []
        conflicts = [c for c in cnames if c and len(class_name_map.get(c, [])) > 1]
        r["class_name_conflicts"] = ",".join(conflicts)

    # mark prompt duplicates everywhere they occur
    for _, idxs in prompt_set.items():
        if len(idxs) > 1:
            for i in idxs:
                for r in results:
                    if r["id"] == i:
                        r["prompt_duplicate"] = True
                        break

    with REPORT_CSV.open("w", encoding="utf-8", newline="") as csvfile:
        fieldnames = [
            "id", "valid_json", "has_required_fields", "missing_fields",
            "prompt_text", "prompt_duplicate",
            "topic_present", "explanation_present",
            "difficulty", "difficulty_ok",
            "code_present", "code_len", "manim_import", "has_comments",
            "code_syntax_ok", "code_syntax_info",
            "has_scene_subclass",
            "class_names", "class_name_conflicts", "class_name_style_ok"
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    total = len(results)
    valid_json = sum(1 for r in results if r["valid_json"])
    required_ok = sum(1 for r in results if r["has_required_fields"])
    code_ok = sum(1 for r in results if r["code_present"] and r["code_syntax_ok"])
    manim_imports = sum(1 for r in results if r["manim_import"])
    prompt_dups = sum(1 for r in results if r["prompt_duplicate"])
    class_conflicts = sum(1 for r in results if r["class_name_conflicts"])
    scene_ok = sum(1 for r in results if r["has_scene_subclass"])
    comment_viol = sum(1 for r in results if r["has_comments"])
    topic_missing = sum(1 for r in results if not r["topic_present"])
    expl_missing = sum(1 for r in results if not r["explanation_present"])
    bad_class_style = sum(1 for r in results if r.get("class_name_style_ok") == "no")

    print("Validation summary")
    print("------------------")
    print(f"Total lines:                         {total}")
    print(f"Valid JSON lines:                    {valid_json}")
    print(f"Records with required fields:        {required_ok}")
    print(f"Records with syntactically valid code: {code_ok}")
    print(f"Records referencing manim import:    {manim_imports}")
    print(f"Records subclassing Scene:           {scene_ok}")
    print(f"Records with prompt duplicates:      {prompt_dups}")
    print(f"Records with class-name conflicts:   {class_conflicts}")
    print(f"Records with TopicNN class names:    {bad_class_style}")
    print(f"Records containing comments (#):     {comment_viol}")
    print(f"Records missing topic:               {topic_missing}")
    print(f"Records missing explanation:         {expl_missing}")
    print()
    print(f"Detailed report written to: {REPORT_CSV.resolve()}")
    print(f"Errors/log written to:      {ERROR_LOG.resolve()}")

if __name__ == "__main__":
    main()
