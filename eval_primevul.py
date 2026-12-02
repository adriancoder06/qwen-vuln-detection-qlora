"""
Evaluate base vs. fine-tuned Qwen2.5-Coder-7B-Instruct on PrimeVul vulnerability detection.

Usage:
  python eval_primevul.py --test primevul_test.jsonl --paired primevul_test_paired.jsonl \
      --train train.jsonl --adapter out/adapter --n 500

Check the field names in your PrimeVul download (expected: func, target, project, cwe, commit_id)
and adjust FIELD_* below if they differ.
"""
import argparse, hashlib, json, random, re
from collections import defaultdict

import torch
from peft import PeftModel
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
FIELD_CODE, FIELD_LABEL, FIELD_COMMIT = "func", "target", "commit_id"
# Must match the system prompt / question wording used in training.
SYS = "You are a security code reviewer. Answer YES or NO, then name the CWE if YES."
MAX_CODE_TOKENS = 1800


def norm_hash(code: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", code).encode()).hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def training_hashes(paths):
    """Hash every function in the training data so test samples seen in training can be dropped.
    Accepts chat-format JSONL ({"messages": [...]}) or raw dataset JSONL with a code field."""
    hashes = set()
    for path in paths or []:
        for row in load_jsonl(path):
            if "messages" in row:
                for m in row["messages"]:
                    for block in re.findall(r"```[a-zA-Z]*\n(.*?)```", m["content"], re.S):
                        hashes.add(norm_hash(block))
            elif FIELD_CODE in row:
                hashes.add(norm_hash(row[FIELD_CODE]))
            else:
                raise KeyError(f"{path}: rows have neither 'messages' nor '{FIELD_CODE}'. "
                               f"Keys found: {list(row.keys())}")
    print(f"Loaded {len(hashes)} training-function hashes for overlap removal")
    return hashes


def build_prompt(tok, code):
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": f"Is this function vulnerable?\n```c\n{code}\n```"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def predict(model, tok, codes, batch_size=1):
    """Returns (hard YES/NO predictions, P(YES) scores for AUROC, unparseable count)."""
    tok.padding_side = "left"
    yes_id = tok("YES", add_special_tokens=False).input_ids[0]
    no_id = tok("NO", add_special_tokens=False).input_ids[0]
    preds, scores, unparsed = [], [], 0
    for i in range(0, len(codes), batch_size):
        prompts = [build_prompt(tok, c) for c in codes[i:i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id,
                             output_scores=True, return_dict_in_generate=True)
        first = out.scores[0].float()                       # logits for the first answer token
        two = torch.stack([first[:, yes_id], first[:, no_id]], dim=1).softmax(dim=1)
        scores.extend(two[:, 0].tolist())                   # P(YES | YES or NO)
        for seq in out.sequences:
            text = tok.decode(seq[enc.input_ids.shape[1]:], skip_special_tokens=True).strip().upper()
            if text.startswith("YES"):
                preds.append(1)
            elif text.startswith("NO"):
                preds.append(0)
            else:
                preds.append(0)
                unparsed += 1
    return preds, scores, unparsed


def report(name, ys, ps, scores, unparsed, out_dir="."):
    print(f"\n=== {name} ===")
    print(f"accuracy={accuracy_score(ys, ps):.3f}  F1={f1_score(ys, ps, zero_division=0):.3f}  "
          f"precision={precision_score(ys, ps, zero_division=0):.3f}  recall={recall_score(ys, ps, zero_division=0):.3f}")
    try:
        auroc = roc_auc_score(ys, scores)
        print(f"AUROC={auroc:.3f}  (0.5 = random, 1.0 = perfect ranking of vulnerable above safe)")
    except ValueError:
        auroc = None
        print("AUROC=n/a (test set has only one class)")
    print("confusion [[TN, FP], [FN, TP]] =", confusion_matrix(ys, ps).tolist())
    print(f"unparseable outputs (counted as NO): {unparsed}")
    return auroc


def plot_roc(curves, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping ROC plot")
        return
    plt.figure(figsize=(5, 5))
    for name, ys, scores in curves:
        fpr, tpr, _ = roc_curve(ys, scores)
        plt.plot(fpr, tpr, label=f"{name} (AUROC={roc_auc_score(ys, scores):.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="random")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("PrimeVul test: ROC"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved ROC curve to {path}")


def paired_report(name, pairs, preds):
    """pairs: list of (vuln_code, patched_code); preds: flat list [v0, p0, v1, p1, ...]."""
    c = defaultdict(int)
    for k in range(len(pairs)):
        v, p = preds[2 * k], preds[2 * k + 1]
        if v == 1 and p == 0: c["P-C (correct)"] += 1
        elif v == 1 and p == 1: c["P-V (both vulnerable)"] += 1
        elif v == 0 and p == 0: c["P-B (both benign)"] += 1
        else: c["P-R (reversed)"] += 1
    n = len(pairs)
    print(f"\n=== {name} — paired ({n} pairs) ===")
    for key in ["P-C (correct)", "P-V (both vulnerable)", "P-B (both benign)", "P-R (reversed)"]:
        print(f"{key}: {c[key] / n:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--paired")
    ap.add_argument("--train", nargs="*", default=[],
                    help="your training file(s) — chat JSONL or raw JSONL; optional but recommended")
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder; omit to evaluate the base model only")
    ap.add_argument("--n", type=int, default=500, help="balanced sample size (half vulnerable)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--roc_out", default="roc_curve.png")
    args = ap.parse_args()
    random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(BASE)
    seen = training_hashes(args.train)

    def usable(r):
        return norm_hash(r[FIELD_CODE]) not in seen and len(tok(r[FIELD_CODE]).input_ids) <= MAX_CODE_TOKENS

    # Balanced sample from the standard test split, excluding anything seen in training.
    rows = [r for r in load_jsonl(args.test) if usable(r)]
    vul = [r for r in rows if r[FIELD_LABEL] == 1]
    safe = [r for r in rows if r[FIELD_LABEL] == 0]
    k = min(args.n // 2, len(vul), len(safe))
    sample = random.sample(vul, k) + random.sample(safe, k)
    random.shuffle(sample)
    print(f"Balanced test set: {k} vulnerable + {k} safe "
          f"(dropped {len(load_jsonl(args.test)) - len(rows)} overlapping/too-long samples)")
    codes, ys = [r[FIELD_CODE] for r in sample], [r[FIELD_LABEL] for r in sample]

    # Paired set: group by commit, keep pairs with exactly one vulnerable and one patched function.
    pairs = []
    if args.paired:
        by_commit = defaultdict(list)
        for r in load_jsonl(args.paired):
            by_commit[r[FIELD_COMMIT]].append(r)
        for group in by_commit.values():
            v = [r for r in group if r[FIELD_LABEL] == 1]
            p = [r for r in group if r[FIELD_LABEL] == 0]
            if len(v) == 1 and len(p) == 1 and usable(v[0]) and usable(p[0]):
                pairs.append((v[0][FIELD_CODE], p[0][FIELD_CODE]))
    pair_codes = [c for pair in pairs for c in pair]

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto")
    model.eval()

    runs = [("BASE", model)] + ([("FINE-TUNED", None)] if args.adapter else [])
    curves = []
    for name, m in runs:
        if m is None:
            m = PeftModel.from_pretrained(model, args.adapter)
            m.eval()
        ps, sc, bad = predict(m, tok, codes)
        if report(name, ys, ps, sc, bad) is not None:
            curves.append((name, ys, sc))
        if pairs:
            pps, _, _ = predict(m, tok, pair_codes)
            paired_report(name, pairs, pps)
    if curves:
        plot_roc(curves, args.roc_out)

if __name__ == "__main__":
    main()
