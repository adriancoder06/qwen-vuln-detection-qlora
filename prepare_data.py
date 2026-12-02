"""
Build a balanced 5,000-sample training set (plus a small validation set) from PrimeVul.

Usage:
  python prepare_data.py --data ~/data/primevul/PrimeVul_Data --out ~/data/primevul/train_data

Writes to --out:
  train.jsonl / val.jsonl          prompt-completion chat format for TRL (loss only on the answer)
  train_raw.jsonl                  raw rows used for training (pass to eval_primevul.py --train)

Check field names in your PrimeVul files first and edit FIELD_* if they differ.
"""
import argparse, hashlib, json, os, random, re

from transformers import AutoTokenizer

BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
FIELD_CODE, FIELD_LABEL, FIELD_CWE = "func", "target", "cwe"
# Keep identical to SYS / question wording in eval_primevul.py.
SYS = "You are a security code reviewer. Answer YES or NO, then name the CWE if YES."
MAX_CODE_TOKENS = 900  # leaves room for the prompt within max_length=1024 on an 8 GB GPU


def norm_hash(code):
    return hashlib.sha256(re.sub(r"\s+", "", code).encode()).hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def answer(row):
    if int(row[FIELD_LABEL]) != 1:
        return "NO"
    cwe = row.get(FIELD_CWE)
    if isinstance(cwe, list):
        cwe = cwe[0] if cwe else None
    return f"YES — {cwe}" if cwe else "YES"


def to_example(row):
    return {
        "prompt": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": f"Is this function vulnerable?\n```c\n{row[FIELD_CODE]}\n```"},
        ],
        "completion": [{"role": "assistant", "content": answer(row)}],
    }


def balanced_sample(rows, n, tok, exclude, rng):
    seen, vul, safe = set(exclude), [], []
    rng.shuffle(rows)
    for r in rows:
        h = norm_hash(r[FIELD_CODE])
        if h in seen:
            continue
        if len(tok(r[FIELD_CODE]).input_ids) > MAX_CODE_TOKENS:
            continue
        seen.add(h)
        (vul if int(r[FIELD_LABEL]) == 1 else safe).append(r)
        if len(vul) >= n // 2 and len(safe) >= n // 2:
            break
    k = min(n // 2, len(vul), len(safe))
    out = vul[:k] + safe[:k]
    rng.shuffle(out)
    return out, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with primevul_train/valid/test(.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, default=5000)
    ap.add_argument("--n_val", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    d = os.path.expanduser(args.data)
    os.makedirs(os.path.expanduser(args.out), exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)

    # Never train on anything in the test sets.
    test_hashes = set()
    for name in ["primevul_test.jsonl", "primevul_test_paired.jsonl"]:
        p = os.path.join(d, name)
        if os.path.exists(p):
            test_hashes |= {norm_hash(r[FIELD_CODE]) for r in load_jsonl(p)}
    print(f"Excluding {len(test_hashes)} test-set functions")

    train_rows, used = balanced_sample(load_jsonl(os.path.join(d, "primevul_train.jsonl")),
                                       args.n_train, tok, test_hashes, rng)
    val_rows, _ = balanced_sample(load_jsonl(os.path.join(d, "primevul_valid.jsonl")),
                                  args.n_val, tok, used, rng)

    out = os.path.expanduser(args.out)
    for name, rows in [("train", train_rows), ("val", val_rows)]:
        with open(os.path.join(out, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(to_example(r)) + "\n")
    with open(os.path.join(out, "train_raw.jsonl"), "w") as f:
        for r in train_rows:
            f.write(json.dumps({FIELD_CODE: r[FIELD_CODE], FIELD_LABEL: r[FIELD_LABEL]}) + "\n")

    nv = sum(int(r[FIELD_LABEL]) == 1 for r in train_rows)
    print(f"train: {len(train_rows)} ({nv} vulnerable / {len(train_rows) - nv} safe) | val: {len(val_rows)}")
    print(f"Wrote {out}/train.jsonl, val.jsonl, train_raw.jsonl")


if __name__ == "__main__":
    main()
