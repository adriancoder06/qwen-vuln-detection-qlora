"""
QLoRA fine-tune of Qwen2.5-Coder-7B-Instruct for vulnerability detection, sized for an 8 GB GPU (bf16).

Usage:
  python train.py --data ~/data/primevul/train_data --out ~/data/primevul/out
  python train.py --data ~/data/primevul/train_data --out ~/data/primevul/out --resume   # continue after a crash

The final adapter is saved to <out>/adapter.
"""
import argparse, os

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"


# ---- Validation accuracy / F1 from the existing eval pass (no extra generation) ----
def preprocess_logits_for_metrics(logits, labels):
    # Keep only the predicted token id per position; full logits (152k vocab) would exhaust memory.
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def make_compute_metrics(tok):
    import numpy as np
    yes_id = tok("YES", add_special_tokens=False).input_ids[0]

    def compute_metrics(eval_pred):
        # Never let a metrics bug kill a multi-hour run: on any problem, log shapes and return nothing.
        try:
            return _metrics(eval_pred)
        except Exception as e:
            p, l = eval_pred.predictions, eval_pred.label_ids
            desc = lambda x: [getattr(a, "shape", type(a)) for a in x] if isinstance(x, (tuple, list)) else getattr(x, "shape", type(x))
            print(f"[metrics skipped] {type(e).__name__}: {e} | predictions={desc(p)} labels={desc(l)}")
            return {}

    def _metrics(eval_pred):
        preds, labels = eval_pred.predictions, eval_pred.label_ids
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        if isinstance(labels, (tuple, list)):
            labels = labels[0]
        preds, labels = np.asarray(preds), np.asarray(labels)
        if preds.ndim == 1 and labels.ndim == 2 and preds.size == labels.size:
            preds = preds.reshape(labels.shape)
        if preds.ndim != 2 or labels.ndim != 2:
            raise ValueError("unexpected shapes")
        tp = fp = fn = correct = total = 0
        for p_row, l_row in zip(preds, labels):
            idx = np.where(l_row != -100)[0]
            if len(idx) == 0 or idx[0] == 0:
                continue
            first = idx[0]                      # first answer token (YES / NO)
            true_yes = l_row[first] == yes_id
            pred_yes = p_row[first - 1] == yes_id   # logits at t predict token t+1
            correct += int(true_yes == pred_yes)
            total += 1
            tp += int(true_yes and pred_yes)
            fp += int(pred_yes and not true_yes)
            fn += int(true_yes and not pred_yes)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {"accuracy": correct / max(total, 1), "f1": f1, "precision": prec, "recall": rec}

    return compute_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    data, out = os.path.expanduser(args.data), os.path.expanduser(args.out)

    assert torch.cuda.is_available(), "CUDA not available — install the cu128 PyTorch build first"

    tok = AutoTokenizer.from_pretrained(BASE)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto",
                                                 dtype=torch.bfloat16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])

    ds = load_dataset("json", data_files={"train": f"{data}/train.jsonl", "val": f"{data}/val.jsonl"})

    cfg = SFTConfig(
        output_dir=out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,      # effective batch 16
        per_device_eval_batch_size=1,
        eval_accumulation_steps=16,          # move eval predictions to CPU in chunks
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=20,                     # ~3% of ~625 steps

        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        max_length=1024,                     # older TRL: rename to max_seq_length
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
    )
    # prompt/completion data -> loss is computed only on the YES/NO answer, not the code.
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["val"],
                         peft_config=lora, processing_class=tok,
                         compute_metrics=make_compute_metrics(tok),
                         preprocess_logits_for_metrics=preprocess_logits_for_metrics)
    # fp16 AMP can't unscale bf16/fp16 gradients: keep every trainable (LoRA) weight in fp32.
    for p in trainer.model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable:,} (all fp32)")
    trainer.train(resume_from_checkpoint=args.resume or None)

    trainer.save_model(f"{out}/adapter")
    tok.save_pretrained(f"{out}/adapter")
    print(f"Saved adapter to {out}/adapter")


if __name__ == "__main__":
    main()
