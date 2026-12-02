# Upgrade Plan: Qwen2.5-Coder-7B QLoRA Vulnerability Detection

Repo: `adriancoder06/qwen-vuln-detection-qlora`

## Current state (v1)

| Metric (500 balanced held-out PrimeVul functions) | Base | Fine-tuned |
|---|---|---|
| Accuracy | 0.502 | 0.738 |
| F1 | 0.008 | 0.754 |
| Precision | 1.000 | 0.710 |
| Recall | 0.004 | 0.804 |
| AUROC | 0.617 | 0.803 |
| Paired: both correct (422 pairs) | 0.000 | 0.002 |

**Known weaknesses**
- Fails the paired test: flags risky-looking code (82% "both vulnerable") but can't tell a vulnerable function from its patched version.
- Test set is balanced 50/50; real code is mostly non-vulnerable, so real-world precision would be lower.
- Single run, single seed, single base model, no non-fine-tuned baselines besides zero-shot.

**Setup:** QLoRA (4-bit NF4, LoRA r=16/α=32, all attention + MLP projections, ~40M trainable params), 5,000 balanced PrimeVul train functions, 2 epochs, Kaggle T4 (~25 s/step, ~6–7 h for train + eval).

---

## Priority order

| # | Upgrade | Why it matters | Effort | GPU time |
|---|---|---|---|---|
| 1 | Publish adapter on Hugging Face | Makes the model usable and verifiable | ~1 h | 0 |
| 2 | Paired training | Fixes the main weakness; strongest story | ~2 h code + 1 run | ~5–7 h |
| 3 | Few-shot prompting baseline | Shows when fine-tuning is worth it | ~1 h code | ~1–2 h |
| 4 | Data-scaling curve (1k / 2.5k / 5k) | Answers "would more data help?" | ~1 h | ~6–8 h |
| 5 | Imbalanced eval + threshold tuning | Answers the "balanced test set" critique | ~2 h | ~2 h |
| 6 | Gradio demo on HF Spaces | Recruiters can try it in 30 seconds | ~3 h | 0 (CPU/free tier) |
| 7 | LoRA ablation (rank / target modules) | Shows understanding of the method | ~1 h | ~10+ h |
| 8 | Multiple seeds | Shows results aren't luck | ~0.5 h | ~10+ h |
| 9 | Compare base models / CodeBERT baseline | Justifies model choice | ~3 h | ~8+ h |
| 10 | DPO, explanations, multi-language | Advanced extensions | Large | Large |

Kaggle quota: ~30 GPU-hours/week, 12-hour session limit. Plan ~1–2 runs per week.

---

## Phase 1: Ship and fix the main weakness (week 1)

### 1. Publish on Hugging Face
- [ ] Create a Hugging Face account and a model repo (e.g. `adriancoder06/qwen2.5-coder-7b-primevul-qlora`)
- [ ] Upload the adapter folder (`adapter_config.json`, `adapter_model.safetensors`, tokenizer files)
- [ ] Write a model card: base model, data, training setup, results table, limitations, usage snippet
- [ ] Link it from the GitHub README

**Done when:** anyone can load the adapter with `PeftModel.from_pretrained(base, "adriancoder06/...")`.

### 2. Paired training
- [ ] Add `--paired_train` option to `prepare_data.py`: for each sampled vulnerable function, include its patched version (label: NO) from the same commit
- [ ] Keep the total at 5,000 (≈2,500 pairs) so results are comparable with v1
- [ ] Make sure no commit/project in the training pairs appears in the paired test set
- [ ] Train with the same hyperparameters as v1
- [ ] Evaluate: standard balanced test + paired test

**Done when:** paired "both correct" rate is measured for v1 vs. v2.
**Success looks like:** P-C (both correct) clearly above v1's 0.002 without a big drop in F1/AUROC. Even a modest improvement is a good result; report honestly either way.

---

## Phase 2: Baselines and experiments (weeks 2–3)

### 3. Few-shot prompting baseline
- [ ] Add a `--few_shot k` option to `eval_primevul.py` that inserts k labeled examples (from the train split) into the prompt
- [ ] Run with k = 0, 3, 5 on the base model
- [ ] Add a "base / few-shot / fine-tuned" comparison table to the README

**Done when:** the README shows whether fine-tuning beats prompting alone.

### 4. Data-scaling curve
- [ ] Train with 1,000 and 2,500 samples (5,000 already done), same settings
- [ ] Evaluate each on the same test set
- [ ] Plot F1 and AUROC vs. training-set size; add to README

**Done when:** a chart shows whether performance is still rising at 5k.

### 5. Realistic evaluation
- [ ] Add an `--imbalanced` eval mode using PrimeVul's natural vulnerable/safe ratio
- [ ] Report precision at fixed recall (e.g. 50%, 80%) and PR-AUC
- [ ] Tune the YES/NO threshold on the validation set using P(YES); report the chosen threshold's precision/recall on test

**Done when:** README has a "realistic setting" section with honest numbers.

---

## Phase 3: Demo and deeper analysis (week 4+)

### 6. Gradio demo
- [ ] Build a Gradio app: paste a C function → verdict, CWE, confidence
- [ ] Host on Hugging Face Spaces (may need a small paid GPU or a CPU-friendly quantized version)
- [ ] Optional: merge the adapter and export to GGUF for llama.cpp / Ollama
- [ ] Add a "Try it" link to README and resume

### 7–9. Ablations and comparisons (pick based on quota)
- [ ] LoRA rank 8 vs. 16 vs. 32
- [ ] Attention-only vs. all-layer LoRA
- [ ] 3 seeds of the main config → report mean ± std
- [ ] Fine-tune CodeBERT/UniXcoder as a classifier baseline
- [ ] Same pipeline with another code model (e.g. DeepSeek-Coder, Llama)

### 10. Advanced extensions (optional)
- [ ] Generate explanations (vulnerable line + CWE) and score CWE accuracy
- [ ] DPO on correct vs. incorrect explanations
- [ ] Add Python/Java vulnerabilities (e.g. CVEfixes)

---

## Tracking

| Version | Change | F1 | AUROC | Paired P-C | Notes |
|---|---|---|---|---|---|
| v1 | Baseline QLoRA, 5k balanced | 0.754 | 0.803 | 0.002 | Flags risky code, not the bug |
| v2 | Paired training | | | | |
| v3 | | | | | |

Keep every run's `results.txt`, `train_log.txt` and `roc_curve.png` in `results/vN/`.

---

## Resume / application updates after each phase

- **After Phase 1:** "Identified a failure mode via paired vulnerable/patched evaluation and retrained on paired data, improving paired accuracy from 0.2% to X% while keeping F1 at Y."
- **After Phase 2:** "Benchmarked fine-tuning against few-shot prompting and measured data-scaling behaviour (1k–5k samples)."
- **After Phase 3:** "Deployed an interactive demo on Hugging Face Spaces."

## Interview talking points to prepare
- Why QLoRA instead of full fine-tuning (memory, cost, 0.5% trainable params)
- Why loss only on the answer tokens
- Why the base model scored F1 ≈ 0 but AUROC 0.62
- What the paired test reveals and why it's hard
- The fp16/bf16 gradient-scaler bug and how it was fixed
- Why a balanced test set overstates real-world precision
