# Fine-tuning Qwen2.5-Coder-7B for Vulnerability Detection (QLoRA)

Fine-tunes **Qwen2.5-Coder-7B-Instruct** with **QLoRA** to answer *"Is this C function vulnerable?"* (YES/NO + CWE), and evaluates it against the base model on the held-out **PrimeVul** benchmark.

## Results

Evaluated on 500 held-out PrimeVul test functions (250 vulnerable / 250 safe), with any function seen in training removed. Same prompt for both models.

| Metric | Base model | Fine-tuned |
|---|---|---|
| Accuracy | 0.502 | **0.738** |
| F1 | 0.008 | **0.754** |
| Precision | 1.000 | 0.710 |
| Recall | 0.004 | **0.804** |
| AUROC | 0.617 | **0.803** |

![ROC curve](results/roc_curve.png)

The base model answers "NO" to almost every function (1 of 250 vulnerable functions caught). After fine-tuning, the model catches ~80% of vulnerable functions at 71% precision, and its ranking of vulnerable vs. safe code (AUROC) improves from 0.62 to 0.80.

### Limitation: paired evaluation

On 422 vulnerable/patched function pairs, a pair counts as correct only if the model flags the vulnerable version **and** clears the patched one.

| | Both correct | Both "vulnerable" | Both "safe" | Reversed |
|---|---|---|---|---|
| Base | 0.000 | 0.002 | 0.995 | 0.002 |
| Fine-tuned | 0.002 | 0.820 | 0.135 | 0.043 |

The fine-tuned model flags risky-looking code but usually cannot distinguish a vulnerable function from its patched version. This matches the findings of the PrimeVul paper for most code models. Training on vulnerable/patched pairs is the natural next step.

Also note: the test set is **balanced** (50/50). Real codebases contain far fewer vulnerable functions, so precision in practice would be lower.

## Method

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-Coder-7B-Instruct` (7.6B params) |
| Method | QLoRA: 4-bit NF4 base weights, LoRA rank 16 / alpha 32 on all attention + MLP projections (~40M trainable params, 0.5%) |
| Training data | 5,000 functions from PrimeVul's train split (2,500 vulnerable / 2,500 safe), deduplicated, ≤900 tokens, no overlap with test |
| Validation | 250 functions from PrimeVul's validation split |
| Training | 2 epochs, effective batch 16, LR 2e-4 cosine, loss on the answer tokens only; best checkpoint by validation loss |
| Hardware | Prototyped on an 8 GB RTX 5070 Laptop GPU (WSL2); final run on a Kaggle T4 (16 GB, fp16) |
| Stack | PyTorch, Hugging Face Transformers, PEFT, TRL, bitsandbytes, scikit-learn |

Prompt format:
~~~
System: You are a security code reviewer. Answer YES or NO, then name the CWE if YES.
User:   Is this function vulnerable?
        ```c
        <function>
        ```
Assistant: YES — CWE-787   |   NO
~~~

## Repository layout

```
prepare_data.py          build the balanced 5k train set + 250 val set from PrimeVul
train.py                 QLoRA training (8 GB GPU settings)
eval_primevul.py         base vs. fine-tuned evaluation: accuracy, F1, precision, recall, AUROC, paired test, ROC plot
kaggle/                  Kaggle T4 (fp16) notebook used for the final run
results/                 results.txt, roc_curve.png
```

## Reproduce

1. **Get PrimeVul** from the [PrimeVul repository](https://github.com/DLVulDet/PrimeVul) (Google Drive links in its README) and place the `.jsonl` files in `PrimeVul_Data/`.
2. **Install** (CUDA GPU required):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the CUDA build for your GPU
   pip install transformers peft trl bitsandbytes accelerate datasets scikit-learn matplotlib
   ```
3. **Prepare data**
   ```bash
   python prepare_data.py --data PrimeVul_Data --out train_data
   ```
4. **Train**
   ```bash
   python train.py --data train_data --out out --epochs 2
   ```
5. **Evaluate**
   ```bash
   python eval_primevul.py --test PrimeVul_Data/primevul_test.jsonl \
     --paired PrimeVul_Data/primevul_test_paired.jsonl \
     --train train_data/train_raw.jsonl --adapter out/adapter --n 500
   ```

On a GPU without bf16 support (e.g. T4), use the notebook in `kaggle/`, which runs in fp16.

## Acknowledgements

Dataset: Ding et al., *Vulnerability Detection with Code Language Models: How Far Are We?* (ICSE 2025), PrimeVul. The dataset is not redistributed here; download it from the original source.
