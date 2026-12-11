# Optical Character Recognition with TrOCR

This project evaluates **Microsoft TrOCR** (Transformer-based Optical Character Recognition) in a **zero-shot / pretrained inference** setting across several text domains:

- clean handwritten lines
- newspaper / print clippings
- real-world scene text ("in the wild")
- a custom handwritten test image

No fine-tuning is performed. The goal is to compare official pretrained checkpoints, report standard OCR metrics, and analyze domain shift.

---

## TrOCR model and variants

**TrOCR** maps a text-line image to a token sequence with an encoder–decoder Transformer:

- **Encoder**: Vision Transformer (ViT / BEiT-style) over image patches
- **Decoder**: autoregressive text Transformer (e.g. RoBERTa-initialized)
- **Training recipe (upstream)**: large-scale synthetic pretraining, then domain fine-tuning by Microsoft

### Checkpoints used in this project

| Role | Hugging Face ID | Notes |
|------|-----------------|-------|
| Printed | `microsoft/trocr-small-printed` | Fast; tuned for printed / document text (e.g. SROIE-style) |
| Handwritten | `microsoft/trocr-base-handwritten` | Tuned on handwriting (e.g. IAM) |
| Scene text (STR) | `microsoft/trocr-large-str` | Tuned on scene-text benchmarks (IC13, IC15, IIIT5K, SVT) |

Other official sizes exist (`small` / `base` / `large` × `printed` / `handwritten` / `str`). Larger STR models are preferred for unconstrained photos; handwritten models for clean handwriting.

### How models are loaded

```python
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

processor_printed = TrOCRProcessor.from_pretrained("microsoft/trocr-small-printed")
model_printed = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-small-printed").to(device)

processor_handwritten = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model_handwritten = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to(device)

processor_str = TrOCRProcessor.from_pretrained("microsoft/trocr-large-str")
model_str = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-str").to(device)
```

Inference uses beam search:

```python
model.generate(pixel_values, max_length=50, num_beams=4, early_stopping=True)
```

---

## Character Error Rate (CER)

Exact-match accuracy is a poor OCR metric (one wrong character → full failure). This project uses **CER**.

### Definition

```text
CER = Levenshtein(reference, hypothesis) / |reference|
```

Levenshtein distance counts the minimum number of single-character **insertions**, **deletions**, and **substitutions**.

- `CER = 0` → perfect character match
- Higher CER → more edits needed
- CER can exceed 1 if the hypothesis is much longer than the reference

### Two reporting modes

| Mode | Preprocessing | What it measures |
|------|---------------|------------------|
| **CER (raw)** | None | Strict match (case, punctuation, spacing) |
| **CER (standardized)** | Lowercase, strip punctuation, normalize whitespace | Content errors only |

Example:

```text
Reference:  "Deep Learning is transforming a lot of industries"
Hypothesis: "Deep learning is transforming a lot of industries"

CER (raw)           ≈ 0.02
CER (standardized)  = 0.00
```

Implemented in the notebook as `levenshtein`, `cer`, and `normalize`.

---

## Dataset

Source: project image archive (Dropbox zip used in the notebook).

```text
images/
├── handwritten/       # 2 clean handwritten lines
├── newspaper/         # 2 newspaper / print lines
└── images_in_wild/    # 2 unconstrained scene photos
test1.jpeg             # extra handwritten sample
```

Ground-truth strings are defined explicitly in the notebook (`gt_map_*`).
**Scale is small** (a few images per domain) — results are indicative, not a large-benchmark claim.

---

## Method

1. Load three pretrained TrOCR variants (printed, handwritten, STR).
2. Run zero-shot inference on each domain (with qualitative side-by-side demos).
3. Score with CER (raw + standardized) against the ground-truth maps.
4. Save tables under `result/`.

There is **no training loop**, no optimizer, and no parameter update.

---

## Results

### Summary (average CER)

| Dataset | Model used for reported CER | CER (raw) | CER (standardized) |
|---------|-----------------------------|-----------|--------------------|
| Handwritten | `trocr-base-handwritten` | 0.0206 | **0.0000** |
| Newspaper | `trocr-base-handwritten` | 0.0658 | **0.0312** |
| Images in the wild | `trocr-large-str` | **0.5000** | **0.5000** |
| Test image (`test1.jpeg`) | `trocr-base-handwritten` | **0.0000** | **0.0000** |

Wild detail with STR:

| File | GT | Prediction | CER |
|------|----|------------|-----|
| `image_1.jpg` | UNITED | OFF | 1.0 |
| `image_2.jpg` | STATES | STATES | **0.0** |
| Average | | | **0.5** |

Previously, with the printed checkpoint only, wild average CER was ~0.67 with both words wrong. STR recovers `STATES` exactly.

### Qualitative pattern

| Domain | Printed | Handwritten | STR (`trocr-large-str`) |
|--------|---------|-------------|-------------------------|
| Handwritten | Poor | Strong | Not the primary choice |
| Newspaper | Readable | Strong | — |
| In the wild | Poor | Poor | Better (partial) |
| Test image | — | Exact | — |

CSV outputs:

- `result/ocr_results_handwritten.csv`
- `result/ocr_results_newspaper.csv`
- `result/ocr_results_wild.csv`
- `result/ocr_results_test.csv`

---

## Analysis

### In-domain pretrained models work well
Matched checkpoints give very low CER on clean handwriting and newspaper lines. The custom test image is recognized perfectly. Most residual raw errors are casing or punctuation and vanish after standardization.

### Scene text is still hard without adaptation
Even `trocr-large-str` only partially solves the wild set (one word correct, one failed). Likely causes:

- Full-frame photos instead of tight text crops
- Perspective, blur, background clutter
- Very short targets (single words) with little language context
- Tiny eval set — high variance

### Model selection matters more than a single "best" OCR
- Handwriting → handwritten checkpoint
- Print-like lines → printed or handwritten (both can work)
- Scene photos → STR checkpoint, ideally after detection/cropping

### What this project is *not*
It is **not** a fine-tuning study. There is no evidence here about how much CER would drop after training on a domain-specific train split. The numbers are **zero-shot baselines**.

---

## Limitations

1. **No fine-tuning** — cannot claim adaptation gains.
2. **Tiny dataset** — 2 images/domain; not statistically robust.
3. **No detect-then-recognize pipeline** — whole images fed to a line-level recognizer.
4. **No train/val/test protocol for learning** — only evaluation labels.
5. **CER only** — no WER, no lexicon, no confidence calibration.

---

## What would make the project substantially stronger

Minimum upgrades aligned with a full OCR project:

1. **Collect / adopt a real dataset** (e.g. IAM lines, synthetic scene text, or a custom labeled set) with documented size and license.
2. **Split train / validation / test** with no leakage.
3. **Fine-tune TrOCR** (Hugging Face `Trainer` or a manual loop: cross-entropy on decoder, AdamW, several epochs, checkpoint selection on val CER).
4. **Report CER (and optionally WER)** for:
   - zero-shot pretrained baseline
   - best fine-tuned checkpoint on the true test set
5. **Optional but high value**: text detection + crop before recognition for wild images; compare printed vs STR vs fine-tuned STR.

Until those exist, the honest framing is: *comparative zero-shot evaluation of TrOCR variants with proper CER reporting*.

---

## How to run

```bash
# Google Colab + GPU recommended
# 1. Open DeepLearningFinalPart2-3.ipynb
# 2. Runtime → Run all
# 3. Inspect printed tables and result/*.csv
```

Dependencies: `transformers`, `torch`, `Pillow`, `pandas`, `matplotlib`, `sentencepiece`.

---

## Conclusion

Off-the-shelf TrOCR is already strong on **clean handwritten and newspaper text** when the checkpoint matches the domain (near-zero standardized CER here). Switching the wild evaluation to **`trocr-large-str`** improves scene-text results relative to a printed-only baseline, but unconstrained photos remain only partially solved without cropping or fine-tuning.

The project’s main technical strengths are **correct OCR metrics (CER)**, **multi-checkpoint comparison** (including STR), and **clear ground truth**. Its main gap versus a full research-style OCR project is the **absence of a training loop and a proper train/test protocol**. The results above should be cited as **pretrained baselines**, not as post-adaptation performance.
