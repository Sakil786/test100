# Building a 300–400M Multimodal SLM on AWS SageMaker

> Prices are approximate SageMaker on-demand figures as of mid-2026. Check the AWS SageMaker pricing page for your region before committing. ap-south-1 (Mumbai) is usually pricier than us-east-1, and P5 instances often need a quota request.

---

## 1. How much data is enough

| | Tokens |
|---|---|
| 25,000 PDF pages (~400–600 tokens/page) | ~10–15M |
| Compute-optimal minimum for 350M params (~20 tokens/param) | ~7B |
| What strong models this size train on (SmolLM2-360M ≈ 4T, Qwen3-0.6B ≈ 36T) | trillions |

25k pages alone is about 0.2% of the minimum. For from-scratch pretraining, mix in public corpora (FineWeb-Edu, DCLM, The Stack v2 / StarCoderData) and upsample your own domain data in the final annealing phase. **The rest of this document assumes enough data is available.**

### Paths
- **Path A: adapt a pretrained small VLM.** Cheapest and fastest way to a useful model.
- **Path B: from scratch.** Your own architecture, pretrained on public data plus your data, with a pretrained vision encoder.
- **Path C: only your data, from scratch.** A learning exercise only; the model won't be usable.

---

## 2. Base model / architecture

### Pretrained starting points (Path A)
| Model | Size | Notes |
|---|---|---|
| SmolVLM-256M / SmolVLM-500M | 256M / 507M | Best size fit, strong on documents and OCR, Apache 2.0 |
| Florence-2-base | 230M | Excellent OCR and document parsing; encoder-decoder, weaker at chat |
| Qwen3-VL / Qwen2.5-VL (smallest) | 2B+ | Best quality, but over budget |
| Qwen3-0.6B + SigLIP2 (self-assembled) | ~0.7B | Qwen-family option if you can go over 400M |

### From-scratch architecture (Path B): Qwen3-style decoder + SigLIP2
Template codebase: Hugging Face **nanoVLM** / SmolVLM design.

```
Vision encoder : SigLIP2-base/16 (pretrained, ~86M)  → 512px tiles
Projector      : pixel-shuffle (r=4) + MLP (~13M)     → 64 tokens per tile
Language model : Qwen3-style decoder (~275M)
  vocab 49,152 | hidden 1024 | 20 layers | 16 heads, 4 KV heads (GQA)
  SwiGLU FFN 2816 | RMSNorm + QK-norm | RoPE | tied embeddings | ctx 4096
Total          : ~375M
```

- **Don't reuse Qwen's 151k vocabulary.** Its embedding table alone would be ~155M params, about half the budget. Train your own 32k–64k BPE tokenizer on text plus code.
- **Tile document pages** (e.g. 4×4 tiles + a thumbnail ≈ 1,100 visual tokens/page). A single 512px image is too low-resolution for dense text.

---

## 3. PDF processing pipeline
1. **Extract** with PyMuPDF (digital PDFs), or Docling / Marker / olmOCR (scans, tables, equations). Output Markdown.
2. **Render page images** at ~150 DPI, giving (page image → Markdown) pairs for document and OCR training.
3. **Generate synthetic data:** use a larger model to write Q&A, summaries and explanations per page (100k–300k instruction pairs). Check that model's license allows this.
4. **Clean up:** dedupe, strip headers and footers, scrub personal data and secrets, hold out 2–5% of pages for evaluation.

---

## 4. Training on code: yes
- Mix your own code with public code (The Stack v2 / StarCoderData).
- Train the tokenizer on code too, so whitespace and indentation are handled efficiently.
- Optional fill-in-the-middle objective on ~50% of code samples, for code completion.
- Suggested mix: 60–70% text, 15–25% code, 5–10% math, plus domain data upsampled 4–8 epochs in the final annealing phase.
- Remove API keys and secrets, and check code licenses.

---

## 5. Using existing embeddings
Embeddings **cannot be training data** for a generative LM. The model learns from tokens, and embeddings are lossy vectors from another model, so you still need the original text. Uses that do work:

| Use | Value |
|---|---|
| Expand domain data: search public corpora for documents near your embeddings | ⭐⭐⭐ |
| Retrieval (RAG) at inference over your pages and code | ⭐⭐⭐ |
| Deduplication, clustering, topic balancing, mixture weights | ⭐⭐ |
| Quality filtering, choosing eval sets | ⭐⭐ |
| Teacher for an embedding head on your SLM | ⭐ |
| Embeddings as an input "modality" through a projector | Niche; needs the same embedding model at inference |

---

## 6. Training pipeline

| Stage | What's trained | Data |
|---|---|---|
| 0. Tokenizer | — | Sample of all text and code |
| 1. Language pretraining | Language model | Public text and code + your data |
| 2. Vision alignment | Projector only | ~1–5M image-caption pairs |
| 3. Multimodal pretraining | All (vision encoder at low LR) | OBELICS, Docmatix, PDFA + your page pairs |
| 4. SFT | All | The Cauldron, SmolTalk, your synthetic Q&A |
| 5. DPO (optional) | All | Preference pairs |

Path A skips stages 0–2.

A 350M model needs ~6–8GB for weights, gradients and optimizer states. Plain DDP is enough; no FSDP or model parallelism needed.

---

## 7. Throughput assumptions

These are estimates for a 275M LM at 2–4k context. Run a 1-hour benchmark to measure your real speed.

| SageMaker instance | GPUs | Tokens/sec (node) | Tokens/hour | Approx. $/hr |
|---|---|---|---|---|
| ml.p5.48xlarge | 8× H100 80GB | ~1.0M | ~3.5B | ~$55–100 |
| ml.p4d.24xlarge | 8× A100 40GB | ~320k | ~1.15B | ~$25–38 |
| ml.g6e.12xlarge | 4× L40S 48GB | ~100k | ~0.36B | ~$13 |
| ml.g6e.xlarge | 1× L40S | — | — | ~$2.3–3 |
| ml.g5.2xlarge | 1× A10G 24GB | — | — | ~$1.5 |

**Hours ≈ training tokens ÷ (tokens/sec × 3,600)**
Compute check: FLOPs ≈ 6 × params × tokens.

---

## 8. Training budgets

| Plan | Language pretraining | Multimodal pretraining | SFT | Quality |
|---|---|---|---|---|
| Minimum | 10B tokens | ~5B | ~1B | Works, weak |
| **Standard (recommended)** | 100B | ~10–15B | ~3B | Good domain model |
| Strong | 300B | ~20B | ~4B | Close to SmolLM2/SmolVLM class |

### Hours on 8× H100 (ml.p5.48xlarge)

| Stage | Minimum | Standard | Strong |
|---|---|---|---|
| 0. Tokenizer (CPU) | 1–2 h | 1–2 h | 1–2 h |
| 1. Language pretraining | ~3 h | ~29 h | ~86 h |
| 2. Vision alignment | ~1 h | ~2 h | ~2 h |
| 3. Multimodal pretraining | ~2–3 h | ~6–9 h | ~12 h |
| 4. SFT | ~1 h | ~3 h | ~4 h |
| 5. DPO | ~0.5 h | ~1 h | ~1 h |
| **Raw GPU time** | ~8–10 h | ~42–45 h | ~105 h |
| **+40% (evals, restarts, ablations)** | **~14 h** | **~60 h (≈2.5 days)** | **~145 h (≈6 days)** |
| **Compute cost** | **~$800–1.4k** | **~$3.3k–6k** | **~$8k–14.5k** |

### Hours on 8× A100 (ml.p4d.24xlarge)

| Stage | Minimum | Standard | Strong |
|---|---|---|---|
| 1. Language pretraining | ~9 h | ~87 h | ~260 h |
| 2. Vision alignment | ~3 h | ~5 h | ~5 h |
| 3. Multimodal pretraining | ~8 h | ~25 h | ~36 h |
| 4 + 5. SFT + DPO | ~4 h | ~12 h | ~15 h |
| **Raw GPU time** | ~24 h | ~130 h | ~316 h |
| **+40% overhead** | **~34 h (≈1.5 days)** | **~185 h (≈8 days)** | **~440 h (≈18 days)** |
| **Compute cost** | **~$850–1.3k** | **~$4.6k–7k** | **~$11k–17k** |

**Budget option for the Minimum plan:** ml.g6e.12xlarge (4× L40S) takes ~70–80 h (≈3 days) for ~$1k, and quota is easier to get.

### Path A (adapt SmolVLM-256M/500M) for comparison
~15–40 GPU hours on g6e/g5, about **$100–300** compute (~$300–1k all-in).

---

## 9. Other time and costs

| Item | Time | Approx. cost |
|---|---|---|
| PDF extraction / OCR / page rendering | 3–10 h | ~$20–50 |
| Dedupe and filtering (datatrove, ml.c5) | 5–15 h | ~$50–150 |
| Tokenizing 100B tokens into shards | 6–12 h on 2–4 CPU instances | ~$50–200 |
| Synthetic data generation | — | ~$100–500 |
| Throughput benchmark | ~1 h | small |
| Eval per checkpoint | 0.5–1 h | small |
| S3 storage (1–3TB) | — | ~$25–70/month |
| Hosting (ml.g4dn.xlarge / ml.g5.xlarge, 24/7) | — | ~$550–1,000/month |

---

## 10. SageMaker tips
- PyTorch Deep Learning Container estimator with `torchrun` distribution.
- Pre-tokenized shards in S3, read in FastFile mode (WebDataset / MosaicML Streaming).
- **Managed Spot Training:** up to ~70% cheaper. Checkpoint to S3 every 30–60 min via `checkpoint_s3_uri`, and expect +10–20% wall time for interruptions.
- Request P5/P4d quota early, or use SageMaker Training Plans for reserved capacity.
- Debug on a cheaper g6e before renting P5s.
- Useful libraries: nanoVLM, nanotron, Hugging Face transformers, litgpt, datatrove, Docling / Marker.

---

## 11. Evaluation
- Perplexity on held-out domain pages.
- Custom domain Q&A set (200–500 questions).
- Documents and vision: DocVQA, ChartQA, OCRBench.
- Code: HumanEval / MBPP (expect modest scores at 350M).
- Baseline: compare against off-the-shelf SmolVLM-256M/500M.

---

## 12. Recommendation
- **From scratch:** Standard plan on ml.p5.48xlarge. About **60 node-hours (≈2.5 days of training)**, roughly **$3.3k–6k** compute, **3–5 weeks** of calendar time including data prep, debugging and evaluation.
- **Fastest route to a useful model:** Path A (SmolVLM-500M + your data + RAG over your existing embeddings) for about $300–1k.
