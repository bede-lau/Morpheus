# Kitchen example matching on the M5 Pro

Keep SigLIP 2 with the existing color and lighting checks for now. Across two replay sets, its pooled features ranked the enrolled target first on 206 of 216 queries. Matching individual SigLIP patches scored 203. A fixed-size implementation of SigLino-70M had lower observed latency and more errors, particularly when only material color changed.

## Observations

| Frozen image representation | Five distinct props | Four similar ducks | p95 ms, props | p95 ms, ducks |
|---|---:|---:|---:|---:|
| SigLIP 2 Base, pooled | 120/120 | 86/96 | 299 | 295 |
| SigLIP 2 Base, foreground patches | 119/120 | 84/96 | 344 | 216 |
| SigLino-70M, native foreground patches | 111/120 | 53/96 | 136 | 148 |

Top-1 retrieval forces a choice among the enrolled examples, counting ties as misses. The live matcher can decline. Applying its independent shape, color and lighting tests to the pooled baseline accepted 102/120 and 94/96 true pairs, respectively. It accepted zero of 480 and 288 mismatched pairs. The same reference counts appear in the archived single-view runs. Color can recover a correct match even when the pooled embedding alone ranked another duck first. No acceptance threshold was tuned for either patch method.

The [DINOv3-S checkpoint](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) required access. The unauthenticated config request returned HTTP 401 and no local weights were available. The script supports an authorized local Transformers directory via `--dinov3`. The DINOv3 arm remains unmeasured.

## Method and limits

* The existing kitchen browser recordings contain JPEG and aligned simulated depth for G1 and Go2. Each robot enrolled one reference per object in each archive. Each reference had twelve query views with changes in yaw, exposure and lighting. All 234 images yielded exactly one localized surface. The script fails if this assumption breaks. It processes the same ordered query keys in every arm.
* Asset labels define the reference gallery and score results. The image encoder sees three 224-pixel square crops using the live framing. Pooled retrieval takes the median cosine similarity across zoom levels. Dense retrieval keeps 16-pixel patches with at least 25% foreground, averages each side's nearest-patch cosine in both directions, then uses the median over zoom levels.
* [SigLino-70M](https://huggingface.co/tiiuae/siglino-70M/tree/bf7e2a0368525b4adff9b5b75c556613e9bb2ba1) uses a local PyTorch implementation of its 12 dense blocks, fixed square input, unpadded attention with learned sinks, and native 512-dimensional patch features. Only the hash-checked safetensors file was downloaded for inference. The first crop matched its batched result exactly. Numerical parity with the upstream CUDA implementation has not been established. No text tower, teacher adapter or text prompt was evaluated.
* On this Mac, the first pooled descriptor exactly matched the live CPU CropMatcher output. The run used Python 3.12.15, PyTorch 2.15.0, Transformers 4.57.3, CPU float32 and two Torch threads. Per-query times cover crops, embeddings and gallery scoring after enrollment. They exclude loading, RGB-D segmentation, optional color checks, browser transport and policy evaluation. Other work was running concurrently. No timed query took over one second. These timings do not measure live camera deadlines or Metal performance.
* This is a small repeated-view diagnostic in one simulated room. It cannot establish tracking continuity, generalization to new homes, missed obstacles, task completion or movement safety. Never use a matching score to override incomplete depth evidence.

## Repeat locally

Use the environment and prepared SigLIP 2 model in [Kitchen vision](KITCHEN_VISION.md). The default inputs are `sweep.npz` and `sweep-variants.npz` under `.morpheus/training/browser/vision/`. The archive format comes from `scripts/vision-recognition.py --conditions sweep --save-views ...`, with a local duck GLB and the second recording using `--variants`. These recordings are local assets. The output includes SHA-256 values to identify each exact input.

```sh
python scripts/benchmark-encoders.py
python -m pytest -q tests/test_encoder_benchmark.py
```

To include SigLino, place the pinned model.safetensors at `.morpheus/assets/siglino-70M.safetensors` or pass `--siglino PATH`. Missing optional weights appear in the skipped list. The script performs no downloads. Set `--archives PATH ...` for other single-object archives with a reference per robot and label. The default report is `.morpheus/training/browser/vision/encoder-benchmark.json`, including each label, prediction, margin and latency.

| Archive | SHA-256 |
|---|---|
| sweep.npz | `bb25cad212b746710e1fc2900186a73c14a2d93dbf2b7f5160b6f16220dda13f` |
| sweep-variants.npz | `077d005c4f9043262c97e8d760dd24ab5fd6b20b6acdb41e90f1d5178e91f9b4` |
