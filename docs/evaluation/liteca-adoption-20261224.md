# LiteCa adoption review

Reviewed 2026-12-24 at LiteCa commit b123ec141e023b89f1a28c8f408c64fd35113e9e on Apple M4 with 32 GiB. Keep LiteCa out of the desktop bundle. Evaluate its bounded diffusion cache as an opt-in improvement to vLLM-Apple's Qwen-Image-2512 path.

## What transfers

LiteCa reuses diffusion-transformer features between denoising steps. It stores a residual plus one aggregate per retained AdaLN gate direction for each anchor and stream. Rank zero uses only the residual. Rank one adds one aggregate. Test-Time Correction fits coefficients on steps that already execute in full. AutoRank can reduce the number of directions applied while retaining its configured cache capacity. These caches correspond to one generation trajectory. Text engine token KV, SSD exact-prefix reuse and PHOTON evidence lookup have separate validity rules. [LiteCa paper](https://arxiv.org/html/2612.06318v1#S3) · [Pinned source](https://github.com/samynhn/LiteCa/tree/b123ec141e023b89f1a28c8f408c64fd35113e9e)

For Qwen-Image-2512, the authors report 16.926 → 0.281 GiB of feature cache and 11.566 → 9.843 s versus TaylorSeer for their rank-one run. The full-step run takes 31.526 s in that table. The cache column measures retained features rather than the total memory of the inference process. Soliton's uncached path starts with zero retained feature cache. The proposed comparison must measure peak process footprint and allocator memory separately, including model weights, active tensors and VAE decode. [Paper Table 11](https://arxiv.org/html/2612.06318v1#A6.T11) · [Practical peak memory](https://arxiv.org/html/2612.06318v1#A5)

## Local probes

Used the existing PyTorch 2.14.0 and Diffusers 0.41.0.dev0 environment with MPS CPU fallback disabled. Both fixtures used randomly initialized native Diffusers transformers, float32, batch one, 64 image tokens, 32 hidden channels, 12 FlowMatch Euler steps, warm-up 3 and refresh interval 3. FLUX.1 used two double and two single blocks. Qwen-Image used three blocks and separate conditional and unconditional CFG forwards with 16 and 12 text tokens. Runs used synthetic latent tensors and performed no VAE decode or model downloads.

| MPS case | FLUX.1 first-block attention calls | Qwen-Image first-block attention calls | Outcome |
| --- | ---: | ---: | --- |
| Native full-step | 12 | 24 | All 12 scheduler updates completed |
| LiteCa all-full, rank 0 | 12 | 24 | Final latent matched native exactly |
| LiteCa skipping, rank 0 | 6 | 12 | All 12 scheduler updates completed with finite output |
| Upstream rank 1, fixed or TTC | 0 | 0 | FP64 conversion failed before the first block |
| Scratch CPU-solve bridge, rank 1 with TTC | 6 | 12 | All 12 scheduler updates completed with finite output |

On CPU the upstream rank-one modes completed. On MPS the FP64 failure also occurred with model cache precision selected. The scratch bridge computes the gate Gram and correction reductions in FP32 on the device, moves only small systems to the CPU for FP64 solving, and uses FP32 vectors on the device for feature reconstruction. Managed MLX 0.32.4 also refused the GPU eigh call. Its CPU stream solved the test 12 × 12 Gram with a maximum eigen-equation residual of 9.82e-6. No GPU-to-WebView transfer is needed for the proposed design. [LiteCa reference arithmetic](https://github.com/samynhn/LiteCa/blob/b123ec141e023b89f1a28c8f408c64fd35113e9e/src/liteca/core/precision.py) · [TTC implementation](https://github.com/samynhn/LiteCa/blob/b123ec141e023b89f1a28c8f408c64fd35113e9e/src/liteca/core/calibration.py)

Qwen-Image final-latent relative L2 error against the same native MPS run was:

| Seed | Rank 0 | Hybrid rank 1 with fixed coefficients | Hybrid rank 1 with TTC |
| ---: | ---: | ---: | ---: |
| 6729 | 0.410% | 0.230% | 0.228% |
| 11 | 0.812% | 0.825% | 1.400% |
| 137 | 0.687% | 0.473% | 0.472% |

Rank-one correction reduced error in two seeds and increased it in one. Raising rank or enabling TTC needs a quality gate. In the exception probe, an interrupted rank-zero run restored the patched hooks and the next native job reproduced its baseline exactly on CPU and MPS. The probes establish execution and numerical behavior on small tensors. End-to-end latency, peak unified memory and rendered-image quality remain unmeasured on production checkpoints.

## Where to apply it

| Soliton path | Decision |
| --- | --- |
| Qwen-Image-2512 through isolated Diffusers/MPS | Closest upstream adapter. Use a bounded rank-zero run as the first comparison, then rank one with fixed coefficients and with TTC on the same seeds. |
| Qwen-Image-2512 through native MLX/MFLUX | Best candidate for practical savings if the real-checkpoint comparison passes. Place the skip decision before the existing per-block weight loader, which could avoid both weight reads and forward work. Keep latents and feature histories in the worker and use the CPU stream for small solves. |
| FLUX.2 Klein, Z-Image Turbo and Wan 2.2 | Require separate bindings or numerical checks. The supplied registry has FLUX.1 and Wan bindings and has no FLUX.2 or Z-Image binding. Wan 2.2 TI2V enables expanded timesteps, which the registry rejects. The paper's Wan 2.1 results therefore apply to a different execution path. |
| Text MLX, Strata, Kapitsa, LFM and PHOTON | Keep their existing cache semantics. LiteCa relies on diffusion trajectories and timestep-dependent modulation. |

The Qwen port should keep one history per CFG branch, require a full warm-up, cap consecutive skips, and discard cached state on cancellation, seed, conditioning, scheduler or shape changes. Compare full-step, rank zero, rank one fixed and rank one TTC at the same seed, resolution, steps, precision and CFG settings. Record denoise and total wall time, block loads, peak physical footprint and MLX allocator use, plus same-seed image similarity and prompt fidelity including text rendering in EN, JA and Simplified Chinese. Retain the existing admission and cleanup checks. [Soliton staged denoising loop](../../vLLM-apple/scripts/qualify_mflux_qwen_streamed_denoise.py) · [Wan 2.2 configuration](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/blob/main/model_index.json) · [LiteCa adapter registry](https://github.com/samynhn/LiteCa/blob/b123ec141e023b89f1a28c8f408c64fd35113e9e/src/liteca/backends/diffusers_registry.py)

## Distribution

LiteCa code is Apache-2.0. Preserve the license and applicable notices and mark modified files if upstream code is redistributed. Its optional Diffusers CacheMixin patch also names the upstream Diffusers attribution. Check checkpoint terms separately. Qwen-Image-2512 is marked Apache-2.0. FLUX.1-dev has its own non-commercial license. No LiteCa source or checkpoint is bundled by this review. [LiteCa NOTICE](https://github.com/samynhn/LiteCa/blob/b123ec141e023b89f1a28c8f408c64fd35113e9e/NOTICE) · [Apache-2.0 §4](https://www.apache.org/licenses/LICENSE-2.0#redistribution) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen-Image-2512) · [FLUX.1-dev model terms](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md)
