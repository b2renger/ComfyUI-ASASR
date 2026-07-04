# ComfyUI-ASASR (native)

FLUX.1-dev super-resolution ([ASASR](https://github.com/wafer-bob/ASASR)) as
**native ComfyUI nodes** — the model runs through ComfyUI's own Flux
(`UNETLoader` → `KSampler` → `VAEDecode`), not a diffusers pipeline. Models load
from ComfyUI's dirs via `folder_paths`; missing ones are reported with links.

> ASASR is **CC-BY-NC-4.0** (non-commercial research).

## How it works (why it's built this way)

ASASR is OminiControl-style conditioning on FLUX.1-dev: the low-res image is
VAE-encoded and injected as **condition tokens** that attend jointly with the
denoised latent in every block, and two LoRAs (SR + DPO) steer the result. Two
facts (verified from ASASR's source) shape this port:

- **`type_id` is unused at inference** — ignored.
- **The LoRAs apply to the *condition branch only*** (`latent_lora=False`): the
  main denoising path runs on **base** FLUX weights. So this package does **not**
  use a global `LoraLoader` (that would wrongly LoRA the whole model). Instead the
  **ASASR Apply Conditioning** node self-loads the two LoRAs and adds their
  low-rank deltas only to the condition-path projections, remapping diffusers keys
  onto comfy's fused linears.

The injection uses ComfyUI's per-block `patches_replace["dit"]` hooks + a
`post_input` patch + a unet-function-wrapper (for the clean-`t` condition vec).

## Nodes (category **ASASR**)

- **ASASR Apply Conditioning (sr)** — `MODEL + VAE + IMAGE (+ sr/dpo LoRA combos, scales, width, height, condition_scale)` → **`MODEL`, `LATENT`**. Patches the Flux model and returns a matching empty latent to sample.
- **ASASR Color Fix** — `IMAGE (SR result) + IMAGE (low-res reference) + method(wavelet/adain/none)` → `IMAGE`.
- **ASASR Check Models** — prints which required models are present + links for missing ones.

## Install

```
cd <ComfyUI>/custom_nodes
git clone <this repo> ComfyUI-ASASR          # (or copy the folder)
```
No extra pip deps (uses ComfyUI's torch/safetensors). Restart ComfyUI.

## Models (the ComfyUI way)

Run **ASASR Check Models** (or see below). Put each file in ComfyUI's dir:

| Role | Dir | File | Source |
|---|---|---|---|
| FLUX.1-dev UNET | `models/diffusion_models` | `flux1-dev.safetensors` | HF `black-forest-labs/FLUX.1-dev` (gated) |
| T5 | `models/text_encoders` | `t5xxl_fp16.safetensors` | HF `comfyanonymous/flux_text_encoders` |
| CLIP-L | `models/text_encoders` | `clip_l.safetensors` | same |
| Flux VAE | `models/vae` | `ae.safetensors` | HF `black-forest-labs/FLUX.1-dev` (gated) |
| ASASR SR LoRA | `models/loras/ASASR` | `asasr_sr_lora_v2.safetensors` | copied from `ASASR/checkpoints/sr_lora/…` |
| ASASR DPO LoRA | `models/loras/ASASR` | `asasr_dpo_lora.safetensors` | copied from `ASASR/checkpoints/dpo_lora/…` |

The two LoRAs are placed for you (in `models/loras/ASASR/`). **You supply
`flux1-dev.safetensors`** (this rig already has t5xxl/clip_l/ae). The fp8 all-in-one
`flux1-dev-fp8.safetensors` (Load Checkpoint) is an alternative to the split UNET/CLIP/VAE.

## Workflow (wire these nodes)

```
UNETLoader(flux1-dev, weight_dtype default)                ┐
                                                            ├─► ASASR Apply Conditioning (sr)
LoadImage(low-res) ─────────────────────────────── image ──┘        model ─┐  latent ─┐
VAELoader(ae) ──────────────────────────── vae ────────────┘                │          │
                                                                            ▼          ▼
DualCLIPLoader(t5xxl, clip_l, type=flux) → CLIPTextEncode("")  → positive ─► KSampler ◄─ latent
                                                                (also feed empty negative; cfg 1.0, guidance via FluxGuidance≈3.5,
                                                                 steps 28, sampler euler, denoise 1.0)
                                            KSampler → VAEDecode(vae) → ASASR Color Fix(reference = the low-res LoadImage) → SaveImage
```

Settings that match ASASR: **empty prompt**, **28 steps**, **guidance ~3.5**,
`width=height=512`, `sr_scale=dpo_scale=1.0`, color fix `wavelet` (or `adain`).
Do **not** add a `LoraLoader` for the ASASR LoRAs — the conditioning node applies
them itself.

## Validation (IMPORTANT — this is a first native implementation)

The architecture and every ComfyUI API are source-grounded and the node
registers/loads cleanly, but the **numerics have not yet been run** (needs
`flux1-dev`). Validate on your rig against ASASR's reference outputs:

1. Run `ASASR/examples/lr/1.png` through this graph at 512×512.
2. Compare to the diffusers reference: in the vendored `ASASR/`, run
   `python inference.py --input_dir examples/lr --output_dir out` and diff.
3. If results differ, the likely culprits (in order):
   - **LoRA internal scale** — assumed `alpha/rank = 1.0`. If the SR effect is too
     weak/strong, adjust `sr_scale` (try 0.5–1.5).
   - **RoPE / clean-`t`** — the condition RoPE and the `t=0` condition modulation.
   - **VAE latent scaling** — the condition uses `process_latent_in`.

Report what you see and we'll tune. The **ASASR Color Fix** node is
independently correct (pure tensor op, validated offline).
