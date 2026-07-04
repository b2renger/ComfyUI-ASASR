# ASASR — model download guide

Paths below are for this rig's portable install. The ComfyUI models root is:

```
J:\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable\ComfyUI\models\
```

Download each file from the link (paste into a browser address bar → it downloads
the file), then move it into the folder shown. **Keep the exact filename.**

| File | Paste this link in your browser | Put it in this folder | This rig |
|---|---|---|---|
| **flux1-dev.safetensors** (~23 GB, **gated** — see below) | `https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/flux1-dev.safetensors` | `...\ComfyUI\models\diffusion_models\` | **NEEDED** |
| t5xxl_fp16.safetensors | `https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp16.safetensors` | `...\ComfyUI\models\text_encoders\` | present |
| clip_l.safetensors | `https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors` | `...\ComfyUI\models\text_encoders\` | present |
| ae.safetensors (**gated**) | `https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/ae.safetensors` | `...\ComfyUI\models\vae\` | present |
| ASASR SR LoRA → save as `asasr_sr_lora_v2.safetensors` | `https://huggingface.co/wafer-bob/ASASR/resolve/main/sr_lora/pytorch_lora_weights_v2.safetensors` | `...\ComfyUI\models\loras\ASASR\` | present |
| ASASR DPO LoRA → save as `asasr_dpo_lora.safetensors` | `https://huggingface.co/wafer-bob/ASASR/resolve/main/dpo_lora/adapter_model.safetensors` | `...\ComfyUI\models\loras\ASASR\` | present |

## The gated files (flux1-dev, ae) — one-time step

`flux1-dev.safetensors` and `ae.safetensors` live in a **gated** HF repo, so the
raw link 401s until you accept the license and are logged in:

1. Open `https://huggingface.co/black-forest-labs/FLUX.1-dev` in a browser and log
   in (create a free HF account if needed).
2. Click **"Agree and access repository"** (one-time license acceptance).
3. Now the download links above work in that same browser session. Go to the
   **Files** tab → click `flux1-dev.safetensors` → **download** (⬇), and drop it in
   `...\models\diffusion_models\`.

`ae.safetensors` is already here, so for a first run you only need flux1-dev.

## Easier alternative (no HF login): fp8 all-in-one

If you'd rather skip the gated download, grab the **non-gated fp8 checkpoint**
(bundles UNET + text encoders + VAE in one file):

```
https://huggingface.co/Comfy-Org/flux1-dev/resolve/main/flux1-dev-fp8.safetensors
```
Put it in `...\ComfyUI\models\checkpoints\`. This one loads via a **Load Checkpoint**
node instead of the UNETLoader/DualCLIPLoader/VAELoader trio — tell me and I'll swap
the workflow to use it. Tradeoff: fp8 base under LoRA is slightly lower quality than
bf16, but it's the fastest way to a first result.

## After the file is in place

Restart is **not** needed for a model file — just click the **refresh** (↻) icon in
ComfyUI (or reload the page), then the `UNETLoader` in `asasr_native.json` will show
`flux1-dev.safetensors` selected.
