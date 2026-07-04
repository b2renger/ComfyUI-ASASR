"""
ComfyUI-ASASR — thin wrapper nodes that run ASASR's own inference code
(FLUX.1-dev + SR-LoRA + DPO-LoRA, OminiControl-style "sr" conditioning) inside
ComfyUI.

Design goal: correctness by delegation. We do NOT reimplement the transformer,
the OminiControl conditioning, the type_id=10 marker, or the color fix. We import
ASASR's src/flux + tools verbatim and call generate() exactly as inference.py does.
This node is a test harness to validate ASASR quality in ComfyUI before deciding
on a native port. It loads its OWN FluxPipeline (separate from ComfyUI's model
manager) — ~24 GB VRAM in bf16, or tick offload for smaller cards.

Repo: https://github.com/wafer-bob/ASASR   (weights: HF wafer-bob/ASASR)
ASASR license: CC-BY-NC-4.0 (non-commercial research). This wrapper only glues it
into ComfyUI; ASASR itself is vendored under ./ASASR.

IMPORTANT: ASASR requires **FLUX.1-dev in diffusers format** (gated on HF, ~24 GB).
It is NOT interchangeable with FLUX.2 or with ComfyUI's single-file flux checkpoints
— the LoRAs are welded to FLUX.1-dev's 3072-wide transformer.
"""

import os
import sys

import numpy as np
import torch
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
# Zero-config defaults: point at the vendored ASASR checkpoints, so once the user
# downloads the LoRAs there (see README) the paths are already correct.
_DEF_SR = os.path.join(_HERE, "ASASR", "checkpoints", "sr_lora", "pytorch_lora_weights_v2.safetensors")
_DEF_DPO = os.path.join(_HERE, "ASASR", "checkpoints", "dpo_lora", "adapter_model.safetensors")

# Heavy pipelines are cached across executions, keyed by the model paths (NOT the
# LoRA scales — scales are re-applied cheaply on every run via set_adapters()).
_PIPE_CACHE = {}


# --------------------------------------------------------------------------- #
# ASASR repo discovery + import
# --------------------------------------------------------------------------- #
def _find_asasr_repo(user_path):
    """Locate a checkout of https://github.com/wafer-bob/ASASR."""
    candidates = []
    if user_path and user_path.strip():
        candidates.append(user_path.strip())
    env = os.environ.get("ASASR_REPO")
    if env:
        candidates.append(env)
    candidates.append(os.path.join(_HERE, "ASASR"))  # vendored (recommended)

    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "src", "flux", "generate.py")):
            return os.path.abspath(c)

    raise RuntimeError(
        "ASASR repo not found. It should be vendored at "
        f"{os.path.join(_HERE, 'ASASR')} (so ASASR/src/flux/generate.py exists).\n"
        "If missing:  cd <this-folder> && git clone https://github.com/wafer-bob/ASASR\n"
        "Or set the `asasr_repo` input / ASASR_REPO env var. Checked: "
        + ", ".join(repr(c) for c in candidates)
    )


def _import_asasr(repo):
    """Add the ASASR repo to sys.path and import its inference modules (lazily)."""
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.flux.condition import Condition  # noqa: E402
    from src.flux.generate import generate, seed_everything  # noqa: E402
    from tools.color_fix import adain_color_fix, wavelet_color_fix  # noqa: E402
    return Condition, generate, seed_everything, adain_color_fix, wavelet_color_fix


# --------------------------------------------------------------------------- #
# Image <-> tensor helpers (ComfyUI IMAGE = float32 [B,H,W,C] in 0..1 on CPU)
# --------------------------------------------------------------------------- #
def _tensor_to_pil(img_bhwc):
    a = img_bhwc[0].detach().cpu().numpy()
    a = (a * 255.0).round().clip(0, 255).astype(np.uint8)
    if a.ndim == 2:                    # [H,W] -> [H,W,1]
        a = a[..., None]
    if a.shape[-1] == 1:               # grayscale -> RGB
        a = np.repeat(a, 3, axis=-1)
    elif a.shape[-1] == 4:             # RGBA -> drop alpha
        a = a[..., :3]
    return Image.fromarray(np.ascontiguousarray(a), "RGB")


def _pil_to_tensor(pil):
    a = np.asarray(pil.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(a)[None, ]  # [1,H,W,C]


def _looks_like_hf_id(path):
    """True for 'org/model' HF ids (not a local dir/file)."""
    return bool(path) and not os.path.isabs(path) and not os.path.exists(path) and "/" in path


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
class ASASRLoader:
    """Loads FLUX.1-dev + the two ASASR LoRAs into a diffusers FluxPipeline."""

    DESCRIPTION = (
        "Load FLUX.1-dev (diffusers format, gated ~24GB) + ASASR's SR & DPO LoRAs. "
        "Loads a standalone pipeline outside ComfyUI's model manager (needs ~24GB "
        "VRAM, or enable offload). FLUX.1-dev only — NOT FLUX.2 / single-file flux."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "flux_path": ("STRING", {
                    "default": "black-forest-labs/FLUX.1-dev",
                    "tooltip": "HF repo id (gated — needs hf_token or a prior hf login) "
                               "OR an absolute path to a local diffusers-format FLUX.1-dev folder.",
                }),
                "sr_lora_path": ("STRING", {
                    "default": _DEF_SR,
                    "tooltip": "Absolute path to sr_lora/pytorch_lora_weights_v2.safetensors",
                }),
                "dpo_lora_path": ("STRING", {
                    "default": _DEF_DPO,
                    "tooltip": "Absolute path to dpo_lora/adapter_model.safetensors",
                }),
                "sr_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                       "tooltip": "SR-prior LoRA weight."}),
                "dpo_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                        "tooltip": "DPO-refinement LoRA weight."}),
                "offload": ("BOOLEAN", {"default": False,
                                        "label_on": "cpu offload (low VRAM)",
                                        "label_off": "all on GPU",
                                        "tooltip": "enable_model_cpu_offload() for <24GB cards (slower)."}),
                # hf_token / asasr_repo are kept as REQUIRED widgets (default "") on
                # purpose: an all-required widget list serializes into widgets_values
                # in a fully deterministic order, so a saved workflow can't drift.
                "hf_token": ("STRING", {"default": "",
                                        "tooltip": "HF access token for the gated FLUX.1-dev download. "
                                                   "Leave blank if you've run `huggingface-cli login` or "
                                                   "use a local flux_path."}),
                "asasr_repo": ("STRING", {"default": "",
                                          "tooltip": "Override path to the ASASR checkout (default: vendored ./ASASR)."}),
            },
        }

    RETURN_TYPES = ("ASASR_PIPE",)
    RETURN_NAMES = ("asasr_pipe",)
    FUNCTION = "load"
    CATEGORY = "ASASR"

    def load(self, flux_path, sr_lora_path, dpo_lora_path, sr_scale, dpo_scale,
             offload, hf_token="", asasr_repo=""):
        repo = _find_asasr_repo(asasr_repo)
        _import_asasr(repo)  # ensure repo on sys.path + deps importable early
        from diffusers.pipelines import FluxPipeline

        for label, p in (("sr_lora_path", sr_lora_path), ("dpo_lora_path", dpo_lora_path)):
            if not (p and os.path.isfile(p)):
                raise RuntimeError(
                    f"{label} not found: {p!r}\nDownload the ASASR LoRAs:\n"
                    f"  huggingface-cli download wafer-bob/ASASR --local-dir "
                    f"{os.path.join(repo, 'checkpoints')}"
                )

        key = (repo, os.path.abspath(flux_path) if os.path.isdir(flux_path) else flux_path,
               os.path.abspath(sr_lora_path), os.path.abspath(dpo_lora_path), bool(offload))

        pipe = _PIPE_CACHE.get(key)
        if pipe is None:
            # Free ComfyUI's own models first so a foreign 24 GB pipeline doesn't OOM.
            try:
                import comfy.model_management as mm
                mm.unload_all_models()
            except Exception:
                pass

            token = hf_token.strip() or None
            print(f"[ASASR] loading FLUX pipeline from {flux_path!r} (bf16) ...")
            try:
                pipe = FluxPipeline.from_pretrained(
                    flux_path, torch_dtype=torch.bfloat16, token=token,
                )
            except Exception as e:
                hint = ""
                if _looks_like_hf_id(flux_path):
                    hint = (
                        "\n\nThis looks like the gated HF model 'black-forest-labs/FLUX.1-dev'.\n"
                        "ASASR needs FLUX.1-dev in *diffusers* format (~24GB). To fix:\n"
                        "  1) Accept the license at https://huggingface.co/black-forest-labs/FLUX.1-dev\n"
                        "  2) Provide an access token in the hf_token input (or run "
                        "`huggingface-cli login`), OR\n"
                        "  3) Point flux_path at a local diffusers-format FLUX.1-dev folder.\n"
                        "NOTE: ComfyUI's own flux*.safetensors are single-file (and FLUX.2) — "
                        "they will NOT work here."
                    )
                raise RuntimeError(f"Failed to load FLUX pipeline: {e}{hint}") from e

            # Load LoRAs via (directory, weight_name) — mirrors inference.py so that
            # HF_HUB_OFFLINE=1 doesn't treat the file path as a repo id.
            try:
                sr_dir, sr_name = os.path.split(sr_lora_path)
                dpo_dir, dpo_name = os.path.split(dpo_lora_path)
                pipe.load_lora_weights(sr_dir, weight_name=sr_name, adapter_name="sr")
                pipe.load_lora_weights(dpo_dir, weight_name=dpo_name, adapter_name="dpo")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load ASASR LoRAs into the pipeline: {e}\n"
                    "Ensure the sr/dpo .safetensors are the real ASASR weights and that "
                    "`peft` is installed in ComfyUI's python."
                ) from e

            # NOTE: offload uses accelerate hooks (no .to('cuda')); ASASR's generate()
            # reads self._execution_device, which accelerate sets correctly under
            # offload. This path is the less-tested fallback for <24GB cards.
            if offload:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            _PIPE_CACHE[key] = pipe
            print("[ASASR] pipeline ready.")

        # LoRA scales are applied per-run in ASASRUpscale, right before generate(), so
        # two Upscale branches that share this cached pipe can't bleed scales into each
        # other — ComfyUI executes nodes sequentially, so set->generate is atomic.
        return ({"pipe": pipe, "repo": repo,
                 "sr_scale": float(sr_scale), "dpo_scale": float(dpo_scale)},)


class ASASRUpscale:
    """Runs ASASR's dual-LoRA 'sr' generation on an image (center-cropped square)."""

    DESCRIPTION = (
        "ASASR super-resolution: center-crops the input to square, resizes to "
        "`resolution`, and runs the FLUX+dual-LoRA 'sr' pass (empty prompt, "
        "OminiControl type_id=10), then AdaIN color-matches to the input."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "asasr_pipe": ("ASASR_PIPE", {"tooltip": "From ASASR — Load FLUX + LoRAs."}),
                "image": ("IMAGE", {"tooltip": "Low-res / soft image to restore."}),
                "resolution": ("INT", {"default": 512, "min": 256, "max": 1024, "step": 16,
                                       "tooltip": "Output size (square). ASASR is trained at 512."}),
                "steps": ("INT", {"default": 28, "min": 1, "max": 60,
                                  "tooltip": "Sampler steps (ASASR default 28)."}),
                "guidance": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 10.0, "step": 0.1,
                                       "tooltip": "FLUX guidance (ASASR default 3.5)."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF,
                                 "tooltip": "Noise seed."}),
                "color_fix": (["adain", "wavelet", "none"],
                              {"tooltip": "Match output color to the input. adain = ASASR default."}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "upscale"
    CATEGORY = "ASASR"

    def upscale(self, asasr_pipe, image, resolution, steps, guidance, seed, color_fix):
        repo = asasr_pipe["repo"]
        pipe = asasr_pipe["pipe"]
        Condition, generate, seed_everything, adain, wavelet = _import_asasr(repo)

        # Assert this branch's LoRA scales immediately before generating (see loader).
        pipe.set_adapters(["sr", "dpo"],
                          adapter_weights=[asasr_pipe.get("sr_scale", 1.0),
                                           asasr_pipe.get("dpo_scale", 1.0)])

        out_batch = []
        for b in range(image.shape[0]):
            pil = _tensor_to_pil(image[b:b + 1])

            # Match inference.py: center-crop to square, resize to `resolution`.
            w, h = pil.size
            m = min(w, h)
            pil = pil.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2))
            pil = pil.resize((resolution, resolution), Image.BICUBIC)

            condition = Condition("sr", pil)          # sr => type_id 10, no position shift
            seed_everything(int(seed) % (2 ** 32))    # np.random.seed needs < 2**32

            result = generate(
                pipe,
                prompt="",
                conditions=[condition],
                default_lora=True,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                height=int(resolution),
                width=int(resolution),
            ).images[0]

            if color_fix == "adain":
                result = adain(result, pil)
            elif color_fix == "wavelet":
                result = wavelet(result, pil)

            out_batch.append(_pil_to_tensor(result))

        return (torch.cat(out_batch, dim=0),)


NODE_CLASS_MAPPINGS = {
    "ASASRLoader": ASASRLoader,
    "ASASRUpscale": ASASRUpscale,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ASASRLoader": "ASASR — Load FLUX + LoRAs",
    "ASASRUpscale": "ASASR — Upscale (sr)",
}
