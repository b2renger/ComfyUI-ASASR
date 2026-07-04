"""ASASR model checker — reports which required models are present in ComfyUI's
dirs and prints download links / setup commands for the missing ones.

'The ComfyUI way': models resolve via folder_paths; missing -> we tell the user
exactly what file to put where, with a link.
"""

import os

import folder_paths

from comfy_api.latest import io


# role, folder_paths category, expected filename(s), where to get it
_REQUIRED = [
    ("FLUX.1-dev UNET (bf16)", "diffusion_models", ["flux1-dev.safetensors"],
     "https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/flux1-dev.safetensors  (gated)"),
    ("T5 text encoder", "text_encoders", ["t5xxl_fp16.safetensors", "t5xxl_fp8_e4m3fn.safetensors"],
     "https://huggingface.co/comfyanonymous/flux_text_encoders"),
    ("CLIP-L text encoder", "text_encoders", ["clip_l.safetensors"],
     "https://huggingface.co/comfyanonymous/flux_text_encoders/blob/main/clip_l.safetensors"),
    ("Flux VAE", "vae", ["ae.safetensors"],
     "https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/ae.safetensors  (gated)"),
    ("ASASR SR LoRA", "loras", ["ASASR/asasr_sr_lora_v2.safetensors", "asasr_sr_lora_v2.safetensors"],
     "copy custom_nodes/ComfyUI-ASASR/ASASR/checkpoints/sr_lora/pytorch_lora_weights_v2.safetensors -> models/loras/ASASR/asasr_sr_lora_v2.safetensors"),
    ("ASASR DPO LoRA", "loras", ["ASASR/asasr_dpo_lora.safetensors", "asasr_dpo_lora.safetensors"],
     "copy custom_nodes/ComfyUI-ASASR/ASASR/checkpoints/dpo_lora/adapter_model.safetensors -> models/loras/ASASR/asasr_dpo_lora.safetensors"),
]


class ASASRCheckModels(io.ComfyNode):
    DESCRIPTION = (
        "Report which ASASR/FLUX models are present in ComfyUI's model dirs and, "
        "for any missing, print the exact filename + where to download/copy it. "
        "The fp8 all-in-one flux1-dev checkpoint (Load Checkpoint) is an alternative "
        "to the split UNET/CLIP/VAE."
    )

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ASASRCheckModels",
            display_name="ASASR Check Models",
            category="ASASR",
            inputs=[],
            outputs=[io.String.Output(display_name="report")],
        )

    @classmethod
    def execute(cls):
        lines = ["ASASR model check:"]
        missing = 0
        for role, cat, names, src in _REQUIRED:
            try:
                have = set(folder_paths.get_filename_list(cat))
            except Exception:
                have = set()
            # match by basename too (folder_paths lists with subdirs, forward slashes)
            found = None
            for n in names:
                if n in have or any(h.replace("\\", "/").endswith(n) for h in have):
                    found = n
                    break
            if found:
                lines.append(f"  [OK]      {role}: {found}")
            else:
                missing += 1
                lines.append(f"  [MISSING] {role}: put one of {names} in models/{cat}/")
                lines.append(f"            -> {src}")
        lines.append("")
        lines.append("All present." if missing == 0 else f"{missing} missing (see above).")
        return io.NodeOutput("\n".join(lines))
