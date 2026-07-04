"""ComfyUI-ASASR (native) — FLUX.1-dev super-resolution via ASASR's OminiControl
'sr' conditioning, implemented against ComfyUI's native Flux (no diffusers).

Nodes (category "ASASR"):
  * ASASR Apply Conditioning (sr) — patches a flux1-dev MODEL with the sr condition
    + condition-branch-only SR/DPO LoRAs; outputs (MODEL, LATENT).
  * ASASR Color Fix — AdaIN/wavelet color match.
  * ASASR Check Models — reports missing models + download links.

The old diffusers-pipeline wrapper is kept under ./legacy for reference and is NOT
registered.
"""

from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .asasr_conditioning import ASASRApplyConditioning
from .asasr_colorfix import ASASRColorFix
from .asasr_models import ASASRCheckModels


class ASASRExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [ASASRApplyConditioning, ASASRColorFix, ASASRCheckModels]


async def comfy_entrypoint() -> ASASRExtension:
    return ASASRExtension()
