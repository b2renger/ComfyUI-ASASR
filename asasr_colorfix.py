"""ASASR color fix — AdaIN / wavelet color correction on comfy IMAGE tensors.

Ported from ASASR tools/color_fix.py to operate directly on [B,H,W,C] 0..1 tensors
(no PIL roundtrip). Matches the SR result's color/illumination to the low-res input.
"""

import torch
from torch.nn import functional as F

from comfy_api.latest import io


def _calc_mean_std(feat, eps=1e-5):
    b, c = feat.shape[:2]
    var = feat.reshape(b, c, -1).var(dim=2) + eps
    std = var.sqrt().reshape(b, c, 1, 1)
    mean = feat.reshape(b, c, -1).mean(dim=2).reshape(b, c, 1, 1)
    return mean, std


def _adain(content, style):
    size = content.size()
    style_mean, style_std = _calc_mean_std(style)
    content_mean, content_std = _calc_mean_std(content)
    normalized = (content - content_mean.expand(size)) / content_std.expand(size)
    return normalized * style_std.expand(size) + style_mean.expand(size)


def _wavelet_blur(image, radius):
    ch = image.shape[1]
    kernel = torch.tensor(
        [[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]],
        dtype=image.dtype, device=image.device,
    )[None, None].repeat(ch, 1, 1, 1)
    image = F.pad(image, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(image, kernel, groups=ch, dilation=radius)


def _wavelet_decomposition(image, levels=5):
    high = torch.zeros_like(image)
    low = image
    for i in range(levels):
        low = _wavelet_blur(image, 2 ** i)
        high = high + (image - low)
        image = low
    return high, low


def _wavelet(content, style):
    content_high, _ = _wavelet_decomposition(content)
    _, style_low = _wavelet_decomposition(style)
    return content_high + style_low


class ASASRColorFix(io.ComfyNode):
    DESCRIPTION = (
        "Match a super-resolution result's color/illumination to a reference "
        "(the low-res input) via AdaIN or wavelet correction."
    )

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ASASRColorFix",
            display_name="ASASR Color Fix",
            category="ASASR",
            inputs=[
                io.Image.Input("image", tooltip="SR result (detail kept, color corrected)."),
                io.Image.Input("reference", tooltip="Low-res input whose color is matched to."),
                io.Combo.Input("method", options=["wavelet", "adain", "none"], default="wavelet"),
            ],
            outputs=[io.Image.Output(display_name="image")],
        )

    @classmethod
    def execute(cls, image, reference, method):
        if method == "none":
            return io.NodeOutput(image)

        target = image.to(torch.float32).permute(0, 3, 1, 2).contiguous()
        source = reference.to(torch.float32).permute(0, 3, 1, 2).contiguous()

        tb, sb = target.shape[0], source.shape[0]
        if sb != tb:
            if sb == 1:
                source = source.expand(tb, -1, -1, -1)
            elif tb == 1:
                target = target.expand(sb, -1, -1, -1)
            else:
                n = min(tb, sb)
                target, source = target[:n], source[:n]

        if source.shape[-2:] != target.shape[-2:]:
            source = F.interpolate(source, size=target.shape[-2:], mode="bilinear", align_corners=False)

        tc, sc = target.shape[1], source.shape[1]
        if sc != tc:
            c = min(tc, sc)
            tgt_m, src_m = target[:, :c], source[:, :c]
        else:
            tgt_m, src_m = target, source

        result = _adain(tgt_m, src_m) if method == "adain" else _wavelet(tgt_m, src_m)

        if result.shape[1] != target.shape[1]:
            merged = target.clone()
            merged[:, : result.shape[1]] = result
            result = merged

        result = result.clamp_(0.0, 1.0).permute(0, 2, 3, 1).contiguous()
        return io.NodeOutput(result)
