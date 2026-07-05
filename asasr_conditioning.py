"""
ASASR native conditioning for ComfyUI's Flux model.

This reproduces ASASR's OminiControl-style "sr" conditioning against ComfyUI's
NATIVE Flux (comfy/ldm/flux) via per-block patches_replace["dit"] hooks — so it
works with UNETLoader + KSampler + VAEDecode, no diffusers pipeline.

Key fidelity facts (verified against ASASR src/flux/{block,transformer}.py):
  * type_id (=10 for sr) is UNUSED at inference — ignored here.
  * The condition = VAE-encoded low-res image, packed like a normal flux latent,
    positioned FULLY OVERLAID on the output grid (index=0, same h/w — no offset,
    no scale), modulated with a CLEAN timestep t=0 (separate vec), and appended
    to every double+single block's attention (full union attention), with a
    per-block gated condition branch that does NOT feed back into the image.
  * ASASR applies its SR+DPO LoRAs **only to the condition branch** (latent_lora
    defaults False -> the sample/text path runs on BASE weights). So we do NOT
    use ComfyUI's global LoraLoader; instead we load the two LoRA safetensors
    here and add their low-rank deltas ONLY to the condition-path projections,
    remapping diffusers keys (attn.to_q/to_k/to_v, norm1.linear, ff.net.2, ...)
    onto comfy's fused linears (img_attn.qkv, img_mod.lin, img_mlp[2], ...).

STATUS: first native implementation. The architecture + APIs are source-grounded,
but the exact numerics (LoRA internal alpha/rank scaling, RoPE, clean-t) MUST be
validated on-rig against ASASR reference outputs. See README "Validation".
"""

import os

import torch
import torch.nn.functional as F

import folder_paths
from safetensors.torch import load_file

from comfy.ldm.flux.layers import ModulationOut, apply_mod, timestep_embedding
import comfy.ldm.flux.math as flux_math

from comfy_api.latest import io


# --------------------------------------------------------------------------- #
# LoRA loading + diffusers->comfy remap
# --------------------------------------------------------------------------- #
# ASASR LoRA keys are diffusers/PEFT format, e.g.
#   transformer.transformer_blocks.{i}.attn.to_q.lora_A.weight / .lora_B.weight
#   transformer.transformer_blocks.{i}.norm1.linear.lora_{A,B}.weight
#   transformer.transformer_blocks.{i}.ff.net.2.lora_{A,B}.weight
#   transformer.single_transformer_blocks.{i}.{attn.to_q,proj_mlp,proj_out,norm.linear}
#   transformer.x_embedder.lora_{A,B}.weight
# We index them by the diffusers module path (minus the .lora_A/.lora_B suffix).

def _strip(prefix, key):
    return key[len(prefix):] if key.startswith(prefix) else None


def _load_lora_pairs(path, user_scale):
    """Return {module_path: (A[r,in], B[out,r], scale)} for one LoRA file.

    scale = user_scale * (alpha/rank) if an .alpha key exists, else user_scale.
    (The ASASR dpo/adv adapters use alpha==rank -> factor 1.0; sr is assumed the
    same. If a rig test shows the SR effect is too weak/strong, tune sr_scale.)
    """
    sd = load_file(path)
    alphas = {k[:-len(".alpha")]: float(v) for k, v in sd.items() if k.endswith(".alpha")}
    out = {}
    for k, v in sd.items():
        base = _strip("", k)
        if k.endswith(".lora_A.weight"):
            mod = k[: -len(".lora_A.weight")]
            b_key = mod + ".lora_B.weight"
            if b_key not in sd:
                continue
            A = v
            B = sd[b_key]
            rank = A.shape[0]
            scale = user_scale * (alphas[mod] / rank if mod in alphas else 1.0)
            # normalize diffusers "transformer." prefix away for uniform keys
            mod_norm = mod[len("transformer."):] if mod.startswith("transformer.") else mod
            out[mod_norm] = (A, B, scale)
    return out


def _merge_loras(paths_scales):
    """Merge several LoRA files into {module_path: [(A,B,scale), ...]}."""
    merged = {}
    for path, scale in paths_scales:
        if not path:
            continue
        for mod, abs_ in _load_lora_pairs(path, scale).items():
            merged.setdefault(mod, []).append(abs_)
    return merged


def _lora_delta(x, entries, dtype):
    """Sum of low-rank deltas for input x [..., in] -> [..., out].

    delta = sum_i scale_i * (x @ A_i^T) @ B_i^T
    Returns None if no entries (caller adds nothing).
    """
    if not entries:
        return None
    out = None
    for A, B, scale in entries:
        A = A.to(x.device, dtype)
        B = B.to(x.device, dtype)
        d = torch.matmul(torch.matmul(x, A.t()), B.t()) * scale
        out = d if out is None else out + d
    return out


# --------------------------------------------------------------------------- #
# The model patch
# --------------------------------------------------------------------------- #
def _prep_lr(image, width, height):
    """image: comfy IMAGE [B,H,W,C] 0..1. Center-crop to target aspect, bicubic
    resize to (height,width). Mirrors ASASR's center-crop-square + resize."""
    img = image[:1, :, :, :3].permute(0, 3, 1, 2)  # [1,3,h,w]
    _, _, h0, w0 = img.shape
    target_ar = width / height
    src_ar = w0 / h0
    if src_ar > target_ar:  # too wide -> crop width
        new_w = int(round(h0 * target_ar))
        x0 = (w0 - new_w) // 2
        img = img[:, :, :, x0:x0 + new_w]
    else:                    # too tall -> crop height
        new_h = int(round(w0 / target_ar))
        y0 = (h0 - new_h) // 2
        img = img[:, :, y0:y0 + new_h, :]
    img = F.interpolate(img, size=(height, width), mode="bicubic", align_corners=False)
    return img.clamp(0, 1).permute(0, 2, 3, 1)  # back to [1,H,W,3]


def apply_asasr_conditioning(model, x_cond, lora, condition_scale):
    """Patch a cloned Flux MODEL to inject ASASR sr conditioning.

    model      : comfy ModelPatcher (native Flux)
    x_cond     : condition latent [1,16,H,W], already process_latent_in-scaled,
                 same spatial size as the sampling latent.
    lora       : {module_path: [(A,B,scale)...]} condition-only LoRA deltas.
    condition_scale : ASASR c_factor. 1.0 -> no attention bias (fast path).
    """
    m = model.clone()
    dm = m.model.diffusion_model  # comfy Flux
    n_double = len(dm.double_blocks)

    # This patch mirrors the standard flux1-dev block math (GELU-Sequential MLP,
    # per-block Modulation). Refuse non-standard variants rather than run wrong.
    if (not isinstance(dm.double_blocks[0].img_mlp, torch.nn.Sequential)
            or getattr(dm.single_blocks[0], "yak_mlp", False)
            or getattr(dm.params, "global_modulation", False)):
        raise RuntimeError("ASASR conditioning supports standard flux1-dev only "
                           "(GELU-Sequential MLP, per-block modulation, no global_modulation).")

    state = {"x_cond": x_cond}
    lg = float(torch.log(torch.tensor(condition_scale))) if condition_scale != 1.0 else 0.0

    # ---- capture timestep/guidance/y so post_input can build the clean-t vec ----
    def unet_wrap(apply_model, args):
        c = args["c"]
        to = c.get("transformer_options", {})
        to["_asasr_ts"] = args["timestep"]
        to["_asasr_guid"] = c.get("guidance", None)
        to["_asasr_y"] = c.get("y", None)
        return apply_model(args["input"], args["timestep"], **c)
    m.set_model_unet_function_wrapper(unet_wrap)

    # ---- build cond tokens/pe/clean-t vec once per forward pass ----
    def post_input(kw):
        to = kw["transformer_options"]
        img, txt = kw["img"], kw["txt"]
        dtype = img.dtype
        bs = img.shape[0]

        ts = to.get("_asasr_ts")
        if ts is None:
            raise RuntimeError(
                "ASASR: timestep not captured by the unet wrapper. Sample the "
                "ASASR-patched MODEL directly (no other node may strip the wrapper)."
            )
        xc = state["x_cond"].to(img.device, dtype)

        # pack + patchify + img_in (LoRA delta on x_embedder for the CONDITION only)
        img_cond, cond_ids = dm.process_img(xc, index=0, h_offset=0, w_offset=0)
        cond_tok = dm.img_in(img_cond)
        d = _lora_delta(img_cond, lora.get("x_embedder"), dtype)
        if d is not None:
            cond_tok = cond_tok + d

        pe_cond = dm.pe_embedder(cond_ids)                       # [1,1,Nc,d,2,2]

        # clean t=0 modulation vec — mirrors forward_orig 170-178 (incl. the
        # vector_in(zeros) bias when y is absent), only t set to 0. IMPORTANT: the
        # guidance/y tensors captured in the unet wrapper may still be on CPU (comfy
        # moves them to device later), so force everything onto the compute device.
        dev = img.device
        vec_cond = dm.time_in(timestep_embedding(torch.zeros_like(ts), 256).to(dev, dtype))
        if dm.params.guidance_embed and to.get("_asasr_guid") is not None:
            g = to["_asasr_guid"].to(dev)
            vec_cond = vec_cond + dm.guidance_in(timestep_embedding(g, 256).to(dev, dtype))
        if dm.vector_in is not None:
            y = to.get("_asasr_y")
            y = (torch.zeros((bs, dm.params.vec_in_dim), device=dev, dtype=dtype)
                 if y is None else y.to(dev, dtype))
            vec_cond = vec_cond + dm.vector_in(y[:, :dm.params.vec_in_dim])

        # broadcast cond to the runtime batch (CFG etc.)
        if cond_tok.shape[0] != bs:
            cond_tok = cond_tok.expand(bs, -1, -1)
        if pe_cond.shape[0] != bs:
            pe_cond = pe_cond.expand(bs, -1, -1, -1, -1, -1)

        st = {"cond": cond_tok.contiguous(), "pe": pe_cond, "vec": vec_cond, "mask": None}
        if lg != 0.0:  # ASASR c_factor bias — identical for every block this forward; build once
            n_cond = cond_tok.shape[1]
            n_total = txt.shape[1] + img.shape[1] + n_cond
            mask = torch.zeros((n_total, n_total), device=img.device, dtype=torch.float32)
            mask[-n_cond:, :-n_cond] = lg
            mask[:-n_cond, -n_cond:] = lg
            st["mask"] = mask
        to["_asasr"] = st
        return {"img": kw["img"], "txt": kw["txt"],
                "img_ids": kw["img_ids"], "txt_ids": kw["txt_ids"]}
    m.set_model_patch(post_input, "post_input")

    # ---- shared attention helper (union over the appended cond tokens) ----
    def union_attn(qs, ks, vs, pe, pe_cond, mask):
        q = torch.cat(qs, dim=2)
        k = torch.cat(ks, dim=2)
        v = torch.cat(vs, dim=2)
        pe_full = torch.cat([pe, pe_cond], dim=2)
        return flux_math.attention(q, k, v, pe=pe_full, mask=mask)

    def add_mod_lora(mod_tuple, vec_cond, mod_key, dtype):
        """Add the AdaLN-linear LoRA delta to base ModulationOut chunks. The delta
        spans 3 params (shift, scale, gate) per non-None ModulationOut => 6 for a
        double block's norm1.linear, 3 for a single block's norm.linear."""
        entries = lora.get(mod_key)
        if not entries:
            return mod_tuple
        vc = vec_cond if vec_cond.ndim == 3 else vec_cond[:, None, :]
        n = sum(1 for mo in mod_tuple if mo is not None)
        ds = _lora_delta(F.silu(vc), entries, dtype).chunk(3 * n, dim=-1)
        outs, j = [], 0
        for mo in mod_tuple:
            if mo is None:
                outs.append(None)
                continue
            outs.append(ModulationOut(mo.shift + ds[j], mo.scale + ds[j + 1], mo.gate + ds[j + 2]))
            j += 3
        return tuple(outs)

    # ---- double block patch ----
    def make_double(i):
        blk = dm.double_blocks[i]
        key = "transformer_blocks.%d" % i
        heads = blk.num_heads

        def patch(args, extra):
            img, txt, vec, pe = args["img"], args["txt"], args["vec"], args["pe"]
            to = args["transformer_options"]
            st = to["_asasr"]
            cond, pe_cond, vec_cond = st["cond"], st["pe"], st["vec"]
            dtype = img.dtype

            def zl(x, name):  # None-safe condition-only LoRA delta (-> 0 if not targeted)
                d = _lora_delta(x, lora.get(key + name), dtype)
                return d if d is not None else 0

            img_mod1, img_mod2 = blk.img_mod(vec)
            txt_mod1, txt_mod2 = blk.txt_mod(vec)
            cmod1, cmod2 = add_mod_lora(blk.img_mod(vec_cond), vec_cond, key + ".norm1.linear", dtype)

            def qkv_stream(x, norm1, attn, mod):
                y = apply_mod(norm1(x), 1 + mod.scale, mod.shift)
                q, k, v = attn.qkv(y).view(x.shape[0], x.shape[1], 3, heads, -1).permute(2, 0, 3, 1, 4)
                q, k = attn.norm(q, k, v)
                return q, k, v

            def qkv_cond(x):
                y = apply_mod(blk.img_norm1(x), 1 + cmod1.scale, cmod1.shift)
                qkv = blk.img_attn.qkv(y)
                d = qkv.shape[-1] // 3
                qkv = torch.cat([qkv[..., :d] + zl(y, ".attn.to_q"),
                                 qkv[..., d:2 * d] + zl(y, ".attn.to_k"),
                                 qkv[..., 2 * d:] + zl(y, ".attn.to_v")], dim=-1)
                q, k, v = qkv.view(x.shape[0], x.shape[1], 3, heads, -1).permute(2, 0, 3, 1, 4)
                q, k = blk.img_attn.norm(q, k, v)  # same QKNorm as sample (ASASR reuses attn.norm)
                return q, k, v

            iq, ik, iv = qkv_stream(img, blk.img_norm1, blk.img_attn, img_mod1)
            tq, tk, tv = qkv_stream(txt, blk.txt_norm1, blk.txt_attn, txt_mod1)
            cq, ck, cv = qkv_cond(cond)

            attn = union_attn([tq, iq, cq], [tk, ik, ck], [tv, iv, cv], pe, pe_cond, st["mask"])
            nt, ni = txt.shape[1], img.shape[1]
            ta, ia, ca = attn[:, :nt], attn[:, nt:nt + ni], attn[:, nt + ni:]

            # image + text streams: EXACTLY the stock block (base weights, no LoRA)
            img = img + apply_mod(blk.img_attn.proj(ia), img_mod1.gate, None)
            img = img + apply_mod(blk.img_mlp(apply_mod(blk.img_norm2(img), 1 + img_mod2.scale, img_mod2.shift)), img_mod2.gate, None)
            txt = txt + apply_mod(blk.txt_attn.proj(ta), txt_mod1.gate, None)
            txt = txt + apply_mod(blk.txt_mlp(apply_mod(blk.txt_norm2(txt), 1 + txt_mod2.scale, txt_mod2.shift)), txt_mod2.gate, None)

            # condition branch: base + condition-only LoRA on proj + mlp-out
            cproj = blk.img_attn.proj(ca) + zl(ca, ".attn.to_out.0")
            cond = cond + apply_mod(cproj, cmod1.gate, None)

            cn2 = apply_mod(blk.img_norm2(cond), 1 + cmod2.scale, cmod2.shift)
            h = blk.img_mlp[1](blk.img_mlp[0](cn2))          # Linear -> GELU
            cmlp = blk.img_mlp[2](h) + zl(h, ".ff.net.2")
            cond = cond + apply_mod(cmlp, cmod2.gate, None)

            st["cond"] = cond
            return {"img": img, "txt": txt}
        return patch

    # ---- single block patch ----
    def make_single(i):
        blk = dm.single_blocks[i]
        key = "single_transformer_blocks.%d" % i
        heads = blk.num_heads
        hs = blk.hidden_size
        mlp_first = blk.mlp_hidden_dim_first

        def patch(args, extra):
            x, vec, pe = args["img"], args["vec"], args["pe"]
            to = args["transformer_options"]
            st = to["_asasr"]
            cond, pe_cond, vec_cond = st["cond"], st["pe"], st["vec"]
            dtype = x.dtype

            def zl(inp, name):
                d = _lora_delta(inp, lora.get(key + name), dtype)
                return d if d is not None else 0

            mod, _ = blk.modulation(vec)
            cmod = add_mod_lora((blk.modulation(vec_cond)[0],), vec_cond, key + ".norm.linear", dtype)[0]

            # stream (txt+img) — stock, base weights
            s_in = apply_mod(blk.pre_norm(x), 1 + mod.scale, mod.shift)
            qkv, mlp = torch.split(blk.linear1(s_in), [3 * hs, mlp_first], dim=-1)
            q, k, v = qkv.view(x.shape[0], x.shape[1], 3, heads, -1).permute(2, 0, 3, 1, 4)
            q, k = blk.norm(q, k, v)

            # condition — base linear1 + condition-only LoRA on to_q/k/v + proj_mlp
            c_in = apply_mod(blk.pre_norm(cond), 1 + cmod.scale, cmod.shift)
            clin = blk.linear1(c_in)
            cqkv = torch.cat([clin[..., :hs] + zl(c_in, ".attn.to_q"),
                              clin[..., hs:2 * hs] + zl(c_in, ".attn.to_k"),
                              clin[..., 2 * hs:3 * hs] + zl(c_in, ".attn.to_v")], dim=-1)
            cmlp_in = clin[..., 3 * hs:] + zl(c_in, ".proj_mlp")
            cq, ck, cv = cqkv.view(cond.shape[0], cond.shape[1], 3, heads, -1).permute(2, 0, 3, 1, 4)
            cq, ck = blk.norm(cq, ck, cv)

            n_noncond = x.shape[1]
            attn = union_attn([q, cq], [k, ck], [v, cv], pe, pe_cond, st["mask"])
            sa, ca = attn[:, :n_noncond], attn[:, n_noncond:]

            out = blk.linear2(torch.cat([sa, blk.mlp_act(mlp)], dim=2))
            x = x + apply_mod(out, mod.gate, None)

            c_cat = torch.cat([ca, blk.mlp_act(cmlp_in)], dim=2)
            cout = blk.linear2(c_cat) + zl(c_cat, ".proj_out")
            cond = cond + apply_mod(cout, cmod.gate, None)

            st["cond"] = cond
            return {"img": x}
        return patch

    for i in range(n_double):
        m.set_model_patch_replace(make_double(i), "dit", "double_block", i)
    for i in range(len(dm.single_blocks)):
        m.set_model_patch_replace(make_single(i), "dit", "single_block", i)
    return m


# --------------------------------------------------------------------------- #
# Node
# --------------------------------------------------------------------------- #
class ASASRApplyConditioning(io.ComfyNode):
    DESCRIPTION = (
        "Apply ASASR super-resolution conditioning to a native Flux MODEL. "
        "Encodes the low-res image and injects it as OminiControl 'sr' condition "
        "tokens (overlaid, clean-t) into every Flux block, with the ASASR SR+DPO "
        "LoRAs applied ONLY to the condition branch. Use flux1-dev; do NOT also "
        "load these LoRAs with a global LoraLoader. Outputs the patched MODEL and "
        "a matching empty LATENT to sample from (empty prompt, guidance ~3.5)."
    )

    @classmethod
    def define_schema(cls):
        loras = folder_paths.get_filename_list("loras")
        return io.Schema(
            node_id="ASASRApplyConditioning",
            display_name="ASASR Apply Conditioning (sr)",
            category="ASASR",
            inputs=[
                io.Model.Input("model", tooltip="Native flux1-dev MODEL (UNETLoader). No global LoRA."),
                io.Vae.Input("vae", tooltip="Flux VAE (ae.safetensors)."),
                io.Image.Input("image", tooltip="Low-res image to super-resolve."),
                io.Combo.Input("sr_lora", options=loras, tooltip="ASASR SR LoRA (models/loras/ASASR/asasr_sr_lora_v2.safetensors)."),
                io.Combo.Input("dpo_lora", options=loras, tooltip="ASASR DPO LoRA (models/loras/ASASR/asasr_dpo_lora.safetensors)."),
                io.Float.Input("sr_scale", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Float.Input("dpo_scale", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Int.Input("width", default=512, min=256, max=2048, step=16, tooltip="Target output width (ASASR trained at 512)."),
                io.Int.Input("height", default=512, min=256, max=2048, step=16, tooltip="Target output height."),
                io.Float.Input("condition_scale", default=1.0, min=0.1, max=4.0, step=0.05, tooltip="ASASR c_factor: >1 strengthens the condition's attention influence."),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.Latent.Output(display_name="latent"),
            ],
        )

    @classmethod
    def execute(cls, model, vae, image, sr_lora, dpo_lora, sr_scale, dpo_scale, width, height, condition_scale):
        # 1. low-res -> target-size pixels -> VAE latent -> same scaling as the sampling latent
        lr = _prep_lr(image, width, height)
        z = vae.encode(lr[:, :, :, :3])
        if hasattr(model.model, "process_latent_in"):
            z = model.model.process_latent_in(z)
        else:
            z = model.model.latent_format.process_in(z)

        # 2. load the two ASASR LoRAs (condition-branch only)
        sr_path = folder_paths.get_full_path("loras", sr_lora)
        dpo_path = folder_paths.get_full_path("loras", dpo_lora)
        lora = _merge_loras([(sr_path, sr_scale), (dpo_path, dpo_scale)])
        if not lora:
            raise RuntimeError(f"No LoRA deltas loaded from {sr_lora!r}/{dpo_lora!r} — are these the ASASR LoRAs?")

        # 3. patch the model
        patched = apply_asasr_conditioning(model, z, lora, float(condition_scale))

        # 4. empty latent to sample from (matches the condition grid)
        latent = {"samples": torch.zeros([1, 16, height // 8, width // 8])}
        return io.NodeOutput(patched, latent)
