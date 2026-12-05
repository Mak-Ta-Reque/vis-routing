"""V1 (text-preserving redirect) for the eager attention of Qwen3-VL. For steered heads of steered layers, per query row:
logits z over keys (causal mask included). Image keys I = [s0,s1). bias b_k = +beta on target keys, -beta on other image keys with region>=0, 0 elsewhere.
New logits on image keys: z_k + b_k - LSE_I(z+b) + LSE_I(z); text/other keys unchanged. Then softmax over all keys keeps (i) total image mass and (ii) every non-image weight identical to the unsteered run;
rows that see no image key (before the image) are unchanged. Computed in float32."""
import torch

def v1_transform(z, img_slice, b_img):
    """z: (B,H,Q,K) float32 logits incl. mask. img_slice: (s0,s1). b_img: (s1-s0,) float32. returns new logits."""
    s0, s1 = img_slice; zi = z[..., s0:s1]; bs = b_img - b_img.max()          # shifted bias (<= 0): same result, no 1e4-sized float32 sums
    lse_u = torch.logsumexp(zi, dim=-1, keepdim=True); lse_b = torch.logsumexp(zi + bs, dim=-1, keepdim=True)
    tg = (b_img == b_img.max()); lse_t = torch.logsumexp(zi.masked_fill(~tg, float('-inf')), dim=-1, keepdim=True)
    valid = (lse_u > -1e30) & (lse_t > -1e30)   # row sees at least one boosted key (else the shifts are uniform and the row is unchanged)
    delta = torch.where(valid, lse_u - lse_b, torch.zeros_like(lse_u)); bsx = torch.where(valid, bs.expand_as(zi), torch.zeros_like(zi))
    out = z.clone(); out[..., s0:s1] = zi + bsx + delta
    return out

TEXT_PRESERVE = {}      # id(module) -> dict(heads=LongTensor, img=(s0,s1), b=Tensor)
_ORIG = {}

def install(mod):
    if "f" in _ORIG: return
    _ORIG["f"] = mod.eager_attention_forward; _ORIG["mod"] = mod
    orig = mod.eager_attention_forward
    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        cfg = TEXT_PRESERVE.get(id(module))
        if cfg is None: return orig(module, query, key, value, attention_mask, scaling, dropout, **kw)
        key_states = mod.repeat_kv(key, module.num_key_value_groups); value_states = mod.repeat_kv(value, module.num_key_value_groups)
        w = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None: w = w + attention_mask
        probs = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32)
        h = cfg["heads"]; z = w.index_select(1, h).float()
        probs[:, h] = torch.softmax(v1_transform(z, cfg["img"], cfg["b"]), dim=-1)
        probs = probs.to(query.dtype); out = torch.matmul(probs, value_states).transpose(1, 2).contiguous()
        return out, probs
    mod.eager_attention_forward = patched

def uninstall():
    if "f" in _ORIG: _ORIG["mod"].eager_attention_forward = _ORIG.pop("f"); _ORIG.pop("mod"); TEXT_PRESERVE.clear()

if __name__ == "__main__":      # toy check on CPU
    torch.manual_seed(0); B, H, Q, K = 1, 3, 12, 12; s0, s1 = 4, 9
    z = torch.randn(B, H, Q, K) * 3; causal = torch.triu(torch.full((Q, K), -3.4e38), 1); z = z + causal
    b = torch.zeros(s1 - s0); b[1:3] = 1e4; b[3:] = -1e4; b[0] = -1e4
    p0 = torch.softmax(z, -1); p1 = torch.softmax(v1_transform(z, (s0, s1), b), -1)
    nonimg = torch.ones(K, dtype=torch.bool); nonimg[s0:s1] = False
    print("max |non-image weight change|:", (p1[..., nonimg] - p0[..., nonimg]).abs().max().item())
    print("max |image mass change|:", (p1[..., s0:s1].sum(-1) - p0[..., s0:s1].sum(-1)).abs().max().item())
    rows_after = p0[..., s0:s1].sum(-1) > 0
    tgt_mass = p1[..., s0 + 1:s0 + 3].sum(-1); print("target share of image mass (rows after the image), min:", (tgt_mass / p1[..., s0:s1].sum(-1).clamp_min(1e-12))[rows_after].min().item())
