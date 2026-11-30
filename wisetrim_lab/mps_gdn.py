"""Autograd-safe Metal kernels & MPS inference optimizations for Qwen3.5 / Qwen3-Next on Apple Silicon:
- `gdn_recurrent`: drop-in replacement for transformers' reference PyTorch GDN fallback (inference only; autograd falls back).
- `causal_conv1d_silu_bt`: register-sliding-window causal depthwise conv1d (k=4) + SiLU directly in [B, T, C] bf16.
- `gdn_recurrent_bf16_fused`: 4-token SRAM-batched threadgroup-shared GDN recurrence directly on [B, T, C] bf16
  (zero transposes, zero fp32 copies, B=1 broadcast read-only prefix state).
- `rms_norm_bf16`, `rms_norm_gated_bf16`, `add_rms_norm_bf16`: fused fp32 RMSNorm kernels in bfloat16.
- `swiglu_fused_bf16`: fused SiLU(gate) * up reading [N, 2*I] directly from fused gate_up_proj.
- `fuse_model(backbone)` / `unfuse_model(backbone)`: fuses GDN in_proj_qkv/z/b/a, Attn q/k/v, and MLP gate/up
  for MPS bf16 inference (automatically falls back to unfused forward when autograd is enabled).
- `PrefixState` & `run_with_prefix(...)`: zero-copy prefix replay + last-token-only final block optimization.

Auto-installed on MPS by `capture.load_lm` unless `WISETRIM_MPS_KERNEL=0`.
"""
import os
import types

import torch
import torch.nn.functional as F

from .capture import stamp

DK = DV = 128
SRC = """
#include <metal_stdlib>
using namespace metal;
constant uint DK = 128;
constant uint DV = 128;
constant uint SPLIT = 8;
constant uint PER = DK / SPLIT;
constant uint GDN_STEP = 4;

// 1. General float32 drop-in GDN kernel (keeps backward compatibility with gdn_mps API).
kernel void gdn_recurrent(device const float* q    [[buffer(0)]],
                          device const float* k    [[buffer(1)]],
                          device const float* v    [[buffer(2)]],
                          device const float* g    [[buffer(3)]],
                          device const float* beta [[buffer(4)]],
                          device float* S          [[buffer(5)]],
                          device float* o          [[buffer(6)]],
                          device const int* meta   [[buffer(7)]],
                          uint tid [[thread_position_in_grid]]) {
    const uint T = uint(meta[0]);
    const bool l2 = meta[1] != 0;
    const uint p = tid % SPLIT;
    const uint dv = (tid / SPLIT) % DV;
    const uint bh = tid / (SPLIT * DV);
    device const float* qb = q + bh * T * DK + p * PER;
    device const float* kb = k + bh * T * DK + p * PER;
    device const float* vb = v + bh * T * DV;
    device float* ob = o + bh * T * DV;
    device float* Sb = S + bh * DK * DV + p * PER * DV;
    const float scale = rsqrt(float(DK));
    float s[PER];
    for (uint i = 0; i < PER; i++) s[i] = Sb[i * DV + dv];
    for (uint t = 0; t < T; t++) {
        const float dec = exp(g[bh * T + t]);
        const float bt = beta[bh * T + t];
        device const float* kt = kb + t * DK;
        device const float* qt = qb + t * DK;
        float kk[PER], qq[PER];
        float kn = 0.0f, qn = 0.0f;
        for (uint i = 0; i < PER; i++) { kk[i] = kt[i]; qq[i] = qt[i]; kn += kk[i] * kk[i]; qn += qq[i] * qq[i]; }
        if (l2) {
            for (uint off = SPLIT / 2; off > 0; off >>= 1) { kn += simd_shuffle_xor(kn, off); qn += simd_shuffle_xor(qn, off); }
            const float ki = rsqrt(kn + 1e-6f), qi = rsqrt(qn + 1e-6f) * scale;
            for (uint i = 0; i < PER; i++) { kk[i] *= ki; qq[i] *= qi; }
        } else {
            for (uint i = 0; i < PER; i++) qq[i] *= scale;
        }
        float mem = 0.0f;
        for (uint i = 0; i < PER; i++) { s[i] *= dec; mem += s[i] * kk[i]; }
        for (uint off = SPLIT / 2; off > 0; off >>= 1) mem += simd_shuffle_xor(mem, off);
        const float delta = (vb[t * DV + dv] - mem) * bt;
        float out = 0.0f;
        for (uint i = 0; i < PER; i++) { s[i] += kk[i] * delta; out += s[i] * qq[i]; }
        for (uint off = SPLIT / 2; off > 0; off >>= 1) out += simd_shuffle_xor(out, off);
        if (p == 0) ob[t * DV + dv] = out;
    }
    for (uint i = 0; i < PER; i++) Sb[i * DV + dv] = s[i];
}

// 2. Sliding-window causal depthwise conv1d (k=4) + SiLU: 1 thread per (b, c) walks t=0..T-1 in registers.
kernel void causal_conv1d_silu_bt(device const bfloat* x         [[buffer(0)]],
                                  device const bfloat* w         [[buffer(1)]],
                                  device const bfloat* state_in  [[buffer(2)]],
                                  device bfloat* y               [[buffer(3)]],
                                  device bfloat* state_out       [[buffer(4)]],
                                  device const int* meta         [[buffer(5)]],
                                  uint tid [[thread_position_in_grid]]) {
    const uint B = uint(meta[0]);
    const uint T = uint(meta[1]);
    const uint C = uint(meta[2]);
    const uint SX = uint(meta[3]);
    const uint flags = uint(meta[4]);
    if (tid >= B * C) return;
    const uint c = tid % C;
    const uint b = tid / C;
    const bool has_state = (flags & 1u) != 0u;
    const bool bcast_state = (flags & 2u) != 0u;
    const bool save_state = (flags & 4u) != 0u;
    const uint b_st = bcast_state ? 0u : b;

    device const bfloat* wc = w + c * 4u;
    const float w0 = float(wc[0]), w1 = float(wc[1]), w2 = float(wc[2]), w3 = float(wc[3]);
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
    if (has_state) {
        device const bfloat* st_in = state_in + (b_st * C + c) * 3u;
        x0 = float(st_in[0]); x1 = float(st_in[1]); x2 = float(st_in[2]);
    }
    const uint x_base = b * T * SX + c;
    const uint y_base = b * T * C + c;
    for (uint t = 0; t < T; t++) {
        const float x3 = float(x[x_base + t * SX]);
        const float acc = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        y[y_base + t * C] = bfloat(acc / (1.0f + exp(-acc)));
        x0 = x1; x1 = x2; x2 = x3;
    }
    if (save_state) {
        device bfloat* st_out = state_out + (b * C + c) * 3u;
        st_out[0] = bfloat(x0);
        st_out[1] = bfloat(x1);
        st_out[2] = bfloat(x2);
    }
}

// 3. Threadgroup-shared 4-token-batched GDN recurrence in bfloat16.
kernel void gdn_recurrent_bf16_fused(device const bfloat* qkv       [[buffer(0)]],
                                     device const bfloat* ba        [[buffer(1)]],
                                     device const float* A_neg_exp  [[buffer(2)]],
                                     device const float* dt_bias    [[buffer(3)]],
                                     device const float* S_in       [[buffer(4)]],
                                     device float* S_out            [[buffer(5)]],
                                     device bfloat* o               [[buffer(6)]],
                                     device const int* meta         [[buffer(7)]],
                                     uint ltid [[thread_position_in_threadgroup]],
                                     uint tgid [[threadgroup_position_in_grid]]) {
    const uint T = uint(meta[1]);
    const uint H = uint(meta[2]);
    const uint SBA = uint(meta[3]);
    const uint BOFF = uint(meta[4]);
    const uint AOFF = uint(meta[5]);
    const uint flags = uint(meta[6]);
    const bool has_init = (flags & 1u) != 0u;
    const bool bcast_init = (flags & 2u) != 0u;
    const bool save_state = (flags & 4u) != 0u;

    const uint dv_tile = tgid & 3u;
    const uint bh = tgid >> 2u;
    const uint b = bh / H;
    const uint h = bh % H;
    const uint p = ltid & 7u;
    const uint dv = dv_tile * 32u + (ltid >> 3u);
    const uint HD = H * DK;
    const uint C3 = 3u * HD;
    const float scale = rsqrt(float(DK));
    const float a_neg = A_neg_exp[h];
    const float dt_b = dt_bias[h];

    threadgroup float sq[GDN_STEP][DK];
    threadgroup float sk[GDN_STEP][DK];
    threadgroup float tg_dec[GDN_STEP];
    threadgroup float tg_bt[GDN_STEP];
    threadgroup float tg_kn[GDN_STEP][4];
    threadgroup float tg_qn[GDN_STEP][4];

    float s[PER];
    if (has_init) {
        const uint bh_in = bcast_init ? h : bh;
        device const float* Sb_in = S_in + bh_in * DK * DV + p * PER * DV;
        for (uint i = 0; i < PER; i++) s[i] = Sb_in[i * DV + dv];
    } else {
        for (uint i = 0; i < PER; i++) s[i] = 0.0f;
    }

    const uint v_base = 2u * HD + h * DV + dv;
    const uint o_base = h * DV + dv;
    const uint base_p = p * PER;

    for (uint t0 = 0; t0 < T; t0 += GDN_STEP) {
        const uint nstep = min(GDN_STEP, T - t0);
        for (uint j = 0; j < nstep; j++) {
            const uint bt_idx = b * T + (t0 + j);
            device const bfloat* row = qkv + bt_idx * C3;
            if (ltid < DK) {
                float qv = float(row[h * DK + ltid]);
                sq[j][ltid] = qv;
                float qsum = simd_sum(qv * qv);
                if ((ltid & 31u) == 0u) tg_qn[j][ltid >> 5u] = qsum;
            } else {
                uint kidx = ltid - DK;
                float kv = float(row[HD + h * DK + kidx]);
                sk[j][kidx] = kv;
                float ksum = simd_sum(kv * kv);
                if ((kidx & 31u) == 0u) tg_kn[j][kidx >> 5u] = ksum;
            }
        }
        if (ltid < nstep) {
            const uint bt_idx = b * T + (t0 + ltid);
            const float b_raw = float(ba[bt_idx * SBA + BOFF + h]);
            const float a_raw = float(ba[bt_idx * SBA + AOFF + h]) + dt_b;
            tg_bt[ltid] = 1.0f / (1.0f + exp(-b_raw));
            const float sp = (a_raw > 20.0f) ? a_raw : log(1.0f + exp(a_raw));
            tg_dec[ltid] = exp(a_neg * sp);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < nstep; j++) {
            const uint bt_idx = b * T + (t0 + j);
            const float qi = rsqrt(tg_qn[j][0] + tg_qn[j][1] + tg_qn[j][2] + tg_qn[j][3] + 1e-6f) * scale;
            const float ki = rsqrt(tg_kn[j][0] + tg_kn[j][1] + tg_kn[j][2] + tg_kn[j][3] + 1e-6f);
            const float dec = tg_dec[j];
            const float bt = tg_bt[j];

            float k_reg[PER];
            float mem = 0.0f;
            for (uint i = 0; i < PER; i++) {
                float kv = sk[j][base_p + i] * ki;
                k_reg[i] = kv;
                s[i] *= dec;
                mem += s[i] * kv;
            }
            for (uint off = SPLIT / 2; off > 0; off >>= 1) mem += simd_shuffle_xor(mem, off);
            const float delta = (float(qkv[bt_idx * C3 + v_base]) - mem) * bt;
            float out = 0.0f;
            for (uint i = 0; i < PER; i++) {
                s[i] += k_reg[i] * delta;
                out += s[i] * (sq[j][base_p + i] * qi);
            }
            for (uint off = SPLIT / 2; off > 0; off >>= 1) out += simd_shuffle_xor(out, off);
            if (p == 0) o[bt_idx * HD + o_base] = bfloat(out);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (save_state) {
        device float* Sb_out = S_out + bh * DK * DV + p * PER * DV;
        for (uint i = 0; i < PER; i++) Sb_out[i * DV + dv] = s[i];
    }
}

// 4. Fused RMSNormGated in bfloat16 reading strided z directly from in_proj_all.
kernel void rms_norm_gated_bf16(device const bfloat* x   [[buffer(0)]],
                                device const bfloat* z   [[buffer(1)]],
                                device const bfloat* w   [[buffer(2)]],
                                device bfloat* y         [[buffer(3)]],
                                device const int* meta   [[buffer(4)]],
                                device const float* eps  [[buffer(5)]],
                                uint tid [[thread_position_in_grid]]) {
    const uint N = uint(meta[0]);
    const uint H = uint(meta[1]);
    const uint SZ = uint(meta[2]);
    const uint ZOFF = uint(meta[3]);
    const uint lane = tid & 31u;
    const uint row = tid >> 5u;
    if (row >= N) return;
    const uint bt = row / H;
    const uint h = row % H;
    device const bfloat* xr = x + row * 128u;
    device const bfloat* zr = z + bt * SZ + ZOFF + h * 128u;
    device bfloat* yr = y + row * 128u;
    float xv[4];
    float ss = 0.0f;
    for (uint i = 0; i < 4; i++) {
        uint idx = lane * 4u + i;
        float v = float(xr[idx]);
        xv[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / 128.0f + eps[0]);
    for (uint i = 0; i < 4; i++) {
        uint idx = lane * 4u + i;
        float zv = float(zr[idx]);
        float gz = zv / (1.0f + exp(-zv));
        float hnorm = float(bfloat(xv[i] * inv)) * float(w[idx]);
        yr[idx] = bfloat(hnorm * gz);
    }
}

// 5. Fused SwiGLU reading concatenated [N, 2*I] from gate_up_proj -> [N, I] bfloat16.
kernel void swiglu_fused_bf16(device const bfloat* gu  [[buffer(0)]],
                              device bfloat* y         [[buffer(1)]],
                              device const int* meta   [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
    const uint N = uint(meta[0]);
    const uint I = uint(meta[1]);
    if (tid >= N * I) return;
    const uint i = tid % I;
    const uint n = tid / I;
    const float g = float(gu[n * 2u * I + i]);
    const float u = float(gu[n * 2u * I + I + i]);
    y[tid] = bfloat((g / (1.0f + exp(-g))) * u);
}

// 6. Fused Qwen3_5 RMSNorm in bfloat16 (any D multiple of 32, 1 simdgroup per row).
kernel void rms_norm_bf16(device const bfloat* x  [[buffer(0)]],
                          device const float* w   [[buffer(1)]],
                          device bfloat* y        [[buffer(2)]],
                          device const int* meta  [[buffer(3)]],
                          device const float* eps [[buffer(4)]],
                          uint tid [[thread_position_in_grid]]) {
    const uint N = uint(meta[0]);
    const uint D = uint(meta[1]);
    const uint lane = tid & 31u;
    const uint row = tid >> 5u;
    if (row >= N) return;
    device const bfloat* xr = x + row * D;
    device bfloat* yr = y + row * D;
    float ss = 0.0f;
    for (uint i = lane; i < D; i += 32u) {
        float v = float(xr[i]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / float(D) + eps[0]);
    for (uint i = lane; i < D; i += 32u) {
        yr[i] = bfloat(float(xr[i]) * inv * w[i]);
    }
}

// 7. Fused Residual Add + RMSNorm in bfloat16: h[i] += delta[i]; y[i] = rms_norm(h)[i] in ONE pass.
kernel void add_rms_norm_bf16(device bfloat* h          [[buffer(0)]],
                              device const bfloat* d    [[buffer(1)]],
                              device const float* w     [[buffer(2)]],
                              device bfloat* y          [[buffer(3)]],
                              device const int* meta    [[buffer(4)]],
                              device const float* eps   [[buffer(5)]],
                              uint tid [[thread_position_in_grid]]) {
    const uint N = uint(meta[0]);
    const uint D = uint(meta[1]);
    const uint lane = tid & 31u;
    const uint row = tid >> 5u;
    if (row >= N) return;
    device bfloat* hr = h + row * D;
    device const bfloat* dr = d + row * D;
    device bfloat* yr = y + row * D;
    float ss = 0.0f;
    for (uint i = lane; i < D; i += 32u) {
        float v = float(hr[i]) + float(dr[i]);
        hr[i] = bfloat(v);
        float vb = float(bfloat(v));
        ss += vb * vb;
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / float(D) + eps[0]);
    for (uint i = lane; i < D; i += 32u) {
        yr[i] = bfloat(float(hr[i]) * inv * w[i]);
    }
}
"""
_LIB = None
_META = {}
_DUMMY_F32 = {}
_DUMMY_BF16 = {}
_MASK_CACHE = {}
_PE_CACHE = {}
_INSTALLED = False


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(SRC)
    return _LIB


def _meta(key, vals, device):
    m = _META.get(key)
    if m is None:
        if len(_META) > 2048:
            _META.clear()
        m = _META[key] = torch.tensor(vals, dtype=torch.int32, device=device)
    return m


def _dummy(store, dtype, device):
    t = store.get(device)
    if t is None:
        t = store[device] = torch.zeros(1, dtype=dtype, device=device)
    return t


def gdn_mps(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
    """Drop-in Metal kernel for torch_chunk_gated_delta_rule / torch_recurrent_gated_delta_rule (inference only)."""
    dtype = query.dtype
    B, T, H, dk = key.shape
    dv = value.shape[-1]
    assert dk == DK and dv == DV, (dk, dv)
    q, k, v, b_, d_ = [x.transpose(1, 2).contiguous().float() for x in (query, key, value, beta, g)]
    S = torch.zeros(B * H, DK, DV, dtype=torch.float32, device=q.device) if initial_state is None else initial_state.to(torch.float32).reshape(B * H, DK, DV).contiguous().clone()
    o = torch.empty(B * H, T, DV, dtype=torch.float32, device=q.device)
    meta = _meta(("gdn", T, int(use_qk_l2norm_in_kernel), q.device), [T, int(use_qk_l2norm_in_kernel)], q.device)
    _lib().gdn_recurrent(q.view(B * H, T, DK), k.view(B * H, T, DK), v.view(B * H, T, DV), d_.view(B * H, T),
                         b_.view(B * H, T), S, o, meta, threads=[B * H * DV * 8, 1, 1], group_size=[DV * 8 // 4, 1, 1])
    out = o.view(B, H, T, DV).transpose(1, 2).contiguous().to(dtype)
    return out, (S.view(B, H, DK, DV) if output_final_state else None)


def _rms_forward(self, x):
    if x.device.type == "mps" and x.dtype == torch.bfloat16 and not torch.is_grad_enabled() and x.is_contiguous() and (x.shape[-1] % 32 == 0):
        w, eps = _rms_params(self, x.device)
        D = x.shape[-1]
        N = x.numel() // D
        y = torch.empty_like(x)
        meta = _meta(("rmsn", N, D, x.device), [N, D], x.device)
        _lib().rms_norm_bf16(x, w, y, meta, eps, threads=[N * 32, 1, 1], group_size=[256, 1, 1])
        return y
    return F.rms_norm(x.float(), (x.shape[-1],), weight=1.0 + self.weight.float(), eps=self.eps).type_as(x)


def _gated_forward(self, hidden_states, gate):
    h = F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), eps=self.variance_epsilon)
    h = self.weight * h.to(hidden_states.dtype)
    return (h * F.silu(gate.float())).to(hidden_states.dtype)


class PrefixState:
    """Read-only prefix cache for zero-copy B=1 broadcast across any batch size B."""
    __slots__ = ("length", "conv_states", "recurrent_states", "kv_states")

    def __init__(self, length, conv_states, recurrent_states, kv_states):
        self.length = length
        self.conv_states = conv_states
        self.recurrent_states = recurrent_states
        self.kv_states = kv_states


def _fused_gdn_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    if (
        attention_mask is not None
        or hidden_states.device.type != "mps"
        or hidden_states.dtype != torch.bfloat16
        or torch.is_grad_enabled()
        or (cache is not None and not isinstance(cache, PrefixState))
    ):
        return self._orig_forward(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    B, T, _ = hidden_states.shape
    dev = hidden_states.device
    C = self._qkv_dim
    H = self.num_v_heads
    proj = F.linear(hidden_states, _fused(self, "_in_proj_all_w", (self.in_proj_qkv.weight, self.in_proj_z.weight, self.in_proj_b.weight, self.in_proj_a.weight)))
    SX = proj.shape[-1]

    record_prefix = kwargs.get("record_prefix")
    has_prefix = isinstance(cache, PrefixState)
    save_state = record_prefix is not None

    if has_prefix:
        st_in = cache.conv_states[self.layer_idx]
        bcast = 1 if st_in.shape[0] == 1 and B > 1 else 0
        c_flags = 1 | (2 if bcast else 0) | (4 if save_state else 0)
    else:
        st_in = _dummy(_DUMMY_BF16, torch.bfloat16, dev)
        c_flags = 4 if save_state else 0
    st_out = torch.empty(B, C, 3, dtype=torch.bfloat16, device=dev) if save_state else _dummy(_DUMMY_BF16, torch.bfloat16, dev)
    qkv = torch.empty(B, T, C, dtype=torch.bfloat16, device=dev)
    c_meta = _meta(("conv", B, T, C, SX, c_flags, dev), [B, T, C, SX, c_flags], dev)
    total_c = B * C
    _lib().causal_conv1d_silu_bt(proj, self._conv_w, st_in, qkv, st_out, c_meta,
                                 threads=[total_c, 1, 1], group_size=[min(256, total_c), 1, 1])

    if has_prefix:
        S_in = cache.recurrent_states[self.layer_idx]
        bcast_s = 1 if S_in.shape[0] == 1 and B > 1 else 0
        g_flags = 1 | (2 if bcast_s else 0) | (4 if save_state else 0)
    else:
        S_in = _dummy(_DUMMY_F32, torch.float32, dev)
        g_flags = 4 if save_state else 0
    S_out = torch.empty(B * H, DK, DV, dtype=torch.float32, device=dev) if save_state else _dummy(_DUMMY_F32, torch.float32, dev)
    gdn_out = torch.empty(B, T, H * DV, dtype=torch.bfloat16, device=dev)
    g_meta = _meta(("gdn_f", B, T, H, SX, self._b_off, self._a_off, g_flags, dev),
                   [B, T, H, SX, self._b_off, self._a_off, g_flags], dev)
    _lib().gdn_recurrent_bf16_fused(qkv, proj, self._A_neg_exp, self._dt_bias_f32, S_in, S_out, gdn_out, g_meta,
                                    threads=[B * H * 4 * 256, 1, 1], group_size=[256, 1, 1])

    if save_state:
        record_prefix.conv_states[self.layer_idx] = st_out
        record_prefix.recurrent_states[self.layer_idx] = S_out.view(B, H, DK, DV)

    N_rows = B * T * H
    norm_out = torch.empty(B, T, H * DV, dtype=torch.bfloat16, device=dev)
    n_meta = _meta(("rng", N_rows, H, SX, self._z_off, dev), [N_rows, H, SX, self._z_off], dev)
    _lib().rms_norm_gated_bf16(gdn_out, proj, self._norm_w_bf16, norm_out, n_meta, self._norm_eps,
                               threads=[N_rows * 32, 1, 1], group_size=[256, 1, 1])
    return self.out_proj(norm_out)


def _fused_mlp_forward(self, x):
    if x.device.type != "mps" or x.dtype != torch.bfloat16 or torch.is_grad_enabled():
        return self._orig_forward(x)
    gu = F.linear(x, _fused(self, "_gate_up_w", (self.gate_proj.weight, self.up_proj.weight)))
    I = gu.shape[-1] // 2  # read from the weights: widen and narrow change it after fusing
    N = gu.numel() // (2 * I)
    mid = torch.empty(*x.shape[:-1], I, dtype=torch.bfloat16, device=x.device)
    meta = _meta(("swiglu", N, I, x.device), [N, I], x.device)
    _lib().swiglu_fused_bf16(gu, mid, meta, threads=[N * I, 1, 1], group_size=[256, 1, 1])
    return self.down_proj(mid)


def _fused(mod, attr, parts):
    """The stacked copy `attr` of the weights `parts`, built again when one of them was written in place or replaced
    since (`capture.stamp`): an edit made after fuse_model (a graft, a write, a merge, widen) is used, where it was
    silently ignored before."""
    v = tuple(stamp(p) for p in parts)
    if None in v or getattr(mod, attr + "_v", None) != v:
        setattr(mod, attr, torch.cat([p.detach() for p in parts], dim=0).contiguous())
        setattr(mod, attr + "_v", v)
    return getattr(mod, attr)


def fuse_model(model):
    """Fuse GDN input projections + Metal conv/GDN/norm, Attn qkv_proj, and MLP gate+up + Metal SwiGLU for MPS bf16.

    The stacked projection weights follow edits (`_fused`). The GDN's small copies (conv, decay, dt bias, norm weight)
    do not, and a PrefixState holds activations of the weights it was made with: call `unfuse_model(model)` before an
    edit that writes those, such as a whole-model merge, and rebuild any prefix after an edit.
    """
    layers = model.model.layers if hasattr(model, "model") else model.layers
    fused_gdn = fused_mlp = fused_attn = 0
    for layer in layers:
        if hasattr(layer, "linear_attn"):
            la = layer.linear_attn
            if (
                not hasattr(la, "_orig_forward")
                and getattr(la, "conv_kernel_size", None) == 4
                and getattr(la.conv1d, "bias", None) is None
                and getattr(la, "head_k_dim", None) == DK
                and getattr(la, "head_v_dim", None) == DV
                and getattr(la, "num_k_heads", None) == getattr(la, "num_v_heads", None)
                and la.in_proj_qkv.weight.dtype == torch.bfloat16
                and la.in_proj_qkv.weight.device.type == "mps"
            ):
                dev = la.in_proj_qkv.weight.device
                la._qkv_dim = la.in_proj_qkv.weight.shape[0]
                la._z_off = la._qkv_dim
                la._b_off = la._z_off + la.in_proj_z.weight.shape[0]
                la._a_off = la._b_off + la.in_proj_b.weight.shape[0]
                _fused(la, "_in_proj_all_w", (la.in_proj_qkv.weight, la.in_proj_z.weight, la.in_proj_b.weight, la.in_proj_a.weight))
                la._conv_w = la.conv1d.weight.detach().squeeze(1).contiguous()
                la._A_neg_exp = (-la.A_log.detach().float().exp()).contiguous().to(dev)
                la._dt_bias_f32 = la.dt_bias.detach().float().contiguous().to(dev)
                la._norm_w_bf16 = la.norm.weight.detach().to(torch.bfloat16).contiguous().to(dev)
                la._norm_eps = torch.tensor([float(la.norm.variance_epsilon)], dtype=torch.float32, device=dev)
                la._orig_forward = la.forward
                la.forward = types.MethodType(_fused_gdn_forward, la)
                fused_gdn += 1
        if hasattr(layer, "self_attn"):
            sa = layer.self_attn
            if (
                not hasattr(sa, "_qkv_w")
                and getattr(sa.q_proj, "bias", None) is None
                and getattr(sa.k_proj, "bias", None) is None
                and getattr(sa.v_proj, "bias", None) is None
                and sa.q_proj.weight.dtype == torch.bfloat16
                and sa.q_proj.weight.device.type == "mps"
            ):
                sa._q_dim = sa.q_proj.weight.shape[0]
                sa._k_dim = sa.k_proj.weight.shape[0]
                sa._v_dim = sa.v_proj.weight.shape[0]
                _fused(sa, "_qkv_w", (sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight))
                fused_attn += 1
        if hasattr(layer, "mlp"):
            mlp = layer.mlp
            if (
                not hasattr(mlp, "_orig_forward")
                and hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj")
                and getattr(mlp.gate_proj, "bias", None) is None
                and getattr(mlp.up_proj, "bias", None) is None
                and mlp.gate_proj.weight.dtype == torch.bfloat16
                and mlp.gate_proj.weight.device.type == "mps"
            ):
                _fused(mlp, "_gate_up_w", (mlp.gate_proj.weight, mlp.up_proj.weight))
                mlp._orig_forward = mlp.forward
                mlp.forward = types.MethodType(_fused_mlp_forward, mlp)
                fused_mlp += 1
    return fused_gdn, fused_mlp, fused_attn


def unfuse_model(model):
    """Restore original unfused forward methods and drop cached fused weight copies."""
    layers = model.model.layers if hasattr(model, "model") else model.layers
    for layer in layers:
        if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "_orig_forward"):
            la = layer.linear_attn
            la.forward = la._orig_forward
            for attr in ("_orig_forward", "_in_proj_all_w", "_in_proj_all_w_v", "_conv_w", "_A_neg_exp", "_dt_bias_f32",
                         "_norm_w_bf16", "_norm_eps", "_qkv_dim", "_z_off", "_b_off", "_a_off"):
                if hasattr(la, attr):
                    delattr(la, attr)
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "_qkv_w"):
            sa = layer.self_attn
            for attr in ("_qkv_w", "_qkv_w_v", "_q_dim", "_k_dim", "_v_dim"):
                if hasattr(sa, attr):
                    delattr(sa, attr)
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "_orig_forward"):
            mlp = layer.mlp
            mlp.forward = mlp._orig_forward
            for attr in ("_orig_forward", "_gate_up_w", "_gate_up_w_v"):
                if hasattr(mlp, attr):
                    delattr(mlp, attr)


def _rms_params(mod, device):
    w, k = getattr(mod, "_w_plus_one", None), stamp(mod.weight)  # a merge writes norm weights: the copy must follow
    if w is None or w.device != device or k is None or getattr(mod, "_w_plus_one_v", None) != k:
        w = (1.0 + mod.weight.detach().float()).contiguous().to(device)
        if not torch.is_grad_enabled():
            mod._w_plus_one, mod._w_plus_one_v = w, k
    eps = getattr(mod, "_eps_buf", None)
    if eps is None or eps.device != device:
        eps = mod._eps_buf = torch.tensor([float(mod.eps)], dtype=torch.float32, device=device)
    return w, eps


def _add_rms_norm(h, delta, norm_mod):
    if h.device.type == "mps" and h.dtype == torch.bfloat16 and h.is_contiguous() and delta.is_contiguous() and (h.shape[-1] % 32 == 0):
        D = h.shape[-1]
        N = h.numel() // D
        w, eps = _rms_params(norm_mod, h.device)
        y = torch.empty_like(h)
        meta = _meta(("add_rmsn", N, D, h.device), [N, D], h.device)
        _lib().add_rms_norm_bf16(h, delta, w, y, meta, eps, threads=[N * 32, 1, 1], group_size=[256, 1, 1])
        return h, y
    h = h + delta
    return h, norm_mod(h)


def _causal_mask(T, p_len, dtype, device):
    key = (T, p_len, dtype, device)
    m = _MASK_CACHE.get(key)
    if m is None:
        if len(_MASK_CACHE) > 256:
            _MASK_CACHE.clear()
        q_pos = torch.arange(T, device=device).unsqueeze(1)
        k_pos = torch.arange(p_len + T, device=device).unsqueeze(0)
        allowed = k_pos <= (p_len + q_pos)
        m = _MASK_CACHE[key] = torch.where(allowed, torch.zeros((), dtype=dtype, device=device), torch.finfo(dtype).min).view(1, 1, T, p_len + T)
    return m


def _rotary(backbone, h, p_len, T, device):
    key = (id(backbone), p_len, T, h.dtype, device)
    pe = _PE_CACHE.get(key)
    if pe is None:
        if len(_PE_CACHE) > 256:
            _PE_CACHE.clear()
        pos = torch.arange(p_len, p_len + T, device=device, dtype=torch.long).unsqueeze(0)
        pe = _PE_CACHE[key] = backbone.rotary_emb(h[:1], pos)
    return pe


def run_with_prefix(backbone, input_ids, prefix=None, record=False, ends=None):
    """Run Qwen3_5TextModel with optional read-only zero-copy PrefixState and last-token-only final block."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, ALL_ATTENTION_FUNCTIONS, eager_attention_forward
    B, T = input_ids.shape
    dev = input_ids.device
    p_len = prefix.length if prefix is not None else 0
    rec = PrefixState(T, {}, {}, {}) if record else None

    h = backbone.embed_tokens(input_ids)
    pe = _rotary(backbone, h, p_len, T, dev)
    attn_mask = _causal_mask(T, p_len, h.dtype, dev) if p_len > 0 else None
    n_layers = len(backbone.layers)
    ar = torch.arange(B, device=dev) if ends is not None else None
    h_norm = backbone.layers[0].input_layernorm(h)

    for idx, layer in enumerate(backbone.layers):
        is_last_opt = (idx == n_layers - 1) and (ends is not None) and (not record) and hasattr(layer, "self_attn")
        if is_last_opt:
            attn = layer.self_attn
            h_last = h_norm[ar, ends].unsqueeze(1)
            q_raw = attn.q_proj(h_last)
            q_states, gate = torch.chunk(q_raw.view(B, 1, -1, attn.head_dim * 2), 2, dim=-1)
            gate = gate.reshape(B, 1, -1)
            q_states = attn.q_norm(q_states.view(B, 1, -1, attn.head_dim)).transpose(1, 2)
            k_states = attn.k_norm(attn.k_proj(h_norm).view(B, T, -1, attn.head_dim)).transpose(1, 2)
            v_states = attn.v_proj(h_norm).view(B, T, -1, attn.head_dim).transpose(1, 2)
            cos_all, sin_all = pe
            cos_q = cos_all[:, ends].transpose(0, 1)
            sin_q = sin_all[:, ends].transpose(0, 1)
            q_states, _ = apply_rotary_pos_emb(q_states, q_states, cos_q, sin_q)
            _, k_states = apply_rotary_pos_emb(k_states, k_states, cos_all, sin_all)
            if prefix is not None:
                pk, pv = prefix.kv_states[idx]
                k_states = torch.cat([pk.expand(B, -1, -1, -1), k_states], dim=2)
                v_states = torch.cat([pv.expand(B, -1, -1, -1), v_states], dim=2)
            k_pos = torch.arange(p_len + T, device=dev).unsqueeze(0)
            allowed = k_pos <= (p_len + ends.unsqueeze(1))
            last_mask = torch.where(allowed, torch.zeros((), dtype=h.dtype, device=dev), torch.finfo(h.dtype).min).view(B, 1, 1, p_len + T)
            attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation, eager_attention_forward)
            a_out, _ = attn_fn(attn, q_states, k_states, v_states, last_mask, dropout=0.0, scaling=attn.scaling)
            a_out = a_out.reshape(B, 1, -1).contiguous()
            h_end = h[ar, ends].unsqueeze(1).contiguous()
            h_end, h_post = _add_rms_norm(h_end, attn.o_proj(a_out * torch.sigmoid(gate)), layer.post_attention_layernorm)
            h_end, h_final = _add_rms_norm(h_end, layer.mlp(h_post), backbone.norm)
            return h_final[:, 0]

        if hasattr(layer, "linear_attn"):
            h_mix = layer.linear_attn(h_norm, cache=prefix, attention_mask=None, record_prefix=rec)
        else:
            attn = layer.self_attn
            input_shape = h_norm.shape[:-1]
            hidden_shape = (*input_shape, -1, attn.head_dim)
            if hasattr(attn, "_qkv_w"):
                qkv_all = F.linear(h_norm, _fused(attn, "_qkv_w", (attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight)))
                q_raw, k_raw, v_raw = torch.split(qkv_all, [attn._q_dim, attn._k_dim, attn._v_dim], dim=-1)
            else:
                q_raw, k_raw, v_raw = attn.q_proj(h_norm), attn.k_proj(h_norm), attn.v_proj(h_norm)
            q_states, gate = torch.chunk(q_raw.view(*input_shape, -1, attn.head_dim * 2), 2, dim=-1)
            gate = gate.reshape(*input_shape, -1)
            q_states = attn.q_norm(q_states.view(hidden_shape)).transpose(1, 2)
            k_states = attn.k_norm(k_raw.view(hidden_shape)).transpose(1, 2)
            v_states = v_raw.view(hidden_shape).transpose(1, 2)
            q_states, k_states = apply_rotary_pos_emb(q_states, k_states, pe[0], pe[1])
            if prefix is not None:
                pk, pv = prefix.kv_states[idx]
                k_states = torch.cat([pk.expand(B, -1, -1, -1), k_states], dim=2)
                v_states = torch.cat([pv.expand(B, -1, -1, -1), v_states], dim=2)
            if rec is not None:
                rec.kv_states[idx] = (k_states.detach().contiguous(), v_states.detach().contiguous())
            attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation, eager_attention_forward)
            a_out, _ = attn_fn(attn, q_states, k_states, v_states, attn_mask, dropout=0.0, scaling=attn.scaling)
            a_out = a_out.reshape(*input_shape, -1).contiguous()
            h_mix = attn.o_proj(a_out * torch.sigmoid(gate))
        h, h_post = _add_rms_norm(h, h_mix, layer.post_attention_layernorm)
        mlp_out = layer.mlp(h_post)
        next_norm = backbone.layers[idx + 1].input_layernorm if idx + 1 < n_layers else backbone.norm
        h, h_norm = _add_rms_norm(h, mlp_out, next_norm)

    if ends is not None and not record:
        return h_norm[ar, ends]
    return (h_norm, rec) if record else h_norm


def _wrap(orig):
    def dispatch(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
        if (query.device.type == "mps" and not torch.is_grad_enabled()
                and key.shape[-1] == DK and value.shape[-1] == DV):
            return gdn_mps(query, key, value, g, beta, initial_state=initial_state,
                           output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        return orig(query, key, value, g, beta, initial_state=initial_state,
                    output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
    return dispatch


def install(norm=True):
    """Patch Qwen3.5 / Qwen3-Next modeling modules with autograd-safe Metal GDN and fused RMSNorm."""
    global _INSTALLED
    if _INSTALLED:
        return True
    patched = False
    for mod_name in ("transformers.models.qwen3_5.modeling_qwen3_5", "transformers.models.qwen3_next.modeling_qwen3_next"):
        try:
            mod = __import__(mod_name, fromlist=["*"])
        except Exception:
            continue
        for attr in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
            orig = getattr(mod, attr, None)
            if orig is not None and getattr(orig, "__module__", "") != __name__:
                setattr(mod, attr, _wrap(orig))
                patched = True
        if norm and hasattr(mod, "Qwen3_5RMSNorm"):
            mod.Qwen3_5RMSNorm.forward = _rms_forward
        if norm and hasattr(mod, "Qwen3_5RMSNormGated"):
            mod.Qwen3_5RMSNormGated.forward = _gated_forward
    _INSTALLED = patched
    return patched


def maybe_install():
    """Install automatically on Apple Silicon MPS unless WISETRIM_MPS_KERNEL=0."""
    if not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        return False
    if os.environ.get("WISETRIM_MPS_KERNEL", "1").lower() in ("0", "false", "no"):
        return False
    return install(norm=os.environ.get("WISETRIM_MPS_NORM", "1").lower() not in ("0", "false", "no"))
