//! End-to-end forward pass. Mirrors `training/distill/model.py::StudentEncoder::forward`
//! and `training/pack/unpack.py::UnpackedModel::forward`.
//!
//! Flow: tokenize -> embedding lookup -> per layer pre-LN attention +
//! FFN (BitLinear ternary, weights decoded from 2-bit packed rodata)
//! -> final LN -> mean pool -> fp32 projection -> L2 normalize.
//!
//! Memory: scratch buffers live in a thread-local arena sized to the
//! active token count, reused across calls. The previous per-call
//! allocation of nine 128-token buffers cost about 2 MB of touched
//! heap per embed regardless of input length (2026-12-19 profile).

use std::cell::RefCell;

use crate::kernels;
use crate::model::{self, BitLinearLayout, LoadedModel};
use crate::tokenizer;

#[derive(Default)]
struct Scratch {
    x: Vec<f32>,
    x_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    ffn: Vec<f32>,
    scores: Vec<f32>,
    pooled: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

fn sized(buf: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if buf.len() < n {
        buf.resize(n, 0.0);
    }
    &mut buf[..n]
}

fn bitlinear(
    m: &LoadedModel,
    x: &[f32],
    layout: &BitLinearLayout,
    n_rows: usize,
    out: &mut [f32],
) {
    let packed = &m.body[layout.weights_offset..layout.weights_offset + layout.weights_bytes];
    let w_scale = model::read_f32(m.body, layout.scale_offset);
    let bias = layout
        .bias_offset
        .map(|off| model::read_f32_vec(m.body, off, layout.out_features));
    kernels::bitlinear_forward(
        x,
        packed,
        w_scale,
        bias.as_deref(),
        n_rows,
        layout.in_features,
        layout.out_features,
        out,
    );
}

fn layer_norm_at(
    m: &LoadedModel,
    x: &[f32],
    ln_offset: usize,
    n_rows: usize,
    d_model: usize,
    out: &mut [f32],
) {
    let weight = model::read_f32_vec(m.body, ln_offset, d_model);
    let bias = model::read_f32_vec(m.body, ln_offset + d_model * 4, d_model);
    parametric_layer_norm(x, &weight, &bias, n_rows, d_model, out);
}

pub fn embed(text: &str) -> Vec<f32> {
    let m = model::get();
    let h = &m.layout.header;
    let d_model = h.d_model as usize;
    let n_layers = h.n_layers as usize;
    let n_heads = h.n_heads as usize;
    let ffn_dim = h.ffn_dim as usize;
    let output_dim = h.output_dim as usize;
    let d_head = d_model / n_heads;

    let input_ids = tokenizer::tokenize_active(text);
    let n = input_ids.len();

    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let Scratch { x, x_norm, q, k, v, attn, ffn, scores, pooled } = &mut *sc;
        let x = sized(x, n * d_model);
        do_embedding_lookup(&input_ids, m, x);
        let x_norm = sized(x_norm, n * d_model);
        let q = sized(q, n * d_model);
        let k = sized(k, n * d_model);
        let v = sized(v, n * d_model);
        let attn = sized(attn, n * d_model);
        let ffn = sized(ffn, n.min(32) * ffn_dim);
        let scores = sized(scores, n * n);

        for layer_idx in 0..n_layers {
            let layer = &m.layout.layers[layer_idx];
            layer_norm_at(m, x, layer.ln1_offset, n, d_model, x_norm);
            bitlinear(m, x_norm, &layer.w_q, n, q);
            bitlinear(m, x_norm, &layer.w_k, n, k);
            bitlinear(m, x_norm, &layer.w_v, n, v);
            scaled_dot_product_attention(q, k, v, n_heads, d_head, d_model, n, scores, attn);
            // W_out into x_norm (dead after Q/K/V), then residual.
            bitlinear(m, attn, &layer.w_out, n, x_norm);
            for i in 0..n * d_model {
                x[i] += x_norm[i];
            }
            layer_norm_at(m, x, layer.ln2_offset, n, d_model, x_norm);
            // FFN in 32-row chunks: ffn scratch stays 128 KB at any
            // sequence length instead of 512 KB at 128 tokens.
            let mut row = 0;
            while row < n {
                let rows = (n - row).min(32);
                bitlinear(m, &x_norm[row * d_model..(row + rows) * d_model], &layer.fc1, rows, &mut ffn[..rows * ffn_dim]);
                gelu_inplace(&mut ffn[..rows * ffn_dim]);
                bitlinear(m, &ffn[..rows * ffn_dim], &layer.fc2, rows, &mut attn[row * d_model..(row + rows) * d_model]);
                for i in row * d_model..(row + rows) * d_model {
                    x[i] += attn[i];
                }
                row += rows;
            }
        }

        layer_norm_at(m, x, m.layout.ln_final_offset, n, d_model, x_norm);
        let pooled = sized(pooled, d_model);
        for d in pooled.iter_mut() {
            *d = 0.0;
        }
        for t in 0..n {
            let row = &x_norm[t * d_model..(t + 1) * d_model];
            for d in 0..d_model {
                pooled[d] += row[d];
            }
        }
        let inv_n = 1.0 / (n as f32).max(1e-9);
        for d in pooled.iter_mut() {
            *d *= inv_n;
        }
        let mut projected = vec![0.0f32; output_dim];
        fp32_linear_bytes(
            pooled,
            m.body,
            m.layout.projection_weights_offset,
            m.layout.projection_bias_offset,
            d_model,
            output_dim,
            &mut projected,
        );
        let norm_sq: f32 = projected.iter().map(|&v| v * v).sum();
        let inv_norm = 1.0 / norm_sq.sqrt().max(1e-12);
        for v in projected.iter_mut() {
            *v *= inv_norm;
        }
        projected
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// Embedding-lookup dispatch — one #[cfg] block fires per build
// ─────────────────────────────────────────────────────────────────────────────

fn do_embedding_lookup(ids: &[u32], m: &LoadedModel, out: &mut [f32]) {
    let layout = &m.layout;
    let d_model = layout.header.d_model as usize;
    let body = m.body;

    #[cfg(feature = "emb_fp32")]
    {
        let table = &body[layout.embedding_weights_offset
            ..layout.embedding_weights_offset + layout.embedding_weights_bytes];
        kernels::embedding_lookup(ids, table, d_model, out);
    }

    #[cfg(feature = "emb_int8")]
    {
        let weights_bytes = &body[layout.embedding_weights_offset
            ..layout.embedding_weights_offset + layout.embedding_weights_bytes];
        // SAFETY: u8 and i8 have identical size + alignment; we're reinterpreting
        // the byte view as a signed-int view of the same bytes.
        let weights: &[i8] = unsafe {
            core::slice::from_raw_parts(weights_bytes.as_ptr() as *const i8, weights_bytes.len())
        };
        kernels::embedding_lookup(ids, weights, &body[layout.embedding_scales_offset..layout.embedding_scales_offset + layout.embedding_scales_bytes], d_model, out);
    }

    #[cfg(any(feature = "emb_ternary", feature = "emb_int4"))]
    {
        let packed = &body[layout.embedding_weights_offset
            ..layout.embedding_weights_offset + layout.embedding_weights_bytes];
        kernels::embedding_lookup(ids, packed, &body[layout.embedding_scales_offset..layout.embedding_scales_offset + layout.embedding_scales_bytes], d_model, out);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Parametric LayerNorm (with learnable scale + shift)
// ─────────────────────────────────────────────────────────────────────────────
//
// y[i] = ((x[i] - mean) / sqrt(var + eps)) * weight[i] + bias[i]
// var is biased (divide by N), matching `torch.nn.LayerNorm`.

const LN_EPS: f32 = 1e-5;

fn parametric_layer_norm(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    n_rows: usize,
    n_cols: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(weight.len(), n_cols);
    debug_assert_eq!(bias.len(), n_cols);
    let inv_n = 1.0 / n_cols as f32;
    for row in 0..n_rows {
        let x_row = &x[row * n_cols..(row + 1) * n_cols];
        let out_row = &mut out[row * n_cols..(row + 1) * n_cols];
        let mean: f32 = x_row.iter().sum::<f32>() * inv_n;
        let var: f32 = x_row
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            * inv_n;
        let inv_std = 1.0 / (var + LN_EPS).sqrt();
        for i in 0..n_cols {
            out_row[i] = (x_row[i] - mean) * inv_std * weight[i] + bias[i];
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Scaled-dot-product multi-head attention with padding mask
// ─────────────────────────────────────────────────────────────────────────────
//
// Memory layout (no physical permutation):
//   Q/K/V are `[T, d_model]` flat; element (t, h, d) at `t*d_model + h*d_head + d`.
//   scores is `[n_heads, T, T]`; element (h, t1, t2) at `h*T*T + t1*T + t2`.
//   attn_out (this function's result) matches Q/K/V layout: `[T, d_model]` flat.

fn scaled_dot_product_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_heads: usize,
    d_head: usize,
    d_model: usize,
    seq_len: usize,
    scores: &mut [f32], // [seq_len x seq_len] scratch, one head at a time
    attn_out: &mut [f32],
) {
    let scale_factor = 1.0 / (d_head as f32).sqrt();
    for h in 0..n_heads {
        for t1 in 0..seq_len {
            for t2 in 0..seq_len {
                let q_base = t1 * d_model + h * d_head;
                let k_base = t2 * d_model + h * d_head;
                let mut dot = 0.0f32;
                for d in 0..d_head {
                    dot += q[q_base + d] * k[k_base + d];
                }
                scores[t1 * seq_len + t2] = dot * scale_factor;
            }
        }
        for t1 in 0..seq_len {
            let row_off = t1 * seq_len;
            let mut max_val = f32::NEG_INFINITY;
            for t2 in 0..seq_len {
                max_val = max_val.max(scores[row_off + t2]);
            }
            let mut sum = 0.0f32;
            for t2 in 0..seq_len {
                let e = libm::expf(scores[row_off + t2] - max_val);
                scores[row_off + t2] = e;
                sum += e;
            }
            let inv_sum = 1.0 / sum.max(1e-9);
            for t2 in 0..seq_len {
                scores[row_off + t2] *= inv_sum;
            }
        }
        for t1 in 0..seq_len {
            let s_base = t1 * seq_len;
            let out_base = t1 * d_model + h * d_head;
            for d in 0..d_head {
                let mut acc = 0.0f32;
                for t2 in 0..seq_len {
                    acc += scores[s_base + t2] * v[t2 * d_model + h * d_head + d];
                }
                attn_out[out_base + d] = acc;
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// GELU (exact erf form — `F.gelu(approximate='none')`)
// ─────────────────────────────────────────────────────────────────────────────
//
// GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
//
// Uses libm::erff to match PyTorch's default (which is the canonical formula).
// Tanh approximation would diverge from training-time math.

fn gelu_inplace(x: &mut [f32]) {
    let inv_sqrt2: f32 = core::f32::consts::FRAC_1_SQRT_2;
    for v in x.iter_mut() {
        *v = 0.5 * (*v) * (1.0 + libm::erff(*v * inv_sqrt2));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// fp32 projection (the output head — NOT ternary)
// ─────────────────────────────────────────────────────────────────────────────
//
// Standard `F.linear(input, weights, bias)` for the [d_model → output_dim] head.
// Weights are row-major [out_features × in_features].

fn fp32_linear_bytes(
    input: &[f32],
    body: &[u8],
    weights_offset: usize,
    bias_offset: usize,
    in_features: usize,
    out_features: usize,
    out: &mut [f32],
) {
    for j in 0..out_features {
        let row_off = weights_offset + j * in_features * 4;
        let mut acc = model::read_f32(body, bias_offset + j * 4);
        for i in 0..in_features {
            acc += input[i] * model::read_f32(body, row_off + i * 4);
        }
        out[j] = acc;
    }
}
