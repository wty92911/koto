//! Batched-beam quantized Qwen2 engine on stock HuggingFace `candle` Metal/CPU ops.
//!
//! Zero custom `.metal` shaders: uses only `candle_core::quantized::QMatMul`, `RmsNorm`,
//! `candle_nn::rotary_emb::rope`, and `candle_nn::ops::{silu, softmax_last_dim, log_softmax}`.
//! Unlike `candle_transformers::models::quantized_qwen2::ModelWeights`, KV caches are held
//! externally per beam hypothesis so multiple Pinyin beam paths advance in a single batched
//! GPU forward pass per step.

use std::path::Path;
use std::sync::Arc;

use candle_core::quantized::{QMatMul, gguf_file};
use candle_core::{D, DType, Device, IndexOp, Result, Tensor};
use candle_nn::{Embedding, Module};
use candle_transformers::quantized_nn::RmsNorm;
use candle_transformers::utils::repeat_kv;

/// External per-beam KV cache across all Transformer layers (`[1, n_kv_head, seq_len, head_dim]`).
#[derive(Clone, Debug)]
pub struct BeamKvCache {
    layers: Vec<(Tensor, Tensor)>,
    seq_len: usize,
}

struct Mlp {
    gate: QMatMul,
    down: QMatMul,
    up: QMatMul,
}

impl Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let g = self.gate.forward(xs)?;
        let u = self.up.forward(xs)?;
        self.down.forward(&(candle_nn::ops::silu(&g)? * u)?)
    }
}

struct Layer {
    wq: QMatMul,
    wk: QMatMul,
    wv: QMatMul,
    bq: Tensor,
    bk: Tensor,
    bv: Tensor,
    wo: QMatMul,
    attn_norm: RmsNorm,
    mlp: Mlp,
    ffn_norm: RmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> Result<Tensor> {
    let m = mask.where_cond(&on_true.broadcast_as(mask.shape().dims())?, on_false)?;
    Ok(m)
}

impl Layer {
    fn apply_rope(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b, _h, seq_len, _d) = x.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)
    }

    /// Runs QKV + Wo via 2D `(b_sz * seq_len, n_embd)` `QMatMul` so `candle` Metal dispatches the
    /// tiled `quantized_matmul_mm_t` kernel (reading weights ONCE across all beams when `b_sz > 1`,
    /// instead of looping `fwd_mv` `b_sz` times on 3D `(b_sz, 1, n_embd)` inputs!).
    fn forward_attn(
        &self,
        x: &Tensor,
        prev_kv: Option<(&Tensor, &Tensor)>,
        mask: Option<&Tensor>,
        index_pos: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b_sz, seq_len, n_embd) = x.dims3()?;
        let x2d = x.reshape((b_sz * seq_len, n_embd))?;
        let q = self.wq.forward(&x2d)?.broadcast_add(&self.bq)?;
        let k = self.wk.forward(&x2d)?.broadcast_add(&self.bk)?;
        let v = self.wv.forward(&x2d)?.broadcast_add(&self.bv)?;

        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.apply_rope(&q, index_pos)?;
        let k = self.apply_rope(&k, index_pos)?;

        let (k_full, v_full) = match prev_kv {
            None => (k, v),
            Some((kc, vc)) => (Tensor::cat(&[kc, &k], 2)?, Tensor::cat(&[vc, &v], 2)?),
        };

        let k_rep = repeat_kv(k_full.clone(), self.n_head / self.n_kv_head)?;
        let v_rep = repeat_kv(v_full.clone(), self.n_head / self.n_kv_head)?;

        let att = (q.matmul(&k_rep.t()?)? / (self.head_dim as f64).sqrt())?;
        let att = match mask {
            None => att,
            Some(m) => {
                let m = m.broadcast_as(att.shape())?;
                masked_fill(&att, &m, &self.neg_inf)?
            }
        };
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v_rep.contiguous()?)?;
        let y2d = y.transpose(1, 2)?.reshape((b_sz * seq_len, n_embd))?;
        let y = self.wo.forward(&y2d)?.reshape((b_sz, seq_len, n_embd))?;
        Ok((y, k_full, v_full))
    }

    fn apply_rope_batched(&self, x: &Tensor, pos_ids: &[u32]) -> Result<Tensor> {
        // x: [B, H, 1, D] -> cos/sin per batch item at its exact true sequence position!
        let b = pos_ids.len();
        let idx = Tensor::from_slice(pos_ids, (b,), x.device())?;
        let cos = self.cos.index_select(&idx, 0)?.unsqueeze(1)?; // [B, 1, D/2]
        let sin = self.sin.index_select(&idx, 0)?.unsqueeze(1)?; // [B, 1, D/2]
        candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)
    }

    /// Batched single-token decode step supporting heterogeneous per-beam KV lengths in ONE
    /// Metal GPU forward pass via exact per-beam RoPE positions + padding attention mask.
    fn forward_attn_step_padded(
        &self,
        x2d: &Tensor,
        prev_k_pad: &Tensor,
        prev_v_pad: &Tensor,
        pad_mask: Option<&Tensor>,
        pos_ids: &[u32],
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b_sz, n_embd) = x2d.dims2()?;
        let q = self.wq.forward(x2d)?.broadcast_add(&self.bq)?;
        let k = self.wk.forward(x2d)?.broadcast_add(&self.bk)?;
        let v = self.wv.forward(x2d)?.broadcast_add(&self.bv)?;

        let q = q
            .reshape((b_sz, 1, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b_sz, 1, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b_sz, 1, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.apply_rope_batched(&q, pos_ids)?;
        let k_new = self.apply_rope_batched(&k, pos_ids)?;

        let k_full = Tensor::cat(&[prev_k_pad, &k_new], 2)?;
        let v_full = Tensor::cat(&[prev_v_pad, &v], 2)?;

        let k_rep = repeat_kv(k_full, self.n_head / self.n_kv_head)?;
        let v_rep = repeat_kv(v_full, self.n_head / self.n_kv_head)?;

        let att = (q.matmul(&k_rep.t()?)? / (self.head_dim as f64).sqrt())?;
        let att = match pad_mask {
            None => att,
            Some(m) => {
                let m = m.broadcast_as(att.shape())?;
                masked_fill(&att, &m, &self.neg_inf)?
            }
        };
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v_rep.contiguous()?)?;
        let y2d = y.transpose(1, 2)?.reshape((b_sz, n_embd))?;
        let y = self.wo.forward(&y2d)?;
        Ok((y, k_new, v))
    }

    fn forward_mlp(&self, x: &Tensor) -> Result<Tensor> {
        let (b_sz, seq_len, n_embd) = x.dims3()?;
        let x2d = x.reshape((b_sz * seq_len, n_embd))?;
        self.mlp.forward(&x2d)?.reshape((b_sz, seq_len, n_embd))
    }
}

/// Output of one batched beam step: `(updated_kv_cache, next_token_log_probs)`.
pub type BeamStepOutput = (Arc<BeamKvCache>, Arc<Vec<f32>>);

/// Quantized Qwen2 model supporting batched beam stepping with external KV caches.
pub struct Qwen2BeamModel {
    tok_embeddings: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    output: QMatMul,
    device: Device,
    vocab_size: usize,
}

fn precompute_rope(
    head_dim: usize,
    freq_base: f32,
    max_len: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let theta: Vec<f32> = (0..head_dim)
        .step_by(2)
        .map(|i| 1.0f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx = Tensor::arange(0, max_len as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((max_len, 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)?;
    Ok((idx.cos()?, idx.sin()?))
}

impl Qwen2BeamModel {
    /// Loads a Qwen2 GGUF file onto Apple Metal (or CPU fallback).
    pub fn load(gguf: &Path) -> Result<Self> {
        let device = Device::new_metal(0).unwrap_or(Device::Cpu);
        let mut file = std::fs::File::open(gguf)?;
        let ct = gguf_file::Content::read(&mut file)?;

        let md = |k: &str| -> Result<&gguf_file::Value> {
            ct.metadata
                .get(k)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing GGUF key `{k}`")))
        };

        let head_count = md("qwen2.attention.head_count")?.to_u32()? as usize;
        let head_count_kv = md("qwen2.attention.head_count_kv")?.to_u32()? as usize;
        let embd = md("qwen2.embedding_length")?.to_u32()? as usize;
        let ctx_len = (md("qwen2.context_length")?.to_u32()? as usize).min(2048);
        let block_count = md("qwen2.block_count")?.to_u32()? as usize;
        let rms_eps = md("qwen2.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let rope_base = ct
            .metadata
            .get("qwen2.rope.freq_base")
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(1_000_000.0);
        let head_dim = embd / head_count;

        let neg_inf = Tensor::new(f32::NEG_INFINITY, &device)?;
        let tok_q = ct.tensor(&mut file, "token_embd.weight", &device)?;
        let vocab_size = tok_q.shape().dims()[0];
        let tok_emb = tok_q.dequantize(&device)?;
        let norm = RmsNorm::from_qtensor(
            ct.tensor(&mut file, "output_norm.weight", &device)?,
            rms_eps,
        )?;
        let output = match ct.tensor(&mut file, "output.weight", &device) {
            Ok(v) => QMatMul::from_qtensor(v)?,
            Err(_) => QMatMul::from_qtensor(ct.tensor(&mut file, "token_embd.weight", &device)?)?,
        };

        let (cos, sin) = precompute_rope(head_dim, rope_base, ctx_len, &device)?;
        let mut layers = Vec::with_capacity(block_count);
        for li in 0..block_count {
            let p = format!("blk.{li}");
            layers.push(Layer {
                wq: QMatMul::from_qtensor(ct.tensor(
                    &mut file,
                    &format!("{p}.attn_q.weight"),
                    &device,
                )?)?,
                wk: QMatMul::from_qtensor(ct.tensor(
                    &mut file,
                    &format!("{p}.attn_k.weight"),
                    &device,
                )?)?,
                wv: QMatMul::from_qtensor(ct.tensor(
                    &mut file,
                    &format!("{p}.attn_v.weight"),
                    &device,
                )?)?,
                bq: ct
                    .tensor(&mut file, &format!("{p}.attn_q.bias"), &device)?
                    .dequantize(&device)?,
                bk: ct
                    .tensor(&mut file, &format!("{p}.attn_k.bias"), &device)?
                    .dequantize(&device)?,
                bv: ct
                    .tensor(&mut file, &format!("{p}.attn_v.bias"), &device)?
                    .dequantize(&device)?,
                wo: QMatMul::from_qtensor(ct.tensor(
                    &mut file,
                    &format!("{p}.attn_output.weight"),
                    &device,
                )?)?,
                attn_norm: RmsNorm::from_qtensor(
                    ct.tensor(&mut file, &format!("{p}.attn_norm.weight"), &device)?,
                    rms_eps,
                )?,
                mlp: Mlp {
                    gate: QMatMul::from_qtensor(ct.tensor(
                        &mut file,
                        &format!("{p}.ffn_gate.weight"),
                        &device,
                    )?)?,
                    down: QMatMul::from_qtensor(ct.tensor(
                        &mut file,
                        &format!("{p}.ffn_down.weight"),
                        &device,
                    )?)?,
                    up: QMatMul::from_qtensor(ct.tensor(
                        &mut file,
                        &format!("{p}.ffn_up.weight"),
                        &device,
                    )?)?,
                },
                ffn_norm: RmsNorm::from_qtensor(
                    ct.tensor(&mut file, &format!("{p}.ffn_norm.weight"), &device)?,
                    rms_eps,
                )?,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim,
                cos: cos.clone(),
                sin: sin.clone(),
                neg_inf: neg_inf.clone(),
            });
        }

        Ok(Self {
            tok_embeddings: Embedding::new(tok_emb, embd),
            layers,
            norm,
            output,
            device,
            vocab_size,
        })
    }

    /// Model vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn causal_mask(&self, t: usize) -> Result<Tensor> {
        let mask: Vec<u8> = (0..t)
            .flat_map(|i| (0..t).map(move |j| u8::from(j > i)))
            .collect();
        Tensor::from_slice(&mask, (t, t), &self.device)
    }

    /// Prefills a prefix `[1, seq_len]` and returns `(kv_cache, next_token_log_probs)`.
    pub fn prefill(&self, token_ids: &[u32]) -> Result<BeamStepOutput> {
        let seq_len = token_ids.len();
        let x = Tensor::new(token_ids, &self.device)?.unsqueeze(0)?;
        let mask = if seq_len > 1 {
            Some(self.causal_mask(seq_len)?)
        } else {
            None
        };
        let mut h = self.tok_embeddings.forward(&x)?;
        let mut kvs = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let norm_h = layer.attn_norm.forward(&h)?;
            let (attn, k, v) = layer.forward_attn(&norm_h, None, mask.as_ref(), 0)?;
            h = (h + attn)?;
            let norm_h = layer.ffn_norm.forward(&h)?;
            let mlp = layer.forward_mlp(&norm_h)?;
            h = (h + mlp)?;
            kvs.push((k, v));
        }
        let h = self.norm.forward(&h)?;
        let last = h.i((.., seq_len - 1, ..))?;
        let logits = self.output.forward(&last)?.to_dtype(DType::F32)?;
        let lps = candle_nn::ops::log_softmax(&logits, D::Minus1)?
            .squeeze(0)?
            .to_vec1::<f32>()?;
        Ok((
            Arc::new(BeamKvCache {
                layers: kvs,
                seq_len,
            }),
            Arc::new(lps),
        ))
    }

    /// Advances a batch of beams by 1 token each in **ONE single Metal GPU forward pass**,
    /// even when beams have heterogeneous KV cache lengths (via exact per-beam RoPE + attention
    /// padding mask, eliminating 3-4x redundant full-model passes per syllable!).
    pub fn step_batch(
        &self,
        parents: &[&BeamKvCache],
        next_tokens: &[u32],
    ) -> Result<Vec<BeamStepOutput>> {
        let b_sz = parents.len();
        debug_assert_eq!(b_sz, next_tokens.len());
        if b_sz == 0 {
            return Ok(Vec::new());
        }

        let pos_ids: Vec<u32> = parents.iter().map(|p| p.seq_len as u32).collect();
        let max_len = parents.iter().map(|p| p.seq_len).max().unwrap_or(0);
        let heterogeneous = parents.iter().any(|p| p.seq_len != max_len);

        let pad_mask = if heterogeneous {
            let total_k = max_len + 1;
            let mut m = vec![0u8; b_sz * total_k];
            for (bi, p) in parents.iter().enumerate() {
                for j in p.seq_len..max_len {
                    m[bi * total_k + j] = 1;
                }
            }
            Some(Tensor::from_slice(&m, (b_sz, 1, 1, total_k), &self.device)?)
        } else {
            None
        };

        let x = Tensor::new(next_tokens, &self.device)?; // [B]
        let mut h = self.tok_embeddings.forward(&x)?; // [B, hidden]

        let mut new_ks: Vec<Tensor> = Vec::with_capacity(self.layers.len());
        let mut new_vs: Vec<Tensor> = Vec::with_capacity(self.layers.len());

        for (li, layer) in self.layers.iter().enumerate() {
            let norm_h = layer.attn_norm.forward(&h)?;
            let (k_pad, v_pad) = if b_sz == 1 {
                let (k, v) = &parents[0].layers[li];
                (k.clone(), v.clone())
            } else if !heterogeneous {
                let ks: Vec<&Tensor> = parents.iter().map(|p| &p.layers[li].0).collect();
                let vs: Vec<&Tensor> = parents.iter().map(|p| &p.layers[li].1).collect();
                (Tensor::cat(&ks, 0)?, Tensor::cat(&vs, 0)?)
            } else {
                let mut ks_pad: Vec<Tensor> = Vec::with_capacity(b_sz);
                let mut vs_pad: Vec<Tensor> = Vec::with_capacity(b_sz);
                for p in parents {
                    let (k, v) = &p.layers[li];
                    let pad = max_len - p.seq_len;
                    if pad == 0 {
                        ks_pad.push(k.clone());
                        vs_pad.push(v.clone());
                    } else {
                        let z = Tensor::zeros(
                            (1, layer.n_kv_head, pad, layer.head_dim),
                            k.dtype(),
                            &self.device,
                        )?;
                        ks_pad.push(Tensor::cat(&[k, &z], 2)?);
                        vs_pad.push(Tensor::cat(&[v, &z], 2)?);
                    }
                }
                let k_refs: Vec<&Tensor> = ks_pad.iter().collect();
                let v_refs: Vec<&Tensor> = vs_pad.iter().collect();
                (Tensor::cat(&k_refs, 0)?, Tensor::cat(&v_refs, 0)?)
            };

            let (attn, k_new, v_new) = layer.forward_attn_step_padded(
                &norm_h,
                &k_pad,
                &v_pad,
                pad_mask.as_ref(),
                &pos_ids,
            )?;
            h = (h + attn)?;
            let norm_h = layer.ffn_norm.forward(&h)?;
            let mlp = layer.mlp.forward(&norm_h)?;
            h = (h + mlp)?;
            new_ks.push(k_new);
            new_vs.push(v_new);
        }

        let h = self.norm.forward(&h)?;
        let logits = self.output.forward(&h)?.to_dtype(DType::F32)?;
        let lps_2d = candle_nn::ops::log_softmax(&logits, D::Minus1)?.to_vec2::<f32>()?;

        let mut results = Vec::with_capacity(b_sz);
        for (bi, p) in parents.iter().enumerate() {
            let mut per_beam_layers = Vec::with_capacity(self.layers.len());
            for li in 0..self.layers.len() {
                let (orig_k, orig_v) = &p.layers[li];
                let kn = if b_sz == 1 {
                    new_ks[li].clone()
                } else {
                    new_ks[li].narrow(0, bi, 1)?.contiguous()?
                };
                let vn = if b_sz == 1 {
                    new_vs[li].clone()
                } else {
                    new_vs[li].narrow(0, bi, 1)?.contiguous()?
                };
                per_beam_layers.push((
                    Tensor::cat(&[orig_k, &kn], 2)?,
                    Tensor::cat(&[orig_v, &vn], 2)?,
                ));
            }
            results.push((
                Arc::new(BeamKvCache {
                    layers: per_beam_layers,
                    seq_len: p.seq_len + 1,
                }),
                Arc::new(lps_2d[bi].clone()),
            ));
        }
        Ok(results)
    }

    /// Scores `cand` given `context` in a single prefill forward pass (`log P(cand | context)`).
    pub fn score_sequence(&self, context: &[u32], cand: &[u32]) -> Result<f32> {
        if cand.is_empty() {
            return Ok(f32::NEG_INFINITY);
        }
        let mut all = Vec::with_capacity(context.len() + cand.len());
        all.extend_from_slice(context);
        all.extend_from_slice(cand);
        let seq_len = all.len();
        if seq_len < 2 {
            return Ok(0.0);
        }
        let x = Tensor::new(all.as_slice(), &self.device)?.unsqueeze(0)?;
        let mask = self.causal_mask(seq_len)?;
        let mut h = self.tok_embeddings.forward(&x)?;
        for layer in &self.layers {
            let norm_h = layer.attn_norm.forward(&h)?;
            let (attn, _, _) = layer.forward_attn(&norm_h, None, Some(&mask), 0)?;
            h = (h + attn)?;
            let norm_h = layer.ffn_norm.forward(&h)?;
            let mlp = layer.forward_mlp(&norm_h)?;
            h = (h + mlp)?;
        }
        let h = self.norm.forward(&h)?.squeeze(0)?;
        // Positions predicting cand tokens: from max(context.len(), 1) - 1 .. seq_len - 1
        let start_pos = context.len().saturating_sub(1);
        let pred_count = seq_len - 1 - start_pos;
        if pred_count == 0 {
            return Ok(0.0);
        }
        let h_slice = h.narrow(0, start_pos, pred_count)?;
        let logits = self.output.forward(&h_slice)?.to_dtype(DType::F32)?;
        let lps = candle_nn::ops::log_softmax(&logits, D::Minus1)?.to_vec2::<f32>()?;
        let target_start = if context.is_empty() { 1 } else { context.len() };
        let mut total = 0.0f32;
        for (row, &tid) in lps.iter().zip(all[target_start..].iter()) {
            total += row.get(tid as usize).copied().unwrap_or(-30.0);
        }
        Ok(total)
    }
}

#[cfg(test)]
mod parity_tests {
    use super::*;
    use crate::CandleReranker;

    #[test]
    #[ignore]
    fn step_batch_matches_prefill_on_metal() {
        let (gguf, tok_path) = CandleReranker::default_model_paths().expect("model present");
        let model = Qwen2BeamModel::load(&gguf).expect("load model");
        let tok = tokenizers::Tokenizer::from_file(&tok_path).expect("load tok");

        let mut base = vec![151_644u32, 872, 198];
        base.extend_from_slice(tok.encode("听说", false).unwrap().get_ids());
        let hai_sea = tok.encode("海", false).unwrap().get_ids()[0];
        let hai_still = tok.encode("还", false).unwrap().get_ids()[0];
        let huo_win = tok.encode("获", false).unwrap().get_ids()[0] as usize;
        let huo_fire = tok.encode("火", false).unwrap().get_ids()[0] as usize;

        let mut full = base.clone();
        full.push(hai_still);
        let (_, lp_prefill) = model.prefill(&full).unwrap();

        let (root_kv, _) = model.prefill(&base).unwrap();
        let res1 = model.step_batch(&[root_kv.as_ref()], &[hai_still]).unwrap();
        let lp_b1 = &res1[0].1;

        let res2 = model
            .step_batch(&[root_kv.as_ref(), root_kv.as_ref()], &[hai_sea, hai_still])
            .unwrap();
        let lp_b2 = &res2[1].1;

        println!(
            "prefill: 获={:.3}, 火={:.3}",
            lp_prefill[huo_win], lp_prefill[huo_fire]
        );
        println!(
            "step b1: 获={:.3}, 火={:.3}",
            lp_b1[huo_win], lp_b1[huo_fire]
        );
        println!(
            "step b2: 获={:.3}, 火={:.3}",
            lp_b2[huo_win], lp_b2[huo_fire]
        );
        assert!(
            (lp_prefill[huo_win] - lp_b1[huo_win]).abs() < 0.2,
            "b1 mismatch"
        );
        assert!(
            (lp_prefill[huo_win] - lp_b2[huo_win]).abs() < 0.2,
            "b2 mismatch!"
        );
    }
}
