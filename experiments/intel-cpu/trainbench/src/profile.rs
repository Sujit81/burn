//! Per-component forward and backward timings at the frozen config's shapes.
//!
//! This explains where a step's time goes. The cases overlap (the attention case contains the
//! softmax and dropout cases), so their per-step totals do not add up to the step time.

use crate::config::FrozenConfig;
use crate::stats::median;
use burn::{
    nn::{
        Dropout, DropoutConfig, Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear,
        LinearConfig,
        attention::{MhaInput, MultiHeadAttentionConfig, generate_autoregressive_mask},
        loss::CrossEntropyLossConfig,
        transformer::PositionWiseFeedForwardConfig,
    },
    prelude::*,
    tensor::{
        Distribution,
        activation::{gelu, softmax},
    },
};
use serde::Serialize;
use std::time::Instant;

/// Timing of one component, in milliseconds.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentTiming {
    pub name: &'static str,
    /// Calls of this component in one training step.
    pub per_step: usize,
    pub forward_ms: f64,
    pub backward_ms: f64,
    /// `per_step * (forward + backward)`.
    pub step_ms: f64,
}

struct Case<'a> {
    name: &'static str,
    per_step: usize,
    /// Cases that build no autograd graph are timed forward only.
    differentiable: bool,
    run: Box<dyn Fn() -> Tensor<1> + 'a>,
}

fn time_case(case: &Case, repeats: usize) -> ComponentTiming {
    for _ in 0..2 {
        let out = (case.run)();
        if case.differentiable {
            let _ = out.backward();
        }
    }
    let (mut forward, mut backward) = (Vec::new(), Vec::new());
    for _ in 0..repeats {
        let t = Instant::now();
        let out = (case.run)();
        forward.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        if case.differentiable {
            let _ = out.backward();
        }
        backward.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let (f, b) = (median(&forward), median(&backward));
    ComponentTiming {
        name: case.name,
        per_step: case.per_step,
        forward_ms: f,
        backward_ms: b,
        step_ms: case.per_step as f64 * (f + b),
    }
}

/// Times each component with `repeats` measured runs after two warm-up runs.
pub fn profile(config: &FrozenConfig, repeats: usize) -> Vec<ComponentTiming> {
    let device = Device::flex().autodiff();
    device.seed(config.train.seed);
    let m = &config.model;
    let (b, t, d, h) = (config.train.batch_size, m.seq_len, m.d_model, m.n_heads);
    let vocab = config.tokenizer.vocab_size;

    let normal = |shape: [usize; 3]| {
        Tensor::<3>::random(shape, Distribution::Normal(0.0, 1.0), &device).require_grad()
    };
    let x = normal([b, t, d]);
    let wide = normal([b, t, m.d_ff]);
    let scores =
        Tensor::<4>::random([b, h, t, t], Distribution::Normal(0.0, 1.0), &device).require_grad();
    let q = Tensor::<3>::random([b * h, t, d / h], Distribution::Normal(0.0, 1.0), &device)
        .require_grad();
    let kt = Tensor::<3>::random([b * h, d / h, t], Distribution::Normal(0.0, 1.0), &device)
        .require_grad();
    let ids = Tensor::<2, Int>::from_data(TensorData::new(vec![1i64; b * t], [b, t]), &device);
    let targets = Tensor::<1, Int>::from_data(TensorData::new(vec![1i64; b * t], [b * t]), &device);
    let positions = Tensor::<1, Int>::arange(0..t as i64, &device).reshape([1, t]);
    let mask = generate_autoregressive_mask(b, t, &device);

    let token: Embedding = EmbeddingConfig::new(vocab, d).init(&device);
    let position: Embedding = EmbeddingConfig::new(t, d).init(&device);
    let norm: LayerNorm = LayerNormConfig::new(d).init(&device);
    let mha = MultiHeadAttentionConfig::new(d, h)
        .with_dropout(m.dropout)
        .init(&device);
    let ffn = PositionWiseFeedForwardConfig::new(d, m.d_ff)
        .with_dropout(m.dropout)
        .init(&device);
    let head: Linear = LinearConfig::new(d, vocab).init(&device);
    let loss = CrossEntropyLossConfig::new().init(&device);
    let dropout: Dropout = DropoutConfig::new(m.dropout).init();

    let cases = vec![
        Case {
            name: "embedding token + position",
            differentiable: true,
            per_step: 1,
            run: Box::new(|| {
                (token.forward(ids.clone()) + position.forward(positions.clone())).sum()
            }),
        },
        Case {
            name: "layer norm [B,T,D]",
            differentiable: true,
            per_step: 2 * m.n_layers + 1,
            run: Box::new(|| norm.forward(x.clone()).sum()),
        },
        Case {
            name: "multi-head attention (whole)",
            differentiable: true,
            per_step: m.n_layers,
            run: Box::new(|| {
                let input = MhaInput::self_attn(x.clone()).mask_attn(mask.clone());
                mha.forward(input).context.sum()
            }),
        },
        Case {
            name: "  q k^T matmul [B*H,T,dh]",
            differentiable: true,
            per_step: m.n_layers,
            run: Box::new(|| q.clone().matmul(kt.clone()).sum()),
        },
        Case {
            name: "  softmax [B,H,T,T]",
            differentiable: true,
            per_step: m.n_layers,
            run: Box::new(|| softmax(scores.clone(), 3).sum()),
        },
        Case {
            name: "  bernoulli mask only [B,H,T,T]",
            differentiable: false,
            per_step: m.n_layers,
            run: Box::new(|| {
                scores
                    .clone()
                    .random_like(Distribution::Bernoulli(0.9))
                    .sum()
            }),
        },
        Case {
            name: "  dropout [B,H,T,T]",
            differentiable: true,
            per_step: m.n_layers,
            run: Box::new(|| dropout.forward(scores.clone()).sum()),
        },
        Case {
            name: "feed-forward (whole)",
            differentiable: true,
            per_step: m.n_layers,
            run: Box::new(|| ffn.forward(x.clone()).sum()),
        },
        Case {
            name: "  gelu [B,T,D_ff]",
            differentiable: true,
            per_step: m.n_layers,
            run: Box::new(|| gelu(wide.clone()).sum()),
        },
        Case {
            name: "residual dropout [B,T,D]",
            differentiable: true,
            per_step: 2 * m.n_layers,
            run: Box::new(|| dropout.forward(x.clone()).sum()),
        },
        Case {
            name: "residual add [B,T,D]",
            differentiable: true,
            per_step: 2 * m.n_layers,
            run: Box::new(|| (x.clone() + x.clone()).sum()),
        },
        Case {
            name: "output head + cross entropy",
            differentiable: true,
            per_step: 1,
            run: Box::new(|| {
                let logits = head.forward(x.clone()).reshape([b * t, vocab]);
                loss.forward(logits, targets.clone())
            }),
        },
    ];
    cases.iter().map(|case| time_case(case, repeats)).collect()
}

/// Markdown table of the timings.
pub fn table(timings: &[ComponentTiming]) -> String {
    let mut out = String::from(
        "| component | per step | forward ms | backward ms | ms per step |\n|---|---|---|---|---|\n",
    );
    for c in timings {
        out.push_str(&format!(
            "| {} | {} | {:.2} | {:.2} | {:.1} |\n",
            c.name, c.per_step, c.forward_ms, c.backward_ms, c.step_ms
        ));
    }
    out
}
