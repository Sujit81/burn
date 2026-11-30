//! Isolated timings of single tensor operations at the frozen config's shapes.
//!
//! `profile` says which layer costs time; this says how fast one operation runs on the shapes that
//! layer uses, so a kernel change can be checked on its own. Inputs are cloned per call, so they
//! are shared and operations take their allocating path, as they do for saved autograd inputs.

use crate::config::FrozenConfig;
use crate::stats::median;
use burn::{
    prelude::*,
    tensor::{
        Distribution, FloatDType,
        activation::{gelu, relu, softmax},
    },
};
use serde::Serialize;
use std::time::Instant;

/// Timing of one operation on one shape.
#[derive(Debug, Clone, Serialize)]
pub struct OpTiming {
    pub name: String,
    pub elements: usize,
    pub ms: f64,
    /// Elements per nanosecond, for comparing across shapes.
    pub elems_per_ns: f64,
}

fn time(name: &str, elements: usize, repeats: usize, run: impl Fn()) -> OpTiming {
    for _ in 0..3 {
        run();
    }
    let samples: Vec<f64> = (0..repeats)
        .map(|_| {
            let t = Instant::now();
            run();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    let ms = median(&samples);
    OpTiming {
        name: name.to_string(),
        elements,
        ms,
        elems_per_ns: elements as f64 / (ms * 1e6),
    }
}

fn random<const D: usize>(shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::random(shape, Distribution::Normal(0.0, 1.0), device)
}

/// Runs the operation timings; `filter` keeps only names that contain it.
pub fn run(config: &FrozenConfig, repeats: usize, filter: Option<&str>) -> Vec<OpTiming> {
    let device = Device::flex();
    device.seed(config.train.seed);
    let m = &config.model;
    let (b, t, d, h, f) = (
        config.train.batch_size,
        m.seq_len,
        m.d_model,
        m.n_heads,
        m.d_ff,
    );
    let vocab = config.tokenizer.vocab_size;
    let wanted = |name: &str| filter.is_none_or(|f| name.contains(f));
    let mut out = Vec::new();
    let mut add = |timing: OpTiming| {
        if wanted(&timing.name) {
            out.push(timing);
        }
    };

    // The activation shapes of one layer, and the widest ones of the step.
    let shapes: [(&str, [usize; 2]); 4] = [
        ("[B*T,D]", [b * t, d]),
        ("[B*T,F]", [b * t, f]),
        ("[B*H*T,T]", [b * h * t, t]),
        ("[B*T,V]", [b * t, vocab]),
    ];
    for (label, shape) in shapes {
        let n = shape[0] * shape[1];
        let x = random(shape, &device);
        let y = random(shape, &device);
        let positive = x.clone().abs().add_scalar(0.5);
        let mask = x.clone().greater_elem(0.0);
        let row_mask = mask.clone().slice([0..shape[0], 0..1]);
        let r = repeats;

        add(time(&format!("add {label}"), n, r, || {
            std::hint::black_box(x.clone() + y.clone());
        }));
        add(time(&format!("sub {label}"), n, r, || {
            std::hint::black_box(x.clone() - y.clone());
        }));
        add(time(&format!("mul {label}"), n, r, || {
            std::hint::black_box(x.clone() * y.clone());
        }));
        add(time(&format!("div {label}"), n, r, || {
            std::hint::black_box(x.clone() / positive.clone());
        }));
        add(time(&format!("add_scalar {label}"), n, r, || {
            std::hint::black_box(x.clone().add_scalar(1.5));
        }));
        add(time(&format!("mul_scalar {label}"), n, r, || {
            std::hint::black_box(x.clone().mul_scalar(1.25));
        }));
        add(time(&format!("relu {label}"), n, r, || {
            std::hint::black_box(relu(x.clone()));
        }));
        add(time(&format!("exp {label}"), n, r, || {
            std::hint::black_box(x.clone().exp());
        }));
        add(time(&format!("gelu {label}"), n, r, || {
            std::hint::black_box(gelu(x.clone()));
        }));
        add(time(&format!("sqrt {label}"), n, r, || {
            std::hint::black_box(positive.clone().sqrt());
        }));
        add(time(&format!("mask_fill {label}"), n, r, || {
            std::hint::black_box(x.clone().mask_fill(mask.clone(), f32::NEG_INFINITY));
        }));
        add(time(&format!("mask_fill rows {label}"), n, r, || {
            std::hint::black_box(x.clone().mask_fill(row_mask.clone(), 0.0));
        }));
        add(time(&format!("cast f32->bf16 {label}"), n, r, || {
            std::hint::black_box(x.clone().cast(FloatDType::BF16));
        }));
        add(time(&format!("sum {label}"), n, r, || {
            std::hint::black_box(x.clone().sum());
        }));
        add(time(&format!("sum_dim(1) {label}"), n, r, || {
            std::hint::black_box(x.clone().sum_dim(1));
        }));
        add(time(&format!("softmax(1) {label}"), n, r, || {
            std::hint::black_box(softmax(x.clone(), 1));
        }));
    }

    // Batched matrix products as the attention layer issues them, and the linear layers.
    let q = random([b * h, t, d / h], &device);
    let kt = random([b * h, d / h, t], &device);
    let w = random([b * h, t, t], &device);
    let v = random([b * h, t, d / h], &device);
    let flops = |m: usize, k: usize, n: usize, batch: usize| 2 * batch * m * k * n;
    let gflops = |name: &str, fl: usize, repeats: usize, run: &dyn Fn()| {
        let mut timing = time(name, fl, repeats, run);
        // For matrix products `elements` carries FLOPs, so `elems_per_ns` is GFLOP/s.
        timing.elems_per_ns = fl as f64 / (timing.ms * 1e6);
        timing
    };
    add(gflops(
        "matmul q.kT [B*H,T,dh]x[B*H,dh,T]",
        flops(t, d / h, t, b * h),
        repeats,
        &|| {
            std::hint::black_box(q.clone().matmul(kt.clone()));
        },
    ));
    add(gflops(
        "matmul w.v [B*H,T,T]x[B*H,T,dh]",
        flops(t, t, d / h, b * h),
        repeats,
        &|| {
            std::hint::black_box(w.clone().matmul(v.clone()));
        },
    ));
    let big = random([4, 1024, 1024], &device);
    add(gflops(
        "matmul [4,1024,1024]x[4,1024,1024]",
        flops(1024, 1024, 1024, 4),
        repeats,
        &|| {
            std::hint::black_box(big.clone().matmul(big.clone()));
        },
    ));
    let (x2, w2) = (random([b * t, d], &device), random([d, d], &device));
    add(gflops(
        "matmul [B*T,D]x[D,D]",
        flops(b * t, d, d, 1),
        repeats,
        &|| {
            std::hint::black_box(x2.clone().matmul(w2.clone()));
        },
    ));
    let (x3, w3) = (random([b * t, d], &device), random([d, f], &device));
    add(gflops(
        "matmul [B*T,D]x[D,F]",
        flops(b * t, d, f, 1),
        repeats,
        &|| {
            std::hint::black_box(x3.clone().matmul(w3.clone()));
        },
    ));
    let (x4, w4) = (random([b * t, d], &device), random([d, vocab], &device));
    add(gflops(
        "matmul [B*T,D]x[D,V]",
        flops(b * t, d, vocab, 1),
        repeats,
        &|| {
            std::hint::black_box(x4.clone().matmul(w4.clone()));
        },
    ));
    out
}

/// Markdown table of the timings.
pub fn table(timings: &[OpTiming]) -> String {
    let mut out = String::from("| operation | elements | ms | elems/ns |\n|---|---|---|---|\n");
    for t in timings {
        out.push_str(&format!(
            "| {} | {} | {:.3} | {:.2} |\n",
            t.name, t.elements, t.ms, t.elems_per_ns
        ));
    }
    out
}
