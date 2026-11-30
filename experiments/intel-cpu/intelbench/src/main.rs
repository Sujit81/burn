use burn_backend::ops::{ActivationOps, FloatTensorOps, ModuleOps};
use burn_backend::{DType, TensorData};
use burn_flex::{Flex, FlexTensor};
use burn_std::ops::ConvOptions;
use std::time::Instant;

fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn t(shape: &[usize], seed: u64) -> FlexTensor {
    let n: usize = shape.iter().product();
    FlexTensor::from_data(TensorData::new(rand_vec(n, seed), shape.to_vec()))
}

fn cast(x: FlexTensor, dt: DType) -> FlexTensor {
    <Flex as FloatTensorOps<Flex>>::float_cast(x, dt.into())
}

/// Median wall time in milliseconds over `iters` runs after one warmup.
fn bench(iters: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut v: Vec<f64> = (0..iters)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let threads = std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "all".into());
    let tag = if cfg!(feature = "x86-v4") {
        "x86-v4"
    } else {
        "default"
    };
    println!("## build={tag} threads={threads}");

    // ---- matmul ----
    for &n in &[512usize, 1024, 2048] {
        let a = t(&[n, n], 1);
        let b = t(&[n, n], 2);
        let ms = bench(5, || {
            let _ = Flex::float_matmul(a.clone(), b.clone());
        });
        let gflops = 2.0 * (n as f64).powi(3) / (ms * 1e6);
        println!("matmul_f32 {n}^3: {ms:.2} ms  {gflops:.1} GFLOP/s");
    }
    for (dt, name) in [(DType::BF16, "bf16"), (DType::F16, "f16")] {
        let n = 1024;
        let a = cast(t(&[n, n], 1), dt);
        let b = cast(t(&[n, n], 2), dt);
        let ms = bench(5, || {
            let _ = Flex::float_matmul(a.clone(), b.clone());
        });
        let gflops = 2.0 * (n as f64).powi(3) / (ms * 1e6);
        println!("matmul_{name} {n}^3: {ms:.2} ms  {gflops:.1} GFLOP/s");
    }
    {
        // attention-like batched: [64, 128, 64] x [64, 64, 128]
        let a = t(&[64, 128, 64], 3);
        let b = t(&[64, 64, 128], 4);
        let ms = bench(10, || {
            let _ = Flex::float_matmul(a.clone(), b.clone());
        });
        let gflops = 2.0 * 64.0 * 128.0 * 64.0 * 128.0 / (ms * 1e6);
        println!("matmul_batched 64x[128x64x128]: {ms:.3} ms  {gflops:.1} GFLOP/s");
    }

    // ---- elementwise (shared inputs, as autodiff keeps them) ----
    for &n in &[1usize << 20, 1 << 24] {
        let x = t(&[n], 5);
        let y = t(&[n], 6);
        let gbps = |ms: f64, bytes: usize| bytes as f64 / (ms * 1e6);
        let add = bench(10, || {
            let _ = Flex::float_add(x.clone(), y.clone());
        });
        let relu = bench(10, || {
            let _ = Flex::relu(x.clone());
        });
        let relu_bw = bench(10, || {
            let _ = Flex::relu_backward(x.clone(), y.clone());
        });
        let exp = bench(10, || {
            let _ = Flex::float_exp(x.clone());
        });
        let sqrt = bench(10, || {
            let _ = Flex::float_sqrt(x.clone());
        });
        let sig_bw = bench(10, || {
            let _ = Flex::sigmoid_backward(x.clone(), y.clone());
        });
        println!(
            "elemwise n={n}: add {add:.3}ms ({:.1} GB/s) | relu {relu:.3}ms ({:.1}) | relu_bw {relu_bw:.3}ms ({:.1}) | exp {exp:.3}ms | sqrt {sqrt:.3}ms | sigmoid_bw {sig_bw:.3}ms ({:.1})",
            gbps(add, n * 12),
            gbps(relu, n * 8),
            gbps(relu_bw, n * 12),
            gbps(sig_bw, n * 12)
        );
    }

    // ---- bias-add broadcast [B*T, C] + [C] ----
    {
        let x = t(&[4096, 1024], 7);
        let b = <Flex as FloatTensorOps<Flex>>::float_reshape(t(&[1024], 8), [1, 1024].into());
        let ms = bench(10, || {
            let _ = Flex::float_add(x.clone(), b.clone());
        });
        println!("bias_add [4096,1024]+[1,1024]: {ms:.3} ms");
        let ms = bench(10, || {
            let _ = Flex::float_sum_dim(x.clone(), 0);
        });
        println!("bias_grad sum_dim0 [4096,1024]: {ms:.3} ms");
    }

    // ---- softmax / layer_norm: fused (Flex) vs decomposed (what autodiff runs) ----
    {
        let x = t(&[64 * 128, 512], 9);
        let fused = bench(10, || {
            let _ = Flex::softmax(x.clone(), 1);
        });
        let decomposed = bench(10, || {
            let m = Flex::float_max_dim(x.clone(), 1);
            let s = Flex::float_sub(x.clone(), m);
            let e = Flex::float_exp(s);
            let z = Flex::float_sum_dim(e.clone(), 1);
            let _ = Flex::float_div(e, z);
        });
        println!(
            "softmax [8192,512]: fused {fused:.3} ms | decomposed {decomposed:.3} ms ({:.1}x)",
            decomposed / fused
        );

        let x = t(&[4096, 1024], 10);
        let g = t(&[1024], 11);
        let bta = t(&[1024], 12);
        let fused = bench(10, || {
            let _ = Flex::layer_norm(x.clone(), g.clone(), Some(bta.clone()), 1e-5);
        });
        let decomposed = bench(10, || {
            let mean = Flex::float_mean_dim(x.clone(), 1);
            let c = Flex::float_sub(x.clone(), mean);
            let var = Flex::float_mean_dim(Flex::float_mul(c.clone(), c.clone()), 1);
            let d = Flex::float_sqrt(Flex::float_add_scalar(var, 1e-5f64.into()));
            let nrm = Flex::float_div(c, d);
            let gb = Flex::float_reshape(g.clone(), [1, 1024].into());
            let bb = Flex::float_reshape(bta.clone(), [1, 1024].into());
            let _ = Flex::float_add(Flex::float_mul(nrm, gb), bb);
        });
        println!(
            "layer_norm [4096,1024]: fused {fused:.3} ms | decomposed {decomposed:.3} ms ({:.1}x)",
            decomposed / fused
        );
    }

    // ---- conv2d forward vs default backward passes ----
    for &(b, c, hw, k, co) in &[
        (16usize, 64usize, 56usize, 3usize, 64usize),
        (32, 256, 14, 3, 256),
    ] {
        let x = t(&[b, c, hw, hw], 13);
        let w = t(&[co, c, k, k], 14);
        let opts = ConvOptions::new([1, 1], [1, 1], [1, 1], 1);
        let fwd = bench(3, || {
            let _ = Flex::conv2d(x.clone(), w.clone(), None, opts.clone());
        });
        let gy = t(&[b, co, hw, hw], 15);
        let wgrad = bench(3, || {
            let _ = Flex::conv2d_weight_backward(x.clone(), w.clone(), gy.clone(), opts.clone());
        });
        let xgrad = bench(3, || {
            let _ = Flex::conv2d_x_backward(x.clone(), w.clone(), gy.clone(), opts.clone());
        });
        let gflop = 2.0 * (b * co * hw * hw * c * k * k) as f64 / 1e9;
        println!(
            "conv2d {b}x{c}x{hw}x{hw} k{k} co{co}: fwd {fwd:.1} ms ({:.0} GFLOP/s) | dW {wgrad:.1} ms ({:.0}) | dX {xgrad:.1} ms ({:.0})",
            gflop / (fwd / 1e3),
            gflop / (wgrad / 1e3),
            gflop / (xgrad / 1e3)
        );
    }
}
