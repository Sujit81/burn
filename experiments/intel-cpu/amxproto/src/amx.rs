//! Feasibility check: Intel AMX-BF16 GEMM from stable Rust via inline asm.
//!
//! Needs a Sapphire Rapids or newer Xeon and Linux 5.16+. The AMX intrinsics, target features and
//! `is_x86_feature_detected!("amx-*")` are unstable, so detection uses raw CPUID and the tile
//! permission is requested with a raw `arch_prctl` syscall.
use std::arch::asm;
use std::time::Instant;

const ARCH_REQ_XCOMP_PERM: u64 = 0x1023;
const XFEATURE_XTILEDATA: u64 = 18;

fn request_amx() -> bool {
    let ret: i64;
    unsafe {
        asm!("syscall", inlateout("rax") 158i64 => ret, in("rdi") ARCH_REQ_XCOMP_PERM,
             in("rsi") XFEATURE_XTILEDATA, lateout("rcx") _, lateout("r11") _, options(nostack));
    }
    ret == 0
}

#[repr(C, align(64))]
struct TileCfg {
    palette: u8,
    start_row: u8,
    _r: [u8; 14],
    colsb: [u16; 16],
    rows: [u8; 16],
}

fn load_cfg() {
    // tmm0..3: C 16x16 f32; tmm4,5: A 16 rows x 32 bf16; tmm6,7: B (VNNI) 16 rows x 64 bytes
    let mut cfg = TileCfg {
        palette: 1,
        start_row: 0,
        _r: [0; 14],
        colsb: [0; 16],
        rows: [0; 16],
    };
    for i in 0..8 {
        cfg.colsb[i] = 64;
        cfg.rows[i] = 16;
    }
    unsafe {
        asm!("ldtilecfg [{}]", in(reg) &cfg, options(nostack));
    }
}

fn f32_to_bf16(x: f32) -> u16 {
    // round to nearest even
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// Pack B[K,N] row-major into VNNI tiles: [n/16][k/32][16 kpairs][16 n][2].
fn pack_b(b: &[u16], k: usize, n: usize) -> Vec<u16> {
    let mut out = vec![0u16; k * n];
    let mut o = 0;
    for nb in (0..n).step_by(16) {
        for kb in (0..k).step_by(32) {
            for kp in 0..16 {
                for j in 0..16 {
                    for e in 0..2 {
                        out[o] = b[(kb + 2 * kp + e) * n + nb + j];
                        o += 1;
                    }
                }
            }
        }
    }
    out
}

/// C[M,N] f32 = A[M,K] bf16 (row-major) x B (packed). M,N multiple of 32, K multiple of 32.
fn gemm_amx(a: &[u16], bp: &[u16], c: &mut [f32], m: usize, n: usize, k: usize) {
    let kt = k / 32; // B tiles per n-block
    let a_stride = (k * 2) as u64;
    let c_stride = (n * 4) as u64;
    let b_stride = 64u64;
    for m0 in (0..m).step_by(32) {
        for n0 in (0..n).step_by(32) {
            unsafe {
                asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    "tilezero tmm2",
                    "tilezero tmm3",
                    options(nostack)
                );
            }
            let b0 = &bp[(n0 / 16) * kt * 512..];
            let b1 = &bp[(n0 / 16 + 1) * kt * 512..];
            for kk in 0..kt {
                let pa0 = a[m0 * k + kk * 32..].as_ptr();
                let pa1 = a[(m0 + 16) * k + kk * 32..].as_ptr();
                let pb0 = b0[kk * 512..].as_ptr();
                let pb1 = b1[kk * 512..].as_ptr();
                unsafe {
                    asm!(
                        "tileloadd tmm4, [{a0} + {sa}*1]",
                        "tileloadd tmm5, [{a1} + {sa}*1]",
                        "tileloadd tmm6, [{b0} + {sb}*1]",
                        "tileloadd tmm7, [{b1} + {sb}*1]",
                        "tdpbf16ps tmm0, tmm4, tmm6",
                        "tdpbf16ps tmm1, tmm4, tmm7",
                        "tdpbf16ps tmm2, tmm5, tmm6",
                        "tdpbf16ps tmm3, tmm5, tmm7",
                        a0 = in(reg) pa0, a1 = in(reg) pa1, b0 = in(reg) pb0, b1 = in(reg) pb1,
                        sa = in(reg) a_stride, sb = in(reg) b_stride, options(nostack, readonly));
                }
            }
            let pc = c[m0 * n + n0..].as_mut_ptr();
            unsafe {
                asm!(
                    "tilestored [{c} + {s}*1], tmm0",
                    "tilestored [{c1} + {s}*1], tmm1",
                    "tilestored [{c2} + {s}*1], tmm2",
                    "tilestored [{c3} + {s}*1], tmm3",
                    c = in(reg) pc, c1 = in(reg) pc.add(16), c2 = in(reg) pc.add(16 * n),
                    c3 = in(reg) pc.add(16 * n + 16), s = in(reg) c_stride, options(nostack));
            }
        }
    }
}

/// Peak: 4 independent accumulators, operands stay in tiles (no memory traffic).
fn peak(iters: usize) -> f64 {
    let a = vec![0x3f80u16; 16 * 32];
    let bp = vec![0x3f80u16; 16 * 32];
    unsafe {
        asm!("tileloadd tmm4, [{p} + {s}*1]", "tileloadd tmm5, [{p} + {s}*1]",
                  "tileloadd tmm6, [{q} + {s}*1]", "tileloadd tmm7, [{q} + {s}*1]",
                  "tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3",
                  p = in(reg) a.as_ptr(), q = in(reg) bp.as_ptr(), s = in(reg) 64u64, options(nostack));
    }
    let t = Instant::now();
    for _ in 0..iters {
        unsafe {
            asm!(
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                options(nostack, nomem)
            );
        }
    }
    let s = t.elapsed().as_secs_f64();
    (iters as f64 * 4.0 * 16.0 * 16.0 * 32.0 * 2.0) / s / 1e9
}

pub fn run() {
    let edx = core::arch::x86_64::__cpuid_count(7, 0).edx;
    // CPUID.(EAX=7,ECX=0):EDX bit 22 = AMX-BF16, bit 24 = AMX-TILE (detection macro is unstable)
    let cpu_ok = (edx >> 22) & 1 == 1 && (edx >> 24) & 1 == 1;
    println!("cpuid amx-bf16+amx-tile: {cpu_ok}");
    if !cpu_ok || !request_amx() {
        println!("AMX unavailable (cpuid or ARCH_REQ_XCOMP_PERM refused)");
        return;
    }
    load_cfg();
    println!(
        "AMX tile peak (1 core, operands in tiles): {:.0} GFLOP/s",
        peak(20_000_000)
    );

    for &sz in &[512usize, 1024, 2048] {
        let (m, n, k) = (sz, sz, sz);
        let af: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0)
            .collect();
        let bf: Vec<f32> = (0..k * n)
            .map(|i| ((i * 104729 % 1000) as f32 / 500.0) - 1.0)
            .collect();
        let a: Vec<u16> = af.iter().map(|&x| f32_to_bf16(x)).collect();
        let b: Vec<u16> = bf.iter().map(|&x| f32_to_bf16(x)).collect();
        let t0 = Instant::now();
        let bp = pack_b(&b, k, n);
        let pack_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut c = vec![0f32; m * n];
        gemm_amx(&a, &bp, &mut c, m, n, k); // warmup
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            gemm_amx(&a, &bp, &mut c, m, n, k);
            best = best.min(t.elapsed().as_secs_f64());
        }
        // correctness vs f64 reference on sampled entries (bf16-rounded inputs)
        let mut max_rel = 0f64;
        for s in 0..256 {
            let (i, j) = ((s * 37) % m, (s * 101) % n);
            let mut r = 0f64;
            for p in 0..k {
                r += bf16_to_f32(a[i * k + p]) as f64 * bf16_to_f32(b[p * n + j]) as f64;
            }
            let rel = ((c[i * n + j] as f64 - r).abs()) / (r.abs() + 1.0);
            max_rel = max_rel.max(rel);
        }
        let gflops = 2.0 * (m * n * k) as f64 / best / 1e9;
        println!(
            "amx_bf16 gemm {sz}^3 (1 core, naive blocking): {:.2} ms {gflops:.0} GFLOP/s | B pack {pack_ms:.2} ms | max rel err {max_rel:.1e}",
            best * 1e3
        );
    }
    unsafe {
        asm!("tilerelease", options(nostack, nomem));
    }
}
