//! Verification harness for ROCm backend bug fixes #1–#5 (code review).
//!
//! Run on an RX 6900 XT (gfx1030):
//!   cargo run --release -p candle-core-mold --features rocm --example rocm_bugfixes
//!
//! Covered:
//!   #1  randn / rand_uniform returned stack-garbage (DeviceBuffer struct
//!       reinterpreted as data bytes) — now statistical range/mean/std checks.
//!   #2  rand_uniform(lo, hi) called the nonexistent `map_scalar_f32` kernel
//!       — now exercises the added kernel via a [2, 3] range check.
//!   #3  RMSNorm GPU path hardcoded eps=1e-6 — a test CustomOp2 named
//!       "rms-norm" carries eps via `rocm_eps`; GPU must match CPU for
//!       eps=1e-5 AND eps=1e-2, and the two eps values must differ.
//!   #4  conv2d ignored params.dilation — dilation=2 conv must match CPU.
//!   #5  BF16 embedding gather used nonexistent kernels — verified here via
//!       index_select (the same kernels the matmul special case now calls);
//!       the matmul path itself has a unit test
//!       (`rocm_bf16_embedding_gather` in rocm_backend/storage.rs).

use candle_core::backend::BackendDevice;
use candle_core::op::BackpropOp;
use candle_core::{CpuStorage, DType, Device, Layout, Shape, Storage, Tensor};

/// Minimal "rms-norm" CustomOp2 that exposes its eps through `rocm_eps`,
/// mirroring candle-nn's RmsNorm op. The ROCm backend dispatches this by
/// name to the rmsnorm_* kernels and reads eps from here.
struct RmsNormOp {
    eps: f32,
}

impl candle_core::CustomOp2 for RmsNormOp {
    fn name(&self) -> &'static str {
        "rms-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let (CpuStorage::F32(x), CpuStorage::F32(w)) = (s1, s2) else {
            candle_core::bail!("test op only supports F32");
        };
        let _ = l2;
        let dims = l1.dims();
        let n = dims[dims.len() - 1];
        let rows = l1.shape().elem_count() / n;
        let mut out = vec![0f32; x.len()];
        for r in 0..rows {
            let row = &x[r * n..(r + 1) * n];
            let sum2: f32 = row.iter().map(|v| v * v).sum();
            let inv = 1.0 / ((sum2 / n as f32 + self.eps).sqrt());
            for (o, (xx, ww)) in
                out[r * n..(r + 1) * n].iter_mut().zip(row.iter().zip(w.iter()))
            {
                *o = *xx * inv * *ww;
            }
        }
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    fn rocm_eps(&self) -> Option<f32> {
        Some(self.eps)
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// BF16 `[6, 4]` table, index_select on dim 0 with the given ids; compares
/// the GPU result against the CPU one. Exercises `index_select_bf16` (u32
/// ids) / `index_select_i64_bf16` (i64 ids) — the kernels the BF16
/// embedding-lookup matmul path now dispatches to.
fn check_bf16_index_select<T>(
    dev: &Device,
    table_vals: &[f32],
    ids: Vec<T>,
    tag: &str,
) -> candle_core::Result<()>
where
    T: candle_core::WithDType + Copy,
{
    let table_gpu =
        Tensor::from_vec(table_vals.to_vec(), (6, 4), dev)?.to_dtype(DType::BF16)?;
    let table_cpu =
        Tensor::from_vec(table_vals.to_vec(), (6, 4), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let n_ids = ids.len();
    let gpu_out = table_gpu
        .index_select(&Tensor::from_vec(ids.clone(), (n_ids,), dev)?, 0)?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?;
    let cpu_out = table_cpu
        .index_select(&Tensor::from_vec(ids, (n_ids,), &Device::Cpu)?, 0)?
        .to_dtype(DType::F32)?;
    let gpu_v = gpu_out.flatten_all()?.to_vec1::<f32>()?;
    let cpu_v = cpu_out.flatten_all()?.to_vec1::<f32>()?;
    let diff = max_abs_diff(&gpu_v, &cpu_v);
    println!("[#5] BF16 index_select ({tag} ids): max diff {diff:.2e}");
    assert!(diff < 1e-3, "BF16 index_select ({tag}) mismatch: {diff}");
    Ok(())
}

fn main() -> candle_core::Result<()> {
    let dev = Device::new_rocm(0)?;
    println!("device: {:?}", dev.as_rocm_device()?.gpu_name().ok());

    // ── #1: randn must produce real normal samples, not stack garbage ──────
    let r = Tensor::randn(0f32, 1f32, (2048, 512), &dev)?;
    let v = r.flatten_all()?.to_vec1::<f32>()?;
    assert!(v.iter().all(|x| x.is_finite()), "randn produced non-finite values");
    let n = v.len() as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    println!("[#1] randn: mean={mean:.4} std={std:.4} (expect ~0 / ~1)");
    assert!(mean.abs() < 0.02, "randn mean off: {mean}");
    assert!((std - 1.0).abs() < 0.02, "randn std off: {std}");

    // ── #1 + #2: rand_uniform with lo/hi exercises map_scalar_f32 ─────────
    let rocm = dev.as_rocm_device()?.clone();
    let uniform = |lo: f64, hi: f64| -> candle_core::Result<Tensor> {
        let shape = Shape::from((1 << 16,));
        let storage = rocm.rand_uniform(&shape, DType::F32, lo, hi)?;
        Ok(Tensor::from_storage(
            Storage::Rocm(storage),
            shape,
            BackpropOp::none(),
            false,
        ))
    };

    let r = uniform(2.0, 3.0)?;
    let v = r.to_vec1::<f32>()?;
    assert!(
        v.iter().all(|&x| (2.0..=3.0).contains(&x)),
        "rand_uniform(2,3) out of range"
    );
    println!("[#2] rand_uniform(2,3): ok ({} values in range)", v.len());

    let r = uniform(0.0, 1.0)?;
    let v = r.to_vec1::<f32>()?;
    assert!(v.iter().all(|&x| (0.0..=1.0).contains(&x)));
    println!("[#1] rand_uniform(0,1): ok");

    // ── #3: RMSNorm must honor the op's eps on GPU ─────────────────────────
    let x_data: Vec<f32> = (0..4 * 64)
        .map(|i| ((i as f32) * 0.37).sin() * 0.01)
        .collect();
    let w_data: Vec<f32> = (0..64).map(|i| 1.0 + (i as f32) * 0.01).collect();
    let x_gpu = Tensor::from_vec(x_data.clone(), (4, 64), &dev)?;
    let w_gpu = Tensor::from_vec(w_data.clone(), (64,), &dev)?;
    let x_cpu = Tensor::from_vec(x_data.clone(), (4, 64), &Device::Cpu)?;
    let w_cpu = Tensor::from_vec(w_data.clone(), (64,), &Device::Cpu)?;

    let mut gpu_outs: Vec<(f32, Vec<f32>)> = Vec::new();
    for eps in [1e-5f32, 1e-2] {
        let op = RmsNormOp { eps };
        let gpu = x_gpu.apply_op2_no_bwd(&w_gpu, &op)?;
        let cpu = x_cpu.apply_op2_no_bwd(&w_cpu, &op)?;
        let gpu_v = gpu.to_vec2::<f32>()?;
        let cpu_v = cpu.to_vec2::<f32>()?;
        let gpu_flat: Vec<f32> = gpu_v.iter().flatten().copied().collect();
        let cpu_flat: Vec<f32> = cpu_v.iter().flatten().copied().collect();
        let diff = max_abs_diff(&gpu_flat, &cpu_flat);
        println!("[#3] rms-norm eps={eps:e}: gpu-vs-cpu max diff {diff:.2e}");
        assert!(diff < 1e-5, "rms-norm eps={eps} GPU/CPU mismatch: {diff}");
        gpu_outs.push((eps, gpu_flat));
    }
    // The two eps values must produce clearly different outputs — this is
    // what the old hardcoded eps=1e-6 could never do.
    let cross = max_abs_diff(&gpu_outs[0].1, &gpu_outs[1].1);
    println!("[#3] eps=1e-5 vs eps=1e-2 outputs differ by {cross:.3} (must be large)");
    assert!(cross > 1e-3, "eps appears to be ignored on GPU (diff={cross})");

    // ── #4: conv2d must honor dilation ─────────────────────────────────────
    let inp_data: Vec<f32> = (0..1 * 2 * 8 * 8)
        .map(|i| ((i as f32) * 0.271).sin() * 2.0)
        .collect();
    let ker_data: Vec<f32> = (0..4 * 2 * 3 * 3)
        .map(|i| ((i as f32) * 0.613).cos())
        .collect();
    let (padding, stride, dilation, groups) = (1usize, 1usize, 2usize, 1usize);
    let gpu = Tensor::from_vec(inp_data.clone(), (1, 2, 8, 8), &dev)?
        .conv2d(
            &Tensor::from_vec(ker_data.clone(), (4, 2, 3, 3), &dev)?,
            padding,
            stride,
            dilation,
            groups,
        )?;
    let cpu = Tensor::from_vec(inp_data, (1, 2, 8, 8), &Device::Cpu)?
        .conv2d(
            &Tensor::from_vec(ker_data, (4, 2, 3, 3), &Device::Cpu)?,
            padding,
            stride,
            dilation,
            groups,
        )?;
    assert_eq!(gpu.shape(), cpu.shape(), "conv2d dilated shape mismatch");
    let gpu_v = gpu.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let cpu_v = cpu.flatten_all()?.to_vec1::<f32>()?;
    let diff = max_abs_diff(&gpu_v, &cpu_v);
    println!("[#4] conv2d dilation=2 {:?}: gpu-vs-cpu max diff {diff:.2e}", gpu.shape());
    assert!(diff < 1e-4, "conv2d dilation GPU/CPU mismatch: {diff}");

    // ── #5: BF16 row-gather kernels (used by the embedding path) ───────────
    let table_vals: Vec<f32> = (0..6 * 4)
        .map(|i| ((i as f32) * 0.419).sin() * 3.0)
        .collect();
    check_bf16_index_select(
        &dev,
        &table_vals,
        vec![5u32, 0, 3, 1],
        "u32",
    )?;
    check_bf16_index_select(
        &dev,
        &table_vals,
        vec![5i64, 0, 3, 1],
        "i64",
    )?;

    println!("ALL ROCM BUGFIX CHECKS PASSED");
    Ok(())
}