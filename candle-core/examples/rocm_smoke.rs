//! ROCm backend smoke test: exercises the ops Higgs TTS needs on the GPU.
//! Run: HIP_ARCH=gfx1030 cargo run -p candle-core --features rocm --example rocm_smoke

use candle_core::{DType, Device, Tensor};

fn main() -> anyhow::Result<()> {
    let device = Device::new_rocm(0)?;
    println!("device: {:?}", device.as_rocm_device()?.gpu_name().ok());

    // 1. matmul (rocBLAS): [2, 4] @ [4, 3] -> [2, 3]
    let a = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6., 7., 8.], (2, 4), &device)?;
    let b = Tensor::from_vec(
        vec![1f32, 0., 2., 0., 1., 2., 1., 1., 1., 2., 0., 1.],
        (4, 3),
        &device,
    )?;
    let c = a.matmul(&b)?;
    let c_cpu = c.to_device(&Device::Cpu)?;
    println!("matmul: {:?}", c_cpu.flatten_all()?.to_vec1::<f32>()?);
    // expected: [12, 2, 12, 35, 6, 32]

    // 2. softmax (manual: unary exp + broadcast div — the ROCm kernel paths)
    let logits = Tensor::from_vec(vec![1f32, 2., 3.], (3,), &device)?;
    let max = logits.max_all()?.to_scalar::<f32>()?;
    let exp = logits.affine(1., -max as f64)?.exp()?;
    let inv_sum = 1.0 / exp.sum_all()?.to_scalar::<f32>()? as f64;
    let probs = exp.affine(inv_sum, 0.)?;
    let p = probs.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
    let sum: f32 = p.iter().sum();
    println!("softmax: {:?} (sum={sum})", p);
    assert!((sum - 1.0).abs() < 1e-5, "softmax must sum to 1");

    // 3. embedding gather (index_select) — the TTS prompt head path
    let table = Tensor::from_vec(vec![1f32, 1., 2., 2., 3., 3.], (3, 2), &device)?;
    let ids = Tensor::from_vec(vec![0u32, 2u32], (2,), &device)?;
    let emb = table.index_select(&ids, 0)?;
    let e = emb.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
    println!("embed: {e:?}");
    assert_eq!(e, vec![vec![1.0, 1.0], vec![3.0, 3.0]]);

    // 4. affine + to_dtype (BF16 round-trip — the working dtype on RDNA2)
    let x = Tensor::from_vec(vec![1f32, 2., 3.], (3,), &device)?;
    let y = x
        .affine(2., 1.)?
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F32)?;
    let y = y.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
    println!("affine+bf16: {y:?}");
    assert!((y[2] - 7.0).abs() < 1e-2);

    // 5. reduce on GPU
    let m = x.to_device(&device)?.mean_all()?.to_scalar::<f32>()?;
    println!("mean_all: {m}");

    println!("ROCM SMOKE OK");
    Ok(())
}
