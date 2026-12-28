//! Verify the GPU fill (const_set) and split-reduce paths against CPU.
use candle_core::{backend::BackendDevice, Device, DType, Tensor};

fn max_diff(a: &Tensor, b: &Tensor) -> anyhow::Result<f32> {
    let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    anyhow::Ok(av.iter().zip(&bv).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max))
}

fn main() -> anyhow::Result<()> {
    let cpu = Device::Cpu;
    let rocm = Device::new_rocm(0)?;

    // --- const_set / ones / full / zeros / zero_set / one_set (GPU fill) ---
    let d = max_diff(
        &Tensor::ones((64, 32, 24, 24), DType::F32, &cpu)?,
        &Tensor::ones((64, 32, 24, 24), DType::F32, &rocm)?,
    )?;
    println!("[ones f32 1.18M] max diff = {d:.2e}");
    assert!(d < 1e-6);

    let d = max_diff(
        &Tensor::zeros((64, 32, 24, 24), DType::F32, &cpu)?,
        &Tensor::zeros((64, 32, 24, 24), DType::F32, &rocm)?,
    )?;
    println!("[zeros f32] max diff = {d:.2e}");
    assert!(d < 1e-6);

    let d = max_diff(
        &Tensor::full(2.5f32, (100, 100), &cpu)?,
        &Tensor::full(2.5f32, (100, 100), &rocm)?,
    )?;
    println!("[full 2.5 f32] max diff = {d:.2e}");
    assert!(d < 1e-6);

    let d = max_diff(
        &Tensor::ones((64, 64), DType::F16, &cpu)?,
        &Tensor::ones((64, 64), DType::F16, &rocm)?,
    )?;
    println!("[ones f16] max diff = {d:.2e}");
    assert!(d < 1e-2);

    let d = max_diff(
        &Tensor::ones((64, 64), DType::BF16, &cpu)?,
        &Tensor::ones((64, 64), DType::BF16, &rocm)?,
    )?;
    println!("[ones bf16] max diff = {d:.2e}");
    assert!(d < 1e-2);

    let mut t = Tensor::ones((200, 200), DType::F32, &rocm)?;
    t.zero_set()?;
    let z = t.flatten_all()?.to_vec1::<f32>()?;
    assert!(z.iter().all(|&x| x == 0.0), "zero_set");
    t.one_set()?;
    let o = t.flatten_all()?.to_vec1::<f32>()?;
    assert!(o.iter().all(|&x| x == 1.0), "one_set");
    println!("[zero_set/one_set] OK");

    // --- split reduce (sum_all on big tensors, out_numel<=64) ---
    let n = 60000 * 784;
    let xt: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.317).sin()).collect();
    for shape in [(60000usize, 784usize), (1024, 1024)] {
        let cpu_t = Tensor::from_slice(&xt, shape, &cpu)?;
        let gpu_t = Tensor::from_slice(&xt, shape, &rocm)?;
        let c = cpu_t.sum_all()?.to_scalar::<f32>()?;
        let g = gpu_t.sum_all()?.to_scalar::<f32>()?;
        let rel = ((c - g) / c.abs().max(1.0)).abs();
        println!("[sum_all {shape:?}] cpu={c:.4} rocm={g:.4} rel={rel:.2e}");
        assert!(rel < 1e-4, "sum_all {shape:?}: rel {rel}");
    }
    // 1.18M-elem 4D reduce (the bench_sumall 3.1ms case)
    let xt4: Vec<f32> = (0..64 * 32 * 24 * 24).map(|i| ((i as f32) * 0.113).sin()).collect();
    let c = Tensor::from_slice(&xt4, (64, 32, 24, 24), &cpu)?.sum_all()?.to_scalar::<f32>()?;
    let g = Tensor::from_slice(&xt4, (64, 32, 24, 24), &rocm)?.sum_all()?.to_scalar::<f32>()?;
    let rel = ((c - g) / c.abs().max(1.0)).abs();
    println!("[sum_all 4D 1.18M] cpu={c:.4} rocm={g:.4} rel={rel:.2e}");
    assert!(rel < 1e-4);

    // small reduces stay deterministic single-block and match CPU closely
    let sc = Tensor::from_slice(&xt[..640], (64, 10), &cpu)?.sum_all()?.to_scalar::<f32>()?;
    let sg = Tensor::from_slice(&xt[..640], (64, 10), &rocm)?.sum_all()?.to_scalar::<f32>()?;
    assert!((sc - sg).abs() < 1e-3, "small sum_all");
    println!("[sum_all small 64x10] OK");

    // keepdim reduce with out_numel > 64 stays on the single-block path
    let dv = Tensor::from_slice(&xt, (1024, 1024), &rocm)?
        .sum_keepdim(1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let dcv = Tensor::from_slice(&xt, (1024, 1024), &cpu)?
        .sum_keepdim(1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let d = dv.iter().zip(&dcv).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!("[sum_keepdim 1024x1024] max diff = {d:.2e}");
    assert!(d < 1e-1, "sum_keepdim: {d}"); // 1024-term fp sums, order differs

    rocm.synchronize()?;
    println!("\nFILL/REDUCE CHECKS PASSED");
    Ok(())
}
