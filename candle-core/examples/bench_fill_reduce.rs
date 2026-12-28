//! Timing for the fixed const_set / split-reduce / upload paths.
use candle_core::{backend::BackendDevice, Device, DType, Tensor};
use std::time::Instant;

fn bench(dev: &Device, label: &str, f: impl Fn() -> candle_core::Result<()>) {
    for _ in 0..3 {
        let _ = f();
        let _ = dev.synchronize();
    }
    let s = Instant::now();
    for _ in 0..5 {
        let _ = f();
        let _ = dev.synchronize();
    }
    println!("  {label:<52} {:9.3} ms", s.elapsed().as_secs_f64() * 1e3 / 5.0);
}

fn main() -> anyhow::Result<()> {
    let dev = Device::new_rocm(0)?;
    let t4 = Tensor::randn(0f32, 1f32, (64, 32, 24, 24), &dev)?;
    bench(&dev, "Tensor::ones((64,32,24,24)) [fill]", || {
        Tensor::ones((64, 32, 24, 24), DType::F32, &dev)?;
        Ok(())
    });
    bench(&dev, "t.zero_set() [fill inplace]", || {
        t4.zero_set()?;
        Ok(())
    });
    let big = Tensor::randn(0f32, 1f32, (60000, 784), &dev)?;
    bench(&dev, "sum_all [60000,784] (47M, split)", || {
        big.sum_all()?;
        Ok(())
    });
    bench(&dev, "sum_all [64,32,24,24] (1.18M, split)", || {
        t4.sum_all()?;
        Ok(())
    });
    let small = Tensor::randn(0f32, 1f32, (60000, 1), &dev)?;
    bench(&dev, "sum_all [60000,1] (nll shape, single)", || {
        small.sum_all()?;
        Ok(())
    });
    // upload path (zero-copy cpu_storage_to_bytes replacement): the real
    // dataset flow is cpu_tensor.to_device(&gpu)
    let cpu_t = Tensor::from_slice(
        &(0..47_040_000).map(|i| (i as f32) * 1e-6).collect::<Vec<f32>>(),
        (60000, 784),
        &Device::Cpu,
    )?;
    bench(&dev, "cpu_tensor.to_device 188MB F32", || {
        let t = cpu_t.to_device(&dev)?;
        let _ = t.sum_all()?;
        Ok(())
    });
    Ok(())
}
