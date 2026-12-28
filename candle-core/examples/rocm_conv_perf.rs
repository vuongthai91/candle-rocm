//! Perf probe for the optimized ROCm conv/matmul paths (candle-core only).
use candle_core::{backend::BackendDevice, Device, DType, Tensor};
use std::time::Instant;

fn bench(dev: &Device, label: &str, f: impl Fn() -> candle_core::Result<Tensor>) {
    for _ in 0..3 {
        let _ = f();
        let _ = dev.synchronize();
    }
    let s = Instant::now();
    for _ in 0..5 {
        let _ = f();
        let _ = dev.synchronize();
    }
    println!("  {label:<52} {:8.3} ms", s.elapsed().as_secs_f64() * 1e3 / 5.0);
}

fn main() -> anyhow::Result<()> {
    let dev = Device::new_rocm(0)?;
    println!("=== conv2d ===");
    let x1 = Tensor::randn(0f32, 1f32, (64, 1, 28, 28), &dev)?;
    let k1 = Tensor::randn(0f32, 1f32, (32, 1, 5, 5), &dev)?;
    bench(&dev, "conv1 fwd [64,1,28,28]*[32,1,5,5]", || x1.conv2d(&k1, 0, 1, 1, 1));
    let xt = Tensor::randn(0f32, 1f32, (1, 64, 28, 28), &dev)?;
    let gt = Tensor::randn(0f32, 1f32, (32, 64, 24, 24), &dev)?;
    bench(&dev, "conv1 grad_kernel [1,64,28,28]*[32,64,24,24]", || xt.conv2d(&gt, 0, 1, 1, 1));

    println!("=== matmul backward (split-K grad_w) ===");
    let x = Tensor::randn(0f32, 1f32, (60000, 784), &dev)?;
    let dy = Tensor::randn(0f32, 1f32, (60000, 10), &dev)?;
    let xt2 = x.t()?;
    bench(&dev, "grad_w x.t()[784,60000] @ dy[60000,10]", || xt2.matmul(&dy));

    println!("=== large-batch conv2d (chunked, no CPU fallback) ===");
    let big = Tensor::randn(0f32, 1f32, (10000, 32, 12, 12), &dev)?;
    let bk = Tensor::randn(0f32, 1f32, (64, 32, 5, 5), &dev)?;
    bench(&dev, "conv2d 10k x [32,12,12]*[64,32,5,5]", || big.conv2d(&bk, 2, 1, 1, 1));
    Ok(())
}
