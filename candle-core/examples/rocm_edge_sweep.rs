//! Edge-case sweep: look for runtime errors / panics across shapes, batch
//! sizes, dtypes and ops on the ROCm backend. Also probes max_pool2d backward
//! against the analytically-correct "full grad to argmax" rule.
use candle_core::{Device, DType, Result, Tensor, Var};

fn t(name: &str, f: impl FnOnce(&Device) -> Result<()>) {
    let dev = Device::new_rocm(0).unwrap();
    match f(&dev) {
        Ok(()) => println!("  [ok]   {name}"),
        Err(e) => println!("  [ERR]  {name}: {e}"),
    }
    let _ = dev.synchronize();
}

fn main() -> anyhow::Result<()> {
    let dev = Device::new_rocm(0)?;

    println!("=== conv2d odd/small batches ===");
    for b in [1usize, 3, 7, 64, 100, 257] {
        t(&format!("conv2d b={b}"), move |dev| {
            let x = Tensor::randn(0f32, 1f32, (b, 3, 16, 16), dev)?;
            let k = Tensor::randn(0f32, 1f32, (8, 3, 3, 3), dev)?;
            x.conv2d(&k, 1, 1, 1, 1)?;
            Ok(())
        });
    }

    println!("=== conv2d batch exceeding im2col limit (chunk path) ===");
    t("conv2d b=10000 [32,12,12]*[64,32,5,5] (chunked)", move |dev| {
        let x = Tensor::randn(0f32, 1f32, (10000, 32, 12, 12), dev)?;
        let k = Tensor::randn(0f32, 1f32, (64, 32, 5, 5), dev)?;
        x.conv2d(&k, 2, 1, 1, 1)?;
        Ok(())
    });

    println!("=== matmul shapes ===");
    for (m, n, k) in [(1usize, 1, 1), (7, 13, 17), (60000, 10, 784), (1, 1, 4096)] {
        t(&format!("matmul [{m},{k}]x[{k},{n}]"), move |dev| {
            let a = Tensor::randn(0f32, 1f32, (m, k), dev)?;
            let b = Tensor::randn(0f32, 1f32, (k, n), dev)?;
            a.matmul(&b)?;
            Ok(())
        });
    }

    println!("=== dtype sweep (ones / matmul) ===");
    for dt in [DType::F32, DType::F16, DType::BF16] {
        t(&format!("ones+matmul {dt:?}"), move |dev| {
            let a = Tensor::ones((32, 64), dt, dev)?;
            let b = Tensor::ones((64, 16), dt, dev)?;
            a.matmul(&b)?;
            Ok(())
        });
    }

    println!("=== max_pool2d backward: single max -> full grad, ties -> split ===");
    // single max: [[1,2],[3,4]] pool 2x2 -> argmax at [1][1] gets the full grad
    {
        let cpu = Device::Cpu;
        let x = Var::from_tensor(&Tensor::from_slice(
            &[1f32, 2f32, 3f32, 4f32],
            (1, 1, 2, 2),
            &cpu,
        )?)?;
        let g = x.max_pool2d(2)?.sum_all()?.backward()?;
        let gx = g.get(&x).unwrap().flatten_all()?.to_vec1::<f32>()?;
        println!("  single-max grad_input = {gx:?} (expect [0,0,0,1])");
        assert!(
            (gx[3] - 1.0).abs() < 1e-6 && gx[..3].iter().all(|&v| v == 0.0),
            "single-max backward wrong: {gx:?}"
        );
    }
    // tie: [[5,5],[0,0]] pool 2x2 -> both maxima split the grad 0.5/0.5
    {
        let cpu = Device::Cpu;
        let x = Var::from_tensor(&Tensor::from_slice(
            &[5f32, 5f32, 0f32, 0f32],
            (1, 1, 2, 2),
            &cpu,
        )?)?;
        let g = x.max_pool2d(2)?.sum_all()?.backward()?;
        let gx = g.get(&x).unwrap().flatten_all()?.to_vec1::<f32>()?;
        println!("  tie grad_input      = {gx:?} (expect [0.5,0.5,0,0])");
        assert!(
            (gx[0] - 0.5).abs() < 1e-6 && (gx[1] - 0.5).abs() < 1e-6 && gx[2] == 0.0 && gx[3] == 0.0,
            "tie backward wrong: {gx:?}"
        );
    }
    // CPU vs ROCm agreement on a real conv->pool->conv shape
    {
        let xs: Vec<f32> = (0..2 * 3 * 8 * 8).map(|i| ((i as f32) * 0.31).sin()).collect();
        let mut outs = Vec::new();
        for dev in [Device::Cpu, Device::new_rocm(0)?] {
            let x = Var::from_tensor(&Tensor::from_slice(&xs, (2, 3, 8, 8), &dev)?)?;
            let k = Var::from_tensor(&Tensor::from_slice(
                &(0..4 * 3 * 3 * 3).map(|i| ((i as f32) * 0.7).cos() * 0.5).collect::<Vec<f32>>(),
                (4, 3, 3, 3),
                &dev,
            )?)?;
            let pooled = x.conv2d(&k, 1, 1, 1, 1)?.max_pool2d(2)?;
            let g = pooled.sum_all()?.backward()?;
            outs.push(g.get(&x).unwrap().flatten_all()?.to_vec1::<f32>()?);
        }
        let d = outs[0]
            .iter()
            .zip(&outs[1])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!("  conv->pool->conv grad_x CPU-vs-ROCm max diff = {d:.2e}");
        assert!(d < 1e-5, "conv->pool backward mismatch: {d}");
    }

    dev.synchronize()?;
    println!("\nEDGE SWEEP DONE (maxpool backward fixed)");
    Ok(())
}
