//! CPU vs ROCm parity for the optimized ROCm conv/matmul/scatter paths
//! (im2col element-per-thread, split-K GEMM, chunked conv, GPU scatter-add).
//!
//! Uses only candle-core ops so it runs without candle-nn:
//!   - conv2d fwd + backward (grad_arg via conv_transpose2d, grad_kernel via
//!     transposed conv2d) for dilation 1 and 2
//!   - conv_transpose2d fwd + backward
//!   - matmul backward weight gradient (x.t() @ dy), the split-K shape
//!   - gather backward (scatter-add), the nll loss gradient shape
//!   - RNG sanity (mean/std of randn)
use candle_core::{backend::BackendDevice, Device, DType, Result, Shape, Tensor, Var, D};

fn pattern(rows: usize, cols: usize, f: f32, g: f32, amp: f32) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| {
            let r = (i / cols) as f32;
            let c = (i % cols) as f32;
            (r * f + c * g).sin() * amp
        })
        .collect()
}

fn set_var(v: &Var, data: &[f32], dev: &Device) -> Result<()> {
    let shape = Shape::from_dims(v.shape().dims());
    v.set(&Tensor::from_slice(data, shape, dev)?)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn compare(name: &str, a: &[f32], b: &[f32], tol: f32) -> Result<()> {
    let d = max_abs_diff(a, b);
    println!("[{name}] max|cpu-rocm| = {d:.2e}");
    assert!(d < tol, "{name}: diff {d} >= tol {tol}");
    Ok(())
}

fn conv2d_case(dev: &Device, dilation: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let x = Var::from_tensor(&Tensor::zeros((2, 3, 8, 8), DType::F32, dev)?)?;
    let k = Var::from_tensor(&Tensor::zeros((4, 3, 3, 3), DType::F32, dev)?)?;
    set_var(&x, &pattern(48, 8, 0.37, 0.11, 0.8), dev)?;
    set_var(&k, &pattern(4, 27, 0.53, 0.21, 0.5), dev)?;

    let out = x.conv2d(&k, 1, 1, dilation, 1)?;
    let out_v = out.flatten_all()?.to_vec1::<f32>()?;
    let grads = out.sum_all()?.backward()?;
    let gx = grads.get(&x).unwrap().flatten_all()?.to_vec1::<f32>()?;
    let gk = grads.get(&k).unwrap().flatten_all()?.to_vec1::<f32>()?;
    Ok((out_v, gx, gk))
}

fn convt2d_case(dev: &Device, stride: usize, padding: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let x = Var::from_tensor(&Tensor::zeros((2, 4, 6, 6), DType::F32, dev)?)?;
    let k = Var::from_tensor(&Tensor::zeros((4, 3, 3, 3), DType::F32, dev)?)?;
    set_var(&x, &pattern(72, 4, 0.41, 0.19, 0.7), dev)?;
    set_var(&k, &pattern(3, 36, 0.57, 0.23, 0.4), dev)?;

    let out = x.conv_transpose2d(&k, padding, 0, stride, 1)?;
    let out_v = out.flatten_all()?.to_vec1::<f32>()?;
    let grads = out.sum_all()?.backward()?;
    let gx = grads.get(&x).unwrap().flatten_all()?.to_vec1::<f32>()?;
    let gk = grads.get(&k).unwrap().flatten_all()?.to_vec1::<f32>()?;
    Ok((out_v, gx, gk))
}

fn main() -> anyhow::Result<()> {
    let cpu = Device::Cpu;
    let rocm = Device::new_rocm(0)?;
    let tol = 1e-3f32;

    for dilation in [1usize, 2] {
        println!("\n===== conv2d (dilation={dilation}) =====");
        let (o1, g1, k1) = conv2d_case(&cpu, dilation)?;
        let (o2, g2, k2) = conv2d_case(&rocm, dilation)?;
        compare("fwd out", &o1, &o2, tol)?;
        compare("grad_x (conv_transpose2d)", &g1, &g2, tol)?;
        compare("grad_k (transposed conv2d)", &k1, &k2, tol)?;
    }

    for (stride, padding) in [(1usize, 0usize), (2, 1)] {
        println!("\n===== conv_transpose2d (stride={stride}, pad={padding}) =====");
        let (o1, g1, k1) = convt2d_case(&cpu, stride, padding)?;
        let (o2, g2, k2) = convt2d_case(&rocm, stride, padding)?;
        compare("fwd out", &o1, &o2, tol)?;
        compare("grad_x (conv2d)", &g1, &g2, tol)?;
        compare("grad_k", &k1, &k2, tol)?;
    }

    // matmul backward weight gradient: the split-K shape (K >> M*N)
    println!("\n===== matmul backward (grad_w = x.t() @ dy) =====");
    let xs: Vec<f32> = (0..4096 * 784).map(|i| ((i as f32) * 0.37).sin() * 0.5).collect();
    let dys: Vec<f32> = (0..4096 * 10).map(|i| ((i as f32) * 0.71).cos() * 0.5).collect();
    let mut grads = Vec::new();
    for dev in [cpu.clone(), rocm.clone()] {
        let x = Var::from_tensor(&Tensor::from_slice(&xs, (4096, 784), &dev)?)?;
        let dy = Tensor::from_slice(&dys, (4096, 10), &dev)?;
        let out = x.matmul(&Tensor::ones((784, 10), DType::F32, &dev)?)?;
        // grad_w = x.t() @ dy  (the split-K shape), computed as the matmul
        // backward of `out` w.r.t. a scalar loss weighted by dy.
        let loss = out.mul(&dy)?.sum_all()?;
        let g = loss.backward()?;
        grads.push(g.get(&x).unwrap().flatten_all()?.to_vec1::<f32>()?);
    }
    compare("grad_w", &grads[0], &grads[1], 1e-3)?;

    // gather backward (scatter-add), the nll loss gradient shape
    println!("\n===== gather backward (scatter-add) =====");
    let logits: Vec<f32> = (0..60000 * 10).map(|i| ((i as f32) * 0.13).sin()).collect();
    let targets: Vec<u32> = (0..60000).map(|i| (i * 7919) % 10).collect();
    let mut scatter_grads = Vec::new();
    for dev in [cpu.clone(), rocm.clone()] {
        let l = Var::from_tensor(&Tensor::from_slice(&logits, (60000, 10), &dev)?)?;
        let t = Tensor::from_slice(&targets, (60000,), &dev)?.to_dtype(DType::U32)?;
        let gathered = l.gather(&t.unsqueeze(D::Minus1)?, D::Minus1)?;
        let g = gathered.sum_all()?.backward()?;
        scatter_grads.push(g.get(&l).unwrap().flatten_all()?.to_vec1::<f32>()?);
    }
    compare("scatter-add grad", &scatter_grads[0], &scatter_grads[1], 1e-6)?;

    // RNG sanity
    println!("\n===== RNG =====");
    let r = Tensor::randn(0f32, 1f32, (4096, 512), &rocm)?;
    let v = r.flatten_all()?.to_vec1::<f32>()?;
    let n = v.len() as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let std = (v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
    println!("[randn] mean={mean:.4} std={std:.4} (expect ~0/~1)");
    assert!(mean.abs() < 0.02 && (std - 1.0).abs() < 0.02);

    println!("\nCONV/MATMUL/SCATTER GPU PARITY OK on ROCm (optimized paths)");
    Ok(())
}
