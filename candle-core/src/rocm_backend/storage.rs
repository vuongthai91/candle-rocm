use super::{bytes_to_cpu_storage, launch_cfg, RocmDevice, RocmStorage};
use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::{CpuStorage, CustomOp2, DType, Layout, Result};
use hip_runtime::memory::DeviceBuffer;
use hip_runtime::module::HipModule;

macro_rules! err {
    ($($arg:tt)*) => { crate::Error::Msg(format!($($arg)*)) };
}

impl RocmStorage {
    /// Fast path: dispatch known CustomOp1 ops to GPU kernels.
    /// Returns Ok(Some(result)) if dispatched, Ok(None) to fall back to CPU.
    pub(crate) fn custom_op1_gpu(&self, layout: &Layout, op_name: &str) -> Result<Option<Self>> {
        match op_name {
            "softmax-last-dim" => {
                if (self.dtype != DType::F32 && self.dtype != DType::F16) || !layout.is_contiguous()
                {
                    return Ok(None);
                }
                let dims = layout.dims();
                let last_dim = dims[dims.len() - 1];
                let nrows = layout.shape().elem_count() / last_dim;
                let ncols = last_dim;

                let elem_size = self.dtype.size_in_bytes();
                let out_buf = self
                    .device
                    .alloc_buf(layout.shape().elem_count() * elem_size)?;
                let nrows_u = nrows as usize;
                let ncols_u = ncols as usize;

                match self.dtype {
                    DType::F32 => {
                        let inp_ptr =
                            unsafe { (self.buf.as_ptr() as *const f32).add(layout.start_offset()) };
                        let out_ptr = out_buf.as_mut_ptr() as *mut f32;
                        self.device.with_module("softmax", |module, _| {
                            let func = module
                                .get_function("softmax_f32")
                                .map_err(|e| err!("{e}"))?;
                            let block = 256u32;
                            let grid = nrows as u32;
                            let shared_mem = (block * 4) as u32;
                            unsafe {
                                let mut p: Vec<*mut std::ffi::c_void> = vec![
                                    &inp_ptr as *const _ as *mut _,
                                    &out_ptr as *const _ as *mut _,
                                    &nrows_u as *const _ as *mut _,
                                    &ncols_u as *const _ as *mut _,
                                ];
                                HipModule::launch(
                                    func,
                                    (grid, 1, 1),
                                    (block, 1, 1),
                                    shared_mem,
                                    &mut p,
                                )
                                .map_err(|e| err!("softmax kernel: {e}"))?;
                            }
                            Ok(())
                        })?;
                    }
                    DType::F16 => {
                        let inp_ptr =
                            unsafe { (self.buf.as_ptr() as *const u16).add(layout.start_offset()) };
                        let out_ptr = out_buf.as_mut_ptr() as *mut u16;
                        self.device.with_module("softmax", |module, _| {
                            let func = module
                                .get_function("softmax_f16")
                                .map_err(|e| err!("{e}"))?;
                            let block = 256u32;
                            let grid = nrows as u32;
                            let shared_mem = (block * 4) as u32; // F32 shared mem for reduction
                            unsafe {
                                let mut p: Vec<*mut std::ffi::c_void> = vec![
                                    &inp_ptr as *const _ as *mut _,
                                    &out_ptr as *const _ as *mut _,
                                    &nrows_u as *const _ as *mut _,
                                    &ncols_u as *const _ as *mut _,
                                ];
                                HipModule::launch(
                                    func,
                                    (grid, 1, 1),
                                    (block, 1, 1),
                                    shared_mem,
                                    &mut p,
                                )
                                .map_err(|e| err!("softmax_f16 kernel: {e}"))?;
                            }
                            Ok(())
                        })?;
                    }
                    _ => unreachable!(),
                }

                Ok(Some(RocmStorage {
                    buf: out_buf,
                    dtype: self.dtype,
                    device: self.device.clone(),
                }))
            }
            _ => Ok(None),
        }
    }

    /// Fast path: dispatch known CustomOp2 ops to GPU kernels.
    /// Returns Ok(Some(result)) if dispatched, Ok(None) to fall back to CPU.
    ///
    /// The op itself is taken (not just its name) so ROCm-specific parameters
    /// can be read from it — e.g. RMSNorm's epsilon via `CustomOp2::rocm_eps`.
    pub(crate) fn custom_op2_gpu(
        &self,
        layout: &Layout,
        op: &dyn CustomOp2,
        rhs: &Self,
        rhs_l: &Layout,
    ) -> Result<Option<Self>> {
        match op.name() {
            "rms-norm" => {
                // RMSNorm: y = x * rsqrt(mean(x²) + eps) * weight
                // self = input (n_rows, n_cols), rhs = weight (n_cols,)
                if !layout.is_contiguous() || !rhs_l.is_contiguous() {
                    return Ok(None);
                }
                // The eps lives on the op struct, which the kernel can't read:
                // require it explicitly and fall back to CPU when absent,
                // rather than silently substituting a wrong default.
                let Some(eps) = op.rocm_eps() else {
                    return Ok(None);
                };
                let dims = layout.dims();
                if dims.len() < 2 {
                    return Ok(None);
                }
                let n_cols = dims[dims.len() - 1];
                let n_rows = layout.shape().elem_count() / n_cols;
                let block_size: i32 = if n_cols < 1024 { 32 } else { 1024 };
                let n_cols_i = n_cols as i32;

                // Dispatch to correct kernel based on dtype
                match (self.dtype, rhs.dtype) {
                    (DType::F32, DType::F32) => {
                        // F32 path: weights are F32, input/output F32
                        let out_buf = self.device.alloc_buf(layout.shape().elem_count() * 4)?;
                        let inp_ptr =
                            unsafe { (self.buf.as_ptr() as *const f32).add(layout.start_offset()) };
                        let out_ptr = out_buf.as_mut_ptr() as *mut f32;
                        let w_ptr =
                            unsafe { (rhs.buf.as_ptr() as *const f32).add(rhs_l.start_offset()) };

                        self.device.with_module("norm", |module, _| {
                            let func = module
                                .get_function("rmsnorm_f32")
                                .map_err(|e| err!("{e}"))?;
                            unsafe {
                                let mut p: Vec<*mut std::ffi::c_void> = vec![
                                    &inp_ptr as *const _ as *mut _,
                                    &out_ptr as *const _ as *mut _,
                                    &w_ptr as *const _ as *mut _,
                                    &n_cols_i as *const _ as *mut _,
                                    &block_size as *const _ as *mut _,
                                    &eps as *const _ as *mut _,
                                ];
                                HipModule::launch(
                                    func,
                                    (n_rows as u32, 1, 1),
                                    (block_size as u32, 1, 1),
                                    0,
                                    &mut p,
                                )
                                .map_err(|e| err!("rmsnorm_f32 kernel: {e}"))?;
                            }
                            Ok(())
                        })?;

                        Ok(Some(RocmStorage {
                            buf: out_buf,
                            dtype: DType::F32,
                            device: self.device.clone(),
                        }))
                    }
                    (DType::BF16, DType::F32) => {
                        // BF16 input, F32 weight. Kernel does F32 reduction, outputs BF16.
                        let out_buf = self.device.alloc_buf(layout.shape().elem_count() * 2)?;
                        let inp_ptr =
                            unsafe { (self.buf.as_ptr() as *const u16).add(layout.start_offset()) };
                        let out_ptr = out_buf.as_mut_ptr() as *mut u16;
                        let w_ptr =
                            unsafe { (rhs.buf.as_ptr() as *const f32).add(rhs_l.start_offset()) };

                        self.device.with_module("norm", |module, _| {
                            let func = module
                                .get_function("rmsnorm_bf16")
                                .map_err(|e| err!("{e}"))?;
                            unsafe {
                                let mut p: Vec<*mut std::ffi::c_void> = vec![
                                    &inp_ptr as *const _ as *mut _,
                                    &out_ptr as *const _ as *mut _,
                                    &w_ptr as *const _ as *mut _,
                                    &n_cols_i as *const _ as *mut _,
                                    &block_size as *const _ as *mut _,
                                    &eps as *const _ as *mut _,
                                ];
                                HipModule::launch(
                                    func,
                                    (n_rows as u32, 1, 1),
                                    (block_size as u32, 1, 1),
                                    0,
                                    &mut p,
                                )
                                .map_err(|e| err!("rmsnorm_bf16 kernel: {e}"))?;
                            }
                            Ok(())
                        })?;

                        Ok(Some(RocmStorage {
                            buf: out_buf,
                            dtype: DType::BF16,
                            device: self.device.clone(),
                        }))
                    }
                    (DType::BF16, DType::BF16) => {
                        // BF16 input + BF16 weight. Dedicated kernel, F32 internal compute.
                        let out_buf = self.device.alloc_buf(layout.shape().elem_count() * 2)?;
                        let inp_ptr =
                            unsafe { (self.buf.as_ptr() as *const u16).add(layout.start_offset()) };
                        let out_ptr = out_buf.as_mut_ptr() as *mut u16;
                        let w_ptr =
                            unsafe { (rhs.buf.as_ptr() as *const u16).add(rhs_l.start_offset()) };

                        self.device.with_module("norm", |module, _| {
                            let func = module
                                .get_function("rmsnorm_bf16_bf16")
                                .map_err(|e| err!("{e}"))?;
                            unsafe {
                                let mut p: Vec<*mut std::ffi::c_void> = vec![
                                    &inp_ptr as *const _ as *mut _,
                                    &out_ptr as *const _ as *mut _,
                                    &w_ptr as *const _ as *mut _,
                                    &n_cols_i as *const _ as *mut _,
                                    &block_size as *const _ as *mut _,
                                    &eps as *const _ as *mut _,
                                ];
                                HipModule::launch(
                                    func,
                                    (n_rows as u32, 1, 1),
                                    (block_size as u32, 1, 1),
                                    0,
                                    &mut p,
                                )
                                .map_err(|e| err!("rmsnorm_bf16_bf16 kernel: {e}"))?;
                            }
                            Ok(())
                        })?;

                        Ok(Some(RocmStorage {
                            buf: out_buf,
                            dtype: DType::BF16,
                            device: self.device.clone(),
                        }))
                    }
                    (DType::F16, DType::F32) => {
                        // F16 path: input/output F16, weights F32
                        let out_buf = self.device.alloc_buf(layout.shape().elem_count() * 2)?;
                        let inp_ptr =
                            unsafe { (self.buf.as_ptr() as *const u16).add(layout.start_offset()) };
                        let out_ptr = out_buf.as_mut_ptr() as *mut u16;
                        let w_ptr =
                            unsafe { (rhs.buf.as_ptr() as *const f32).add(rhs_l.start_offset()) };

                        self.device.with_module("norm", |module, _| {
                            let func = module
                                .get_function("rmsnorm_f16")
                                .map_err(|e| err!("{e}"))?;
                            unsafe {
                                let mut p: Vec<*mut std::ffi::c_void> = vec![
                                    &inp_ptr as *const _ as *mut _,
                                    &out_ptr as *const _ as *mut _,
                                    &w_ptr as *const _ as *mut _,
                                    &n_cols_i as *const _ as *mut _,
                                    &block_size as *const _ as *mut _,
                                    &eps as *const _ as *mut _,
                                ];
                                HipModule::launch(
                                    func,
                                    (n_rows as u32, 1, 1),
                                    (block_size as u32, 1, 1),
                                    0,
                                    &mut p,
                                )
                                .map_err(|e| err!("rmsnorm_f16 kernel: {e}"))?;
                            }
                            Ok(())
                        })?;

                        Ok(Some(RocmStorage {
                            buf: out_buf,
                            dtype: DType::F16,
                            device: self.device.clone(),
                        }))
                    }
                    (DType::F16, DType::F16) => {
                        // F16 input + F16 weight. Dedicated kernel, F32 internal compute.
                        let out_buf = self.device.alloc_buf(layout.shape().elem_count() * 2)?;
                        let inp_ptr =
                            unsafe { (self.buf.as_ptr() as *const u16).add(layout.start_offset()) };
                        let out_ptr = out_buf.as_mut_ptr() as *mut u16;
                        let w_ptr =
                            unsafe { (rhs.buf.as_ptr() as *const u16).add(rhs_l.start_offset()) };

                        self.device.with_module("norm", |module, _| {
                            let func = module
                                .get_function("rmsnorm_f16_f16")
                                .map_err(|e| err!("{e}"))?;
                            unsafe {
                                let mut p: Vec<*mut std::ffi::c_void> = vec![
                                    &inp_ptr as *const _ as *mut _,
                                    &out_ptr as *const _ as *mut _,
                                    &w_ptr as *const _ as *mut _,
                                    &n_cols_i as *const _ as *mut _,
                                    &block_size as *const _ as *mut _,
                                    &eps as *const _ as *mut _,
                                ];
                                HipModule::launch(
                                    func,
                                    (n_rows as u32, 1, 1),
                                    (block_size as u32, 1, 1),
                                    0,
                                    &mut p,
                                )
                                .map_err(|e| err!("rmsnorm_f16_f16 kernel: {e}"))?;
                            }
                            Ok(())
                        })?;

                        Ok(Some(RocmStorage {
                            buf: out_buf,
                            dtype: DType::F16,
                            device: self.device.clone(),
                        }))
                    }
                    _ => Ok(None), // Fallback for unsupported dtype combinations
                }
            }
            _ => Ok(None),
        }
    }

    fn to_cpu(&self) -> Result<CpuStorage> {
        let bytes = self
            .buf
            .to_vec()
            .map_err(|e| err!("download failed: {e}"))?;
        Ok(bytes_to_cpu_storage(&bytes, self.dtype))
    }

    /// Fall back to CPU for an operation, then upload the result.
    fn cpu_fallback<F>(&self, layout: &Layout, f: F) -> Result<Self>
    where
        F: FnOnce(&CpuStorage, &Layout) -> Result<CpuStorage>,
    {
        eprintln!(
            "[CPU-FB] unary dtype={:?} shape={:?}",
            self.dtype,
            layout.shape()
        );
        let cpu = self.to_cpu()?;
        let result = f(&cpu, layout)?;
        self.device.storage_from_cpu_storage(&result)
    }

    /// Fall back for binary ops that need two inputs.
    /// For matmul with BF16 inputs, converts both to F32, computes, then converts back.
    fn cpu_fallback_binary<F>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
        f: F,
    ) -> Result<Self>
    where
        F: FnOnce(&CpuStorage, &CpuStorage, &Layout, &Layout) -> Result<CpuStorage>,
    {
        if std::env::var_os("MOLD_ROCM_FB").is_some() {
            eprintln!(
                "[CPU-FB] {} lhs={:?} rhs={:?} shape={:?} lhs_cont={} rhs_cont={}",
                std::env::var("MOLD_ROCM_FB").unwrap_or_default(),
                self.dtype,
                rhs.dtype,
                lhs_l.shape(),
                lhs_l.is_contiguous(),
                rhs_l.is_contiguous()
            );
        }
        let lhs_cpu = self.to_cpu()?;
        let rhs_cpu = rhs.to_cpu()?;
        // BF16 matmul: the CPU MatMul only supports F16/F32/F64.
        // Intercept here: convert both to F32, call matmul, convert result to BF16.
        if self.dtype == DType::BF16 && rhs.dtype == DType::BF16 {
            let lhs_f32_storage = match lhs_cpu {
                CpuStorage::BF16(v) => CpuStorage::F32(v.iter().map(|&b| b.to_f32()).collect()),
                _ => unreachable!("lhs should be BF16"),
            };
            let rhs_f32_storage = match rhs_cpu {
                CpuStorage::BF16(v) => CpuStorage::F32(v.iter().map(|&b| b.to_f32()).collect()),
                _ => unreachable!("rhs should be BF16"),
            };

            let result_f32 = f(&lhs_f32_storage, &rhs_f32_storage, lhs_l, rhs_l)?;

            // Convert F32 result → BF16
            let CpuStorage::F32(floats) = result_f32 else {
                return Err(err!("matmul result should be F32"));
            };
            let bf16_data: Vec<half::bf16> =
                floats.iter().map(|&f| half::bf16::from_f32(f)).collect();
            let elem_count = bf16_data.len();
            let byte_len = elem_count * 2;

            // Upload BF16 to GPU
            let mut bytes = vec![0u8; byte_len];
            for (i, &bf) in bf16_data.iter().enumerate() {
                bytes[i * 2..i * 2 + 2].copy_from_slice(&bf.to_le_bytes());
            }
            let dst_buf = DeviceBuffer::from_host_bytes(&bytes)
                .map_err(|e| err!("bf16 upload failed: {e}"))?;
            return Ok(RocmStorage {
                buf: dst_buf,
                dtype: DType::BF16,
                device: self.device.clone(),
            });
        }

        // BF16 × F32 matmul: CPU matmul supports F32×F32. Convert lhs to F32, call matmul, convert result to BF16.
        if self.dtype == DType::BF16 && rhs.dtype == DType::F32 {
            let lhs_f32_storage = match lhs_cpu {
                CpuStorage::BF16(v) => CpuStorage::F32(v.iter().map(|&b| b.to_f32()).collect()),
                _ => unreachable!("lhs should be BF16"),
            };
            let result_f32 = f(&lhs_f32_storage, &rhs_cpu, lhs_l, rhs_l)?;

            let CpuStorage::F32(floats) = result_f32 else {
                return Err(err!("matmul result should be F32"));
            };
            let bf16_data: Vec<half::bf16> =
                floats.iter().map(|&f| half::bf16::from_f32(f)).collect();
            let elem_count = bf16_data.len();
            let byte_len = elem_count * 2;
            let mut bytes = vec![0u8; byte_len];
            for (i, &bf) in bf16_data.iter().enumerate() {
                bytes[i * 2..i * 2 + 2].copy_from_slice(&bf.to_le_bytes());
            }
            let dst_buf = DeviceBuffer::from_host_bytes(&bytes)
                .map_err(|e| err!("bf16 upload failed: {e}"))?;
            return Ok(RocmStorage {
                buf: dst_buf,
                dtype: DType::BF16,
                device: self.device.clone(),
            });
        }

        // F32 × BF16 matmul: convert rhs to F32, call matmul.
        if self.dtype == DType::F32 && rhs.dtype == DType::BF16 {
            let rhs_f32_storage = match rhs_cpu {
                CpuStorage::BF16(v) => CpuStorage::F32(v.iter().map(|&b| b.to_f32()).collect()),
                _ => unreachable!("rhs should be BF16"),
            };
            return self.device.storage_from_cpu_storage(&f(
                &lhs_cpu,
                &rhs_f32_storage,
                lhs_l,
                rhs_l,
            )?);
        }

        // Catch-all: convert lhs or rhs BF16 to F32, call CPU op, re-upload if needed.
        let result = if self.dtype == DType::BF16 {
            let lhs_f32 = match lhs_cpu {
                CpuStorage::BF16(v) => CpuStorage::F32(v.iter().map(|&b| b.to_f32()).collect()),
                _ => unreachable!("lhs should be BF16"),
            };
            // Also convert rhs if it's BF16
            let rhs_f32 = if rhs.dtype == DType::BF16 {
                match rhs_cpu {
                    CpuStorage::BF16(v) => CpuStorage::F32(v.iter().map(|&b| b.to_f32()).collect()),
                    _ => unreachable!("rhs should be BF16"),
                }
            } else {
                rhs_cpu
            };
            f(&lhs_f32, &rhs_f32, lhs_l, rhs_l)?
        } else {
            // self is not BF16 but rhs might be
            if rhs.dtype == DType::BF16 {
                let rhs_f32 = match rhs_cpu {
                    CpuStorage::BF16(v) => CpuStorage::F32(v.iter().map(|&b| b.to_f32()).collect()),
                    _ => unreachable!("rhs should be BF16"),
                };
                f(&lhs_cpu, &rhs_f32, lhs_l, rhs_l)?
            } else {
                f(&lhs_cpu, &rhs_cpu, lhs_l, rhs_l)?
            }
        };

        // BF16 result: convert F32 → BF16 and upload.
        if self.dtype == DType::BF16 {
            let elem_count = lhs_l.shape().elem_count();
            let byte_len = elem_count * 2;
            let CpuStorage::F32(floats) = &result else {
                // Result already BF16
                let CpuStorage::BF16(v) = &result else {
                    return self.device.storage_from_cpu_storage(&result);
                };
                let mut bytes = vec![0u8; byte_len];
                for (i, &bf) in v.iter().enumerate() {
                    bytes[i * 2..i * 2 + 2].copy_from_slice(&bf.to_le_bytes());
                }
                let dst_buf = DeviceBuffer::from_host_bytes(&bytes)
                    .map_err(|e| err!("bf16 upload failed: {e}"))?;
                return Ok(RocmStorage {
                    buf: dst_buf,
                    dtype: DType::BF16,
                    device: self.device.clone(),
                });
            };
            let bf16_data: Vec<half::bf16> =
                floats.iter().map(|&f| half::bf16::from_f32(f)).collect();
            let mut bytes = vec![0u8; byte_len];
            for (i, &bf) in bf16_data.iter().enumerate() {
                bytes[i * 2..i * 2 + 2].copy_from_slice(&bf.to_le_bytes());
            }
            let dst_buf = DeviceBuffer::from_host_bytes(&bytes)
                .map_err(|e| err!("bf16 upload failed: {e}"))?;
            return Ok(RocmStorage {
                buf: dst_buf,
                dtype: DType::BF16,
                device: self.device.clone(),
            });
        }

        self.device.storage_from_cpu_storage(&result)
    }
}

/// The leading dimension of a layout that is a pure transpose of a contiguous
/// right-hand GEMM operand, `None` otherwise.
///
/// A `[.., k, n]` view with strides `[.., 1, k]` is exactly the column-major
/// `[k, n]` matrix rocBLAS wants for `transa = true`, and its batch slabs are
/// `n * k` elements apart when the underlying `[.., n, k]` buffer is
/// contiguous — which is what `sgemm_strided_batched` needs. Detecting that
/// shape is what lets the GEMM read the weights and the key/value cache
/// in place instead of transposing a copy of them first.
fn transposed_rhs_ld(layout: &Layout, k: usize, n: usize) -> Option<usize> {
    let dims = layout.dims();
    let strides = layout.stride();
    let rank = dims.len();
    if rank < 2 || dims[rank - 2] != k || dims[rank - 1] != n {
        return None;
    }
    if strides[rank - 2] != 1 || strides[rank - 1] != k {
        return None;
    }
    let mut expected = k * n;
    for i in (0..rank - 2).rev() {
        if strides[i] != expected {
            return None;
        }
        expected *= dims[i];
    }
    Some(k)
}

/// Symmetric fast path for a *left-hand* operand that is a pure transpose of
/// a contiguous `[.., k, m]` buffer: dims `[.., m, k]`, strides `[.., 1, m]`,
/// batch slabs `m * k` elements apart.
///
/// This is the weight-gradient shape in matmul backward
/// (`grad_w = x.t().matmul(&grad)`). Reading the underlying `[k, m]` buffer as
/// the col-major `[m, k]` matrix (ld = m, transb = true) avoids materialising
/// an `m * k` temporary via `copy_strided` on every training step.
fn transposed_lhs_ld(layout: &Layout, m: usize, k: usize) -> Option<usize> {
    let dims = layout.dims();
    let strides = layout.stride();
    let rank = dims.len();
    if rank < 2 || dims[rank - 2] != m || dims[rank - 1] != k {
        return None;
    }
    if strides[rank - 2] != 1 || strides[rank - 1] != m {
        return None;
    }
    let mut expected = m * k;
    for i in (0..rank - 2).rev() {
        if strides[i] != expected {
            return None;
        }
        expected *= dims[i];
    }
    Some(m)
}

/// Build the permuted dims/strides info buffer for reduce kernels.
/// Reorders dimensions so non-reduced dims come first, then reduced dims.
/// Returns (info_vec, out_numel, reduce_size).
fn reduce_info(layout: &Layout, reduce_dims: &[usize]) -> (Vec<usize>, usize, usize) {
    let dims = layout.dims();
    let strides = layout.stride();
    let mut nr_dims = Vec::new();
    let mut nr_strides = Vec::new();
    let mut r_dims = Vec::new();
    let mut r_strides = Vec::new();

    for (i, (&d, &s)) in dims.iter().zip(strides.iter()).enumerate() {
        if reduce_dims.contains(&i) {
            r_dims.push(d);
            r_strides.push(s);
        } else {
            nr_dims.push(d);
            nr_strides.push(s);
        }
    }

    let out_numel: usize = nr_dims.iter().product::<usize>().max(1);
    let reduce_size: usize = r_dims.iter().product::<usize>().max(1);

    let mut info = nr_dims;
    info.extend(&r_dims);
    info.extend(&nr_strides);
    info.extend(&r_strides);

    (info, out_numel, reduce_size)
}

impl BackendStorage for RocmStorage {
    type Device = RocmDevice;

    fn try_clone(&self, layout: &Layout) -> Result<Self> {
        let numel = layout.shape().elem_count();
        let byte_size = numel * self.dtype.size_in_bytes();
        let out_buf = self.device.alloc_buf(byte_size)?;

        if layout.is_contiguous() {
            let src_offset = layout.start_offset() * self.dtype.size_in_bytes();
            unsafe {
                hip_sys::hip_runtime::hipMemcpy(
                    out_buf.as_void_ptr(),
                    (self.buf.as_ptr() as *const u8).add(src_offset) as *const _,
                    byte_size,
                    hip_sys::hip_runtime::hipMemcpyKind::hipMemcpyDeviceToDevice,
                );
            }
        } else if self.dtype == DType::F32 || self.dtype == DType::F16 {
            let is_f16 = self.dtype == DType::F16;
            let info: Vec<usize> = [layout.dims(), layout.stride()].concat();
            let info_buf =
                DeviceBuffer::from_slice(&info).map_err(|e| err!("info upload failed: {e}"))?;
            self.device.with_module("fill", |module, _| {
                let kernel_name = if is_f16 {
                    "copy_strided_f16"
                } else {
                    "copy_strided_f32"
                };
                let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
                let (grid, block) = launch_cfg(numel);
                let num_dims = layout.dims().len();
                let info_ptr = info_buf.as_ptr();
                let src_offset = layout.start_offset();
                let dst_offset: usize = 0;
                if is_f16 {
                    let src_ptr = self.buf.as_ptr() as *const u16;
                    let dst_ptr = out_buf.as_mut_ptr() as *mut u16;
                    unsafe {
                        let mut params: Vec<*mut std::ffi::c_void> = vec![
                            &src_ptr as *const _ as *mut _,
                            &dst_ptr as *const _ as *mut _,
                            &numel as *const _ as *mut _,
                            &num_dims as *const _ as *mut _,
                            &info_ptr as *const _ as *mut _,
                            &src_offset as *const _ as *mut _,
                            &dst_offset as *const _ as *mut _,
                        ];
                        HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                            .map_err(|e| err!("{e}"))?;
                    }
                } else {
                    let src_ptr = self.buf.as_ptr() as *const f32;
                    let dst_ptr = out_buf.as_mut_ptr() as *mut f32;
                    unsafe {
                        let mut params: Vec<*mut std::ffi::c_void> = vec![
                            &src_ptr as *const _ as *mut _,
                            &dst_ptr as *const _ as *mut _,
                            &numel as *const _ as *mut _,
                            &num_dims as *const _ as *mut _,
                            &info_ptr as *const _ as *mut _,
                            &src_offset as *const _ as *mut _,
                            &dst_offset as *const _ as *mut _,
                        ];
                        HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                            .map_err(|e| err!("{e}"))?;
                    }
                }
                Ok(())
            })?;
        } else {
            return self.cpu_fallback(layout, |cpu, l| cpu.try_clone(l));
        }

        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        self.to_cpu()
    }

    fn reshape(&self, layout: &Layout) -> Result<Self> {
        BackendStorage::try_clone(self, layout)
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        if self.dtype != DType::F32 {
            return self.cpu_fallback(layout, |cpu, l| cpu.affine(l, mul, add));
        }
        let numel = layout.shape().elem_count();
        let out_buf = self.device.alloc_buf(numel * 4)?;
        let info = self.device.upload_info(layout)?;
        self.device.with_module("affine", |module, _| {
            let func = module.get_function("affine_f32").map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let num_dims = layout.dims().len();
            let info_ptr: *const usize = info.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
            let inp_ptr = unsafe { (self.buf.as_ptr() as *const f32).add(layout.start_offset()) };
            let out_ptr = out_buf.as_mut_ptr() as *mut f32;
            let mul_f32 = mul as f32;
            let add_f32 = add as f32;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &inp_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &mul_f32 as *const _ as *mut _,
                    &add_f32 as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: DType::F32,
            device: self.device.clone(),
        })
    }

    fn powf(&self, layout: &Layout, e: f64) -> Result<Self> {
        if self.dtype != DType::F32 {
            return self.cpu_fallback(layout, |cpu, l| cpu.powf(l, e));
        }
        let numel = layout.shape().elem_count();
        let out_buf = self.device.alloc_buf(numel * 4)?;
        let info = self.device.upload_info(layout)?;
        self.device.with_module("unary", |module, _| {
            let func = module.get_function("upowf_f32").map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let num_dims = layout.dims().len();
            let info_ptr: *const usize = info.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
            let inp_ptr = unsafe { (self.buf.as_ptr() as *const f32).add(layout.start_offset()) };
            let out_ptr = out_buf.as_mut_ptr() as *mut f32;
            let param = e as f32;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &inp_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &param as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: DType::F32,
            device: self.device.clone(),
        })
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        if self.dtype != DType::F32 {
            return self.cpu_fallback(layout, |cpu, l| cpu.elu(l, alpha));
        }
        let numel = layout.shape().elem_count();
        let out_buf = self.device.alloc_buf(numel * 4)?;
        let info = self.device.upload_info(layout)?;
        self.device.with_module("unary", |module, _| {
            let func = module.get_function("uelu_f32").map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let num_dims = layout.dims().len();
            let info_ptr: *const usize = info.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
            let inp_ptr = unsafe { (self.buf.as_ptr() as *const f32).add(layout.start_offset()) };
            let out_ptr = out_buf.as_mut_ptr() as *mut f32;
            let param = alpha as f32;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &inp_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &param as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: DType::F32,
            device: self.device.clone(),
        })
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        // F16/BF16 reduce outputs float (accumulate in float for precision)
        let (kernel_name, out_dtype) = match (self.dtype, op) {
            (DType::F32, ReduceOp::Sum) => ("fast_sum_f32", DType::F32),
            (DType::F32, ReduceOp::Max) => ("fast_max_f32", DType::F32),
            (DType::F32, ReduceOp::Min) => ("fast_min_f32", DType::F32),
            (DType::F32, ReduceOp::ArgMax) => ("fast_argmax_f32", DType::U32),
            (DType::F32, ReduceOp::ArgMin) => ("fast_argmin_f32", DType::U32),
            (DType::F16, ReduceOp::Sum) => ("fast_sum_f16", DType::F32),
            (DType::F16, ReduceOp::Max) => ("fast_max_f16", DType::F32),
            (DType::F16, ReduceOp::Min) => ("fast_min_f16", DType::F32),
            (DType::F16, ReduceOp::ArgMax) => ("fast_argmax_f16", DType::U32),
            (DType::F16, ReduceOp::ArgMin) => ("fast_argmin_f16", DType::U32),
            (DType::BF16, ReduceOp::Sum) => ("fast_sum_bf16", DType::F32),
            (DType::BF16, ReduceOp::Max) => ("fast_max_bf16", DType::F32),
            (DType::BF16, ReduceOp::Min) => ("fast_min_bf16", DType::F32),
            (DType::BF16, ReduceOp::ArgMax) => ("fast_argmax_bf16", DType::U32),
            (DType::BF16, ReduceOp::ArgMin) => ("fast_argmin_bf16", DType::U32),
            _ => {
                return self.cpu_fallback(layout, |cpu, l| cpu.reduce_op(op, l, reduce_dims));
            }
        };

        let (info_vec, out_numel, reduce_size) = reduce_info(layout, reduce_dims);
        let num_dims = layout.dims().len();
        let info_buf =
            DeviceBuffer::from_slice(&info_vec).map_err(|e| err!("info upload failed: {e}"))?;

        // Multi-block sum for huge reductions: fast_sum_f32 runs one block per
        // output element, so sum_all on a big tensor serializes the entire
        // reduce dim on a single CU ([60000,784] took 97ms on one 256-thread
        // block). Split the reduce dim across blocks and atomicAdd the
        // partials. Gated to big F32 sums only — small reduces (nll's [N,1],
        // per-batch losses) keep the deterministic single-block path.
        if op == ReduceOp::Sum
            && self.dtype == DType::F32
            && out_numel <= 64
            && reduce_size >= (1 << 20)
        {
            let splits = ((reduce_size + 4095) / 4096).clamp(2, 1024);
            let out_buf = self.device.alloc_zeros_buf(out_numel * 4)?;
            self.device.with_module("reduce", |module, _| {
                let func = module
                    .get_function("fast_sum_split_f32")
                    .map_err(|e| err!("{e}"))?;
                let info_ptr = info_buf.as_ptr();
                let inp_ptr = unsafe {
                    (self.buf.as_ptr() as *const f32).add(layout.start_offset()) as *const _
                };
                let out_ptr = out_buf.as_mut_ptr() as *mut std::ffi::c_void;
                let block = 256u32;
                let grid = (out_numel * splits) as u32;
                let splits_sz = splits;
                unsafe {
                    let mut params: Vec<*mut std::ffi::c_void> = vec![
                        &inp_ptr as *const _ as *mut _,
                        &out_ptr as *const _ as *mut _,
                        &info_ptr as *const _ as *mut _,
                        &out_numel as *const _ as *mut _,
                        &reduce_size as *const _ as *mut _,
                        &num_dims as *const _ as *mut _,
                        &splits_sz as *const _ as *mut _,
                    ];
                    HipModule::launch(
                        func,
                        (grid.max(1), 1, 1),
                        (block, 1, 1),
                        block * 4,
                        &mut params,
                    )
                    .map_err(|e| err!("{e}"))?;
                }
                Ok(())
            })?;
            return Ok(RocmStorage {
                buf: out_buf,
                dtype: DType::F32,
                device: self.device.clone(),
            });
        }

        let block = 256u32;
        let grid = out_numel as u32;
        // argmax/argmin: float[block] + u32[block] in shared mem
        let is_arg = matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin);
        let shared_bytes = if is_arg {
            block * (4 + 4)
        } else {
            block * 4 // sizeof(float)
        };

        let out_byte_size = if is_arg { 4 } else { 4 }; // u32 or f32
        let out_buf = self.device.alloc_buf(out_numel * out_byte_size)?;

        self.device.with_module("reduce", |module, _| {
            let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
            let info_ptr = info_buf.as_ptr();
            let inp_ptr = match self.dtype {
                DType::F32 => unsafe {
                    (self.buf.as_ptr() as *const f32).add(layout.start_offset()) as *const _
                },
                DType::F16 => unsafe {
                    (self.buf.as_ptr() as *const u16).add(layout.start_offset()) as *const _
                },
                DType::BF16 => unsafe {
                    (self.buf.as_ptr() as *const u16).add(layout.start_offset()) as *const _
                },
                _ => unreachable!(),
            };
            let out_ptr = out_buf.as_mut_ptr() as *mut std::ffi::c_void;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &inp_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &out_numel as *const _ as *mut _,
                    &reduce_size as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                ];
                HipModule::launch(
                    func,
                    (grid.max(1), 1, 1),
                    (block, 1, 1),
                    shared_bytes,
                    &mut params,
                )
                .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: out_dtype,
            device: self.device.clone(),
        })
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        if self.dtype != DType::F32 {
            return self
                .cpu_fallback_binary(rhs, lhs_l, rhs_l, |lc, rc, ll, rl| lc.cmp(op, rc, ll, rl));
        }
        let numel = lhs_l.shape().elem_count();
        let out_buf = self.device.alloc_buf(numel)?; // u8 output
        let info = self.device.upload_binary_info(lhs_l, rhs_l)?;

        let kernel_name = match op {
            CmpOp::Eq => "eq_f32",
            CmpOp::Ne => "ne_f32",
            CmpOp::Lt => "lt_f32",
            CmpOp::Le => "le_f32",
            CmpOp::Gt => "gt_f32",
            CmpOp::Ge => "ge_f32",
        };

        self.device.with_module("binary", |module, _| {
            let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let num_dims = lhs_l.dims().len();
            let info_ptr: *const usize = info.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
            let lhs_ptr = unsafe { (self.buf.as_ptr() as *const f32).add(lhs_l.start_offset()) };
            let rhs_ptr = unsafe { (rhs.buf.as_ptr() as *const f32).add(rhs_l.start_offset()) };
            let out_ptr = out_buf.as_mut_ptr() as *mut u8;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &lhs_ptr as *const _ as *mut _,
                    &rhs_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: DType::U8,
            device: self.device.clone(),
        })
    }

    fn to_dtype(&self, layout: &Layout, dst_dtype: DType) -> Result<Self> {
        if self.dtype == dst_dtype {
            return self.try_clone(layout);
        }

        let numel = layout.shape().elem_count();
        let kernel_name = match (self.dtype, dst_dtype) {
            (DType::F32, DType::U8) => Some("cast_f32_u8"),
            (DType::F32, DType::U32) => Some("cast_f32_u32"),
            (DType::F32, DType::I64) => Some("cast_f32_i64"),
            (DType::F32, DType::F64) => Some("cast_f32_f64"),
            (DType::U8, DType::F32) => Some("cast_u8_f32"),
            (DType::U32, DType::F32) => Some("cast_u32_f32"),
            (DType::I64, DType::F32) => Some("cast_i64_f32"),
            (DType::F64, DType::F32) => Some("cast_f64_f32"),
            (DType::U32, DType::I64) => Some("cast_u32_i64"),
            (DType::I64, DType::U32) => Some("cast_i64_u32"),
            (DType::U8, DType::U32) => Some("cast_u8_u32"),
            (DType::U32, DType::U8) => Some("cast_u32_u8"),
            // F16↔F32 — attention bottleneck, keeps tensors on GPU
            (DType::F16, DType::F32) => Some("cast_f16_f32"),
            (DType::F32, DType::F16) => Some("cast_f32_f16"),
            (DType::BF16, DType::F32) => Some("cast_bf16_f32"),
            (DType::F32, DType::BF16) => Some("cast_f32_bf16"),
            (DType::BF16, DType::F16) => Some("cast_bf16_f16"),
            (DType::F16, DType::BF16) => Some("cast_f16_bf16"),
            _ => None,
        };

        let kernel_name = match kernel_name {
            Some(k) => k,
            None => return self.cpu_fallback(layout, |cpu, l| cpu.to_dtype(l, dst_dtype)),
        };

        let out_buf = self.device.alloc_buf(numel * dst_dtype.size_in_bytes())?;
        let info = self.device.upload_info(layout)?;

        self.device.with_module("cast", |module, _| {
            let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let num_dims = layout.dims().len();
            let info_ptr: *const usize = info.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
            let inp_ptr = unsafe {
                (self.buf.as_ptr()).add(layout.start_offset() * self.dtype.size_in_bytes())
            };
            let out_ptr = out_buf.as_mut_ptr();
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &inp_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: dst_dtype,
            device: self.device.clone(),
        })
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        let (func_name, byte_size) = match self.dtype {
            DType::F32 => (format!("{}_f32", B::KERNEL), 4),
            DType::F16 => (format!("{}_f16", B::KERNEL), 2),
            DType::BF16 => (format!("{}_bf16", B::KERNEL), 2),
            _ => {
                return self.cpu_fallback(layout, |cpu, l| cpu.unary_impl::<B>(l));
            }
        };
        let numel = layout.shape().elem_count();
        let out_buf = self.device.alloc_buf(numel * byte_size)?;
        let info = self.device.upload_info(layout)?;

        self.device.with_module("unary", |module, _| {
            let func = module.get_function(&func_name).map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let num_dims = layout.dims().len();
            let info_ptr: *const usize = info.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
            let inp_ptr = match self.dtype {
                DType::F32 => unsafe {
                    (self.buf.as_ptr() as *const f32).add(layout.start_offset()) as *const _
                },
                DType::F16 => unsafe {
                    (self.buf.as_ptr() as *const u16).add(layout.start_offset()) as *const _
                },
                DType::BF16 => unsafe {
                    (self.buf.as_ptr() as *const u16).add(layout.start_offset()) as *const _
                },
                _ => unreachable!(),
            };
            let out_ptr_void = out_buf.as_mut_ptr() as *mut std::ffi::c_void;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &inp_ptr as *const _ as *mut _,
                    &out_ptr_void as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        // Handle mixed BF16/F32 on GPU: dispatch to binary_mixed kernel.
        // BF16 lhs, F32 rhs → BF16 out. Avoids CPU fallback for RoPE/attention/mask.
        if self.dtype == DType::BF16 && rhs.dtype == DType::F32 {
            let numel = lhs_l.shape().elem_count();
            let out_buf = self.device.alloc_buf(numel * 2)?;
            let kernel_name = match B::NAME {
                "mul" => "mul_bf16_f32",
                "add" => "add_bf16_f32",
                "sub" => "sub_bf16_f32",
                _ => {
                    return self.cpu_fallback_binary(rhs, lhs_l, rhs_l, |lc, rc, ll, rl| {
                        lc.binary_impl::<B>(rc, ll, rl)
                    });
                }
            };
            let lhs_ptr = unsafe {
                (self.buf.as_ptr() as *const u16).add(lhs_l.start_offset())
                    as *const std::ffi::c_void
            };
            let rhs_ptr = unsafe {
                (rhs.buf.as_ptr() as *const f32).add(rhs_l.start_offset())
                    as *const std::ffi::c_void
            };
            let out_ptr = out_buf.as_mut_ptr() as *mut std::ffi::c_void;
            self.device.with_module("binary_mixed", |module, _| {
                let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
                let (grid, block) = launch_cfg(numel);
                // Upload layout info for non-contiguous tensors
                let info: Vec<usize> = if lhs_l.is_contiguous() {
                    vec![]
                } else {
                    [lhs_l.dims(), lhs_l.stride()].concat()
                };
                let info_buf = if info.is_empty() {
                    None
                } else {
                    Some(DeviceBuffer::from_slice(&info).map_err(|e| err!("info: {e}"))?)
                };
                let info_ptr: *const usize =
                    info_buf.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                let num_dims = lhs_l.dims().len();
                unsafe {
                    let mut params: Vec<*mut std::ffi::c_void> = vec![
                        &numel as *const _ as *mut _,
                        &num_dims as *const _ as *mut _,
                        &info_ptr as *const _ as *mut _,
                        &lhs_ptr as *const _ as *mut _,
                        &rhs_ptr as *const _ as *mut _,
                        &out_ptr as *const _ as *mut _,
                    ];
                    HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                        .map_err(|e| err!("binary_mixed kernel: {e}"))
                }
            })?;
            return Ok(RocmStorage {
                buf: out_buf,
                dtype: DType::BF16,
                device: self.device.clone(),
            });
        }
        if self.dtype == DType::F32 && rhs.dtype == DType::BF16 {
            // Cast F32 tensor → BF16 on GPU, then dispatch BF16 binary kernel.
            // Output dtype matches lhs (F32), but binary kernel dispatches on matched dtypes.
            // Since lhs=F32 rhs=BF16 and we want F32 output, we cast lhs BF16 instead.
            let numel = lhs_l.shape().elem_count();
            let bf16_buf = self.device.alloc_buf(numel * 2)?;
            let f32_ptr = unsafe { (self.buf.as_ptr() as *const f32).add(lhs_l.start_offset()) };
            let bf16_ptr = bf16_buf.as_mut_ptr() as *mut u16;
            self.device.with_module("cast", |module, _| {
                let func = module
                    .get_function("cast_f32_bf16")
                    .map_err(|e| err!("cast_f32_bf16 kernel: {e}"))?;
                let (grid, block) = launch_cfg(numel);
                let num_dims: usize = 0;
                let info_ptr: *const usize = std::ptr::null();
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    // Pointers to the argument values, not the values themselves.
                    &f32_ptr as *const _ as *mut _,
                    &bf16_ptr as *const _ as *mut _,
                ];
                unsafe {
                    HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                        .map_err(|e| err!("cast kernel: {e}"))
                }
            })?;
            let lhs_bf16 = RocmStorage {
                buf: bf16_buf,
                dtype: DType::BF16,
                device: self.device.clone(),
            };
            return lhs_bf16.binary_impl::<B>(rhs, lhs_l, rhs_l);
        }

        // Dispatch to GPU kernel based on dtype. All operands must match.
        if self.dtype != rhs.dtype {
            return self.cpu_fallback_binary(rhs, lhs_l, rhs_l, |lc, rc, ll, rl| {
                lc.binary_impl::<B>(rc, ll, rl)
            });
        }
        let (func_name, byte_size) = match self.dtype {
            DType::F32 => (format!("{}_f32", B::KERNEL), 4),
            DType::F16 => (format!("{}_f16", B::KERNEL), 2),
            DType::BF16 => (format!("{}_bf16", B::KERNEL), 2),
            _ => {
                return self.cpu_fallback_binary(rhs, lhs_l, rhs_l, |lc, rc, ll, rl| {
                    lc.binary_impl::<B>(rc, ll, rl)
                });
            }
        };
        let numel = lhs_l.shape().elem_count();
        let out_buf = self.device.alloc_buf(numel * byte_size)?;
        let info = self.device.upload_binary_info(lhs_l, rhs_l)?;

        self.device.with_module("binary", |module, _| {
            let func = module.get_function(&func_name).map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let num_dims = lhs_l.dims().len();
            let info_ptr: *const usize = info.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
            let lhs_ptr = match self.dtype {
                DType::F32 => unsafe {
                    (self.buf.as_ptr() as *const f32).add(lhs_l.start_offset()) as *const _
                },
                DType::F16 => unsafe {
                    (self.buf.as_ptr() as *const u16).add(lhs_l.start_offset()) as *const _
                },
                DType::BF16 => unsafe {
                    (self.buf.as_ptr() as *const u16).add(lhs_l.start_offset()) as *const _
                },
                _ => unreachable!(),
            };
            let rhs_ptr = match self.dtype {
                DType::F32 => unsafe {
                    (rhs.buf.as_ptr() as *const f32).add(rhs_l.start_offset()) as *const _
                },
                DType::F16 => unsafe {
                    (rhs.buf.as_ptr() as *const u16).add(rhs_l.start_offset()) as *const _
                },
                DType::BF16 => unsafe {
                    (rhs.buf.as_ptr() as *const u16).add(rhs_l.start_offset()) as *const _
                },
                _ => unreachable!(),
            };
            let out_ptr_void = out_buf.as_mut_ptr() as *mut std::ffi::c_void;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &lhs_ptr as *const _ as *mut _,
                    &rhs_ptr as *const _ as *mut _,
                    &out_ptr_void as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        if t.dtype != DType::F32
            || !layout.is_contiguous()
            || !t_l.is_contiguous()
            || !f_l.is_contiguous()
        {
            let cpu_cond = self.to_cpu()?;
            let cpu_t = t.to_cpu()?;
            let cpu_f = f.to_cpu()?;
            let result = cpu_cond.where_cond(layout, &cpu_t, t_l, &cpu_f, f_l)?;
            return self.device.storage_from_cpu_storage(&result);
        }

        let numel = layout.shape().elem_count();
        let out_buf = self.device.alloc_buf(numel * 4)?;

        self.device.with_module("ternary", |module, _| {
            let func = module
                .get_function("where_cond_f32")
                .map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let num_dims: usize = 0;
            let info_ptr: *const usize = std::ptr::null();
            let cond_ptr = unsafe { (self.buf.as_ptr() as *const u8).add(layout.start_offset()) };
            let t_ptr = unsafe { (t.buf.as_ptr() as *const f32).add(t_l.start_offset()) };
            let f_ptr = unsafe { (f.buf.as_ptr() as *const f32).add(f_l.start_offset()) };
            let out_ptr = out_buf.as_mut_ptr() as *mut f32;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &cond_ptr as *const _ as *mut _,
                    &t_ptr as *const _ as *mut _,
                    &f_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: DType::F32,
            device: self.device.clone(),
        })
    }

    fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        // CPU fallback for non-F32/F16 or non-contiguous
        if (self.dtype != DType::F32 && self.dtype != DType::F16)
            || !l.is_contiguous()
            || !kernel_l.is_contiguous()
            || params.dilation != 1
        {
            let cpu_inp = self.to_cpu()?;
            let cpu_ker = kernel.to_cpu()?;
            let cpu_out = cpu_inp.conv1d(l, &cpu_ker, kernel_l, params)?;
            return self.device.storage_from_cpu_storage(&cpu_out);
        }

        // Conv1d CPU fallback: GPU path via conv2d+im2col is complex due to
        // 3D→4D layout mismatch on CPU fallback within conv2d. The codec decode
        // is only 3% of total time, so CPU is fine.
        let cpu_inp = self.to_cpu()?;
        let cpu_ker = kernel.to_cpu()?;
        let cpu_out = cpu_inp.conv1d(l, &cpu_ker, kernel_l, params)?;
        self.device.storage_from_cpu_storage(&cpu_out)
    }

    fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        let cpu_inp = self.to_cpu()?;
        let cpu_ker = kernel.to_cpu()?;
        let cpu_out = cpu_inp.conv_transpose1d(l, &cpu_ker, kernel_l, params)?;
        self.device.storage_from_cpu_storage(&cpu_out)
    }

    fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        // GPU conv2d via im2col + rocBLAS GEMM
        match self.dtype {
            DType::F32 | DType::F16 => {}
            _ => {
                return self.cpu_fallback_binary(kernel, l, kernel_l, |sc, kc, sl, kl| {
                    sc.conv2d(sl, kc, kl, params)
                });
            }
        }
        if self.dtype != kernel.dtype {
            return self.cpu_fallback_binary(kernel, l, kernel_l, |sc, kc, sl, kl| {
                sc.conv2d(sl, kc, kl, params)
            });
        }
        // Materialize non-contiguous views on the GPU instead of round-
        // tripping through the CPU. Conv backward hits this path on every
        // step: grad_kernel = arg.transpose(0,1).conv2d(&grad.transpose(0,1))
        // feeds transposed (NCHW<->CNHW) views straight into conv2d.
        let x_owned;
        let x: &Self = if l.is_contiguous() {
            self
        } else {
            x_owned = self.try_clone(l)?;
            &x_owned
        };
        let k_owned;
        let k: &Self = if kernel_l.is_contiguous() {
            kernel
        } else {
            k_owned = kernel.try_clone(kernel_l)?;
            &k_owned
        };
        let x_off = if l.is_contiguous() {
            l.start_offset()
        } else {
            0
        };
        let k_off = if kernel_l.is_contiguous() {
            kernel_l.start_offset()
        } else {
            0
        };

        let elem_size = self.dtype.size_in_bytes();
        let c_in = params.c_in;
        let c_out = params.c_out;
        let k_h = params.k_h;
        let k_w = params.k_w;
        let i_h = params.i_h;
        let i_w = params.i_w;
        let b_size = params.b_size;
        let padding = params.padding;
        let stride = params.stride;
        // Must match the dilation used by params.out_h()/out_w() — passing a
        // hardcoded 1 here silently mis-shapes dilated convolutions.
        let dilation = params.dilation;

        let h_out = params.out_h();
        let w_out = params.out_w();
        let col_rows = c_in * k_h * k_w; // im2col rows
        let col_cols = b_size * h_out * w_out; // im2col cols

        // Allocate im2col buffer and output buffer on GPU
        let im2col_bytes = col_rows * col_cols * elem_size;
        // GPU atomic crash on RDNA2 with large repeated allocations — cap at 128MB.
        // Rather than round-tripping the whole conv through the CPU when a large
        // batch (e.g. 10k-image CNN eval) exceeds the cap, stream it through
        // several bounded-batch GPU chunks and concatenate on the device.
        const IM2COL_LIMIT: usize = 128 * 1024 * 1024;
        if im2col_bytes > IM2COL_LIMIT {
            let per_batch = (col_rows * h_out * w_out * elem_size).max(1);
            let chunk_b = (IM2COL_LIMIT / per_batch).max(1).min(b_size);
            let out_per_batch = c_out * h_out * w_out;
            let out_buf = self.device.alloc_buf(b_size * out_per_batch * elem_size)?;
            let in_per_batch = c_in * i_h * i_w;
            for n in (0..b_size).step_by(chunk_b) {
                let cb = (b_size - n).min(chunk_b);
                let chunk_l =
                    Layout::contiguous_with_offset((cb, c_in, i_h, i_w), x_off + n * in_per_batch);
                let chunk_params = crate::conv::ParamsConv2D {
                    b_size: cb,
                    ..params.clone()
                };
                let chunk_out = self.conv2d(&chunk_l, kernel, kernel_l, &chunk_params)?;
                unsafe {
                    hip_sys::hip_runtime::hipMemcpy(
                        (out_buf.as_ptr() as *mut u8).add(n * out_per_batch * elem_size)
                            as *mut std::ffi::c_void,
                        chunk_out.buf.as_void_ptr() as *const std::ffi::c_void,
                        cb * out_per_batch * elem_size,
                        hip_sys::hip_runtime::hipMemcpyKind::hipMemcpyDeviceToDevice,
                    );
                }
            }
            return Ok(RocmStorage {
                buf: out_buf,
                dtype: self.dtype,
                device: self.device.clone(),
            });
        }

        let im2col_buf = self.device.alloc_buf(im2col_bytes)?;
        let out_buf = self.device.alloc_buf(c_out * col_cols * elem_size)?;

        let input_ptr = unsafe {
            (x.buf.as_ptr() as *const u8).add(x_off * elem_size) as *const std::ffi::c_void
        };
        let im2col_ptr = im2col_buf.as_void_ptr();
        let weight_ptr = unsafe {
            (k.buf.as_ptr() as *const u8).add(k_off * elem_size) as *const std::ffi::c_void
        };
        let out_ptr = out_buf.as_void_ptr();

        let kernel_name = match self.dtype {
            DType::F32 => "im2col_f32",
            DType::F16 => "im2col_f16",
            _ => unreachable!(),
        };

        self.device.with_module("conv2d", |module, blas| {
            // Launch im2col kernel
            let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
            let total = col_rows * col_cols;
            let (grid, block) = launch_cfg(total);

            let b_i = b_size as i32;
            let c_i = c_in as i32;
            let ih_i = i_h as i32;
            let iw_i = i_w as i32;
            let kh_i = k_h as i32;
            let kw_i = k_w as i32;
            let pad_i = padding as i32;
            let str_i = stride as i32;
            let dil_i = dilation as i32;
            let ho_i = h_out as i32;
            let wo_i = w_out as i32;

            unsafe {
                let mut p: Vec<*mut std::ffi::c_void> = vec![
                    &input_ptr as *const _ as *mut _,
                    &im2col_ptr as *const _ as *mut _,
                    &b_i as *const _ as *mut _,
                    &c_i as *const _ as *mut _,
                    &ih_i as *const _ as *mut _,
                    &iw_i as *const _ as *mut _,
                    &kh_i as *const _ as *mut _,
                    &kw_i as *const _ as *mut _,
                    &pad_i as *const _ as *mut _,
                    &str_i as *const _ as *mut _,
                    &dil_i as *const _ as *mut _,
                    &ho_i as *const _ as *mut _,
                    &wo_i as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut p)
                    .map_err(|e| err!("im2col failed: {e}"))?;
            }

            // GEMM per batch item: out_n [c_out, hw] (the NCHW slice n) =
            // weight [c_out, col_rows] × im2col_n [col_rows, hw].
            //
            // Col-major form per n: C'_n [hw, c_out] (ldc=hw) =
            //   A'_n [hw, col_rows]  (im2col batch-n slice as col-major,
            //                         lda = col_cols, batch stride hw)
            //   ×    B'  [col_rows, c_out] (weight, ldb = col_rows, shared,
            //                         batch stride 0)
            // Output batch stride c_out*hw → contiguous NCHW [b, c_out, h, w].
            // A single flat GEMM cannot produce this layout for b > 1 (it
            // writes [c_out, b*hw]), so the strided-batched form is required.
            let hw = h_out * w_out;
            let m = hw;
            let n = c_out;
            let k = col_rows;
            let lda = col_cols;
            let ldb = col_rows;
            let ldc = hw;
            let stride_a: i64 = hw as i64;
            let stride_b: i64 = 0;
            let stride_c: i64 = (c_out * hw) as i64;
            let batch = b_size;

            // Split-K for the conv weight-gradient shape: M*N tiny (e.g. 5x5
            // spatial x 32 outputs = 800) while K is huge (C*KH*KW = 36864).
            // rocBLAS runs that GEMM on a handful of CUs (~1.8ms for the MNIST
            // conv1 grad_kernel); splitting K into independent strided-batched
            // GEMMs and summing the partials is ~100x faster.
            let mn = m * n;
            let splits = if mn <= 4096 && k >= 4096 {
                let want = (65536 / mn).max(2);
                (2..=want.min(512))
                    .rev()
                    .find(|&d| k % d == 0 && k / d >= 64)
                    .unwrap_or(1)
            } else {
                1
            };
            if splits > 1 {
                let k_chunk = k / splits;
                let scratch_buf = self.device.alloc_buf(splits * mn * elem_size)?;
                let scratch_ptr = scratch_buf.as_void_ptr();
                // A: im2col row-major [col_rows, col_cols] read as col-major
                // [col_cols, col_rows] (ld = col_cols); chunk s starts at row
                // s*k_chunk, i.e. s*k_chunk*lda elements.
                let sstride_a: i64 = (k_chunk * lda) as i64;
                // B: weight row-major [c_out, col_rows] read as col-major
                // [col_rows, c_out] (ld = col_rows); chunk s starts at row
                // s*k_chunk, i.e. s*k_chunk elements.
                let sstride_b: i64 = k_chunk as i64;
                let sstride_c: i64 = mn as i64;
                let reduce_name = match self.dtype {
                    DType::F32 => "reduce_splitk_f32",
                    DType::F16 => "reduce_splitk_f16",
                    _ => unreachable!(),
                };
                let reduce_func = module.get_function(reduce_name).map_err(|e| err!("{e}"))?;
                let (grid, block) = launch_cfg(mn);
                let splits_i = splits as i32;
                let mn_i = mn as i32;
                for b_i in 0..batch {
                    let a_ptr = unsafe {
                        (im2col_ptr as *mut u8).add(b_i * hw * elem_size) as *mut std::ffi::c_void
                    };
                    let c_ptr = unsafe {
                        (out_ptr as *mut u8).add(b_i * mn * elem_size) as *mut std::ffi::c_void
                    };
                    match self.dtype {
                        DType::F32 => unsafe {
                            blas.sgemm_strided_batched_raw(
                                false,
                                false,
                                m,
                                n,
                                k_chunk,
                                1.0,
                                a_ptr,
                                lda,
                                sstride_a,
                                weight_ptr,
                                ldb,
                                sstride_b,
                                0.0,
                                scratch_ptr,
                                ldc,
                                sstride_c,
                                splits,
                            )
                            .map_err(|e| err!("sgemm split-k failed: {e}"))?;
                        },
                        DType::F16 => {
                            let alpha: u16 = 0x3C00;
                            let beta: u16 = 0x0000;
                            unsafe {
                                blas.hgemm_strided_batched_raw(
                                    false,
                                    false,
                                    m,
                                    n,
                                    k_chunk,
                                    alpha,
                                    a_ptr,
                                    lda,
                                    sstride_a,
                                    weight_ptr,
                                    ldb,
                                    sstride_b,
                                    beta,
                                    scratch_ptr,
                                    ldc,
                                    sstride_c,
                                    splits,
                                )
                                .map_err(|e| err!("hgemm split-k failed: {e}"))?;
                            }
                        }
                        _ => unreachable!(),
                    }
                    unsafe {
                        let mut p: Vec<*mut std::ffi::c_void> = vec![
                            &scratch_ptr as *const _ as *mut _,
                            &c_ptr as *const _ as *mut _,
                            &splits_i as *const _ as *mut _,
                            &mn_i as *const _ as *mut _,
                        ];
                        HipModule::launch(reduce_func, (grid, 1, 1), (block, 1, 1), 0, &mut p)
                            .map_err(|e| err!("reduce_splitk failed: {e}"))?;
                    }
                }
            } else {
                match self.dtype {
                    DType::F32 => unsafe {
                        blas.sgemm_strided_batched_raw(
                            false, false, m, n, k, 1.0, im2col_ptr, lda, stride_a, weight_ptr, ldb,
                            stride_b, 0.0, out_ptr, ldc, stride_c, batch,
                        )
                        .map_err(|e| err!("sgemm failed: {e}"))?;
                    },
                    DType::F16 => {
                        let alpha: u16 = 0x3C00; // f16 1.0
                        let beta: u16 = 0x0000; // f16 0.0
                        unsafe {
                            blas.hgemm_strided_batched_raw(
                                false, false, m, n, k, alpha, im2col_ptr, lda, stride_a,
                                weight_ptr, ldb, stride_b, beta, out_ptr, ldc, stride_c, batch,
                            )
                            .map_err(|e| err!("hgemm failed: {e}"))?;
                        }
                    }
                    _ => unreachable!(),
                }
            }
            Ok(())
        })?;

        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        // GPU conv_transpose2d = strided-batched GEMM + col2im scatter.
        //
        // Per batch item n the result is T_n [IH*IW, C_out*KH*KW] (row-major)
        // = X_nᵀ @ W2, where X_n is the contiguous [C_in, IH*IW] NCHW slice
        // and W2 is the weight buffer viewed as [C_in, C_out*KH*KW]. In
        // col-major terms that is one gemm per n:
        //   C' [M2, R] = A' [M2, C_in] (transa=N, strideA=0 — weights shared)
        //                × B'ᵀ (transb=T, B = X slice as col-major [R, C_in])
        // then col2im scatters T into the [N, C_out, OH, OW] output, summing
        // the kernel taps that land on each position. Positions nothing
        // scatters into (e.g. output_padding rows) stay zero.
        //
        // This used to round-trip through the CPU on every call, which made
        // conv2d backward (grad_arg = conv_transpose2d) the dominant cost of
        // CNN training.
        match self.dtype {
            DType::F32 | DType::F16 => {}
            _ => {
                return self.cpu_fallback_binary(kernel, l, kernel_l, |sc, kc, sl, kl| {
                    sc.conv_transpose2d(sl, kc, kl, params)
                });
            }
        }
        if self.dtype != kernel.dtype {
            return self.cpu_fallback_binary(kernel, l, kernel_l, |sc, kc, sl, kl| {
                sc.conv_transpose2d(sl, kc, kl, params)
            });
        }

        // Materialize non-contiguous views on the GPU (same pattern as conv2d).
        let x_owned;
        let x: &Self = if l.is_contiguous() {
            self
        } else {
            x_owned = self.try_clone(l)?;
            &x_owned
        };
        let k_owned;
        let k: &Self = if kernel_l.is_contiguous() {
            kernel
        } else {
            k_owned = kernel.try_clone(kernel_l)?;
            &k_owned
        };
        let x_off = if l.is_contiguous() {
            l.start_offset()
        } else {
            0
        };
        let k_off = if kernel_l.is_contiguous() {
            kernel_l.start_offset()
        } else {
            0
        };

        let elem_size = x.dtype.size_in_bytes();
        let b = params.b_size;
        let c_in = params.c_in;
        let c_out = params.c_out;
        let i_h = params.i_h;
        let i_w = params.i_w;
        let k_h = params.k_h;
        let k_w = params.k_w;
        let pad = params.padding;
        let stride = params.stride;
        let dilation = params.dilation;
        let o_h = params.out_h();
        let o_w = params.out_w();

        let r = i_h * i_w; // GEMM rows per batch item
        let m2 = c_out * k_h * k_w; // GEMM cols

        let t_buf = self.device.alloc_buf(b * r * m2 * elem_size)?;
        let out_buf = self.device.alloc_buf(b * c_out * o_h * o_w * elem_size)?;

        let x_ptr = unsafe {
            (x.buf.as_ptr() as *const u8).add(x_off * elem_size) as *const std::ffi::c_void
        };
        let w_ptr = unsafe {
            (k.buf.as_ptr() as *const u8).add(k_off * elem_size) as *const std::ffi::c_void
        };
        let t_ptr = t_buf.as_void_ptr();
        let out_ptr = out_buf.as_void_ptr();

        let col2im_name = match x.dtype {
            DType::F32 => "col2im_f32",
            DType::F16 => "col2im_f16",
            _ => unreachable!(),
        };

        self.device.with_module("conv2d", |module, blas| {
            // col-major: C'[M2, R] = A'[M2, C_in] (transa=N) × B'ᵀ (transb=T,
            // B' = X batch slice as col-major [R, C_in], ldb=R)
            let m = m2;
            let n = r;
            let k = c_in;
            let lda = m2;
            let ldb = r;
            let ldc = m2;
            let stride_a: i64 = 0; // weights shared across batches
            let stride_b: i64 = (c_in * r) as i64;
            let stride_c: i64 = (r * m2) as i64;
            let batch = b;

            match x.dtype {
                DType::F32 => unsafe {
                    blas.sgemm_strided_batched_raw(
                        false, true, m, n, k, 1.0, w_ptr, lda, stride_a, x_ptr, ldb, stride_b, 0.0,
                        t_ptr, ldc, stride_c, batch,
                    )
                    .map_err(|e| err!("sgemm_strided_batched (conv_transpose2d) failed: {e}"))?;
                },
                DType::F16 => {
                    let alpha: u16 = 0x3C00; // f16 1.0
                    let beta: u16 = 0x0000; // f16 0.0
                    unsafe {
                        blas.hgemm_strided_batched_raw(
                            false, true, m, n, k, alpha, w_ptr, lda, stride_a, x_ptr, ldb,
                            stride_b, beta, t_ptr, ldc, stride_c, batch,
                        )
                        .map_err(|e| {
                            err!("hgemm_strided_batched (conv_transpose2d) failed: {e}")
                        })?;
                    }
                }
                _ => unreachable!(),
            }

            // col2im scatter
            let func = module.get_function(col2im_name).map_err(|e| err!("{e}"))?;
            let total = b * c_out * o_h * o_w;
            let (grid, block) = launch_cfg(total);
            let n_i = b as i32;
            let co_i = c_out as i32;
            let ih_i = i_h as i32;
            let iw_i = i_w as i32;
            let oh_i = o_h as i32;
            let ow_i = o_w as i32;
            let kh_i = k_h as i32;
            let kw_i = k_w as i32;
            let pad_i = pad as i32;
            let str_i = stride as i32;
            let dil_i = dilation as i32;
            unsafe {
                let mut p: Vec<*mut std::ffi::c_void> = vec![
                    &t_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &n_i as *const _ as *mut _,
                    &co_i as *const _ as *mut _,
                    &ih_i as *const _ as *mut _,
                    &iw_i as *const _ as *mut _,
                    &oh_i as *const _ as *mut _,
                    &ow_i as *const _ as *mut _,
                    &kh_i as *const _ as *mut _,
                    &kw_i as *const _ as *mut _,
                    &pad_i as *const _ as *mut _,
                    &str_i as *const _ as *mut _,
                    &dil_i as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut p)
                    .map_err(|e| err!("col2im failed: {e}"))?;
            }
            Ok(())
        })?;

        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn avg_pool2d(
        &self,
        l: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        // CPU fallback for non-F32 or non-contiguous
        if self.dtype != DType::F32 || !l.is_contiguous() {
            let cpu_inp = self.to_cpu()?;
            let cpu_out = cpu_inp.avg_pool2d(l, kernel_size, stride)?;
            return self.device.storage_from_cpu_storage(&cpu_out);
        }

        let (b, c, ih, iw) = l.shape4()?;
        let (kh, kw) = kernel_size;
        let (sh, sw) = stride;
        let oh = (ih + 2 * 0 - kh) / sh + 1;
        let ow = (iw + 2 * 0 - kw) / sw + 1;
        let total = b * c * oh * ow;
        let elem_size = self.dtype.size_in_bytes();

        let out_buf = self.device.alloc_buf(total * elem_size)?;
        let in_ptr = unsafe {
            (self.buf.as_ptr() as *const u8).add(l.start_offset() * elem_size)
                as *const std::ffi::c_void
        };
        let out_ptr = out_buf.as_void_ptr();

        let kernel_name = match self.dtype {
            DType::F32 => "avg_pool2d_f32",
            _ => unreachable!(),
        };
        self.device.with_module("pool2d", |module, _blas| {
            let func = module
                .get_function(kernel_name)
                .map_err(|e| err!("get_function: {e}"))?;
            let (grid, block) = crate::rocm_backend::launch_cfg(total);
            let b_i = b as i32;
            let c_i = c as i32;
            let ih_i = ih as i32;
            let iw_i = iw as i32;
            let kh_i = kh as i32;
            let kw_i = kw as i32;
            let sh_i = sh as i32;
            let sw_i = sw as i32;
            let oh_i = oh as i32;
            let ow_i = ow as i32;
            unsafe {
                let mut p: Vec<*mut std::ffi::c_void> = vec![
                    &in_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &b_i as *const _ as *mut _,
                    &c_i as *const _ as *mut _,
                    &ih_i as *const _ as *mut _,
                    &iw_i as *const _ as *mut _,
                    &kh_i as *const _ as *mut _,
                    &kw_i as *const _ as *mut _,
                    &0i32 as *const _ as *mut _,
                    &0i32 as *const _ as *mut _,
                    &sh_i as *const _ as *mut _,
                    &sw_i as *const _ as *mut _,
                    &oh_i as *const _ as *mut _,
                    &ow_i as *const _ as *mut _,
                ];
                crate::rocm_backend::HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut p)
                    .map_err(|e| err!("avg_pool2d launch: {e}"))
            }
        })?;

        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn max_pool2d(
        &self,
        l: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        if self.dtype != DType::F32 || !l.is_contiguous() {
            let cpu_inp = self.to_cpu()?;
            let cpu_out = cpu_inp.max_pool2d(l, kernel_size, stride)?;
            return self.device.storage_from_cpu_storage(&cpu_out);
        }

        let (b, c, ih, iw) = l.shape4()?;
        let (kh, kw) = kernel_size;
        let (sh, sw) = stride;
        let oh = (ih + 2 * 0 - kh) / sh + 1;
        let ow = (iw + 2 * 0 - kw) / sw + 1;
        let total = b * c * oh * ow;
        let elem_size = self.dtype.size_in_bytes();

        let out_buf = self.device.alloc_buf(total * elem_size)?;
        let in_ptr = unsafe {
            (self.buf.as_ptr() as *const u8).add(l.start_offset() * elem_size)
                as *const std::ffi::c_void
        };
        let out_ptr = out_buf.as_void_ptr();

        self.device.with_module("pool2d", |module, _blas| {
            let func = module
                .get_function("max_pool2d_f32")
                .map_err(|e| err!("{e}"))?;
            let (grid, block) = crate::rocm_backend::launch_cfg(total);
            let b_i = b as i32;
            let c_i = c as i32;
            let ih_i = ih as i32;
            let iw_i = iw as i32;
            let kh_i = kh as i32;
            let kw_i = kw as i32;
            let sh_i = sh as i32;
            let sw_i = sw as i32;
            let oh_i = oh as i32;
            let ow_i = ow as i32;
            unsafe {
                let mut p: Vec<*mut std::ffi::c_void> = vec![
                    &in_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &b_i as *const _ as *mut _,
                    &c_i as *const _ as *mut _,
                    &ih_i as *const _ as *mut _,
                    &iw_i as *const _ as *mut _,
                    &kh_i as *const _ as *mut _,
                    &kw_i as *const _ as *mut _,
                    &0i32 as *const _ as *mut _,
                    &0i32 as *const _ as *mut _,
                    &sh_i as *const _ as *mut _,
                    &sw_i as *const _ as *mut _,
                    &oh_i as *const _ as *mut _,
                    &ow_i as *const _ as *mut _,
                ];
                crate::rocm_backend::HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut p)
                    .map_err(|e| err!("max_pool2d launch: {e}"))
            }
        })?;

        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn upsample_nearest1d(&self, l: &Layout, target_size: usize) -> Result<Self> {
        if self.dtype != DType::F32 || !l.is_contiguous() {
            let cpu_inp = self.to_cpu()?;
            let cpu_out = cpu_inp.upsample_nearest1d(l, target_size)?;
            return self.device.storage_from_cpu_storage(&cpu_out);
        }

        let (n, c, i_len) = l.shape3()?;
        let o_len = target_size;
        let total = n * c * o_len;
        let elem_size = self.dtype.size_in_bytes();

        let out_buf = self.device.alloc_buf(total * elem_size)?;
        let in_ptr = unsafe {
            (self.buf.as_ptr() as *const u8).add(l.start_offset() * elem_size)
                as *const std::ffi::c_void
        };
        let out_ptr = out_buf.as_void_ptr();

        self.device.with_module("upsample", |module, _blas| {
            let func = module
                .get_function("upsample_nearest1d_f32")
                .map_err(|e| err!("{e}"))?;
            let (grid, block) = crate::rocm_backend::launch_cfg(total);
            let n_i = n as i32;
            let c_i = c as i32;
            let i_i = i_len as i32;
            let o_i = o_len as i32;
            unsafe {
                let mut p: Vec<*mut std::ffi::c_void> = vec![
                    &in_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &n_i as *const _ as *mut _,
                    &c_i as *const _ as *mut _,
                    &i_i as *const _ as *mut _,
                    &o_i as *const _ as *mut _,
                ];
                crate::rocm_backend::HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut p)
                    .map_err(|e| err!("upsample_nearest1d launch: {e}"))
            }
        })?;

        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn upsample_nearest2d(&self, l: &Layout, target_h: usize, target_w: usize) -> Result<Self> {
        if self.dtype != DType::F32 || !l.is_contiguous() {
            let cpu_inp = self.to_cpu()?;
            let cpu_out = cpu_inp.upsample_nearest2d(l, target_h, target_w)?;
            return self.device.storage_from_cpu_storage(&cpu_out);
        }

        let (n, c, ih, iw) = l.shape4()?;
        let oh = target_h;
        let ow = target_w;
        let total = n * c * oh * ow;
        let elem_size = self.dtype.size_in_bytes();

        let out_buf = self.device.alloc_buf(total * elem_size)?;
        let in_ptr = unsafe {
            (self.buf.as_ptr() as *const u8).add(l.start_offset() * elem_size)
                as *const std::ffi::c_void
        };
        let out_ptr = out_buf.as_void_ptr();

        self.device.with_module("upsample", |module, _blas| {
            let func = module
                .get_function("upsample_nearest2d_f32")
                .map_err(|e| err!("{e}"))?;
            let (grid, block) = crate::rocm_backend::launch_cfg(total);
            let n_i = n as i32;
            let c_i = c as i32;
            let ih_i = ih as i32;
            let iw_i = iw as i32;
            let oh_i = oh as i32;
            let ow_i = ow as i32;
            unsafe {
                let mut p: Vec<*mut std::ffi::c_void> = vec![
                    &in_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &n_i as *const _ as *mut _,
                    &c_i as *const _ as *mut _,
                    &ih_i as *const _ as *mut _,
                    &iw_i as *const _ as *mut _,
                    &oh_i as *const _ as *mut _,
                    &ow_i as *const _ as *mut _,
                ];
                crate::rocm_backend::HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut p)
                    .map_err(|e| err!("upsample_nearest2d launch: {e}"))
            }
        })?;

        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn upsample_bilinear2d(
        &self,
        l: &Layout,
        target_h: usize,
        target_w: usize,
        align_corners: bool,
        scales_h: Option<f64>,
        scales_w: Option<f64>,
    ) -> Result<Self> {
        // scales not yet supported — fall back to CPU
        if self.dtype != DType::F32
            || !l.is_contiguous()
            || scales_h.is_some()
            || scales_w.is_some()
        {
            let cpu_inp = self.to_cpu()?;
            let cpu_out = cpu_inp.upsample_bilinear2d(
                l,
                target_h,
                target_w,
                align_corners,
                scales_h,
                scales_w,
            )?;
            return self.device.storage_from_cpu_storage(&cpu_out);
        }

        let (n, c, ih, iw) = l.shape4()?;
        let oh = target_h;
        let ow = target_w;
        let total = n * c * oh * ow;
        let elem_size = self.dtype.size_in_bytes();

        let out_buf = self.device.alloc_buf(total * elem_size)?;
        let in_ptr = unsafe {
            (self.buf.as_ptr() as *const u8).add(l.start_offset() * elem_size)
                as *const std::ffi::c_void
        };
        let out_ptr = out_buf.as_void_ptr();

        self.device.with_module("upsample", |module, _blas| {
            let func = module
                .get_function("upsample_bilinear2d_f32")
                .map_err(|e| err!("{e}"))?;
            let (grid, block) = crate::rocm_backend::launch_cfg(total);
            let n_i = n as i32;
            let c_i = c as i32;
            let ih_i = ih as i32;
            let iw_i = iw as i32;
            let oh_i = oh as i32;
            let ow_i = ow as i32;
            let ac_i: i32 = if align_corners { 1 } else { 0 };
            unsafe {
                let mut p: Vec<*mut std::ffi::c_void> = vec![
                    &in_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &n_i as *const _ as *mut _,
                    &c_i as *const _ as *mut _,
                    &ih_i as *const _ as *mut _,
                    &iw_i as *const _ as *mut _,
                    &oh_i as *const _ as *mut _,
                    &ow_i as *const _ as *mut _,
                    &ac_i as *const _ as *mut _,
                ];
                crate::rocm_backend::HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut p)
                    .map_err(|e| err!("upsample_bilinear2d launch: {e}"))
            }
        })?;

        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn gather(&self, layout: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        if self.dtype != DType::F32 || !layout.is_contiguous() || !ids_l.is_contiguous() {
            return self.cpu_fallback_binary(ids, layout, ids_l, |sc, ic, sl, il| {
                sc.gather(sl, ic, il, dim)
            });
        }

        let dims = layout.dims();
        let left_size: usize = dims[..dim].iter().product();
        let src_dim_size = dims[dim];
        let ids_dim_size = ids_l.dims()[dim];
        let right_size: usize = dims[dim + 1..].iter().product::<usize>().max(1);
        let numel = ids_l.shape().elem_count();
        let out_buf = self.device.alloc_buf(numel * 4)?;

        let kernel_name = match ids.dtype {
            DType::U32 => "gather_u32_f32",
            DType::I64 => "gather_i64_f32",
            _ => return Err(err!("gather: unsupported index type {:?}", ids.dtype)),
        };

        self.device.with_module("indexing", |module, _| {
            let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let ids_ptr =
                unsafe { (ids.buf.as_ptr()).add(ids_l.start_offset() * ids.dtype.size_in_bytes()) };
            let inp_ptr = unsafe { (self.buf.as_ptr() as *const f32).add(layout.start_offset()) };
            let out_ptr = out_buf.as_mut_ptr() as *mut f32;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &ids_ptr as *const _ as *mut _,
                    &inp_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &left_size as *const _ as *mut _,
                    &src_dim_size as *const _ as *mut _,
                    &ids_dim_size as *const _ as *mut _,
                    &right_size as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: DType::F32,
            device: self.device.clone(),
        })
    }

    fn scatter_set(
        &mut self,
        layout: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        // CPU fallback: download, scatter on CPU, upload
        let cpu_self = self.to_cpu()?;
        let cpu_ids = ids.to_cpu()?;
        let cpu_src = src.to_cpu()?;
        let mut cpu_result = cpu_self.try_clone(layout)?;
        cpu_result.scatter_set(layout, &cpu_ids, ids_l, &cpu_src, src_l, dim)?;
        let new_buf = DeviceBuffer::from_slice(&super::cpu_storage_to_bytes(cpu_result).0)
            .map_err(|e| err!("upload failed: {e}"))?;
        self.buf = new_buf;
        Ok(())
    }

    fn scatter_add_set(
        &mut self,
        layout: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        // GPU scatter-add via atomicAdd (used by nll/gather backward on every
        // training step); the CPU fallback round-trips 2.4MB over PCIe and
        // synchronizes the stream, costing ~3ms per step on MNIST.
        if self.dtype == DType::F32
            && src.dtype == DType::F32
            && matches!(ids.dtype, DType::U32 | DType::I64)
            && layout.is_contiguous()
            && ids_l.is_contiguous()
            && src_l.is_contiguous()
            && dim < layout.dims().len()
            && dim < ids_l.dims().len()
            && ids_l.shape().elem_count() == src_l.shape().elem_count()
        {
            let ids_dims = ids_l.dims();
            let dst_dims = layout.dims();
            let left_size: usize = ids_dims[..dim].iter().product();
            let src_dim_size = ids_dims[dim];
            let dst_dim_size = dst_dims[dim];
            let right_size: usize = dst_dims[dim + 1..].iter().product();
            let ids_right_size: usize = ids_dims[dim + 1..].iter().product();
            if left_size == layout.dims()[..dim].iter().product::<usize>()
                && right_size == ids_right_size
            {
                let kernel_name = match ids.dtype {
                    DType::U32 => "scatter_add_u32_f32",
                    DType::I64 => "scatter_add_i64_f32",
                    _ => unreachable!(),
                };
                let numel = src_l.shape().elem_count();
                let ids_ptr = unsafe {
                    (ids.buf.as_ptr() as *const u8)
                        .add(ids_l.start_offset() * ids.dtype.size_in_bytes())
                        as *const std::ffi::c_void
                };
                let src_ptr = unsafe {
                    (src.buf.as_ptr() as *const f32).add(src_l.start_offset())
                        as *const std::ffi::c_void
                };
                let dst_ptr = unsafe {
                    (self.buf.as_mut_ptr() as *mut u8).add(layout.start_offset() * 4)
                        as *mut std::ffi::c_void
                };
                self.device.with_module("indexing", |module, _| {
                    let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
                    let (grid, block) = launch_cfg(numel);
                    unsafe {
                        let mut params: Vec<*mut std::ffi::c_void> = vec![
                            &numel as *const _ as *mut _,
                            &ids_ptr as *const _ as *mut _,
                            &src_ptr as *const _ as *mut _,
                            &dst_ptr as *const _ as *mut _,
                            &left_size as *const _ as *mut _,
                            &src_dim_size as *const _ as *mut _,
                            &dst_dim_size as *const _ as *mut _,
                            &right_size as *const _ as *mut _,
                        ];
                        HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                            .map_err(|e| err!("{e}"))?;
                    }
                    Ok(())
                })?;
                return Ok(());
            }
        }
        // CPU fallback: download, scatter-add on CPU, upload
        let cpu_self = self.to_cpu()?;
        let cpu_ids = ids.to_cpu()?;
        let cpu_src = src.to_cpu()?;
        let mut cpu_result = cpu_self.try_clone(layout)?;
        cpu_result.scatter_add_set(layout, &cpu_ids, ids_l, &cpu_src, src_l, dim)?;
        let new_buf = DeviceBuffer::from_slice(&super::cpu_storage_to_bytes(cpu_result).0)
            .map_err(|e| err!("upload failed: {e}"))?;
        self.buf = new_buf;
        Ok(())
    }

    fn index_select(
        &self,
        ids: &Self,
        layout: &Layout,
        ids_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        if self.dtype != DType::F32 || !layout.is_contiguous() || !ids_l.is_contiguous() {
            // BF16 index_select: use a dedicated kernel that reads BF16 weight, outputs BF16.
            if (self.dtype == DType::BF16 || self.dtype == DType::F16)
                && layout.is_contiguous()
                && ids_l.is_contiguous()
            {
                let dims = layout.dims();
                let left_size: usize = dims[..dim].iter().product();
                let src_dim_size = dims[dim];
                let ids_dim_size = ids_l.dims()[0];
                let right_size: usize = dims[dim + 1..].iter().product::<usize>().max(1);
                let numel = left_size * ids_dim_size * right_size;
                let out_buf = self.device.alloc_buf(numel * 2)?;
                let out_dtype = self.dtype;

                let kernel_name = match (self.dtype, ids.dtype) {
                    (DType::BF16, DType::U32) => "index_select_bf16",
                    (DType::BF16, DType::I64) => "index_select_i64_bf16",
                    (DType::F16, DType::U32) => "index_select_f16",
                    (DType::F16, DType::I64) => "index_select_i64_f16",
                    _ => {
                        return Err(err!(
                            "index_select: unsupported dtype combo {:?} {:?}",
                            self.dtype,
                            ids.dtype
                        ))
                    }
                };
                self.device.with_module("indexing", |module, _| {
                    let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
                    let (grid, block) = launch_cfg(numel);
                    let ids_ptr = unsafe {
                        (ids.buf.as_ptr()).add(ids_l.start_offset() * ids.dtype.size_in_bytes())
                    };
                    let inp_ptr =
                        unsafe { (self.buf.as_ptr() as *const u16).add(layout.start_offset()) };
                    let out_ptr = out_buf.as_mut_ptr() as *mut u16;
                    unsafe {
                        let mut params: Vec<*mut std::ffi::c_void> = vec![
                            &numel as *const _ as *mut _,
                            &ids_ptr as *const _ as *mut _,
                            &inp_ptr as *const _ as *mut _,
                            &out_ptr as *const _ as *mut _,
                            &left_size as *const _ as *mut _,
                            &src_dim_size as *const _ as *mut _,
                            &ids_dim_size as *const _ as *mut _,
                            &right_size as *const _ as *mut _,
                        ];
                        HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                            .map_err(|e| err!("{e}"))?;
                    }
                    Ok(())
                })?;
                return Ok(RocmStorage {
                    buf: out_buf,
                    dtype: out_dtype,
                    device: self.device.clone(),
                });
            }
            return self.cpu_fallback_binary(ids, layout, ids_l, |sc, ic, sl, il| {
                sc.index_select(ic, sl, il, dim)
            });
        }

        let dims = layout.dims();
        let left_size: usize = dims[..dim].iter().product();
        let src_dim_size = dims[dim];
        let ids_dim_size = ids_l.dims()[0];
        let right_size: usize = dims[dim + 1..].iter().product::<usize>().max(1);
        let numel = left_size * ids_dim_size * right_size;
        let out_buf = self.device.alloc_buf(numel * 4)?;

        let kernel_name = match ids.dtype {
            DType::U32 => "index_select_u32_f32",
            DType::I64 => "index_select_i64_f32",
            _ => return Err(err!("index_select: unsupported index type {:?}", ids.dtype)),
        };

        self.device.with_module("indexing", |module, _| {
            let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let ids_ptr =
                unsafe { (ids.buf.as_ptr()).add(ids_l.start_offset() * ids.dtype.size_in_bytes()) };
            let inp_ptr = unsafe { (self.buf.as_ptr() as *const f32).add(layout.start_offset()) };
            let out_ptr = out_buf.as_mut_ptr() as *mut f32;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &ids_ptr as *const _ as *mut _,
                    &inp_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                    &left_size as *const _ as *mut _,
                    &src_dim_size as *const _ as *mut _,
                    &ids_dim_size as *const _ as *mut _,
                    &right_size as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(RocmStorage {
            buf: out_buf,
            dtype: DType::F32,
            device: self.device.clone(),
        })
    }

    fn index_add(
        &self,
        layout: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        if self.dtype != DType::F32
            || !layout.is_contiguous()
            || !ids_l.is_contiguous()
            || !src_l.is_contiguous()
        {
            let cpu_self = self.to_cpu()?;
            let cpu_ids = ids.to_cpu()?;
            let cpu_src = src.to_cpu()?;
            let result = cpu_self.index_add(layout, &cpu_ids, ids_l, &cpu_src, src_l, dim)?;
            return self.device.storage_from_cpu_storage(&result);
        }

        let dst = self.try_clone(layout)?;
        let src_dims = src_l.dims();
        let left_size: usize = src_dims[..dim].iter().product();
        let ids_dim_size = ids_l.dims()[0];
        let dst_dim_size = layout.dims()[dim];
        let right_size: usize = src_dims[dim + 1..].iter().product::<usize>().max(1);
        let numel = src_l.shape().elem_count();

        let kernel_name = match ids.dtype {
            DType::U32 => "index_add_u32_f32",
            DType::I64 => "index_add_i64_f32",
            _ => return Err(err!("index_add: unsupported index type {:?}", ids.dtype)),
        };

        self.device.with_module("indexing", |module, _| {
            let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
            let (grid, block) = launch_cfg(numel);
            let ids_ptr =
                unsafe { (ids.buf.as_ptr()).add(ids_l.start_offset() * ids.dtype.size_in_bytes()) };
            let src_ptr = unsafe { (src.buf.as_ptr() as *const f32).add(src_l.start_offset()) };
            let dst_ptr = dst.buf.as_mut_ptr() as *mut f32;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &ids_ptr as *const _ as *mut _,
                    &ids_dim_size as *const _ as *mut _,
                    &src_ptr as *const _ as *mut _,
                    &dst_ptr as *const _ as *mut _,
                    &left_size as *const _ as *mut _,
                    &dst_dim_size as *const _ as *mut _,
                    &right_size as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })?;
        Ok(dst)
    }

    fn matmul(
        &self,
        rhs: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        // Only F32, F16, BF16 supported on GPU; others fall back to CPU.
        match self.dtype {
            DType::F32 | DType::F16 | DType::BF16 => {}
            _ => {
                return self.cpu_fallback_binary(rhs, lhs_l, rhs_l, |lc, rc, ll, rl| {
                    lc.matmul(rc, (b, m, n, k), ll, rl)
                });
            }
        }

        // BF16×BF16: dispatch via rocBLAS gemm_ex (BF16 I/O, F32 compute) below.

        if self.dtype == DType::BF16
            && matches!(rhs.dtype, DType::U32 | DType::I64)
            && lhs_l.is_contiguous()
            && rhs_l.is_contiguous()
        {
            // Embedding-lookup special case: lhs is the [vocab, hidden] BF16
            // table, rhs is a contiguous tensor of integer token ids. Gather
            // rows entirely on the GPU with the index_select kernels:
            //   out[left, ids_idx, right] = inp[left, ids[ids_idx], right]
            // with left_size = 1, src_dim_size = vocab, right_size = hidden,
            // so out[i] = table[ids[i / hidden] * hidden + i % hidden].
            let elem_size = 2; // BF16
            let vocab_size = lhs_l.dims()[0];
            let hidden = lhs_l.dims()[1];
            let num_ids = rhs_l.shape().elem_count();
            let out_buf = self.device.alloc_buf(num_ids * hidden * elem_size)?;

            let kernel_name = match rhs.dtype {
                DType::U32 => "index_select_bf16",
                DType::I64 => "index_select_i64_bf16",
                _ => unreachable!("embedding ids must be U32 or I64"),
            };
            self.device.with_module("indexing", |module, _| {
                let func = module
                    .get_function(kernel_name)
                    .map_err(|e| err!("embedding index_select kernel: {e}"))?;
                let numel = num_ids * hidden;
                let (grid, block) = launch_cfg(numel);
                let lhs_ptr = self.buf.as_ptr() as *const std::ffi::c_void;
                let ids_ptr = rhs.buf.as_ptr() as *const std::ffi::c_void;
                let out_ptr = out_buf.as_mut_ptr() as *mut std::ffi::c_void;
                let left_size: usize = 1;
                let src_dim_size = vocab_size;
                let ids_dim_size = num_ids;
                let right_size = hidden;
                unsafe {
                    let mut params: Vec<*mut std::ffi::c_void> = vec![
                        &numel as *const _ as *mut _,
                        &ids_ptr as *const _ as *mut _,
                        &lhs_ptr as *const _ as *mut _,
                        &out_ptr as *const _ as *mut _,
                        &left_size as *const _ as *mut _,
                        &src_dim_size as *const _ as *mut _,
                        &ids_dim_size as *const _ as *mut _,
                        &right_size as *const _ as *mut _,
                    ];
                    HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                        .map_err(|e| err!("embedding kernel: {e}"))
                }
            })?;
            return Ok(RocmStorage {
                buf: out_buf,
                dtype: DType::BF16,
                device: self.device.clone(),
            });
        }

        if self.dtype != rhs.dtype {
            return self.cpu_fallback_binary(rhs, lhs_l, rhs_l, |lc, rc, ll, rl| {
                lc.matmul(rc, (b, m, n, k), ll, rl)
            });
        }

        if !lhs_l.is_contiguous() || !rhs_l.is_contiguous() {
            // For BF16 with non-contiguous layouts, we can't directly use GPU GEMM.
            // Handle non-contiguous case on GPU by copying to contiguous buffers.
            if self.dtype == DType::BF16 {
                return self.matmul_non_contiguous_bf16(rhs, lhs_l, rhs_l, b, m, n, k);
            }
            // For F16 with non-contiguous layouts, use rocBLAS transpose flags.
            // The most common case is weight.t() in Linear::forward — weight is
            // [N, K] transposed to [K, N] with stride [N, 1], still usable via
            // gemm(transA, ...) flags.
            if self.dtype == DType::F16 {
                return self.matmul_non_contiguous_f16(rhs, lhs_l, rhs_l, b, m, n, k);
            }
            // F32 has the same shape as the F16 case — every `Linear::forward`
            // hands the GEMM a `weight.t()` view. Sending it to the CPU
            // fallback round-trips the whole model over PCIe per layer, so it
            // stays on the GPU like the F16/BF16 paths.
            if self.dtype == DType::F32 {
                return self.matmul_non_contiguous_f32(rhs, lhs_l, rhs_l, b, m, n, k);
            }
            return self.cpu_fallback_binary(rhs, lhs_l, rhs_l, |lc, rc, ll, rl| {
                lc.matmul(rc, (b, m, n, k), ll, rl)
            });
        }

        let elem_size = self.dtype.size_in_bytes();
        let out_byte_size = b * m * n * elem_size;
        let out_buf = self.device.alloc_buf(out_byte_size)?;

        // Row-major A[m,k] * B[k,n] = C[m,n]
        // In col-major: C'[n,m] = B'[n,k] * A'[k,m]
        // gemm(N, N, n, m, k, 1.0, B, n, A, k, 0.0, C, n)
        let lhs_ptr = unsafe {
            (self.buf.as_ptr() as *const u8).add(lhs_l.start_offset() * elem_size)
                as *const std::ffi::c_void
        };
        let rhs_ptr = unsafe {
            (rhs.buf.as_ptr() as *const u8).add(rhs_l.start_offset() * elem_size)
                as *const std::ffi::c_void
        };
        let out_ptr = out_buf.as_void_ptr();

        match self.dtype {
            DType::F32 => {
                self.device.with_blas(|blas| {
                    if b == 1 {
                        unsafe {
                            blas.sgemm_raw(
                                false, false, n, m, k, 1.0, rhs_ptr, n, lhs_ptr, k, 0.0, out_ptr, n,
                            )
                            .map_err(|e| err!("sgemm failed: {e}"))?;
                        }
                    } else {
                        let stride_a = (k * n) as i64;
                        let stride_b = (m * k) as i64;
                        let stride_c = (m * n) as i64;
                        unsafe {
                            blas.sgemm_strided_batched_raw(
                                false, false, n, m, k, 1.0, rhs_ptr, n, stride_a, lhs_ptr, k,
                                stride_b, 0.0, out_ptr, n, stride_c, b,
                            )
                            .map_err(|e| err!("sgemm_strided_batched failed: {e}"))?;
                        }
                    }
                    Ok(())
                })?;
            }
            DType::F16 => {
                // Use rocblas_hgemm — native f16 GEMM on RDNA2+
                // f16 ONE = 0x3C00, ZERO = 0x0000
                let alpha: u16 = 0x3C00;
                let beta: u16 = 0x0000;
                self.device.with_blas(|blas| {
                    if b == 1 {
                        unsafe {
                            blas.hgemm_raw(
                                false, false, n, m, k, alpha, rhs_ptr, n, lhs_ptr, k, beta,
                                out_ptr, n,
                            )
                            .map_err(|e| err!("hgemm failed: {e}"))?;
                        }
                    } else {
                        let stride_a = (k * n) as i64;
                        let stride_b = (m * k) as i64;
                        let stride_c = (m * n) as i64;
                        unsafe {
                            blas.hgemm_strided_batched_raw(
                                false, false, n, m, k, alpha, rhs_ptr, n, stride_a, lhs_ptr, k,
                                stride_b, beta, out_ptr, n, stride_c, b,
                            )
                            .map_err(|e| err!("hgemm_strided_batched failed: {e}"))?;
                        }
                    }
                    Ok(())
                })?;
            }
            DType::BF16 => {
                // BF16 GEMM: cast inputs to F16 on GPU, use rocBLAS hgemm, cast output back to BF16.
                // rocBLAS gemm_ex with BF16 has issues on gfx1030; hgemm is well-supported.
                let lhs_nelem = lhs_l.shape().elem_count();
                let rhs_nelem = rhs_l.shape().elem_count();
                let out_nelem = b * m * n;
                let elem_size = 2usize;

                // Cast lhs BF16→F16
                let lhs_f16_buf = self.device.alloc_buf(lhs_nelem * elem_size)?;
                self.cast_bf16_to_f16_on_gpu(
                    &self.buf,
                    &lhs_f16_buf,
                    lhs_nelem,
                    lhs_l.start_offset(),
                )?;

                // Cast rhs BF16→F16
                let rhs_f16_buf = self.device.alloc_buf(rhs_nelem * elem_size)?;
                self.cast_bf16_to_f16_on_gpu(
                    &rhs.buf,
                    &rhs_f16_buf,
                    rhs_nelem,
                    rhs_l.start_offset(),
                )?;

                // Allocate F16 output
                let out_f16_buf = self.device.alloc_buf(out_nelem * elem_size)?;

                let lhs_f16_ptr = lhs_f16_buf.as_ptr() as *const std::ffi::c_void;
                let rhs_f16_ptr = rhs_f16_buf.as_ptr() as *const std::ffi::c_void;
                let out_f16_ptr = out_f16_buf.as_mut_ptr() as *mut std::ffi::c_void;

                // hgemm: C = A^T * B^T in col-major = C'[n,m] = B'[n,k] * A'[k,m]
                let alpha: u16 = 0x3C00; // 1.0 in f16
                let beta: u16 = 0x0000; // 0.0 in f16
                self.device.with_blas(|blas| {
                    if b == 1 {
                        unsafe {
                            blas.hgemm_raw(
                                false,
                                false,
                                n,
                                m,
                                k,
                                alpha,
                                rhs_f16_ptr,
                                n,
                                lhs_f16_ptr,
                                k,
                                beta,
                                out_f16_ptr,
                                n,
                            )
                            .map_err(|e| err!("hgemm (bf16→f16) failed: {e}"))?;
                        }
                    } else {
                        let stride_a = (k * n) as i64;
                        let stride_b = (m * k) as i64;
                        let stride_c = (m * n) as i64;
                        unsafe {
                            blas.hgemm_strided_batched_raw(
                                false,
                                false,
                                n,
                                m,
                                k,
                                alpha,
                                rhs_f16_ptr,
                                n,
                                stride_a,
                                lhs_f16_ptr,
                                k,
                                stride_b,
                                beta,
                                out_f16_ptr,
                                n,
                                stride_c,
                                b,
                            )
                            .map_err(|e| err!("hgemm_strided_batched (bf16→f16) failed: {e}"))?;
                        }
                    }
                    Ok(())
                })?;

                // Cast output F16→BF16
                let out_buf = self.device.alloc_buf(out_nelem * elem_size)?;
                self.cast_f16_to_bf16_on_gpu(&out_f16_buf, &out_buf, out_nelem)?;

                return Ok(RocmStorage {
                    buf: out_buf,
                    dtype: DType::BF16,
                    device: self.device.clone(),
                });
            }
            _ => unreachable!(),
        }

        Ok(RocmStorage {
            buf: out_buf,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, layout: &Layout) -> Result<()> {
        if self.dtype != DType::F32 && self.dtype != DType::F16 {
            let cpu_self = self.to_cpu()?;
            let mut cpu_dst = dst.to_cpu()?;
            cpu_self.copy_strided_src(&mut cpu_dst, dst_offset, layout)?;
            let (bytes, _dtype) = super::cpu_storage_to_bytes(cpu_dst);
            let new_buf =
                DeviceBuffer::from_slice(&bytes).map_err(|e| err!("upload failed: {e}"))?;
            dst.buf = new_buf;
            return Ok(());
        }

        let elem_size = self.dtype.size_in_bytes();
        let numel = layout.shape().elem_count();

        if layout.is_contiguous() {
            let src_offset = layout.start_offset() * elem_size;
            let dst_byte_offset = dst_offset * elem_size;
            let byte_size = numel * elem_size;
            unsafe {
                hip_sys::hip_runtime::hipMemcpy(
                    (dst.buf.as_mut_ptr() as *mut u8).add(dst_byte_offset) as *mut _,
                    (self.buf.as_ptr() as *const u8).add(src_offset) as *const _,
                    byte_size,
                    hip_sys::hip_runtime::hipMemcpyKind::hipMemcpyDeviceToDevice,
                );
            }
        } else {
            let info: Vec<usize> = [layout.dims(), layout.stride()].concat();
            let info_buf =
                DeviceBuffer::from_slice(&info).map_err(|e| err!("info upload failed: {e}"))?;
            let kernel_name = match self.dtype {
                DType::F32 => "copy_strided_f32",
                DType::F16 => "copy_strided_f16",
                _ => unreachable!(),
            };
            self.device.with_module("fill", |module, _| {
                let func = module.get_function(kernel_name).map_err(|e| err!("{e}"))?;
                let (grid, block) = launch_cfg(numel);
                let num_dims = layout.dims().len();
                let info_ptr = info_buf.as_ptr();
                let src_ptr = self.buf.as_ptr() as *const u8;
                let dst_ptr = dst.buf.as_mut_ptr() as *mut u8;
                let src_offset = layout.start_offset();
                unsafe {
                    let mut params: Vec<*mut std::ffi::c_void> = vec![
                        &src_ptr as *const _ as *mut _,
                        &dst_ptr as *const _ as *mut _,
                        &numel as *const _ as *mut _,
                        &num_dims as *const _ as *mut _,
                        &info_ptr as *const _ as *mut _,
                        &src_offset as *const _ as *mut _,
                        &dst_offset as *const _ as *mut _,
                    ];
                    HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                        .map_err(|e| err!("{e}"))?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_stride1: usize,
        dst_stride1: usize,
        src_offset: usize,
        dst_offset: usize,
    ) -> Result<()> {
        if self.dtype != DType::F32 {
            let cpu_self = self.to_cpu()?;
            let mut cpu_dst = dst.to_cpu()?;
            cpu_self.copy2d(
                &mut cpu_dst,
                d1,
                d2,
                src_stride1,
                dst_stride1,
                src_offset,
                dst_offset,
            )?;
            let (bytes, _dtype) = super::cpu_storage_to_bytes(cpu_dst);
            let new_buf =
                DeviceBuffer::from_slice(&bytes).map_err(|e| err!("upload failed: {e}"))?;
            dst.buf = new_buf;
            return Ok(());
        }

        self.device.with_module("fill", |module, _| {
            let func = module.get_function("copy2d_f32").map_err(|e| err!("{e}"))?;
            let numel = d1 * d2;
            let (grid, block) = launch_cfg(numel);
            let src_ptr = self.buf.as_ptr() as *const f32;
            let dst_ptr = dst.buf.as_mut_ptr() as *mut f32;
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &src_ptr as *const _ as *mut _,
                    &dst_ptr as *const _ as *mut _,
                    &d1 as *const _ as *mut _,
                    &d2 as *const _ as *mut _,
                    &src_stride1 as *const _ as *mut _,
                    &dst_stride1 as *const _ as *mut _,
                    &src_offset as *const _ as *mut _,
                    &dst_offset as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("{e}"))?;
            }
            Ok(())
        })
    }

    fn const_set(&mut self, v: crate::scalar::Scalar, layout: &Layout) -> Result<()> {
        // GPU fill for contiguous float tensors: Tensor::ones / full /
        // zero_set / one_set used to round-trip the whole buffer through the
        // CPU (~9ms for 1.2M elems), which dominated any op built on them.
        let f32_val = match v {
            crate::scalar::Scalar::F32(x) => Some(x),
            crate::scalar::Scalar::F16(x) => Some(x.to_f32()),
            crate::scalar::Scalar::BF16(x) => Some(x.to_f32()),
            _ => None,
        };
        let func_name = match self.dtype {
            DType::F32 => Some("fill_f32"),
            DType::F16 => Some("fill_f16"),
            DType::BF16 => Some("fill_bf16"),
            _ => None,
        };
        if let (Some(val), true, Some(func_name)) = (f32_val, layout.is_contiguous(), func_name) {
            let numel = layout.shape().elem_count();
            let elem_size = self.dtype.size_in_bytes();
            let out_ptr = unsafe {
                (self.buf.as_mut_ptr() as *mut u8).add(layout.start_offset() * elem_size)
                    as *mut std::ffi::c_void
            };
            self.device.with_module("fill", |module, _| {
                let func = module.get_function(func_name).map_err(|e| err!("{e}"))?;
                let (grid, block) = launch_cfg(numel);
                unsafe {
                    let mut params: Vec<*mut std::ffi::c_void> = vec![
                        &out_ptr as *const _ as *mut _,
                        &numel as *const _ as *mut _,
                        &val as *const _ as *mut _,
                    ];
                    HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                        .map_err(|e| err!("{e}"))?;
                }
                Ok(())
            })?;
            return Ok(());
        }
        // CPU fallback: download full tensor to CpuStorage, mutate there,
        // re-upload. CpuStorage.const_set is defined on the CPU backend enum
        // (not RocmStorage), so there is no recursion risk here.
        // DeviceBuffer has Drop — assignment self.buf = new_buf frees the
        // old GPU allocation via hipFree automatically.
        let mut cpu_self = self.to_cpu()?;
        cpu_self.const_set(v, layout)?;
        let (bytes, _dtype) = super::cpu_storage_to_bytes(cpu_self);
        let new_buf = DeviceBuffer::from_slice(&bytes).map_err(|e| err!("upload failed: {e}"))?;
        self.buf = new_buf;
        Ok(())
    }
}

/// Extension methods for RocmStorage (not part of BackendStorage trait).
impl RocmStorage {
    /// Cast BF16 buffer to F16 on GPU using cast kernel.
    pub(crate) fn cast_bf16_to_f16_on_gpu(
        &self,
        src_buf: &DeviceBuffer<u8>,
        dst_buf: &DeviceBuffer<u8>,
        numel: usize,
        start_offset: usize,
    ) -> Result<()> {
        let inp_ptr = unsafe {
            (src_buf.as_ptr() as *const u16).add(start_offset) as *const std::ffi::c_void
        };
        let out_ptr = dst_buf.as_mut_ptr() as *mut std::ffi::c_void;
        self.device.with_module("cast", |module, _| {
            let func = module
                .get_function("cast_bf16_f16")
                .map_err(|e| err!("cast_bf16_f16 kernel: {e}"))?;
            let (grid, block) = launch_cfg(numel);
            let num_dims: usize = 0;
            let info_ptr: *const usize = std::ptr::null();
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &inp_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("cast_bf16_f16 launch: {e}"))
            }
        })
    }

    /// Cast F16 buffer to BF16 on GPU using cast kernel.
    pub(crate) fn cast_f16_to_bf16_on_gpu(
        &self,
        src_buf: &DeviceBuffer<u8>,
        dst_buf: &DeviceBuffer<u8>,
        numel: usize,
    ) -> Result<()> {
        let inp_ptr = src_buf.as_ptr() as *const std::ffi::c_void;
        let out_ptr = dst_buf.as_mut_ptr() as *mut std::ffi::c_void;
        self.device.with_module("cast", |module, _| {
            let func = module
                .get_function("cast_f16_bf16")
                .map_err(|e| err!("cast_f16_bf16 kernel: {e}"))?;
            let (grid, block) = launch_cfg(numel);
            let num_dims: usize = 0;
            let info_ptr: *const usize = std::ptr::null();
            unsafe {
                let mut params: Vec<*mut std::ffi::c_void> = vec![
                    &numel as *const _ as *mut _,
                    &num_dims as *const _ as *mut _,
                    &info_ptr as *const _ as *mut _,
                    &inp_ptr as *const _ as *mut _,
                    &out_ptr as *const _ as *mut _,
                ];
                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut params)
                    .map_err(|e| err!("cast_f16_bf16 launch: {e}"))
            }
        })
    }

    /// Handle BF16 matmul with non-contiguous layouts by copying to contiguous GPU buffers.
    pub(crate) fn matmul_non_contiguous_bf16(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
        b: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        // Copy both operands to contiguous BF16 on GPU
        let lhs_cont = self.try_clone(lhs_l)?;
        let rhs_cont = rhs.try_clone(rhs_l)?;

        // The materialized copies hold the view data at offset 0, so the
        // contiguous layouts must claim offset 0, and the matmul must run on
        // `lhs_cont` — NOT on `self`. `self`'s buffer still holds the original
        // (non-contiguous) view; reading it with a contiguous layout
        // reinterprets the memory with the wrong shape, which silently
        // corrupts weight gradients during training.
        let lhs_l_cont = Layout::contiguous_with_offset(lhs_l.shape().clone(), 0);
        let rhs_l_cont = Layout::contiguous_with_offset(rhs_l.shape().clone(), 0);

        lhs_cont.matmul(&rhs_cont, (b, m, n, k), &lhs_l_cont, &rhs_l_cont)
    }

    /// Handle F16 matmul with non-contiguous layouts by copying to contiguous GPU buffers.
    /// This avoids the CPU fallback path which is extremely slow.
    /// The GPU copy (via try_clone's copy_strided kernel) is microseconds;
    /// the subsequent contiguous matmul uses fast rocBLAS hgemm (~900µs).
    pub(crate) fn matmul_non_contiguous_f16(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
        b: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        // Copy both operands to contiguous F16 on GPU
        let lhs_cont = self.try_clone(lhs_l)?;
        let rhs_cont = rhs.try_clone(rhs_l)?;

        // The materialized copies hold the view data at offset 0, so the
        // contiguous layouts must claim offset 0, and the matmul must run on
        // `lhs_cont` — NOT on `self`. `self`'s buffer still holds the original
        // (non-contiguous) view; reading it with a contiguous layout
        // reinterprets the memory with the wrong shape, which silently
        // corrupts weight gradients during training.
        let lhs_l_cont = Layout::contiguous_with_offset(lhs_l.shape().clone(), 0);
        let rhs_l_cont = Layout::contiguous_with_offset(rhs_l.shape().clone(), 0);

        lhs_cont.matmul(&rhs_cont, (b, m, n, k), &lhs_l_cont, &rhs_l_cont)
    }

    /// Handle F32 matmul with non-contiguous layouts by copying to contiguous
    /// GPU buffers — the F16 path above, for the F32 weights most engines
    /// (Dia 1.6B) run in. Staying on the GPU avoids the per-layer PCIe
    /// round-trip of `cpu_fallback_binary`.
    pub(crate) fn matmul_non_contiguous_f32(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
        b: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        // `Linear::forward` is `xs.matmul(weight.t())`, so the right operand
        // seen here is almost always a pure transpose of a contiguous
        // `[n, k]` weight. Read column-major, that buffer already *is* the
        // `[k, n]` GEMM operand: rocBLAS takes it with `transa = true` and no
        // copy. Materialising the transpose instead — what the path below
        // does — re-copies every weight of the model on every call, and for a
        // one-frame-at-a-time decoder (Dia) that copy dwarfed the arithmetic.
        //
        // Attention hits the same shape with a batch: `q.matmul(&k.transpose(2, 3))`
        // is a strided-batched GEMM whose right operand is a transposed view,
        // and copying it costs the cached key/value stream every step.
        if lhs_l.is_contiguous() {
            if let Some(lda) = transposed_rhs_ld(rhs_l, k, n) {
                let out_buf = self.device.alloc_buf(b * m * n * 4)?;
                let lhs_ptr = unsafe {
                    (self.buf.as_ptr() as *const u8).add(lhs_l.start_offset() * 4)
                        as *const std::ffi::c_void
                };
                let rhs_ptr = unsafe {
                    (rhs.buf.as_ptr() as *const u8).add(rhs_l.start_offset() * 4)
                        as *const std::ffi::c_void
                };
                let out_ptr = out_buf.as_void_ptr();
                self.device.with_blas(|blas| unsafe {
                    if b == 1 {
                        blas.sgemm_raw(
                            true, false, n, m, k, 1.0, rhs_ptr, lda, lhs_ptr, k, 0.0, out_ptr, n,
                        )
                        .map_err(|e| err!("sgemm (transposed rhs) failed: {e}"))
                    } else {
                        blas.sgemm_strided_batched_raw(
                            true,
                            false,
                            n,
                            m,
                            k,
                            1.0,
                            rhs_ptr,
                            lda,
                            (n * k) as i64,
                            lhs_ptr,
                            k,
                            (m * k) as i64,
                            0.0,
                            out_ptr,
                            n,
                            (m * n) as i64,
                            b,
                        )
                        .map_err(|e| err!("sgemm_strided_batched (transposed rhs) failed: {e}"))
                    }
                })?;
                return Ok(RocmStorage {
                    buf: out_buf,
                    dtype: DType::F32,
                    device: self.device.clone(),
                });
            }
        }

        // Weight-gradient fast path (matmul backward): lhs is `x.t()` of a
        // contiguous `[k, m]` buffer, rhs is the contiguous output grad. In
        // col-major, C'[n, m] = rhs_cm[n, k] × lhs_cm[m, k]^T, so rocBLAS reads
        // both operands in place with zero copies instead of materialising an
        // `m * k` temporary on every training step.
        if rhs_l.is_contiguous() {
            if let Some(ldb) = transposed_lhs_ld(lhs_l, m, k) {
                let out_buf = self.device.alloc_buf(b * m * n * 4)?;
                let lhs_ptr = unsafe {
                    (self.buf.as_ptr() as *const u8).add(lhs_l.start_offset() * 4)
                        as *const std::ffi::c_void
                };
                let rhs_ptr = unsafe {
                    (rhs.buf.as_ptr() as *const u8).add(rhs_l.start_offset() * 4)
                        as *const std::ffi::c_void
                };
                let out_ptr = out_buf.as_void_ptr();
                // Split-K when the reduction dim dwarfs the output: the
                // MNIST weight-gradient shape is M=n=10, N=m=784, K=60000,
                // which rocBLAS runs at ~5 GB/s (4.7ms) because only n*m =
                // 7840 threads are active. Splitting K into independent
                // strided-batched GEMMs and summing the partials keeps the
                // same math but uses ~splits* more CUs.
                let mn = m * n;
                let splits = if k >= 4096 && mn <= 65536 {
                    let want = (1048576 / mn).max(2).min(512);
                    (2..=want)
                        .rev()
                        .find(|&d| k % d == 0 && k / d >= 64)
                        .unwrap_or(1)
                } else {
                    1
                };
                if splits > 1 {
                    let k_chunk = k / splits;
                    let scratch_buf = self.device.alloc_buf(splits * mn * 4)?;
                    let scratch_ptr = scratch_buf.as_void_ptr();
                    self.device.with_module("conv2d", |module, blas| {
                        let func = module
                            .get_function("reduce_splitk_f32")
                            .map_err(|e| err!("{e}"))?;
                        let (grid, block) = launch_cfg(mn);
                        let splits_i = splits as i32;
                        let mn_i = mn as i32;
                        for b_i in 0..b {
                            let a_ptr = unsafe {
                                (rhs_ptr as *mut u8).add(b_i * k * n * 4) as *mut std::ffi::c_void
                            };
                            let b_ptr = unsafe {
                                (lhs_ptr as *mut u8).add(b_i * m * k * 4) as *mut std::ffi::c_void
                            };
                            let c_ptr = unsafe {
                                (out_ptr as *mut u8).add(b_i * mn * 4) as *mut std::ffi::c_void
                            };
                            unsafe {
                                blas.sgemm_strided_batched_raw(
                                    false,
                                    true,
                                    n,
                                    m,
                                    k_chunk,
                                    1.0,
                                    a_ptr,
                                    n,
                                    (k_chunk * n) as i64,
                                    b_ptr,
                                    ldb,
                                    (k_chunk * ldb) as i64,
                                    0.0,
                                    scratch_ptr,
                                    n,
                                    mn as i64,
                                    splits,
                                )
                                .map_err(|e| err!("sgemm split-k (transposed lhs) failed: {e}"))?;
                                let mut p: Vec<*mut std::ffi::c_void> = vec![
                                    &scratch_ptr as *const _ as *mut _,
                                    &c_ptr as *const _ as *mut _,
                                    &splits_i as *const _ as *mut _,
                                    &mn_i as *const _ as *mut _,
                                ];
                                HipModule::launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut p)
                                    .map_err(|e| err!("reduce_splitk failed: {e}"))?;
                            }
                        }
                        Ok(())
                    })?;
                } else {
                    self.device.with_blas(|blas| unsafe {
                        if b == 1 {
                            blas.sgemm_raw(
                                false, true, n, m, k, 1.0, rhs_ptr, n, lhs_ptr, ldb, 0.0, out_ptr,
                                n,
                            )
                            .map_err(|e| err!("sgemm (transposed lhs) failed: {e}"))
                        } else {
                            blas.sgemm_strided_batched_raw(
                                false,
                                true,
                                n,
                                m,
                                k,
                                1.0,
                                rhs_ptr,
                                n,
                                (k * n) as i64,
                                lhs_ptr,
                                ldb,
                                (m * k) as i64,
                                0.0,
                                out_ptr,
                                n,
                                (m * n) as i64,
                                b,
                            )
                            .map_err(|e| err!("sgemm_strided_batched (transposed lhs) failed: {e}"))
                        }
                    })?;
                }
                return Ok(RocmStorage {
                    buf: out_buf,
                    dtype: DType::F32,
                    device: self.device.clone(),
                });
            }
        }

        // Copy both operands to contiguous F32 on GPU
        let lhs_cont = self.try_clone(lhs_l)?;
        let rhs_cont = rhs.try_clone(rhs_l)?;

        // The materialized copies hold the view data at offset 0, so the
        // contiguous layouts must claim offset 0, and the matmul must run on
        // `lhs_cont` — NOT on `self`. `self`'s buffer still holds the original
        // (non-contiguous) view; reading it with a contiguous layout
        // reinterprets the memory with the wrong shape, which silently
        // corrupts weight gradients during training. (Root cause of the
        // wrong-axis weight grads found by the CPU-vs-ROCm gradcmp test.)
        let lhs_l_cont = Layout::contiguous_with_offset(lhs_l.shape().clone(), 0);
        let rhs_l_cont = Layout::contiguous_with_offset(rhs_l.shape().clone(), 0);

        lhs_cont.matmul(&rhs_cont, (b, m, n, k), &lhs_l_cont, &rhs_l_cont)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendDevice;

    /// Regression test for the BF16 embedding-lookup special case in `matmul`
    /// (review bug #5): a BF16 `[vocab, hidden]` table matmul'd against
    /// integer token ids must gather rows on the GPU via the
    /// `index_select_bf16` / `index_select_i64_bf16` kernels. The previous
    /// implementation looked up kernels that don't exist
    /// (`index_select_bf16_bf16` / `index_select_bf16_f32`) and passed the
    /// wrong number of parameters, so this path always errored.
    ///
    /// Skips (without failing) when no ROCm device is present.
    #[test]
    fn rocm_bf16_embedding_gather() {
        let device = match crate::RocmDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipping rocm_bf16_embedding_gather: {e}");
                return;
            }
        };

        // Table [3, 2] BF16 with rows [1, 2], [3, 4], [5, 6].
        let table_vals: Vec<f32> = vec![1., 2., 3., 4., 5., 6.];
        let table_f32 = device.storage_from_slice(&table_vals).unwrap();
        let table_l = Layout::contiguous((3, 2));
        let table = table_f32.to_dtype(&table_l, DType::BF16).unwrap();

        // Rows [1, 2], [3, 4], [5, 6]; gather ids 2, 0, 1.
        let expected: Vec<half::bf16> = [2u32, 0, 1]
            .iter()
            .flat_map(|&id| {
                [
                    half::bf16::from_f32(table_vals[id as usize * 2]),
                    half::bf16::from_f32(table_vals[id as usize * 2 + 1]),
                ]
            })
            .collect();

        check_embedding_case(
            &device,
            &table,
            &table_l,
            &vec![2u32, 0, 1],
            &expected,
            "u32",
        );
        check_embedding_case(
            &device,
            &table,
            &table_l,
            &vec![2i64, 0, 1],
            &expected,
            "i64",
        );
    }

    fn check_embedding_case<T>(
        device: &crate::RocmDevice,
        table: &RocmStorage,
        table_l: &Layout,
        ids: &Vec<T>,
        expected: &[half::bf16],
        tag: &str,
    ) where
        T: crate::WithDType + Copy,
    {
        let _ = device;
        let ids_storage = table.device.storage_from_slice(ids).unwrap();
        let ids_l = Layout::contiguous((ids.len(),));
        // (b, m, n, k) is unused by the embedding special case; the path
        // derives everything from the layouts.
        let out = table
            .matmul(&ids_storage, (1, 3, 2, 3), table_l, &ids_l)
            .unwrap_or_else(|e| panic!("matmul embedding ({tag}) failed: {e}"));
        match out.to_cpu_storage().unwrap() {
            CpuStorage::BF16(got) => {
                assert_eq!(got, expected, "wrong gathered rows ({tag})");
            }
            other => panic!("expected BF16 output, got {other:?} ({tag})"),
        }
    }
}
