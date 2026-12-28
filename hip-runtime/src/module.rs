//! HIP module and kernel loading.

use crate::error::{check_hip, HipError, Result};
use crate::stream::HipStream;
use hip_sys::hip_runtime;
use std::collections::HashMap;
use std::ffi::CString;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// State shared by every clone of a [`HipModule`].
///
/// `HipModule` handles are cheaply cloneable (e.g. `HipRng` clones itself on
/// every RNG call) and all clones refer to the *same* runtime module. The
/// module is therefore only unloaded when the last clone is dropped.
///
/// Unloading on every drop (the previous behaviour) tore the module out from
/// under the remaining clones: dropping one `HipRng` clone called
/// `hipModuleUnload` on the shared handle, leaving the original with a
/// dangling module and the next `hipModuleGetFunction` failing with
/// `hipErrorNotFound` (500) — a use-after-free on the HIP module object.
struct HipModuleShared {
    module: hip_runtime::hipModule_t,
    functions: Mutex<HashMap<String, hip_runtime::hipFunction_t>>,
}

// Safety: the module/function handles are opaque runtime objects; the HIP
// API is thread-safe and all cache mutations go through the Mutex. This
// matches the previous `unsafe impl Send/Sync for HipModule`.
unsafe impl Send for HipModuleShared {}
unsafe impl Sync for HipModuleShared {}

impl Drop for HipModuleShared {
    fn drop(&mut self) {
        if !self.module.is_null() {
            // Ignore errors — the runtime may already be shutting down.
            let _ = unsafe { hip_runtime::hipModuleUnload(self.module) };
        }
    }
}

#[derive(Clone)]
pub struct HipModule {
    inner: Arc<HipModuleShared>,
}

impl HipModule {
    /// Load a compiled .hsaco GPU binary.
    pub fn load(path: &Path) -> Result<Self> {
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let mut module = std::ptr::null_mut();
        check_hip(unsafe { hip_runtime::hipModuleLoad(&mut module, c_path.as_ptr()) })?;
        Ok(Self {
            inner: Arc::new(HipModuleShared {
                module,
                functions: Mutex::new(HashMap::new()),
            }),
        })
    }

    /// Get a kernel function by name. Caches the lookup.
    ///
    /// The cache is shared by all clones of the module.
    pub fn get_function(&self, name: &str) -> Result<hip_runtime::hipFunction_t> {
        if let Some(&func) = self.inner.functions.lock().unwrap().get(name) {
            return Ok(func);
        }
        let c_name = CString::new(name).unwrap();
        let mut func = std::ptr::null_mut();
        check_hip(unsafe {
            hip_runtime::hipModuleGetFunction(&mut func, self.inner.module, c_name.as_ptr())
        })?;
        self.inner
            .functions
            .lock()
            .unwrap()
            .insert(name.to_string(), func);
        Ok(func)
    }

    /// Launch a kernel on the default (null) stream.
    pub unsafe fn launch(
        func: hip_runtime::hipFunction_t,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        params: &mut [*mut std::ffi::c_void],
    ) -> Result<()> {
        check_hip(hip_runtime::hipModuleLaunchKernel(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            shared_mem,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ))
    }

    /// Launch a kernel on a specific stream (async, pipelined).
    pub unsafe fn launch_on_stream(
        func: hip_runtime::hipFunction_t,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        params: &mut [*mut std::ffi::c_void],
        stream: &HipStream,
    ) -> Result<()> {
        check_hip(hip_runtime::hipModuleLaunchKernel(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            shared_mem,
            stream.as_raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ))
    }
}

unsafe impl Send for HipModule {}
unsafe impl Sync for HipModule {}

/// Compile a .hip source file to .hsaco using hipcc.
pub fn compile_kernel(src: &Path, out: &Path, arch: &str) -> Result<()> {
    // Discover hipcc in priority order:
    // 1. $ROCM_PATH/bin/hipcc  (respects ROCM_PATH env, used by upstream installs)
    // 2. /opt/rocm/bin/hipcc   (upstream AMD installer)
    // 3. /usr/bin/hipcc        (Ubuntu/Debian apt package)
    // 4. hipcc                 (PATH fallback for custom installations)
    let rocm_path = std::env::var("ROCM_PATH")
        .ok()
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| "/opt/rocm".to_string());
    let hipcc = [
        format!("{}/bin/hipcc", rocm_path),
        "/opt/rocm/bin/hipcc".to_string(),
        "/usr/bin/hipcc".to_string(),
        "hipcc".to_string(),
    ]
    .into_iter()
    .find(|p| std::path::Path::new(p).exists())
    .unwrap_or_else(|| "hipcc".to_string());
    // On Ubuntu-packaged ROCm, the system math.h declares host-only functions
    // that conflict with HIP device math intrinsics. Use --rocm-path and
    // include the HIP wrapper to get proper device-side declarations.
    let status = std::process::Command::new(hipcc)
        .args([
            "--genco",
            &format!("--offload-arch={arch}"),
            "-O3",
            "--cuda-device-only",
            "-include",
            "hip/hip_runtime.h",
            "-o",
            out.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .status()
        .map_err(|e| HipError::KernelCompileFailed { msg: e.to_string() })?;
    if !status.success() {
        return Err(HipError::KernelCompileFailed {
            msg: format!("hipcc exited with {status}"),
        });
    }
    Ok(())
}