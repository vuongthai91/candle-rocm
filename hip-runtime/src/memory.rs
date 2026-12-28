//! Typed GPU memory buffers with RAII.

use crate::error::{check_hip, Result};
use crate::stream::HipStream;
use hip_sys::hip_runtime::{self, hipMemcpyKind};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::sync::Mutex;

/// Reuse pool for device buffers, keyed by exact byte size.
///
/// `hipMalloc` and `hipFree` both device-synchronize, and the backend
/// allocates a fresh buffer for nearly every op result — hundreds per
/// transformer step — so raw allocator calls serialize the whole pipeline.
/// Recycling freed same-size pointers keeps allocation off the critical path.
///
/// Race safety: every launch and copy in this runtime runs on the in-order
/// default stream or blocks until complete, so reusing a freed pointer for
/// the next op of the same size is stream-ordered — the same single-stream
/// assumption a caching allocator on one stream makes.
struct BufferPool {
    free: HashMap<usize, Vec<usize>>,
    pooled_bytes: usize,
}

/// Ceiling on memory held by the pool. Pooled memory stays `hipMalloc`ed, so
/// this must stay well below the 16 GiB of an RX 6900 XT beside the resident
/// weights and activations.
const POOL_MAX_BYTES: usize = 2 << 30;
const POOL_MAX_PER_BUCKET: usize = 64;

static POOL: Mutex<Option<BufferPool>> = Mutex::new(None);

fn pool_take(bytes: usize) -> Option<usize> {
    let mut guard = POOL.lock().unwrap();
    let pool = guard.get_or_insert_with(|| BufferPool {
        free: HashMap::new(),
        pooled_bytes: 0,
    });
    let ptr = pool.free.get_mut(&bytes)?.pop()?;
    pool.pooled_bytes -= bytes;
    Some(ptr)
}

fn pool_give(bytes: usize, ptr: usize) {
    let mut guard = POOL.lock().unwrap();
    let pool = guard.get_or_insert_with(|| BufferPool {
        free: HashMap::new(),
        pooled_bytes: 0,
    });
    let bucket_full = pool.free.get(&bytes).is_some_and(|v| v.len() >= POOL_MAX_PER_BUCKET);
    if pool.pooled_bytes + bytes > POOL_MAX_BYTES || bucket_full {
        unsafe { hip_runtime::hipFree(ptr as *mut std::ffi::c_void) };
        return;
    }
    pool.free.entry(bytes).or_default().push(ptr);
    pool.pooled_bytes += bytes;
}

/// Typed GPU memory buffer with RAII.
pub struct DeviceBuffer<T> {
    ptr: *mut std::ffi::c_void,
    len: usize,
    _phantom: PhantomData<T>,
}

impl<T: Copy> DeviceBuffer<T> {
    /// Allocate uninitialized GPU memory for `len` elements.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len * std::mem::size_of::<T>();
        let ptr = match pool_take(bytes) {
            Some(ptr) => ptr as *mut std::ffi::c_void,
            None => {
                let mut ptr = std::ptr::null_mut();
                check_hip(unsafe { hip_runtime::hipMalloc(&mut ptr, bytes) })?;
                ptr
            }
        };
        Ok(Self {
            ptr,
            len,
            _phantom: PhantomData,
        })
    }

    /// Allocate zero-initialized GPU memory.
    pub fn alloc_zeros(len: usize) -> Result<Self> {
        let buf = Self::alloc(len)?;
        let bytes = len * std::mem::size_of::<T>();
        check_hip(unsafe { hip_runtime::hipMemset(buf.ptr, 0, bytes) })?;
        Ok(buf)
    }

    /// Copy from host slice to device.
    pub fn from_slice(data: &[T]) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        let bytes = data.len() * std::mem::size_of::<T>();
        check_hip(unsafe {
            hip_runtime::hipMemcpy(
                buf.ptr,
                data.as_ptr() as *const _,
                bytes,
                hipMemcpyKind::hipMemcpyHostToDevice,
            )
        })?;
        Ok(buf)
    }

    /// Copy device buffer back to host.
    pub fn to_vec(&self) -> Result<Vec<T>> {
        let mut result: Vec<MaybeUninit<T>> = Vec::with_capacity(self.len);
        // Allocate uninitialized backing store
        let ptr = result.as_mut_ptr();
        std::mem::forget(result);

        let bytes = self.len * std::mem::size_of::<T>();
        check_hip(unsafe {
            hip_runtime::hipMemcpy(
                ptr as *mut _,
                self.ptr,
                bytes,
                hipMemcpyKind::hipMemcpyDeviceToHost,
            )
        })?;

        // SAFETY: hipMemcpy fully overwrote every element. Re-interpret from
        // MaybeUninit to initialized T. This matches the std library pattern
        // for reading from potentially-uninitialized memory that was actually
        // fully initialized by the copy.
        let result = unsafe { Vec::from_raw_parts(ptr as *mut T, self.len, self.len) };
        Ok(result)
    }

    /// Asynchronously copy from host slice to device.
    /// The copy is enqueued on the given stream and may not be complete
    /// when this function returns. Use `stream.synchronize()` to wait.
    pub fn from_slice_async(data: &[T], stream: &HipStream) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        let bytes = data.len() * std::mem::size_of::<T>();
        check_hip(unsafe {
            hip_runtime::hipMemcpyAsync(
                buf.ptr,
                data.as_ptr() as *const _,
                bytes,
                hipMemcpyKind::hipMemcpyHostToDevice,
                stream.as_raw(),
            )
        })?;
        Ok(buf)
    }

    /// Asynchronously copy device buffer back to host.
    /// The copy is enqueued on the given stream and may not be complete
    /// when this function returns. Use `stream.synchronize()` to wait.
    pub fn to_vec_async(&self, stream: &HipStream) -> Result<Vec<T>> {
        let mut result: Vec<MaybeUninit<T>> = Vec::with_capacity(self.len);
        let ptr = result.as_mut_ptr();
        std::mem::forget(result);

        let bytes = self.len * std::mem::size_of::<T>();
        check_hip(unsafe {
            hip_runtime::hipMemcpyAsync(
                ptr as *mut _,
                self.ptr,
                bytes,
                hipMemcpyKind::hipMemcpyDeviceToHost,
                stream.as_raw(),
            )
        })?;

        let result = unsafe { Vec::from_raw_parts(ptr as *mut T, self.len, self.len) };
        Ok(result)
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr as *mut T
    }

    /// Raw void pointer for kernel params and rocBLAS.
    /// When the buffer is used as input to rocBLAS (which takes *const),
    /// cast via `as_void_ptr() as *const c_void`.
    pub fn as_void_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn byte_size(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    /// Reinterpret this buffer as `DeviceBuffer<U>` without copying.
    ///
    /// The underlying allocation is *moved* into the new buffer — `self` is
    /// consumed and its `Drop` is suppressed, so the allocation is not freed
    /// twice. Use this to retag an allocation with a different element type
    /// (e.g. view an `f32` random-number buffer as raw `u8` bytes for
    /// `RocmStorage`, which is typed `DeviceBuffer<u8>`).
    ///
    /// `new_len` must satisfy `new_len * size_of::<U>() <= len * size_of::<T>()`;
    /// the caller is responsible for the byte-size accounting.
    pub fn reinterpret<U: Copy>(self, new_len: usize) -> DeviceBuffer<U> {
        // ManuallyDrop suppresses DeviceBuffer's Drop impl (which would return
        // the pointer to the pool), transferring ownership of the allocation
        // to the returned buffer.
        let this = std::mem::ManuallyDrop::new(self);
        DeviceBuffer {
            ptr: this.ptr,
            len: new_len,
            _phantom: PhantomData,
        }
    }
}

/// Specialised methods for byte buffers (`DeviceBuffer<u8>`).
impl DeviceBuffer<u8> {
    /// Allocate `bytes.len()` bytes of GPU memory and copy the host
    /// data directly — no intermediate `Vec` or type cast.
    ///
    /// This is the fast path for uploading mmap'd safetensors weight
    /// slices to the GPU: the `&[u8]` comes straight from the mmap
    /// region and lands in VRAM in a single `hipMemcpy`.
    pub fn from_host_bytes(bytes: &[u8]) -> Result<Self> {
        let buf = Self::alloc(bytes.len())?;
        if !bytes.is_empty() {
            check_hip(unsafe {
                hip_runtime::hipMemcpy(
                    buf.ptr,
                    bytes.as_ptr() as *const _,
                    bytes.len(),
                    hipMemcpyKind::hipMemcpyHostToDevice,
                )
            })?;
        }
        Ok(buf)
    }

    /// Async version of `from_host_bytes`. Enqueues the copy on a stream.
    pub fn from_host_bytes_async(bytes: &[u8], stream: &HipStream) -> Result<Self> {
        let buf = Self::alloc(bytes.len())?;
        if !bytes.is_empty() {
            check_hip(unsafe {
                hip_runtime::hipMemcpyAsync(
                    buf.ptr,
                    bytes.as_ptr() as *const _,
                    bytes.len(),
                    hipMemcpyKind::hipMemcpyHostToDevice,
                    stream.as_raw(),
                )
            })?;
        }
        Ok(buf)
    }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let bytes = self.len * std::mem::size_of::<T>();
            if bytes == 0 {
                unsafe { hip_runtime::hipFree(self.ptr) };
            } else {
                pool_give(bytes, self.ptr as usize);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

unsafe impl<T: Send> Send for DeviceBuffer<T> {}
unsafe impl<T: Send + Sync> Sync for DeviceBuffer<T> {}
