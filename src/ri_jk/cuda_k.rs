//! Experimental single-device FP64 packed RI-K primitive.
//!
//! `rimatr` is column-major `[n_pair, n_aux]`, with upper-triangle AO pairs
//! in the order `(00, 01, 11, 02, ...)`. The packed input remains resident.
//! The bounded device scratch expands at most `batch` columns at a time.
//! This module is not yet connected to SCF dispatch.

use anyhow::{bail, ensure, Context, Result};
use cudarc::cublas::{sys, CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg,
};
use cudarc::nvrtc::{result as nvrtc_result, sys as nvrtc_sys, Ptx};
use std::ffi::{CStr, CString};
use std::sync::Arc;

const UNPACK: &str = r#"
extern "C" __global__ void unpack_ri(const double *packed, double *full,
    unsigned long long n, unsigned long long npair,
    unsigned long long start, unsigned long long count) {
    unsigned long long x = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long size = n * n * count;
    if (x >= size) return;
    unsigned long long row = x % n;
    unsigned long long col = (x / n) % n;
    unsigned long long p = x / (n * n);
    unsigned long long hi = row > col ? row : col;
    unsigned long long lo = row > col ? col : row;
    full[x] = packed[(start + p) * npair + hi * (hi + 1) / 2 + lo];
}
extern "C" __global__ void tile_coeff(const double *coeff, double *batch,
    unsigned long long coeff_size, unsigned long long count) {
    unsigned long long x = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (x < coeff_size * count) batch[x] = coeff[x % coeff_size];
}
"#;

// NVRTC's safe wrapper returns PTX, whose version may exceed an older driver's
// supported PTX ISA. Compile native SASS for this device instead.
fn native_cubin(major: i32, minor: i32) -> Result<Ptx> {
    struct Program {
        raw: nvrtc_sys::nvrtcProgram,
        _source: CString,
    }
    impl Drop for Program {
        fn drop(&mut self) {
            // The program and source live until this drop, including error exits.
            let _ = unsafe { nvrtc_result::destroy_program(self.raw) };
        }
    }

    let source = CString::new(UNPACK)?;
    let raw = nvrtc_result::create_program(&source, None)?;
    let prog = Program { raw, _source: source };
    let arch = format!("--gpu-architecture=sm_{}{}", major, minor);
    if let Err(error) = unsafe { nvrtc_result::compile_program(prog.raw, &[arch]) } {
        let log = unsafe { nvrtc_result::get_program_log(prog.raw) }
            .map(|v| unsafe { CStr::from_ptr(v.as_ptr()) }.to_string_lossy().into_owned())
            .unwrap_or_default();
        bail!("NVRTC compilation failed: {error}: {log}");
    }
    let mut size = 0usize;
    unsafe { nvrtc_sys::nvrtcGetCUBINSize(prog.raw, &mut size).result()? };
    ensure!(size > 0, "NVRTC returned an empty CUDA binary");
    let mut image = vec![0u8; size];
    unsafe { nvrtc_sys::nvrtcGetCUBIN(prog.raw, image.as_mut_ptr().cast()).result()? };
    Ok(Ptx::from_binary(image))
}

/// Fixed-shape RI-K instance. One instance owns one device and its RI data;
/// coefficients and occupations may be changed on each `evaluate`.
pub struct CudaRiK {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    unpack: CudaFunction,
    tile: CudaFunction,
    ri: CudaSlice<f64>,
    full_batch: CudaSlice<f64>,
    weighted_c: CudaSlice<f64>,
    weighted_batch: CudaSlice<f64>,
    products: CudaSlice<f64>,
    k: CudaSlice<f64>,
    nao: usize,
    naux: usize,
    nocc: usize,
    batch: usize,
}

impl CudaRiK {
    pub fn new(device: usize, nao: usize, naux: usize, nocc: usize, batch: usize, packed: &[f64]) -> Result<Self> {
        // cudarc's dynamic loader can panic when a CUDA library is absent.
        // Translate that specific loading path into a regular device error.
        std::panic::catch_unwind(|| Self::try_new(device, nao, naux, nocc, batch, packed))
            .unwrap_or_else(|_| Err(anyhow::anyhow!("CUDA library loading or device initialization failed")))
    }

    fn try_new(device: usize, nao: usize, naux: usize, nocc: usize, batch: usize, packed: &[f64]) -> Result<Self> {
        ensure!(nao > 0 && naux > 0 && nocc > 0 && batch > 0, "RI-K dimensions and batch must be positive");
        let _ = i32::try_from(device).context("CUDA device ordinal exceeds driver limit")?;
        let pair = nao.checked_add(1).and_then(|x| nao.checked_mul(x)).map(|x| x / 2)
            .context("AO pair count overflow")?;
        let ri_size = pair.checked_mul(naux).context("RI size overflow")?;
        ensure!(packed.len() == ri_size, "packed RI size mismatch: expected {ri_size}, got {}", packed.len());
        ensure!(packed.iter().all(|v| v.is_finite()), "packed RI must be finite");
        let batch = batch.min(naux);
        let full = nao.checked_mul(nao).context("AO matrix size overflow")?;
        let expanded = full.checked_mul(batch).context("RI batch size overflow")?;
        let coeff = nao.checked_mul(nocc).context("coefficient size overflow")?;
        let products = coeff.checked_mul(batch).context("product size overflow")?;
        for size in [ri_size, full, expanded, coeff, products] {
            ensure!(size.checked_mul(std::mem::size_of::<f64>()).and_then(|bytes| isize::try_from(bytes).ok()).is_some(),
                "RI-K allocation size overflow");
        }
        ensure!(u32::try_from(expanded).is_ok(), "RI batch exceeds CUDA launch limit");
        ensure!(u32::try_from(products).is_ok(), "coefficient batch exceeds CUDA launch limit");
        let _ = i32::try_from(nao).context("AO count exceeds cuBLAS limit")?;
        let _ = i32::try_from(nocc.checked_mul(batch).context("occupied batch overflow")?)
            .context("occupied batch exceeds cuBLAS limit")?;
        let _ = i32::try_from(batch).context("batch exceeds cuBLAS limit")?;
        let _ = i64::try_from(full).context("RI stride exceeds cuBLAS limit")?;
        let _ = i64::try_from(coeff).context("product stride exceeds cuBLAS limit")?;

        let context = CudaContext::new(device).with_context(|| format!("CUDA device {device}"))?;
        let stream = context.default_stream();
        let blas = CudaBlas::new(stream.clone())?;
        let (major, minor) = context.compute_capability()?;
        let module = context.load_module(native_cubin(major, minor)?)?;
        let unpack = module.load_function("unpack_ri")?;
        let tile = module.load_function("tile_coeff")?;
        let ri = stream.clone_htod(packed)?;
        // A caller-owned host slice may be pinned; do not return its borrow
        // until the asynchronous upload has completed.
        stream.synchronize()?;
        Ok(Self {
            ri,
            full_batch: stream.alloc_zeros(expanded)?,
            weighted_c: stream.alloc_zeros(coeff)?,
            weighted_batch: stream.alloc_zeros(products)?,
            products: stream.alloc_zeros(products)?,
            k: stream.alloc_zeros(full)?,
            stream, blas, unpack, tile, nao, naux, nocc, batch,
        })
    }

    /// `coeff` is column-major `[nao,nocc]`. `occ` is nonnegative; weighting
    /// by its square root occurs once per evaluation before the device upload.
    /// Returns `scaling * K` in packed upper-triangle order.
    pub fn evaluate(&mut self, coeff: &[f64], occ: &[f64], scaling: f64) -> Result<Vec<f64>> {
        ensure!(coeff.len() == self.nao * self.nocc, "coefficient size mismatch");
        ensure!(occ.len() == self.nocc, "occupation size mismatch");
        ensure!(scaling.is_finite(), "RI-K scaling must be finite");
        ensure!(coeff.iter().all(|v| v.is_finite()), "coefficients must be finite");
        ensure!(occ.iter().all(|v| v.is_finite() && *v >= 0.0), "occupations must be finite and nonnegative");
        let weighted: Vec<f64> = coeff.chunks_exact(self.nao).zip(occ)
            .flat_map(|(col, occupation)| col.iter().map(move |x| x * occupation.sqrt()))
            .collect();
        ensure!(weighted.iter().all(|v| v.is_finite()), "weighted coefficients overflowed");
        self.stream.memcpy_htod(&weighted, &mut self.weighted_c)?;
        // Keep this pageable host allocation alive until HtoD completion,
        // including all later CUDA-error exits.
        self.stream.synchronize()?;
        let coeff_size = (self.nao * self.nocc) as u64;
        let batch_arg = self.batch as u64;
        let mut tile = self.stream.launch_builder(&self.tile);
        tile.arg(&self.weighted_c).arg(&mut self.weighted_batch)
            .arg(&coeff_size).arg(&batch_arg);
        // Allocation is exactly coeff_size*batch; all threads bounds-check.
        unsafe { tile.launch(LaunchConfig::for_num_elems((coeff_size * batch_arg) as u32))? };
        let n = self.nao as i32;
        let nocc = self.nocc as i32;
        let npair = self.nao * (self.nao + 1) / 2;
        let op_n = sys::cublasOperation_t::CUBLAS_OP_N;
        for start in (0..self.naux).step_by(self.batch) {
            let count = self.batch.min(self.naux - start);
            let elements = self.nao * self.nao * count;
            let (n_arg, pair_arg, start_arg, count_arg) =
                (self.nao as u64, npair as u64, start as u64, count as u64);
            let mut launch = self.stream.launch_builder(&self.unpack);
            launch.arg(&self.ri).arg(&mut self.full_batch)
                .arg(&n_arg).arg(&pair_arg).arg(&start_arg).arg(&count_arg);
            // `elements` and each allocation were checked at construction;
            // the kernel only addresses this batch and the resident RI.
            unsafe { launch.launch(LaunchConfig::for_num_elems(elements as u32))? };
            let config = StridedBatchedConfig {
                gemm: GemmConfig { transa: op_n, transb: op_n, m: n, n: nocc, k: n,
                    alpha: 1.0, lda: n, ldb: n, beta: 0.0, ldc: n },
                batch_size: count as i32,
                stride_a: (self.nao * self.nao) as i64,
                stride_b: (self.nao * self.nocc) as i64,
                stride_c: (self.nao * self.nocc) as i64,
            };
            // Every batch reads a disjoint expanded matrix and writes a
            // disjoint product; the tiled coefficients have nonzero stride.
            unsafe { self.blas.gemm_strided_batched(config, &self.full_batch, &self.weighted_batch, &mut self.products)? };
            let (a, _a_use) = self.products.device_ptr(&self.stream);
            let (k, _k_use) = self.k.device_ptr_mut(&self.stream);
            let beta = if start == 0 { 0.0 } else { 1.0 };
            // Products of each auxiliary column are contiguous, so one SYRK
            // over nocc*count columns accumulates this entire batch.
            unsafe {
                sys::cublasDsyrk_v2(*self.blas.handle(), sys::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
                    op_n, n, nocc * count as i32, &scaling, a as *const f64, n,
                    &beta, k as *mut f64, n).result()?
            };
        }
        let full = self.stream.clone_dtoh(&self.k)?;
        // Do not read (or release) the host result while its copy is pending.
        self.stream.synchronize()?;
        Ok((0..self.nao).flat_map(|j| full[j * self.nao..j * self.nao + j + 1].iter().copied()).collect())
    }
}
