//! Experimental single-device FP64 packed RI-J/K contraction.
//!
//! `rimatr` is column-major `[n_pair, n_aux]`, with upper-triangle AO pairs
//! in the order `(00, 01, 11, 02, ...)`. The packed input remains resident.
//! The bounded exchange scratch expands at most `batch` columns at a time.

use anyhow::{bail, ensure, Context, Result};
use cudarc::cublas::{sys, CudaBlas, Gemm, GemmConfig, Gemv, GemvConfig, StridedBatchedConfig};
use cudarc::driver::{
    result::event, sys::CUevent_flags::CU_EVENT_DEFAULT, CudaContext, CudaEvent, CudaFunction, CudaSlice,
    CudaStream, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg,
};
use cudarc::nvrtc::{result as nvrtc_result, sys as nvrtc_sys, Ptx};
use rest_tensors::MatrixFull;
use std::ffi::{CStr, CString};
use std::sync::Arc;
use std::time::Instant;

// The CUDA 12 cuBLAS default workspace recommendation for Volta and Turing.
const BLAS_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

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
    compile_native_cuda(UNPACK, major, minor)
}

pub(crate) fn compile_native_cuda(code: &str, major: i32, minor: i32) -> Result<Ptx> {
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

    let source = CString::new(code)?;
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
    j: Option<CudaRiJBuffers>,
    // The handle is destroyed before its workspace (fields drop in declaration order).
    _blas_workspace: CudaSlice<u8>,
    device_bytes: usize,
    ri_upload_wall_ms: f64,
    nao: usize,
    naux: usize,
    nocc: usize,
    batch: usize,
}

struct CudaRiJBuffers {
    ri_version: u64,
    // First holds weighted D, then holds J after RI^T D completes.
    pair: CudaSlice<f64>,
    auxiliary: CudaSlice<f64>,
}

/// Coulomb timings and transfer volume for one packed density and J matrix.
#[derive(Clone, Copy, Debug)]
pub struct CudaRiJTiming {
    pub h2d_ms: f32,
    pub compute_ms: f32,
    pub d2h_ms: f32,
    pub host_wall_ms: f64,
    pub h2d_bytes: usize,
    pub d2h_bytes: usize,
}

/// Per-call timings in milliseconds, measured after the one-time RI upload.
#[derive(Clone, Copy, Debug)]
pub struct CudaRiKTiming {
    /// Stream span for transfer of the weighted coefficients.
    pub h2d_ms: f32,
    /// Stream span enclosing tile, unpack, GEMM and SYRK.
    pub compute_ms: f32,
    /// Stream span for transfer of the full output matrix.
    pub d2h_ms: f32,
    /// Includes host weighting, kernel submission, synchronization and host packing.
    pub host_wall_ms: f64,
    /// Host elapsed time across weighted coefficient copy and stream completion.
    pub coeff_htod_wall_s: f64,
    /// Host elapsed time across output copy and stream completion, including any queued compute.
    pub k_dtoh_wall_s: f64,
    pub h2d_bytes: usize,
    pub d2h_bytes: usize,
}

fn device_bytes(sizes: impl IntoIterator<Item = usize>) -> Result<usize> {
    sizes.into_iter().try_fold(BLAS_WORKSPACE_BYTES, |total, elements| {
        let bytes = elements.checked_mul(std::mem::size_of::<f64>())
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .context("RI-K allocation size overflow")?;
        total.checked_add(bytes).context("RI-K total allocation size overflow")
    })
}

fn packed_pair_count(nao: usize) -> Result<usize> {
    nao.checked_add(1)
        .and_then(|next| nao.checked_mul(next))
        .map(|size| size / 2)
        .context("AO pair count overflow")
}

fn check_budget(device: usize, batch: usize, required: usize, configured: Option<usize>, free: Option<usize>) -> Result<()> {
    let available = configured.into_iter().chain(free).min();
    if let Some(available) = available {
        ensure!(required <= available,
            "CUDA RI-K memory budget exceeded on device {device} for effective batch {batch}: \
             required {required} bytes, available {available} bytes \
             (configured limit: {configured:?}, free device memory: {free:?})");
    }
    Ok(())
}

impl CudaRiK {
    pub fn new(device: usize, nao: usize, naux: usize, nocc: usize, batch: usize, packed: &[f64]) -> Result<Self> {
        Self::new_with_budget(device, nao, naux, nocc, batch, packed, None)
    }

    /// Cap RI-K's owned device buffers, including the explicit cuBLAS workspace.
    /// Driver and library context storage is reflected in the free-memory query.
    pub fn new_with_budget(
        device: usize, nao: usize, naux: usize, nocc: usize, batch: usize, packed: &[f64],
        budget_bytes: Option<usize>,
    ) -> Result<Self> {
        // cudarc's dynamic loader can panic when a CUDA library is absent.
        // Translate that specific loading path into a regular device error.
        std::panic::catch_unwind(|| Self::try_new(device, nao, naux, nocc, batch, packed, budget_bytes, None))
            .unwrap_or_else(|_| Err(anyhow::anyhow!("CUDA library loading or device initialization failed")))
    }

    /// Upload one version of an existing contiguous packed RI tensor for both J and K.
    /// The instance is tied to this version. The caller creates a new instance
    /// when the RI data change. Auxiliary columns may be rank-local.
    pub fn new_shared_with_budget(
        device: usize, nao: usize, nocc: usize, batch: usize, ri: &MatrixFull<f64>,
        ri_version: u64, budget_bytes: Option<usize>,
    ) -> Result<Self> {
        let npair = packed_pair_count(nao)?;
        ensure!(ri.size[0] == npair, "packed RI row count must be {npair}, got {}", ri.size[0]);
        ensure!(ri.indicing == [1, npair], "packed RI must be contiguous and column-major");
        std::panic::catch_unwind(|| {
            Self::try_new(device, nao, ri.size[1], nocc, batch, &ri.data, budget_bytes, Some(ri_version))
        })
        .unwrap_or_else(|_| Err(anyhow::anyhow!("CUDA library loading or device initialization failed")))
    }

    fn try_new(
        device: usize, nao: usize, naux: usize, nocc: usize, batch: usize, packed: &[f64],
        budget_bytes: Option<usize>, shared_ri_version: Option<u64>,
    ) -> Result<Self> {
        ensure!(nao > 0 && naux > 0 && nocc > 0 && batch > 0, "RI-K dimensions and batch must be positive");
        let _ = i32::try_from(device).context("CUDA device ordinal exceeds driver limit")?;
        let pair = packed_pair_count(nao)?;
        let ri_size = pair.checked_mul(naux).context("RI size overflow")?;
        ensure!(packed.len() == ri_size, "packed RI size mismatch: expected {ri_size}, got {}", packed.len());
        let batch = batch.min(naux);
        let full = nao.checked_mul(nao).context("AO matrix size overflow")?;
        let expanded = full.checked_mul(batch).context("RI batch size overflow")?;
        let coeff = nao.checked_mul(nocc).context("coefficient size overflow")?;
        let products = coeff.checked_mul(batch).context("product size overflow")?;
        let j_sizes = shared_ri_version.map(|_| [pair, naux]).into_iter().flatten();
        let device_bytes = device_bytes([ri_size, expanded, coeff, products, products, full]
            .into_iter().chain(j_sizes))?;
        check_budget(device, batch, device_bytes, budget_bytes, None)?;
        ensure!(u32::try_from(expanded).is_ok(), "RI batch exceeds CUDA launch limit");
        ensure!(u32::try_from(products).is_ok(), "coefficient batch exceeds CUDA launch limit");
        let _ = i32::try_from(nao).context("AO count exceeds cuBLAS limit")?;
        let _ = i32::try_from(nocc.checked_mul(batch).context("occupied batch overflow")?)
            .context("occupied batch exceeds cuBLAS limit")?;
        let _ = i32::try_from(batch).context("batch exceeds cuBLAS limit")?;
        let _ = i64::try_from(full).context("RI stride exceeds cuBLAS limit")?;
        let _ = i64::try_from(coeff).context("product stride exceeds cuBLAS limit")?;
        if shared_ri_version.is_some() {
            let _ = i32::try_from(pair).context("AO pair count exceeds cuBLAS GEMV limit")?;
            let _ = i32::try_from(naux).context("auxiliary count exceeds cuBLAS GEMV limit")?;
        }

        let context = CudaContext::new(device).with_context(|| format!("CUDA device {device}"))?;
        let stream = context.default_stream();
        let blas = CudaBlas::new(stream.clone()).context("CUDA RI-K cuBLAS initialization")?;
        let (major, minor) = context.compute_capability()?;
        let module = context.load_module(native_cubin(major, minor)?)?;
        let unpack = module.load_function("unpack_ri")?;
        let tile = module.load_function("tile_coeff")?;
        let (free, _) = context.mem_get_info().context("querying free memory for CUDA RI-K")?;
        check_budget(device, batch, device_bytes, budget_bytes, Some(free))?;
        ensure!(packed.iter().all(|v| v.is_finite()), "packed RI must be finite");
        let allocation_error = |name| format!(
            "CUDA RI-K allocation {name} failed on device {device} \
             (batch {batch}, {device_bytes} bytes planned, {free} bytes free at preflight)"
        );
        let mut blas_workspace = unsafe { stream.alloc::<u8>(BLAS_WORKSPACE_BYTES) }
            .with_context(|| allocation_error("cuBLAS workspace"))?;
        {
            let (ptr, _use_workspace) = blas_workspace.device_ptr_mut(&stream);
            // CUDA allocations have the alignment required by cuBLAS. The work
            // area has this handle's lifetime and evaluate uses &mut self.
            unsafe { sys::cublasSetWorkspace_v2(*blas.handle(), ptr as *mut _, BLAS_WORKSPACE_BYTES).result() }
                .context("configuring CUDA RI-K cuBLAS workspace")?;
        }
        let mut ri = unsafe { stream.alloc(ri_size) }.with_context(|| allocation_error("packed RI"))?;
        let upload_start = Instant::now();
        stream.memcpy_htod(packed, &mut ri).context("uploading the packed RI tensor")?;
        // A caller-owned host slice may be pinned; do not return its borrow
        // until the asynchronous upload has completed.
        stream.synchronize().context("waiting for the packed RI upload")?;
        let ri_upload_wall_ms = upload_start.elapsed().as_secs_f64() * 1000.0;
        let j = shared_ri_version.map(|ri_version| -> Result<CudaRiJBuffers> {
            Ok(CudaRiJBuffers {
                ri_version,
                pair: unsafe { stream.alloc(pair) }.with_context(|| allocation_error("J AO-pair buffer"))?,
                auxiliary: unsafe { stream.alloc(naux) }.with_context(|| allocation_error("J auxiliary buffer"))?,
            })
        }).transpose()?;
        Ok(Self {
            ri,
            full_batch: stream.alloc_zeros(expanded).with_context(|| allocation_error("expanded RI batch"))?,
            weighted_c: stream.alloc_zeros(coeff).with_context(|| allocation_error("weighted coefficients"))?,
            weighted_batch: stream.alloc_zeros(products).with_context(|| allocation_error("tiled coefficients"))?,
            products: stream.alloc_zeros(products).with_context(|| allocation_error("RI products"))?,
            k: stream.alloc_zeros(full).with_context(|| allocation_error("K output"))?,
            j,
            _blas_workspace: blas_workspace, device_bytes, ri_upload_wall_ms,
            stream, blas, unpack, tile, nao, naux, nocc, batch,
        })
    }

    pub fn device_allocation_bytes(&self) -> usize {
        self.device_bytes
    }

    pub fn ri_upload_bytes(&self) -> usize {
        self.ri.len() * std::mem::size_of::<f64>()
    }

    /// Number of uploads of the persistent RI data during this instance's lifetime.
    pub fn ri_upload_count(&self) -> usize {
        // Construction completes exactly one transfer of `ri`; contractions
        // take no host RI argument and operate on this allocation.
        1
    }

    pub fn ri_version(&self) -> Option<u64> {
        self.j.as_ref().map(|j| j.ri_version)
    }

    pub fn ri_upload_wall_ms(&self) -> f64 {
        self.ri_upload_wall_ms
    }

    /// Evaluate `scaling * J` from REST's column-major symmetric AO density.
    /// The result uses upper-triangle AO pair order.
    pub fn evaluate_j(&mut self, density: &MatrixFull<f64>, scaling: f64) -> Result<Vec<f64>> {
        self.evaluate_j_inner(density, scaling, false).map(|(values, _)| values)
    }

    pub fn evaluate_j_profiled(
        &mut self, density: &MatrixFull<f64>, scaling: f64,
    ) -> Result<(Vec<f64>, CudaRiJTiming)> {
        let (values, timing) = self.evaluate_j_inner(density, scaling, true)?;
        Ok((values, timing.expect("requested RI-J timing")))
    }

    fn evaluate_j_inner(
        &mut self, density: &MatrixFull<f64>, scaling: f64, profile: bool,
    ) -> Result<(Vec<f64>, Option<CudaRiJTiming>)> {
        let host_start = profile.then(Instant::now);
        let j = self.j.as_mut().context("CUDA RI-J requires shared RI-J/K construction")?;
        let n = self.nao;
        ensure!(density.size == [n, n] && density.indicing == [1, n]
            && density.data.len() == n * n, "RI-J density must be a contiguous {n} by {n} matrix");
        ensure!(scaling.is_finite(), "RI-J scaling must be finite");
        let mut weighted = Vec::with_capacity(j.pair.len());
        for col in 0..n {
            for row in 0..=col {
                let value = density.data[col * n + row];
                weighted.push(if row == col { value } else { 2.0 * value });
            }
        }
        ensure!(weighted.iter().all(|value| value.is_finite()), "weighted RI-J density must be finite");

        let mark = || -> Result<Option<CudaEvent>> {
            profile.then(|| self.stream.record_event(Some(CU_EVENT_DEFAULT))).transpose()
                .context("recording a CUDA RI-J timing event")
        };
        let upload_start = mark()?;
        self.stream.memcpy_htod(&weighted, &mut j.pair).context("uploading weighted RI-J density")?;
        let upload_end = mark();
        self.stream.synchronize().context("waiting for weighted RI-J density upload")?;
        let upload_end = upload_end?;
        let compute_start = mark()?;
        let npair = j.pair.len() as i32;
        let naux = self.naux as i32;
        let contraction = GemvConfig {
            trans: sys::cublasOperation_t::CUBLAS_OP_T,
            m: npair, n: naux, alpha: 1.0, lda: npair, incx: 1, beta: 0.0, incy: 1,
        };
        let projection = GemvConfig {
            trans: sys::cublasOperation_t::CUBLAS_OP_N, alpha: scaling, ..contraction
        };
        // RI has shape [npair,naux]. Both operations use one stream. The
        // projection overwrites the pair vector once `RI^T D` has consumed it.
        unsafe {
            self.blas.gemv(contraction, &self.ri, &j.pair, &mut j.auxiliary)
                .context("computing the CUDA RI-J auxiliary contraction")?;
            self.blas.gemv(projection, &self.ri, &j.auxiliary, &mut j.pair)
                .context("computing the CUDA RI-J projection")?;
        }
        let compute_end = mark()?;
        let values = self.stream.clone_dtoh(&j.pair).context("downloading the packed RI-J matrix")?;
        let download_end = mark();
        self.stream.synchronize().context("waiting for the packed RI-J matrix")?;
        let download_end = download_end?;
        let timing = match (host_start, upload_start, upload_end, compute_start, compute_end, download_end) {
            (Some(host), Some(h0), Some(h1), Some(c0), Some(c1), Some(d1)) => Some(CudaRiJTiming {
                host_wall_ms: host.elapsed().as_secs_f64() * 1000.0,
                h2d_ms: unsafe { event::elapsed(h0.cu_event(), h1.cu_event())? },
                compute_ms: unsafe { event::elapsed(c0.cu_event(), c1.cu_event())? },
                d2h_ms: unsafe { event::elapsed(c1.cu_event(), d1.cu_event())? },
                h2d_bytes: weighted.len() * std::mem::size_of::<f64>(),
                d2h_bytes: values.len() * std::mem::size_of::<f64>(),
            }),
            _ => None,
        };
        Ok((values, timing))
    }

    /// `coeff` is column-major `[nao,nocc]`. `occ` is nonnegative; weighting
    /// by its square root occurs once per evaluation before the device upload.
    /// Returns `scaling * K` in packed upper-triangle order.
    pub fn evaluate(&mut self, coeff: &[f64], occ: &[f64], scaling: f64) -> Result<Vec<f64>> {
        self.evaluate_inner(coeff, occ, scaling, false).map(|(values, _)| values)
    }

    pub fn evaluate_profiled(&mut self, coeff: &[f64], occ: &[f64], scaling: f64) -> Result<(Vec<f64>, CudaRiKTiming)> {
        let (values, timing) = self.evaluate_inner(coeff, occ, scaling, true)?;
        Ok((values, timing.expect("requested RI-K timing")))
    }

    fn evaluate_inner(
        &mut self, coeff: &[f64], occ: &[f64], scaling: f64, profile: bool,
    ) -> Result<(Vec<f64>, Option<CudaRiKTiming>)> {
        let host_start = profile.then(Instant::now);
        ensure!(coeff.len() == self.nao * self.nocc, "coefficient size mismatch");
        ensure!(occ.len() == self.nocc, "occupation size mismatch");
        ensure!(scaling.is_finite(), "RI-K scaling must be finite");
        ensure!(coeff.iter().all(|v| v.is_finite()), "coefficients must be finite");
        ensure!(occ.iter().all(|v| v.is_finite() && *v >= 0.0), "occupations must be finite and nonnegative");
        let weighted: Vec<f64> = coeff.chunks_exact(self.nao).zip(occ)
            .flat_map(|(col, occupation)| col.iter().map(move |x| x * occupation.sqrt()))
            .collect();
        ensure!(weighted.iter().all(|v| v.is_finite()), "weighted coefficients overflowed");
        let mark = |stream: &CudaStream| -> Result<Option<CudaEvent>> {
            profile.then(|| stream.record_event(Some(CU_EVENT_DEFAULT))).transpose()
                .context("recording a CUDA RI-K timing event")
        };
        let upload_start = mark(&self.stream)?;
        let htod_start = profile.then(Instant::now);
        self.stream.memcpy_htod(&weighted, &mut self.weighted_c).context("uploading weighted RI-K coefficients")?;
        // Keep this pageable host allocation alive until HtoD completion,
        // including all later CUDA-error exits.
        let upload_end = mark(&self.stream);
        self.stream.synchronize().context("waiting for weighted RI-K coefficient upload")?;
        let coeff_htod_wall_s = htod_start.map(|start| start.elapsed().as_secs_f64());
        let upload_end = upload_end?;
        let compute_start = mark(&self.stream)?;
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
            unsafe { self.blas.gemm_strided_batched(config, &self.full_batch, &self.weighted_batch, &mut self.products) }
                .with_context(|| format!("CUDA RI-K cuBLAS GEMM at auxiliary column {start} (batch {count})"))?;
            let (a, _a_use) = self.products.device_ptr(&self.stream);
            let (k, _k_use) = self.k.device_ptr_mut(&self.stream);
            let beta = if start == 0 { 0.0 } else { 1.0 };
            // Products of each auxiliary column are contiguous, so one SYRK
            // over nocc*count columns accumulates this entire batch.
            unsafe {
                sys::cublasDsyrk_v2(*self.blas.handle(), sys::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
                    op_n, n, nocc * count as i32, &scaling, a as *const f64, n,
                    &beta, k as *mut f64, n).result()
            }.with_context(|| format!("CUDA RI-K cuBLAS SYRK at auxiliary column {start} (batch {count})"))?;
        }
        let compute_end = mark(&self.stream)?;
        let dtoh_start = profile.then(Instant::now);
        let full = self.stream.clone_dtoh(&self.k).context("downloading the RI-K output matrix")?;
        let download_end = mark(&self.stream);
        // Do not read (or release) the host result while its copy is pending.
        self.stream.synchronize().context("waiting for the RI-K output matrix")?;
        let k_dtoh_wall_s = dtoh_start.map(|start| start.elapsed().as_secs_f64());
        let download_end = download_end?;
        let values = (0..self.nao).flat_map(|j| full[j * self.nao..j * self.nao + j + 1].iter().copied()).collect();
        let timing = match (host_start, upload_start, upload_end, compute_start, compute_end, download_end) {
            (Some(host), Some(h0), Some(h1), Some(c0), Some(c1), Some(d1)) => Some(CudaRiKTiming {
                host_wall_ms: host.elapsed().as_secs_f64() * 1000.0,
                coeff_htod_wall_s: coeff_htod_wall_s.expect("requested RI-K timing"),
                k_dtoh_wall_s: k_dtoh_wall_s.expect("requested RI-K timing"),
                // All events belong to the current context and have completed on this stream.
                h2d_ms: unsafe { event::elapsed(h0.cu_event(), h1.cu_event())? },
                compute_ms: unsafe { event::elapsed(c0.cu_event(), c1.cu_event())? },
                d2h_ms: unsafe { event::elapsed(c1.cu_event(), d1.cu_event())? },
                h2d_bytes: weighted.len() * std::mem::size_of::<f64>(),
                d2h_bytes: full.len() * std::mem::size_of::<f64>(),
            }),
            _ => None,
        };
        Ok((values, timing))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_rejects_requested_batch_before_device_initialization() -> Result<()> {
        let planned = BLAS_WORKSPACE_BYTES + 8 * (30 + 18 + 6 + 12 + 12 + 9);
        let error = CudaRiK::new_with_budget(0, 3, 5, 2, 2, &[1.0; 30], Some(planned - 1))
            .err()
            .context("a one-byte budget shortfall must fail")?;
        let message = error.to_string();
        assert!(message.contains("effective batch 2"), "{message}");
        assert!(message.contains(&format!("required {planned} bytes")), "{message}");
        assert!(message.contains(&format!("available {} bytes", planned - 1)), "{message}");
        assert!(check_budget(0, 2, planned, Some(planned), Some(planned - 1)).is_err());
        check_budget(0, 2, planned, Some(planned), Some(planned))?;
        assert!(device_bytes([usize::MAX; 6]).is_err());
        Ok(())
    }

    #[test]
    fn budget_and_profile_with_cuda() -> Result<()> {
        if std::env::var_os("REST_TEST_CUDA").is_none() {
            eprintln!("skipping GPU test; set REST_TEST_CUDA=1 to require a device");
            return Ok(());
        }
        let resident_bytes = BLAS_WORKSPACE_BYTES + 8 * (3 + 2 + 1 + 2 + 2 + 1);
        let mut kernel = CudaRiK::new_with_budget(0, 1, 3, 1, 2, &[1.0, 2.0, 3.0], Some(resident_bytes))?;
        assert_eq!(kernel.device_allocation_bytes(), resident_bytes);
        assert_eq!(kernel.ri_upload_bytes(), 24);
        assert!(kernel.ri_upload_wall_ms().is_finite());
        let regular = kernel.evaluate(&[0.5], &[2.0], 1.0)?;
        let (profiled, timing) = kernel.evaluate_profiled(&[0.5], &[2.0], 1.0)?;
        assert!((regular[0] - 7.0).abs() < 1e-12);
        assert_eq!(regular, profiled);
        assert_eq!((timing.h2d_bytes, timing.d2h_bytes), (8, 8));
        assert!([timing.h2d_ms, timing.compute_ms, timing.d2h_ms]
            .into_iter().all(|elapsed| elapsed.is_finite() && elapsed >= 0.0));
        assert!(timing.compute_ms > 0.0 && timing.host_wall_ms > 0.0);
        println!("RI-K owned device allocation {resident_bytes} bytes, profiling {timing:?}");
        Ok(())
    }
}
