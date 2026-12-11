//! FP64 row contraction for closed-shell GGA gradients.

use crate::ri_jk::cuda_k::compile_native_cuda;
use anyhow::{ensure, Context, Result};
use cudarc::cublas::{sys::cublasOperation_t::CUBLAS_OP_N, CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::{mem::size_of, sync::Arc, time::Instant};
use tensors::MatrixFull;

const POINT_TILE: usize = 64;
const CUDA_SOURCE: &str = r#"
extern "C" __global__ void xc_gradient_tiles(const double *ao, const double *q,
                                            const double *wv, int n, int ng, double *tile_sum) {
    const int tile_size = 64;
    int item = blockIdx.x * blockDim.x + threadIdx.x;
    int rows = 3 * n;
    int tile = item / rows;
    if (tile >= (ng + tile_size - 1) / tile_size) return;
    int row = item % rows;
    int mu = row % n;
    int axis = row / n;
    int c1 = axis + 4;
    int c2 = axis == 0 ? 5 : axis == 1 ? 7 : 8;
    int c3 = axis == 0 ? 6 : axis == 1 ? 8 : 9;
    int stride = n * ng;
    int end = min(ng, (tile + 1) * tile_size);
    double sum = 0.0;
    for (int g = tile * tile_size; g < end; ++g) {
        int p = mu + g * n;
        double w0 = wv[g], w1 = wv[g + ng], w2 = wv[g + 2 * ng], w3 = wv[g + 3 * ng];
        double a = ao[p + (axis + 1) * stride];
        double weighted = a * w0 + ao[p + c1 * stride] * w1
                        + ao[p + c2 * stride] * w2 + ao[p + c3 * stride] * w3;
        double projection = q[p] * w0 + q[p + stride] * w1
                          + q[p + 2 * stride] * w2 + q[p + 3 * stride] * w3;
        sum += a * projection + weighted * q[p];
    }
    tile_sum[item] = sum;
}

extern "C" __global__ void xc_gradient_sum(const double *tiles, int rows, int ntile, double *out) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    double sum = 0.0;
    for (int tile = 0; tile < ntile; ++tile) sum += tiles[row + tile * rows];
    out[row] = sum;
}
"#;

#[derive(Default)]
struct Traffic {
    blocks: usize,
    ao: usize,
    density: usize,
    weights: usize,
    output: usize,
    wait_s: f64,
    upload_submit_s: f64,
    compute_submit_s: f64,
    download_and_complete_s: f64,
}

pub(super) struct Session {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    contract_tiles: CudaFunction,
    sum_tiles: CudaFunction,
    ao: CudaSlice<f64>,
    density: CudaSlice<f64>,
    weights: CudaSlice<f64>,
    projected: CudaSlice<f64>,
    tiles: CudaSlice<f64>,
    output: CudaSlice<f64>,
    max_nao: usize,
    max_points: usize,
    workspace_bytes: usize,
    setup_s: f64,
    traffic: Traffic,
}

impl Session {
    pub(super) fn new(nao: usize, points: usize) -> Result<Self> {
        // The cudarc dynamic loader can unwind before a CUDA library is loaded.
        std::panic::catch_unwind(|| Self::try_new(nao, points))
            .unwrap_or_else(|_| Err(anyhow::anyhow!("CUDA library loading or device initialization failed")))
    }

    fn try_new(nao: usize, points: usize) -> Result<Self> {
        let start = Instant::now();
        ensure!(nao > 0 && points > 0, "CUDA gradient workspace dimensions must be positive");
        let plane = nao.checked_mul(points).context("AO plane too large")?;
        ensure!(plane <= i32::MAX as usize / 10 && nao <= i32::MAX as usize / nao,
            "CUDA gradient workspace exceeds kernel indexing");
        let aos = 10 * plane;
        let density = nao * nao;
        let weights = 4 * points;
        let projection = 4 * plane;
        let rows = 3 * nao;
        let tiles = rows * points.div_ceil(POINT_TILE);
        let workspace_bytes = size_of::<f64>() * (aos + density + weights + projection + tiles + rows);
        let context = CudaContext::new(0)?;
        let (free, _) = context.mem_get_info()?;
        ensure!(workspace_bytes <= free, "CUDA gradient workspace requires {workspace_bytes} bytes, {free} free");
        let (major, minor) = context.compute_capability()?;
        let module = context.load_module(compile_native_cuda(CUDA_SOURCE, major, minor)?)?;
        let stream = context.new_stream()?;
        let blas = CudaBlas::new(stream.clone())?;
        // Each buffer's live slice is initialized by a copy or a complete overwrite.
        let (ao, density, weights, projected, tiles, output) = unsafe {
            (stream.alloc(aos)?, stream.alloc(density)?, stream.alloc(weights)?,
                stream.alloc(projection)?, stream.alloc(tiles)?, stream.alloc(rows)?)
        };
        stream.synchronize()?;
        Ok(Self {
            stream, blas, contract_tiles: module.load_function("xc_gradient_tiles")?,
            sum_tiles: module.load_function("xc_gradient_sum")?, ao, density, weights, projected,
            tiles, output, max_nao: nao, max_points: points, workspace_bytes,
            setup_s: start.elapsed().as_secs_f64(), traffic: Traffic::default(),
        })
    }

    pub(super) fn contract(&mut self, ao: &[f64], wv: &[f64], density: &MatrixFull<f64>,
                           nao: usize, ng: usize, wait_s: f64) -> Result<MatrixFull<f64>> {
        if nao == 0 || ng == 0 {
            return Ok(MatrixFull::new([nao, 3], 0.0));
        }
        ensure!(nao <= self.max_nao && ng <= self.max_points, "CUDA gradient block exceeds workspace");
        let plane = nao * ng;
        ensure!(ao.len() == 10 * plane && wv.len() == 4 * ng && density.size == [nao, nao],
            "CUDA gradient block has inconsistent dimensions");

        let t = Instant::now();
        self.stream.memcpy_htod(ao, &mut self.ao.slice_mut(..ao.len()))?;
        self.stream.memcpy_htod(wv, &mut self.weights.slice_mut(..wv.len()))?;
        self.stream.memcpy_htod(&density.data, &mut self.density.slice_mut(..nao * nao))?;
        self.traffic.upload_submit_s += t.elapsed().as_secs_f64();

        let t = Instant::now();
        let n = i32::try_from(nao)?;
        let points = i32::try_from(ng)?;
        let rows = 3 * n;
        let ntile = i32::try_from(ng.div_ceil(POINT_TILE))?;
        let mut q = self.projected.slice_mut(..4 * plane);
        // D[n,n] × fields[n,4*ng] initializes the entire live slice of q.
        unsafe {
            self.blas.gemm(GemmConfig {
                transa: CUBLAS_OP_N, transb: CUBLAS_OP_N, m: n, n: 4 * points, k: n,
                alpha: 1.0, lda: n, ldb: n, beta: 0.0, ldc: n,
            }, &self.density, &self.ao, &mut q)?;
        }
        let q = q.as_view();
        let mut contract = self.stream.launch_builder(&self.contract_tiles);
        contract.arg(&self.ao).arg(&q).arg(&self.weights).arg(&n).arg(&points).arg(&mut self.tiles);
        // One thread owns one row of one point tile. The final kernel sums those tiles
        // in fixed order and initializes the row buffer before download.
        unsafe { contract.launch(LaunchConfig::for_num_elems(u32::try_from(rows * ntile)?))?; }
        let mut reduce = self.stream.launch_builder(&self.sum_tiles);
        reduce.arg(&self.tiles).arg(&rows).arg(&ntile).arg(&mut self.output);
        unsafe { reduce.launch(LaunchConfig::for_num_elems(u32::try_from(rows)?))?; }
        self.traffic.compute_submit_s += t.elapsed().as_secs_f64();

        let t = Instant::now();
        let mut result = MatrixFull::new([nao, 3], 0.0);
        self.stream.memcpy_dtoh(&self.output.slice(..nao * 3), &mut result.data)?;
        self.stream.synchronize()?;
        self.traffic.download_and_complete_s += t.elapsed().as_secs_f64();
        self.traffic.ao += size_of::<f64>() * ao.len();
        self.traffic.density += size_of::<f64>() * density.data.len();
        self.traffic.weights += size_of::<f64>() * wv.len();
        self.traffic.output += size_of::<f64>() * result.data.len();
        self.traffic.wait_s += wait_s;
        self.traffic.blocks += 1;
        Ok(result)
    }

    pub(super) fn report(&self) {
        let t = &self.traffic;
        println!("[xc-grad-cuda] blocks={} ao_h2d_bytes={} density_h2d_bytes={} weight_h2d_bytes={} row_d2h_bytes={} workspace_bytes={} setup_s={:.9} mutex_wait_sum_s={:.9} upload_submit_s={:.9} compute_submit_s={:.9} download_and_complete_s={:.9}",
            t.blocks, t.ao, t.density, t.weights, t.output, self.workspace_bytes, self.setup_s,
            t.wait_s, t.upload_submit_s, t.compute_submit_s, t.download_and_complete_s);
    }
}
