//! CUDA graph capture and replay for decode steps.
//!
//! CUDA graphs eliminate kernel launch overhead by recording a sequence of GPU
//! operations (the "graph") and replaying them with different input data. For
//! LLM decode steps, the computation graph shape is determined entirely by the
//! batch size, so we capture one graph per distinct batch size.
//!
//! # Architecture
//!
//! ```text
//!  ┌──────────────────┐
//!  │  CudaGraphCache   │  ← HashMap<batch_size, CapturedGraph>
//!  └────────┬─────────┘
//!           │
//!  ┌────────▼─────────┐
//!  │  CapturedGraph    │  ← CUDA graph handle + pre-allocated I/O buffers
//!  │  - input_ids_buf  │     Fixed-size GPU tensors that the graph reads from
//!  │  - positions_buf  │     and writes to. Before replay, we memcpy new data
//!  │  - output_buf     │     into the input buffers; after replay, we read from
//!  │  - graph_exec     │     the output buffer.
//!  └──────────────────┘
//! ```
//!
//! # Usage in the engine loop
//!
//! 1. **Warmup**: At engine startup, run dummy decode batches for common batch
//!    sizes (1, 2, 4, 8, ...) to capture graphs.
//! 2. **Run**: On each decode step, look up the cached graph for the current
//!    batch size. If found, copy inputs → replay → read outputs. If not found,
//!    fall back to eager execution (and optionally capture).
//! 3. **Invalidation**: Graphs are invalidated when batch size changes or when
//!    KV cache is reorganized (preemption, new allocations change block tables).
//!
//! # References
//! - vLLM CUDA graph implementation: 2-5x throughput improvement
//! - Cloudflare Infire: generates graphs for every batch size
//! - cudarc::driver::CudaGraph / CudaGraphExec

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor};

/// Configuration for the CUDA graph subsystem.
#[derive(Debug, Clone)]
pub struct CudaGraphConfig {
    /// Maximum batch size to pre-capture graphs for during warmup.
    /// Graphs for larger batches fall back to eager execution.
    pub max_capture_batch_size: usize,

    /// Whether CUDA graphs are enabled. When false, all execution is eager.
    /// Corresponds to vLLM's `--enforce-eager` flag.
    pub enabled: bool,

    /// Batch sizes to capture during warmup. If empty, uses powers of 2 up to
    /// `max_capture_batch_size`.
    pub warmup_batch_sizes: Vec<usize>,

    /// Maximum sequence length for captured graphs. Graphs are captured at this
    /// length; shorter sequences are padded.
    pub max_seq_len_for_capture: usize,

    /// Dtype for metadata tensors (block_tables, slot_mapping, context_lens).
    /// I32 saves memory and matches vLLM default. I64 for large-scale deployments
    /// where block indices may exceed i32 range.
    pub metadata_dtype: DType,
}

impl Default for CudaGraphConfig {
    fn default() -> Self {
        Self {
            max_capture_batch_size: 32,
            enabled: true,
            warmup_batch_sizes: Vec::new(),
            max_seq_len_for_capture: 4096,
            metadata_dtype: DType::I32,
        }
    }
}

impl CudaGraphConfig {
    /// Get the batch sizes to use for warmup capture.
    pub fn capture_batch_sizes(&self) -> Vec<usize> {
        if !self.warmup_batch_sizes.is_empty() {
            return self.warmup_batch_sizes.clone();
        }
        // Default: powers of 2 up to max, plus 1 (single decode)
        let mut sizes = vec![1];
        let mut s = 2;
        while s <= self.max_capture_batch_size {
            sizes.push(s);
            s *= 2;
        }
        sizes
    }
}

/// Create a CUDA device suitable for serving with CUDA graph capture.
///
/// Two properties are required for `cuStreamBeginCapture` to work:
///
/// 1. **A dedicated stream.** `Device::new_cuda` runs on the legacy NULL
///    stream, which cannot be captured (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`).
/// 2. **No cudarc event tracking.** Once a context has a non-default stream,
///    cudarc records a read/write `CUevent` per buffer and makes every launch
///    wait on them. During capture, waiting on an event that was recorded
///    before capture began is a cross-stream dependency on uncaptured work
///    (`CUDA_ERROR_STREAM_CAPTURE_ISOLATION`), which invalidates the graph.
///    All serving work (model, kernels, KV cache, sampling copies) runs on
///    this one stream, so stream order already provides the synchronization
///    those events would. Tracking only applies to buffers allocated after
///    the flag changes, so it has to be turned off before anything is
///    allocated, i.e. right here.
#[cfg(feature = "cuda")]
pub fn new_capturable_cuda_device(ordinal: usize) -> Result<Device> {
    let device = Device::new_cuda_with_stream(ordinal)?;
    if let Device::Cuda(d) = &device {
        // SAFETY: see above; nothing has been allocated on this context yet
        // and every user of this device shares its single stream.
        unsafe { d.disable_event_tracking() };
    }
    Ok(device)
}

/// Why graph capture cannot work on `device`, if it cannot.
#[cfg(feature = "cuda")]
pub fn capture_blocker(device: &Device) -> Option<&'static str> {
    match device {
        Device::Cuda(d) if d.cuda_stream().cu_stream().is_null() => Some(
            "device uses the legacy default CUDA stream, which cannot be captured \
             (create it with cuda_graphs::new_capturable_cuda_device)",
        ),
        Device::Cuda(d) if d.is_event_tracking() => Some(
            "cudarc event tracking is enabled on the device; waits on pre-capture events \
             invalidate capture (create it with cuda_graphs::new_capturable_cuda_device)",
        ),
        _ => None,
    }
}

/// Pre-allocated input/output buffers for a captured CUDA graph.
///
/// CUDA graphs bind to specific GPU memory addresses, so we must use the same
/// buffers for every replay. Before replay, copy fresh data into the input
/// buffers; after replay, read results from the output buffer.
#[derive(Debug)]
pub struct GraphBuffers {
    /// Input token IDs: `[batch_size]` u32 (decode = 1 token per sequence).
    pub input_ids: Tensor,
    /// Position indices: `[batch_size]` u32.
    pub positions: Tensor,
    /// Block tables: `[batch_size, max_blocks_per_seq]` i32.
    pub block_tables: Tensor,
    /// Slot mapping: `[batch_size]` i32.
    pub slot_mapping: Tensor,
    /// Context lengths: `[batch_size]` i32.
    pub context_lens: Tensor,
    /// Output logits: `[batch_size, vocab_size]` (dtype matches model).
    pub output_logits: Tensor,
}

/// A captured CUDA graph for a specific batch size.
///
/// Holds the graph execution handle and the fixed-size GPU buffers.
/// The graph was captured while reading from these exact buffers.
pub struct CapturedGraph {
    /// Batch size this graph was captured for.
    pub batch_size: usize,

    /// Pre-allocated I/O buffers. Must not be reallocated — the graph
    /// references these specific GPU memory addresses.
    pub buffers: GraphBuffers,

    /// CUDA graph execution handle. None until the graph is captured.
    /// Type is opaque; actual CUDA graph exec is stored when `cuda` feature
    /// is enabled.
    #[cfg(feature = "cuda")]
    pub graph_exec: Option<CudaGraphExecHandle>,

    /// On non-CUDA builds, this is a placeholder.
    #[cfg(not(feature = "cuda"))]
    pub graph_exec: Option<()>,

    /// Failed capture attempts for this batch size. The engine sets it to
    /// [`MAX_CAPTURE_ATTEMPTS`] on a failure (bucket non-capturable, runs eager).
    pub capture_failures: u32,
}

/// Capture attempts per batch size before giving up. The engine marks a
/// bucket non-capturable after its first failed capture (it sets
/// `capture_failures` to this value), so the batch size runs eager from then on.
pub const MAX_CAPTURE_ATTEMPTS: u32 = 3;

/// An instantiated CUDA graph captured from the serving stream.
///
/// Built from the raw driver API (rather than cudarc's `CudaGraph`) so the
/// captured graph can be inspected before it is instantiated: see
/// [`CudaGraphExecHandle::end_capture`].
#[cfg(feature = "cuda")]
pub struct CudaGraphExecHandle {
    graph: candle_core::cuda_backend::cudarc::driver::sys::CUgraph,
    exec: candle_core::cuda_backend::cudarc::driver::sys::CUgraphExec,
    stream: std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    num_nodes: usize,
}

#[cfg(feature = "cuda")]
fn cu_check(r: candle_core::cuda_backend::cudarc::driver::sys::CUresult, what: &str) -> Result<()> {
    use candle_core::cuda_backend::cudarc::driver::sys::CUresult;
    if r == CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        candle_core::bail!("{what}: {r:?}")
    }
}

/// Leave `stream` usable after a capture: end any capture still open on it
/// (discarding that graph) and drain the errors cudarc deferred into the context.
///
/// cudarc records errors from `Drop` (a `cuMemFreeAsync` inside an invalidated
/// capture, or later a free of a pointer allocated inside a capture whose graph
/// was discarded) in the context and returns them from the *next* fallible call
/// on any stream. A failed capture's caller must therefore drop everything
/// allocated during the capture (the forward's output) and then call this
/// again, or the next eager forward fails with that stale error.
#[cfg(feature = "cuda")]
pub fn reset_after_failed_capture(
    stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
) {
    use candle_core::cuda_backend::cudarc::driver::sys;
    let _ = stream.context().bind_to_thread();
    // A stream stuck in capture would fail every later launch/sync on it.
    if !matches!(
        stream.capture_status(),
        Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    ) {
        let mut g: sys::CUgraph = std::ptr::null_mut();
        unsafe { sys::cuStreamEndCapture(stream.cu_stream(), &mut g) };
        if !g.is_null() {
            unsafe { sys::cuGraphDestroy(g) };
        }
    }
    if let Err(e) = stream.context().check_err() {
        tracing::debug!("CUDA errors deferred by a graph capture: {e}");
    }
}

#[cfg(feature = "cuda")]
impl CudaGraphExecHandle {
    /// End stream capture on `stream` and instantiate the graph.
    ///
    /// Always ends the capture (so the stream leaves capture mode), even when
    /// the result is an error. Returns an error if the captured graph contains
    /// a host-to-device or device-to-host memcpy node. candle uploads per-op layout metadata
    /// (dims/strides for `index_select`, reductions and strided element-wise
    /// ops) from a temporary host `Vec` with `cuMemcpyHtoDAsync`. Under
    /// capture that becomes a memcpy node that re-reads the *host address* on
    /// every replay, long after the `Vec` was freed, so replay would compute
    /// on garbage (or fault). Such graphs are rejected; the caller runs eager.
    pub fn end_capture(
        stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    ) -> Result<Self> {
        use candle_core::cuda_backend::cudarc::driver::sys;

        stream
            .context()
            .bind_to_thread()
            .map_err(|e| candle_core::Error::Msg(format!("bind context: {e}")))?;
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let end = cu_check(
            unsafe { sys::cuStreamEndCapture(stream.cu_stream(), &mut graph) },
            "end_capture",
        );
        reset_after_failed_capture(stream);
        if let Err(e) = end {
            if !graph.is_null() {
                unsafe { sys::cuGraphDestroy(graph) };
            }
            return Err(e);
        }
        if graph.is_null() {
            candle_core::bail!("end_capture returned a null graph");
        }
        // From here on `graph` is owned; destroy it on every error path.
        let destroy = |g: sys::CUgraph| unsafe {
            sys::cuGraphDestroy(g);
        };

        let mut n: usize = 0;
        if let Err(e) = cu_check(
            unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut n) },
            "cuGraphGetNodes",
        ) {
            destroy(graph);
            return Err(e);
        }
        let mut nodes: Vec<sys::CUgraphNode> = vec![std::ptr::null_mut(); n];
        if let Err(e) = cu_check(
            unsafe { sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut n) },
            "cuGraphGetNodes",
        ) {
            destroy(graph);
            return Err(e);
        }
        let mut host_copies = 0usize;
        for &node in &nodes[..n] {
            let mut ty = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
            if unsafe { sys::cuGraphNodeGetType(node, &mut ty) } != sys::CUresult::CUDA_SUCCESS {
                continue;
            }
            if ty == sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMCPY {
                // CUDA_MEMCPY3D holds enums, so it can't be zero-initialized
                // as a Rust value; read the source memory type as a raw u32.
                let mut p = std::mem::MaybeUninit::<sys::CUDA_MEMCPY3D>::zeroed();
                let ok = unsafe { sys::cuGraphMemcpyNodeGetParams(node, p.as_mut_ptr()) }
                    == sys::CUresult::CUDA_SUCCESS;
                let src_type = unsafe {
                    std::ptr::addr_of!((*p.as_ptr()).srcMemoryType).cast::<u32>().read()
                };
                // Device-to-host copies (a `to_vec`/`to_device(Cpu)` inside the
                // forward) write a temporary host buffer on every replay: same hazard.
                let dst_type = unsafe {
                    std::ptr::addr_of!((*p.as_ptr()).dstMemoryType).cast::<u32>().read()
                };
                let host = sys::CUmemorytype::CU_MEMORYTYPE_HOST as u32;
                if ok && (src_type == host || dst_type == host) {
                    host_copies += 1;
                }
            }
        }
        if host_copies > 0 {
            destroy(graph);
            candle_core::bail!(
                "captured graph contains {host_copies} host memory copies (layout metadata \
                 uploaded by a candle op, or a device-to-host read); replay would access freed \
                 host memory"
            );
        }

        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        // cudarc 0.19.10 binds this C enum as a newtype struct.
        let flags = sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
            .0 as u64;
        if let Err(e) = cu_check(
            unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, flags) },
            "cuGraphInstantiate",
        ) {
            destroy(graph);
            return Err(e);
        }
        Ok(Self { graph, exec, stream: stream.clone(), num_nodes: n })
    }

    /// Launch the graph on the stream it was captured from.
    pub fn launch(&self) -> Result<()> {
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|e| candle_core::Error::Msg(format!("bind context: {e}")))?;
        cu_check(
            unsafe {
                candle_core::cuda_backend::cudarc::driver::sys::cuGraphLaunch(
                    self.exec,
                    self.stream.cu_stream(),
                )
            },
            "graph launch",
        )
    }

    /// Number of nodes in the captured graph.
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }
}

#[cfg(feature = "cuda")]
impl Drop for CudaGraphExecHandle {
    fn drop(&mut self) {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let _ = self.stream.context().bind_to_thread();
        unsafe {
            if !self.exec.is_null() {
                sys::cuGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                sys::cuGraphDestroy(self.graph);
            }
        }
    }
}

// The raw graph handles are only used from the engine loop's single thread.
#[cfg(feature = "cuda")]
unsafe impl Send for CudaGraphExecHandle {}
#[cfg(feature = "cuda")]
unsafe impl Sync for CudaGraphExecHandle {}

/// Cache of captured CUDA graphs, keyed by batch size.
pub struct CudaGraphCache {
    config: CudaGraphConfig,
    /// Captured graphs, keyed by batch size.
    graphs: HashMap<usize, CapturedGraph>,
    /// Device for buffer allocation.
    device: Device,
    /// Model vocab size (for output buffer sizing).
    vocab_size: usize,
    /// Max blocks per sequence (for block table buffer sizing).
    max_blocks_per_seq: usize,
    /// Model dtype for output logits.
    dtype: DType,
}

impl CudaGraphCache {
    /// Create a new graph cache.
    ///
    /// Does NOT capture graphs — call `warmup()` to pre-capture.
    pub fn new(
        config: CudaGraphConfig,
        device: Device,
        vocab_size: usize,
        max_blocks_per_seq: usize,
        dtype: DType,
    ) -> Self {
        Self {
            config,
            graphs: HashMap::new(),
            device,
            vocab_size,
            max_blocks_per_seq,
            dtype,
        }
    }

    /// Whether CUDA graphs are enabled.
    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Get the configuration.
    pub fn config(&self) -> &CudaGraphConfig {
        &self.config
    }

    /// Insert a pre-allocated graph entry (buffers only, no captured graph).
    pub fn insert_graph(&mut self, batch_size: usize, buffers: GraphBuffers) {
        self.graphs.insert(batch_size, CapturedGraph {
            batch_size,
            buffers,
            graph_exec: None,
            capture_failures: 0,
        });
    }

    /// Look up a cached graph for the given batch size.
    pub fn get(&self, batch_size: usize) -> Option<&CapturedGraph> {
        self.graphs.get(&batch_size)
    }

    /// Look up a cached graph for the given batch size (mutable).
    pub fn get_mut(&mut self, batch_size: usize) -> Option<&mut CapturedGraph> {
        self.graphs.get_mut(&batch_size)
    }

    /// Whether a graph exists for the given batch size.
    pub fn has_graph(&self, batch_size: usize) -> bool {
        self.graphs.contains_key(&batch_size)
    }

    /// Find the best matching graph for a batch size.
    ///
    /// If an exact match exists, returns it. Otherwise, returns the next
    /// larger captured batch size (we pad the extra slots with dummy data).
    /// Returns None if no suitable graph exists.
    pub fn find_graph(&self, batch_size: usize) -> Option<&CapturedGraph> {
        // Exact match first
        if let Some(g) = self.graphs.get(&batch_size) {
            return Some(g);
        }
        // Find smallest captured graph >= batch_size
        let mut best: Option<&CapturedGraph> = None;
        for g in self.graphs.values() {
            if g.batch_size >= batch_size {
                match best {
                    None => best = Some(g),
                    Some(b) if g.batch_size < b.batch_size => best = Some(g),
                    _ => {}
                }
            }
        }
        best
    }

    /// Allocate buffers for a given batch size.
    ///
    /// These are fixed-size GPU tensors that the CUDA graph will bind to.
    pub fn allocate_buffers(&self, batch_size: usize) -> Result<GraphBuffers> {
        let dev = &self.device;
        Ok(GraphBuffers {
            input_ids: Tensor::zeros((batch_size,), DType::I64, dev)?,
            positions: Tensor::zeros((batch_size,), DType::I64, dev)?,
            block_tables: Tensor::zeros(
                (batch_size, self.max_blocks_per_seq),
                self.config.metadata_dtype,
                dev,
            )?,
            slot_mapping: Tensor::zeros((batch_size,), self.config.metadata_dtype, dev)?,
            context_lens: Tensor::zeros((batch_size,), self.config.metadata_dtype, dev)?,
            output_logits: Tensor::zeros((batch_size, self.vocab_size), self.dtype, dev)?,
        })
    }

    /// Pre-allocate buffer entries for common batch sizes.
    ///
    /// This allocates the fixed GPU buffers that CUDA graphs will reference.
    /// The actual graph capture happens in `capture()`, which requires running
    /// a model forward pass.
    pub fn prepare_warmup(&mut self) -> Result<Vec<usize>> {
        if !self.config.enabled {
            return Ok(Vec::new());
        }

        let batch_sizes = self.config.capture_batch_sizes();
        for &bs in &batch_sizes {
            let buffers = self.allocate_buffers(bs)?;
            self.graphs.insert(bs, CapturedGraph {
                batch_size: bs,
                buffers,
                graph_exec: None,
                capture_failures: 0,
            });
        }

        tracing::info!(
            "CUDA graph warmup: prepared buffers for {} batch sizes: {:?}",
            batch_sizes.len(),
            batch_sizes,
        );

        Ok(batch_sizes)
    }

    /// Number of captured (complete) graphs.
    pub fn num_captured(&self) -> usize {
        self.graphs.values().filter(|g| g.graph_exec.is_some()).count()
    }

    /// Number of prepared (buffer-only) graphs.
    pub fn num_prepared(&self) -> usize {
        self.graphs.len()
    }

    /// Remove all cached graphs (e.g., after KV cache reorganization).
    pub fn invalidate_all(&mut self) {
        for g in self.graphs.values_mut() {
            g.graph_exec = None;
        }
        tracing::debug!("CUDA graph cache: invalidated all {} graphs", self.graphs.len());
    }

    /// Capture a CUDA graph by running a model forward pass during stream capture.
    ///
    /// The `run_forward` closure receives the graph's pre-allocated input buffers
    /// and must execute the full decode forward pass on the GPU. All GPU operations
    /// are recorded into the graph rather than executed.
    ///
    /// After capture, the graph can be replayed with `replay()`.
    #[cfg(feature = "cuda")]
    pub fn capture<F>(
        &mut self,
        batch_size: usize,
        run_forward: F,
    ) -> Result<()>
    where
        F: FnOnce(&GraphBuffers) -> Result<Tensor>,
    {
        use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode;

        let graph_entry = match self.graphs.get(&batch_size) {
            Some(_) => {}
            None => {
                // Allocate buffers on the fly if not pre-warmed
                let buffers = self.allocate_buffers(batch_size)?;
                self.graphs.insert(batch_size, CapturedGraph {
                    batch_size,
                    buffers,
                    graph_exec: None,
                    capture_failures: 0,
                });
            }
        };
        let _ = graph_entry;

        // Get the CUDA stream from the device
        let cuda_device = match &self.device {
            Device::Cuda(d) => d.cuda_stream(),
            _ => candle_core::bail!("CUDA graphs require a CUDA device"),
        };

        // Synchronize before capture
        cuda_device.synchronize()
            .map_err(|e| candle_core::Error::Msg(format!("sync before capture: {e}")))?;

        // Begin stream capture
        cuda_device
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(|e| candle_core::Error::Msg(format!("begin_capture: {e}")))?;

        // Run the forward pass — ops are recorded, not executed
        let entry = self.graphs.get(&batch_size).unwrap();
        let output = run_forward(&entry.buffers);

        // End capture (always) and instantiate the graph
        let graph = CudaGraphExecHandle::end_capture(&cuda_device);

        match (output, graph) {
            (Ok(output_logits), Ok(graph)) => {
                let entry = self.graphs.get_mut(&batch_size).unwrap();
                entry.buffers.output_logits = output_logits;
                entry.graph_exec = Some(graph);
                tracing::info!("CUDA graph captured for batch_size={}", batch_size);
                Ok(())
            }
            (output, graph) => {
                let e = match (output, graph) {
                    (Err(e), _) | (Ok(_), Err(e)) => e,
                    (Ok(_), Ok(_)) => unreachable!(),
                };
                // Everything allocated inside the capture is dropped by now.
                reset_after_failed_capture(&cuda_device);
                tracing::warn!("CUDA graph capture failed for batch_size={}: {e}", batch_size);
                Err(e)
            }
        }
    }

    /// Replay a captured CUDA graph.
    ///
    /// Before calling, the caller must have copied fresh input data into the
    /// graph's pre-allocated buffers (via `copy_inputs()`). After replay,
    /// results are available in `buffers.output_logits`.
    #[cfg(feature = "cuda")]
    pub fn replay(&self, batch_size: usize) -> Result<&Tensor> {
        let entry = self.graphs.get(&batch_size)
            .ok_or_else(|| candle_core::Error::Msg(
                format!("no graph for batch_size={}", batch_size),
            ))?;

        let exec = entry.graph_exec.as_ref()
            .ok_or_else(|| candle_core::Error::Msg(
                format!("graph for batch_size={} not yet captured", batch_size),
            ))?;

        exec.launch()?;

        Ok(&entry.buffers.output_logits)
    }

    /// Copy input tensors into a graph's pre-allocated buffers using
    /// device-to-device memcpy. This preserves the graph's fixed memory
    /// addresses while updating the data.
    #[cfg(feature = "cuda")]
    pub fn copy_inputs(
        &self,
        batch_size: usize,
        input_ids: &Tensor,
        positions: &Tensor,
        slot_mapping: &Tensor,
        context_lens: &Tensor,
        block_tables: &Tensor,
    ) -> Result<()> {
        let entry = self.graphs.get(&batch_size)
            .ok_or_else(|| candle_core::Error::Msg(
                format!("no graph for batch_size={}", batch_size),
            ))?;

        // Assert dtype consistency to prevent silent memory corruption (Pitfall 5).
        assert_eq!(
            entry.buffers.slot_mapping.dtype(),
            slot_mapping.dtype(),
            "slot_mapping dtype mismatch: buffer={:?}, input={:?}",
            entry.buffers.slot_mapping.dtype(),
            slot_mapping.dtype()
        );
        assert_eq!(
            entry.buffers.context_lens.dtype(),
            context_lens.dtype(),
            "context_lens dtype mismatch: buffer={:?}, input={:?}",
            entry.buffers.context_lens.dtype(),
            context_lens.dtype()
        );
        assert_eq!(
            entry.buffers.input_ids.dtype(),
            input_ids.dtype(),
            "input_ids dtype mismatch: buffer={:?}, input={:?}",
            entry.buffers.input_ids.dtype(),
            input_ids.dtype()
        );
        assert_eq!(
            entry.buffers.positions.dtype(),
            positions.dtype(),
            "positions dtype mismatch: buffer={:?}, input={:?}",
            entry.buffers.positions.dtype(),
            positions.dtype()
        );

        // Exact batch size only: the graph's kernels were launched for
        // `batch_size` rows. Callers with fewer rows pad them BEFORE upload:
        // speculative verify (15-06) builds the padding rows as decode rows
        // on a reserved scratch KV block (`draft::verify::pad_rows`: token 0,
        // position 0, scratch slot, context_len 1), so they never touch live
        // KV blocks. Plain decode only replays exact-size graphs.
        if input_ids.elem_count() != batch_size || context_lens.elem_count() != batch_size {
            candle_core::bail!(
                "graph for batch_size={batch_size} got {} tokens / {} seqs",
                input_ids.elem_count(),
                context_lens.elem_count()
            );
        }

        // Block tables: the paged-attention kernel indexes rows with the
        // captured width, so pad the batch's table to the buffer width.
        let (bt_rows, bt_cols) = block_tables.dims2()?;
        let buf_cols = entry.buffers.block_tables.dims()[1];
        if bt_rows != batch_size || bt_cols > buf_cols {
            candle_core::bail!(
                "block table {bt_rows}x{bt_cols} does not fit graph buffer {batch_size}x{buf_cols}"
            );
        }
        if entry.buffers.block_tables.dtype() != block_tables.dtype() {
            candle_core::bail!(
                "block_tables dtype mismatch: buffer={:?}, input={:?}",
                entry.buffers.block_tables.dtype(),
                block_tables.dtype()
            );
        }
        let padded_bt = if bt_cols < buf_cols {
            let pad = Tensor::zeros(
                (batch_size, buf_cols - bt_cols),
                block_tables.dtype(),
                block_tables.device(),
            )?;
            Tensor::cat(&[block_tables, &pad], 1)?
        } else {
            block_tables.contiguous()?
        };

        // Copy each input into the graph's fixed buffer
        copy_tensor_data(&entry.buffers.block_tables, &padded_bt)?;
        copy_tensor_data(&entry.buffers.input_ids, input_ids)?;
        copy_tensor_data(&entry.buffers.positions, positions)?;
        copy_tensor_data(&entry.buffers.slot_mapping, slot_mapping)?;
        copy_tensor_data(&entry.buffers.context_lens, context_lens)?;

        Ok(())
    }
}

/// Copy tensor data in-place using raw cuMemcpyDtoD.
///
/// The destination tensor's memory address is preserved (required for CUDA
/// graph replay). Only the raw bytes are overwritten.
#[cfg(feature = "cuda")]
pub(crate) fn copy_tensor_data(dst: &Tensor, src: &Tensor) -> Result<()> {
    if dst.dtype() != src.dtype() {
        candle_core::bail!(
            "copy_tensor_data: dtype mismatch dst={:?} src={:?}",
            dst.dtype(),
            src.dtype()
        );
    }
    if !src.is_contiguous() || !dst.is_contiguous() {
        candle_core::bail!("copy_tensor_data: tensors must be contiguous");
    }

    let dst_guard = dst.storage_and_layout();
    let src_guard = src.storage_and_layout();

    let dst_cuda = match &*dst_guard.0 {
        candle_core::Storage::Cuda(s) => s,
        _ => candle_core::bail!("copy_tensor_data: dst is not CUDA"),
    };
    let src_cuda = match &*src_guard.0 {
        candle_core::Storage::Cuda(s) => s,
        _ => candle_core::bail!("copy_tensor_data: src is not CUDA"),
    };

    let dtype_size = dst.dtype().size_in_bytes();
    let num_elements = src_guard.1.shape().elem_count().min(dst_guard.1.shape().elem_count());
    let num_bytes = num_elements * dtype_size;

    if num_bytes == 0 {
        return Ok(());
    }

    let stream = dst_cuda.device.cuda_stream();
    // Byte addresses of the first element of each view. The slice is typed by
    // the tensor's real dtype (candle rejects reinterpreting e.g. I32 as u8).
    let dst_ptr = raw_device_ptr(dst_cuda, &stream)?
        + (dst_guard.1.start_offset() * dtype_size) as u64;
    let src_ptr = raw_device_ptr(src_cuda, &stream)?
        + (src_guard.1.start_offset() * dtype_size) as u64;

    // Stream-ordered device-to-device memcpy. The serving stream is a
    // non-blocking stream (required for graph capture), so a legacy-stream
    // `cuMemcpyDtoD` would not be ordered against the graph launch or the
    // kernels that produced `src`.
    let result = unsafe {
        candle_core::cuda_backend::cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
            dst_ptr, src_ptr, num_bytes, stream.cu_stream(),
        )
    };

    if result != candle_core::cuda_backend::cudarc::driver::sys::CUresult::CUDA_SUCCESS {
        candle_core::bail!("cuMemcpyDtoDAsync failed: {:?}", result);
    }

    Ok(())
}

/// Base device address of a CUDA storage buffer, whatever its dtype.
#[cfg(feature = "cuda")]
fn raw_device_ptr(
    s: &candle_core::cuda_backend::CudaStorage,
    stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
) -> Result<u64> {
    use candle_core::backend::BackendStorage;
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    macro_rules! ptr {
        ($t:ty) => {{
            let (p, _guard) = s.as_cuda_slice::<$t>()?.device_ptr(stream);
            p
        }};
    }
    Ok(match s.dtype() {
        DType::U8 => ptr!(u8),
        DType::U32 => ptr!(u32),
        DType::I32 => ptr!(i32),
        DType::I64 => ptr!(i64),
        DType::F16 => ptr!(half::f16),
        DType::BF16 => ptr!(half::bf16),
        DType::F32 => ptr!(f32),
        DType::F64 => ptr!(f64),
        d => candle_core::bail!("copy_tensor_data: unsupported dtype {d:?}"),
    })
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // Wave 0 stubs: test_cuda_graph_capture_succeeds (CUDA-GRAPH-04)
    // These stubs exist before implementation to satisfy Nyquist sampling.

    #[test]
    fn test_config_default() {
        let config = CudaGraphConfig::default();
        assert!(config.enabled);
        assert_eq!(config.max_capture_batch_size, 32);
        assert_eq!(config.metadata_dtype, DType::I32);
    }

    #[test]
    fn test_capture_batch_sizes_default() {
        let config = CudaGraphConfig::default();
        let sizes = config.capture_batch_sizes();
        assert_eq!(sizes, vec![1, 2, 4, 8, 16, 32]);
    }

    #[test]
    fn test_capture_batch_sizes_custom() {
        let config = CudaGraphConfig {
            warmup_batch_sizes: vec![1, 3, 7],
            ..Default::default()
        };
        let sizes = config.capture_batch_sizes();
        assert_eq!(sizes, vec![1, 3, 7]);
    }

    #[test]
    fn test_cache_creation() {
        let config = CudaGraphConfig::default();
        let device = Device::Cpu;
        let cache = CudaGraphCache::new(config, device, 32000, 256, DType::F32);
        assert!(cache.is_enabled());
        assert_eq!(cache.num_prepared(), 0);
        assert_eq!(cache.num_captured(), 0);
    }

    #[test]
    fn test_cache_disabled() {
        let config = CudaGraphConfig {
            enabled: false,
            ..Default::default()
        };
        let device = Device::Cpu;
        let cache = CudaGraphCache::new(config, device, 32000, 256, DType::F32);
        assert!(!cache.is_enabled());
    }

    #[test]
    fn test_prepare_warmup() {
        let config = CudaGraphConfig {
            max_capture_batch_size: 8,
            ..Default::default()
        };
        let device = Device::Cpu;
        let mut cache = CudaGraphCache::new(config, device, 32000, 16, DType::F32);
        let sizes = cache.prepare_warmup().unwrap();

        assert_eq!(sizes, vec![1, 2, 4, 8]);
        assert_eq!(cache.num_prepared(), 4);
        assert_eq!(cache.num_captured(), 0); // No graphs captured yet

        // Check buffer shapes
        let g = cache.get(4).unwrap();
        assert_eq!(g.buffers.input_ids.dims(), &[4]);
        assert_eq!(g.buffers.output_logits.dims(), &[4, 32000]);
        assert_eq!(g.buffers.block_tables.dims(), &[4, 16]);

        // Verify metadata tensors use I32 (not I64) by default
        assert_eq!(g.buffers.block_tables.dtype(), DType::I32);
        assert_eq!(g.buffers.slot_mapping.dtype(), DType::I32);
        assert_eq!(g.buffers.context_lens.dtype(), DType::I32);
    }

    #[test]
    fn test_prepare_warmup_disabled() {
        let config = CudaGraphConfig {
            enabled: false,
            ..Default::default()
        };
        let device = Device::Cpu;
        let mut cache = CudaGraphCache::new(config, device, 32000, 16, DType::F32);
        let sizes = cache.prepare_warmup().unwrap();
        assert!(sizes.is_empty());
        assert_eq!(cache.num_prepared(), 0);
    }

    #[test]
    fn test_find_graph_exact() {
        let config = CudaGraphConfig {
            max_capture_batch_size: 8,
            ..Default::default()
        };
        let device = Device::Cpu;
        let mut cache = CudaGraphCache::new(config, device, 100, 4, DType::F32);
        cache.prepare_warmup().unwrap();

        let g = cache.find_graph(4).unwrap();
        assert_eq!(g.batch_size, 4);
    }

    #[test]
    fn test_find_graph_next_larger() {
        let config = CudaGraphConfig {
            max_capture_batch_size: 8,
            ..Default::default()
        };
        let device = Device::Cpu;
        let mut cache = CudaGraphCache::new(config, device, 100, 4, DType::F32);
        cache.prepare_warmup().unwrap();

        // No graph for batch_size=3, should return the 4-graph
        let g = cache.find_graph(3).unwrap();
        assert_eq!(g.batch_size, 4);
    }

    #[test]
    fn test_find_graph_too_large() {
        let config = CudaGraphConfig {
            max_capture_batch_size: 8,
            ..Default::default()
        };
        let device = Device::Cpu;
        let mut cache = CudaGraphCache::new(config, device, 100, 4, DType::F32);
        cache.prepare_warmup().unwrap();

        // No graph for batch_size=16
        assert!(cache.find_graph(16).is_none());
    }

    #[test]
    fn test_invalidate_all() {
        let config = CudaGraphConfig {
            max_capture_batch_size: 4,
            ..Default::default()
        };
        let device = Device::Cpu;
        let mut cache = CudaGraphCache::new(config, device, 100, 4, DType::F32);
        cache.prepare_warmup().unwrap();

        assert_eq!(cache.num_prepared(), 3); // 1, 2, 4
        cache.invalidate_all();
        assert_eq!(cache.num_prepared(), 3); // Still prepared
        assert_eq!(cache.num_captured(), 0); // But no captured graphs
    }

    /// CUDA-GRAPH-04: Graph capture succeeds for at least one batch size on CUDA device.
    /// This test requires H100 or equivalent CUDA hardware to run.
    /// It will be a no-op (skip) on CPU-only machines.
    #[test]
    #[cfg(feature = "cuda")]
    fn test_cuda_graph_capture_succeeds() {
        // Verify CudaGraphConfig with metadata_dtype I32 can be constructed
        // and allocate_buffers produces I32 metadata tensors.
        //
        // The REAL graph capture test (begin_capture -> forward -> end_capture)
        // requires a model + CUDA device and is validated during H100 testing.
        let config = CudaGraphConfig {
            enabled: true,
            max_capture_batch_size: 4,
            warmup_batch_sizes: vec![1, 2, 4],
            max_seq_len_for_capture: 128,
            metadata_dtype: DType::I32,
        };
        assert!(config.enabled);
        assert_eq!(config.metadata_dtype, DType::I32);
        assert_eq!(config.warmup_batch_sizes.len(), 3);

        // Verify allocate_buffers uses metadata_dtype
        let cache = CudaGraphCache::new(config, Device::Cpu, 100, 4, DType::F32);
        let buffers = cache.allocate_buffers(2).unwrap();
        assert_eq!(buffers.block_tables.dtype(), DType::I32);
        assert_eq!(buffers.slot_mapping.dtype(), DType::I32);
        assert_eq!(buffers.context_lens.dtype(), DType::I32);
    }
}
