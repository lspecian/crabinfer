//! CUDA block copier for the host KV tier: async `cuMemcpy{DtoH,HtoD}Async` on the
//! serving stream, coalescing runs of consecutive block ids, refusing to enqueue while
//! the stream is capturing a graph.
//!
//! Filled by plan 16-03.
