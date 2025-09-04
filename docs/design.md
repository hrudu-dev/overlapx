# OverlapX: Kernel Optimization Project for AMD Developer Challenge 2025

OverlapX is a kernel optimization project built for the AMD Developer Challenge 2025, focused on pushing the boundaries of multi-GPU performance for distributed inference workloads. The project explores how communication–computation overlap can eliminate idle GPU cycles and bring execution closer to the theoretical roofline on AMD Instinct™ GPUs.

## Key Techniques
- **Asynchronous HIP Streams**: Enable concurrent execution of data transfers and kernel computations.
- **Double-buffering & Tiling**: Allow pipelined processing and efficient memory usage.
- **RCCL-based Collective Communication**: Leverage high-performance collectives for multi-GPU data movement.

## Kernel Pipelines
- **All-to-All**: Tensors are tiled and processed with a pipelined communication strategy to reduce synchronization stalls.
- **GEMM + Reducescatter**: Partial matrix multiplications are computed while earlier outputs are simultaneously reduced and scattered using multi-stream execution.
- **Allgather + GEMM**: Computation is overlapped with communication by initiating allgather operations early and prefetching inputs, effectively hiding network latency.

## Impact
These optimizations not only target the competition’s scoring metrics but also have real-world impact: scaling large language model (LLM) training and inference, accelerating HPC simulations, and improving efficiency in distributed AI systems.

OverlapX aims to demonstrate that thoughtful kernel design with overlap techniques can bridge the gap between baseline implementations and true peak hardware performance.
