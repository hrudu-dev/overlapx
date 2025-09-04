# 🚀 OverlapX  

**Optimizing Multi-GPU Kernels with Overlapped Communication and Computation**  
*AMD Developer Challenge 2025 – Distributed Inference Kernels*  

---

## 📖 Overview  

**OverlapX** is a high-performance kernel optimization project designed for the **AMD Developer Challenge 2025**.  
The project explores **multi-GPU distributed inference kernels** on AMD Instinct™ GPUs, targeting:  

- **All-to-All kernel** (Single node, 8 GPU)  
- **GEMM + Reducescatter kernel** (Single node, 8 GPU)  
- **Allgather + GEMM kernel** (Single node, 8 GPU)  

The core philosophy of OverlapX is **communication–computation overlap** — ensuring GPUs never sit idle by overlapping data transfers with computation. By using **double-buffering, HIP streams, tiling, and bandwidth-aware layouts**, OverlapX aims to achieve near-roofline performance on all kernels.  

---

## 🎯 Goals  

- Minimize synchronization stalls and idle GPU cycles.  
- Exploit **asynchronous streams** for parallel execution of compute and communication.  
- Design **pipelined communication strategies** for continuous GPU utilization.  
- Approach theoretical roofline performance for each kernel workload.  

---

## 🧩 Key Techniques  

### 1. All-to-All Kernel  
- Tensor is **partitioned into tiles**.  
- **Pipelined transfer + compute** → while one tile transfers via RCCL/peer-to-peer, another is processed.  
- Reduced latency from synchronization stalls.  

### 2. GEMM + Reducescatter Kernel  
- **Multi-stream execution** for simultaneous compute + communication.  
- **Double-buffering** to alternate partial results across buffers.  
- Overlap ensures no waiting cycles between GEMM and reducescatter.  

### 3. Allgather + GEMM Kernel  
- **Communication-computation overlap** → Allgather initiated early while GEMM runs on available data.  
- Inputs are pre-fetched in parallel, hiding network latency.  
- Ensures readiness of tensors for continuous GEMM execution.  

---

## ⚙️ Technical Stack  

- **ROCm** – AMD’s GPU compute platform  
- **HIP** – GPU programming model  
- **RCCL** – Collective communication library for AMD GPUs  
- **Multi-stream & asynchronous execution**  
- **Double-buffering + Tiling strategies**  

---

## 📊 Performance Vision  

| Kernel Task                | Optimization Focus               | Goal |
|-----------------------------|----------------------------------|------|
| All-to-All                  | Pipelined tiling + overlap       | Hide communication latency |
| GEMM + Reducescatter        | Multi-stream + double-buffering  | Continuous execution |
| Allgather + GEMM            | Overlap allgather + GEMM compute | Max GPU utilization |  

> Final scoring is based on **speedup vs. baseline reference** and proximity to the **roofline performance** published by AMD.  

---

## 🌌 Why "OverlapX"?  

The **X** symbolizes:  
- **Cross-GPU overlap** → merging communication and computation.  
- **Exponential efficiency** → leveraging optimization beyond linear gains.  
- **Crossover point** → where kernels move closer to the roofline.  

OverlapX represents the idea of **scaling AI efficiently across clusters**, enabling faster training and inference for **large language models (LLMs)**, recommender systems, and other HPC workloads.  

---

## 📂 Repository Structure  

overlapx/
**Optimizing Multi-GPU Kernels with Overlapped Communication and Computation**  
│ ├── gemm_reducescatter/
│ ├── allgather_gemm/
│
│── benchmarks/
│ ├── configs/
│ └── results/
│
│── scripts/
│ ├── run.sh
│ ├── profiling.sh
│ └── analysis.py
│
│── docs/
│ ├── design.md
│ ├── performance_notes.md
│
└── README.md


---

## 🚀 Future Applications  

While built for AMD’s challenge, OverlapX techniques can extend to:  
- **LLM inference & training pipelines** (e.g., GPT, LLaMA, Falcon)  
- **Multi-modal AI workloads** (vision-language models)  
- **HPC workloads** (scientific simulations, genomics, fluid dynamics)  
- **Edge AI clusters** where bandwidth efficiency is critical  

---

## 👤 Author  

**Hrudu Shibu**  
- GitHub: [hrudu-dev](https://github.com/hrudu-dev)  
- Discord: `hrudu_dev`  
- Bengaluru, India  

---

## 📜 License  

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.  

---

✨ *Project OverlapX: Eliminating idle cycles, maximizing GPU performance.*  
