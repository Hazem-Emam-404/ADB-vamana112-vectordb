# Vamana112 — Disk-Based 20M-Vector Semantic Search Engine

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pure NumPy](https://img.shields.io/badge/Implementation-Pure%20Python%20%2B%20NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Scale](https://img.shields.io/badge/Scale-20M%20Vectors%20(5.12%20GB)-blueviolet)](#problem-formulation--constraints)
[![Official Rank](https://img.shields.io/badge/Official%20Rank-4th%20%2F%2018%20Teams-brightgreen)](#official-unseen-test-set-evaluation)
[![Score](https://img.shields.io/badge/Final%20Score-52.784%20(7%2F7%20Targets)-success)](#official-unseen-test-set-evaluation)
[![Peak RAM](https://img.shields.io/badge/Peak%20Retrieval%20RAM-%E2%89%A4%2012%20MB%20(Zero%20Cache)-orange)](#memory-management--zero-cache-guarantees)

An on-disk Approximate Nearest Neighbor (ANN) vector search engine built **from scratch in pure Python and NumPy** (no FAISS, Annoy, HNSWlib, or C/C++ ANN extensions) to perform top-10 cosine similarity search over **20,000,000 64-dimensional sentence embeddings (5.12 GB)** under a strict **200 MB RAM budget**, **3.0 s/query latency cap**, and **zero cross-query caching**.

> **Key Highlights**
> - **Ranked 4th out of 18 teams** on the official blind evaluation benchmark with a final score of **52.784** (vs. **98.525** brute-force baseline), achieving **all 7/7 recall targets (0.75 → 0.99)** — a milestone reached by only 8 of 18 teams.
> - **6,961× to 98,024× lower per-query cost** than brute force on the official unseen test set (up to **116,416×** across 3,000 benchmark queries), reading only **46.5 KB – 756.5 KB** per query out of 5.12 GB (**> 6,700× I/O reduction** even at 0.99+ recall).
> - **≤ 12.0 MB peak retrieval RAM** (**6%** of the 200 MB limit) under strict cold-start, zero-caching execution via direct `os.pread` I/O and per-query memmap teardown.
> - **Smallest index footprint among the Top 4 submissions** (**3.70 GiB** across 8 fixed-row binary files) via 25-bit packed neighbor lists and 4-bit bitplane decomposition.
> - **7.9× – 19.1× cheaper than our clustering baseline** (2-Level IVF + 2-Stage Residual PQ), validated via controlled head-to-head ablation (**−11.066** score improvement).

---

## Table of Contents

1. [Problem Formulation & Constraints](#problem-formulation--constraints)
2. [System Architecture (Vamana112)](#system-architecture-vamana112)
3. [On-Disk Storage Layout & Out-of-Core Indexing](#on-disk-storage-layout--out-of-core-indexing)
4. [Experimental Results](#experimental-results)
   - [Official Unseen Test Set Evaluation](#official-unseen-test-set-evaluation)
   - [Robustness Across 6 Independent Benchmarks (3,000 Queries)](#robustness-across-6-independent-benchmarks-3000-queries)
   - [Per-Query I/O & Compute Cost Breakdown](#per-query-io--compute-cost-breakdown)
   - [Architectural Ablation: Vamana112 vs. 2-Level IVF-PQ2](#architectural-ablation-vamana112-vs-2-level-ivf-pq2)
5. [Memory Management & Zero-Cache Guarantees](#memory-management--zero-cache-guarantees)
6. [Repository Structure & Quick Start](#repository-structure--quick-start)
7. [Documentation & Credits](#documentation--credits)

---

## Problem Formulation & Constraints

Given $N = 20{,}000{,}000$ float32 embeddings ($d = 64$, 256 bytes/vector, 5.12 GB raw data from OpenSubtitles English sentence embeddings), retrieve the exact top-10 nearest neighbors by cosine similarity for unseen query sentences under the following systems constraints:

| Constraint | Requirement |
| :--- | :--- |
| **Peak Retrieval RAM** | $\le 200\text{ MB}$ (~4% of raw dataset size) |
| **Latency Limit** | $\le 3.0\text{ s/query}$ |
| **Caching Policy** | **Strict zero caching** — `__init__()` stores paths only; every query starts cold from disk and closes all handles before returning |
| **Implementation Stack** | Pure Python + NumPy/SciPy/scikit-learn only (**no** FAISS, Annoy, HNSWlib, or DBMS) |
| **Cost Model (Ranking Metric)** | $\text{cost} = B_{\text{read}} + \dfrac{100 \times B_{\text{dist}}}{256}$ &nbsp;(`bytes_read` and `dist_bytes`) |
| **Final Score (Lower is Better)** | Mean of $10\log_{10}(\text{cost}(T))$ over 7 fixed recall targets $T \in \lbrace 0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99 \rbrace$; missed targets incur brute-force penalty $7.12 \times 10^9$ ($98.525$) |

---

## System Architecture (Vamana112)

To avoid the high scan cost of inverted files at 0.98–0.99 recall, **Vamana112** combines a **3-layer navigable proximity graph (HNSW/Vamana)** with an **unbiased 1+1+2 bitplane quantization cascade** and **two-stage precision reranking**:

```mermaid
flowchart LR
    Q["Query (64-D float32)"] --> R["L2 Norm + RFWHT<br/>+ Query-Only LUTs (32 KiB)"]
    R --> U["Upper Graph Descent<br/>L2 (2K) → L1 (65K)<br/>2-bit scoring (16 B/vec)"]
    U --> L0["Layer-0 Vamana Beam Search<br/>20M Nodes, M0=32 (25-bit packed)<br/>Adaptive Prefix Reads + Early Stopping"]
    L0 --> C1["Bitplane Cascade<br/>b1 (8 B) → b2 (+8 B) → lo2 (+16 B)<br/>OLS De-Biased Filtering"]
    C1 --> I8["Stage 3a Rerank<br/>vecs.i8 (66 B/vec)<br/>Top 58–800 candidates"]
    I8 --> F32["Stage 3b Exact Rerank<br/>Raw float32 DB (256 B/vec)<br/>Top 18–80 survivors"]
    F32 --> OUT["Top-10 IDs<br/>(Deterministic Tie-Break)"]
```

### Core Engineering Innovations

1. **Orthonormal RFWHT Decorrelation (Zero Storage Overhead):**
   - All vectors and queries are L2-normalized (reducing cosine similarity to inner product) and rotated by a deterministic orthonormal Randomized Fast Walsh-Hadamard Transform (seed `2026`).
   - Spreads energy uniformly across all 64 dimensions ($\sigma = 1/\sqrt{64} = 0.125$), minimizing scalar quantization error without storing or reading a rotation matrix from disk.

2. **3-Layer Navigable Proximity Graph (`L2 → L1 → L0`) with 25-Bit Packed Adjacency:**
   - Upper layers (`L2`: 2,048 nodes; `L1`: 65,536 nodes; degree $M_{\text{upper}} = 16$) quickly route the query to the target neighborhood in a handful of hops before seeding the 20M-node Layer-0 Vamana graph ($M_0 = 32$).
   - Because $20{,}000{,}000 < 2^{25}$, Layer-0 neighbor IDs are bit-packed into **25 bits** (**100 bytes/node** instead of 128 bytes — a **21.9% I/O reduction**).
   - Neighbors are stored in pruned quality order, allowing **adaptive prefix reads** ($\lceil 25 \cdot m_{\text{read}} / 8 \rceil$ bytes, with $m_{\text{read}} \in [25, 32]$) so lower-recall queries avoid reading weak trailing edges.

3. **Unbiased 1+1+2 Bitplane Cascade:**
   - Each rotated vector is quantized to 4 bits/dimension ($\Delta = 0.335/\sqrt{64} = 0.041875$) and linearly decomposed into three exact additive bitplanes:

     $$
     (q_j - 7.5)\Delta = (2b_{3,j}-1)(4\Delta) + (2b_{2,j}-1)(2\Delta) + (l_j - 1.5)\Delta
     $$

   - Stored across three separate files (`vecs.b1`: 8 B, `vecs.b2`: 8 B, `vecs.lo2`: 16 B) and scored via **32 KiB of query-only lookup tables** (zero codebook disk reads).
   - Unvisited neighbors are filtered progressively: `b1` rejects the majority of non-competitive candidates after reading just **8 bytes**, passing only survivors to `b2` (+8 B) and `lo2` (+16 B). Regression de-biasing slopes ($\alpha_1 = 0.923$, $\alpha_2 = 1.017$) correct projection shrinkage while preserving high recall.

4. **Adaptive Early Stopping & Two-Stage Precision Reranking:**
   - Batched beam traversal combines warmup stabilization with dynamic score-gap (`gap_delta`) and stale-hop (`patience`) termination.
   - Final Layer-0 candidates are refined with compact 66-byte `int8` vectors (`vecs.i8`: 64 `int8` + 1 `float16` scale) before exact cosine scoring on only **18–80 raw `float32` vectors** (256 B each) with deterministic lowest-ID tie-breaking (`np.lexsort`).

---

## On-Disk Storage Layout & Out-of-Core Indexing

### Index File Layout (`vamana112_index/`)

Every file uses fixed-size rows enabling $O(1)$ byte-offset addressing without any in-memory offset tables:

| File | Row Format | Rows | Row Size | Total Size |
| :--- | :--- | ---: | ---: | ---: |
| `vecs.b1` | 64-bit MSB bitplane (`uint8[8]`) | 20,000,000 | 8 B | 152.59 MiB |
| `vecs.b2` | 64-bit 2nd bitplane (`uint8[8]`) | 20,000,000 | 8 B | 152.59 MiB |
| `vecs.lo2` | 64 × 2-bit lower plane (`uint8[16]`) | 20,000,000 | 16 B | 305.18 MiB |
| `vecs.i8` | 64 `int8` + 1 `float16` scale | 20,000,000 | 66 B | 1,258.85 MiB |
| `graph_l0.p25` | 32 × 25-bit packed neighbor IDs (`uint8[100]`) | 20,000,000 | 100 B | 1,907.35 MiB |
| `graph_l1.u32` | `down_idx`, `global_id`, 16 local + 16 global IDs | 65,536 | 136 B | 8.50 MiB |
| `graph_l2.u32` | `down_idx`, `global_id`, 16 local + 16 global IDs | 2,048 | 136 B | 0.27 MiB |
| `meta.u32` | `[ep_l2_loc, ep_glob, M0, M_upper]` | 1 | 16 B | 16 B |
| **Total** | **8 flat binary files** | — | — | **3,785.32 MiB (3.70 GiB)** |

### 5-Stage Checkpointed Build Pipeline

To construct a 20M-node Vamana graph in pure NumPy without exceeding workstation/Colab RAM, [`build_20m_vamana112.py`](./build_20m_vamana112.py) runs an out-of-core partition-and-merge pipeline (**~2.5 GB peak build RAM**):

1. **Streaming Vector Encoding (~130 MiB RAM):** Streams 5.12 GB in 200K-vector chunks, applies RFWHT, and writes `vecs.b1`, `vecs.b2`, `vecs.lo2`, and `vecs.i8`.
2. **Upper-Layer Construction (< 150 MiB RAM):** Builds exact all-pairs `L2` (2,048 nodes) and Vamana `L1` (65,536 nodes).
3. **Overlapping Shard Partitioning (~150 MiB RAM):** Trains $P = 32$ spherical $k$-means centroids and assigns each vector to its **top-2 nearest shards**, creating intentional boundary overlap so cross-cluster navigation paths remain connected.
4. **Parallel Per-Shard Vamana Construction (~1.5–2.5 GB RAM/shard):** Builds each ~1.25M-node shard ($M_{\text{shard}} = 24$) via overlapped 2-level spherical $k$-means seeding, batched NN-Descent refinement, bitmask-accelerated Vamana `RobustPrune` ($\alpha = 1.1 \to 1.2$), and batched Vamana search passes (~4.5–5 hours wall-clock across 4 parallel sessions).
5. **Global Merge & 25-Bit Packing (~2.0 GB RAM):** Collects the 48 global candidates per node from the 32 shard checkpoints, dequantizes `vecs.i8` on the fly in batches of 2,048, runs final `RobustPrune` ($\alpha = 1.2$) down to $M_0 = 32$, and packs directly into `graph_l0.p25`.

---

## Experimental Results

### Official Unseen Test Set Evaluation

Evaluated by the course automated grading harness on **500 unseen queries** against the full 20M-vector database (Team 7):

- **Official Leaderboard Rank:** **4th / 18 teams**
- **Official Final Score:** **`52.784`** (Brute-force baseline: `98.525`)
- **Recall Targets Met:** **7 / 7** *(only 8 of 18 teams satisfied all 7 targets including 0.99)*
- **Disk Footprint:** **3,785.3 MiB (3.70 GiB)** *(smallest index among the Top 4 teams: 6.04 GB, 5.57 GB, 4.39 GB, **3.79 GB**)*

| Recall Target | Served By (`ef_search`) | Achieved Recall@10 | Cost / Query | $10\log_{10}(\text{cost})$ | Cost Reduction vs. Brute Force |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.75** | `400`\* | 0.8112 | 72,635 | 48.611 | **98,024×** |
| **0.80** | `400` | 0.8112 | 72,635 | 48.611 | **98,024×** |
| **0.85** | `680` | 0.8576 | 98,352 | 49.928 | **72,393×** |
| **0.90** | `1050` | 0.9090 | 129,903 | 51.136 | **54,810×** |
| **0.95** | `2750` | 0.9584 | 248,398 | 53.951 | **28,664×** |
| **0.98** | `5600` | 0.9848 | 518,905 | 57.151 | **13,721×** |
| **0.99** | `12200` | 0.9918 | 1,022,776 | 60.098 | **6,961×** |
| **Overall** | **7 / 7 Reached** | **0.811 – 0.992** | — | **52.784** | **6,961× – 98,024×** |

*\*Note: On the official test harness, Run 1 (`ef_search = 280`) achieved `0.7656` recall, but 1 of 500 queries hit the 3.0 s cold-start timeout; Target `0.75` was therefore fulfilled by Run 2 (`ef_search = 400`). Runs 2–7 completed with 0 timeouts and 0 errors.*

---

### Robustness Across 6 Independent Benchmarks (3,000 Queries)

To prevent overfitting hyperparameters to a single query split, we evaluated Vamana112 across **6 independent 500-query test sets** (`test_1234` through `test_6666`, 3,000 unseen queries total). All 42 runs passed both the 200 MB RAM and 3.0 s/query caps:

- **Best Single-Set Score (`test_3333`):** **`52.434`** (7/7 targets)
- **6-Set Average Curve Score:** **`52.567`** (5-set 7/7 mean: **`52.630`**, range ±0.11)

| Knob (`ef_search`) | Target | Mean Recall@10 (± std) | Mean Cost / Query | $10\log_{10}(\text{cost})$ | Peak RAM Mean (Max) | Latency Mean (Max) |
| :---: | :---: | :---: | ---: | :---: | :---: | :---: |
| `280` | 0.75 | 0.7682 ± 0.0146 | 61,160 | 47.865 | 1.5 MB (1.9 MB) | 0.257 s (0.307 s) |
| `400` | 0.80 | 0.8149 ± 0.0096 | 71,613 | 48.550 | 0.9 MB (1.1 MB) | 0.225 s (0.252 s) |
| `680` | 0.85 | 0.8669 ± 0.0072 | 96,445 | 49.843 | 1.2 MB (1.2 MB) | 0.246 s (0.260 s) |
| `1050` | 0.90 | 0.9127 ± 0.0093 | 126,756 | 51.030 | 1.4 MB (1.5 MB) | 0.329 s (0.342 s) |
| `2750` | 0.95 | 0.9594 ± 0.0076 | 241,403 | 53.827 | 3.9 MB (4.1 MB) | 0.560 s (0.587 s) |
| `5600` | 0.98 | 0.9832 ± 0.0025 | 496,222 | 56.957 | 5.4 MB (6.2 MB) | 1.050 s (1.079 s) |
| `12200` | 0.99 | 0.9919 ± 0.0013 | 976,371 | 59.896 | 11.7 MB (12.0 MB) | 2.193 s (2.315 s) |

---

### Per-Query I/O & Compute Cost Breakdown

Averaged across all 3,000 benchmark queries, I/O accounts for ~76–77.5% of total cost and distance computation for ~22.5–24%:

| Component (Bytes / Query) | Low (`ef=280`, R≈0.77) | Mid (`ef=1050`, R≈0.91) | High (`ef=12200`, R≈0.99) |
| :--- | ---: | ---: | ---: |
| Metadata (`meta.u32`) | 16 B | 16 B | 16 B |
| Graph adjacency (`L2` + `L1` + `L0` prefix) | 9,095 B | 22,839 B | 193,728 B |
| Bitplane cascade (`b1` + `b2` + `lo2`) | 28,992 B | 60,429 B | 489,508 B |
| Stage 3a `int8` rerank ($r_{\text{i8}} \times 66\text{ B}$) | 3,828 B (58 vecs) | 8,910 B (135 vecs) | 52,800 B (800 vecs) |
| Stage 3b exact `float32` rerank ($r_{\text{f32}} \times 256\text{ B}$) | 4,608 B (18 vecs) | 5,376 B (21 vecs) | 20,480 B (80 vecs) |
| **Total `bytes_read` / Query** | **46.5 KB** | **97.6 KB** | **756.5 KB** |
| **Total `dist_bytes` / Query** | **37.4 KB** | **74.7 KB** | **562.8 KB** |
| **Total Cost / Query** | **61,160** | **126,756** | **976,371** |

---

### Architectural Ablation: Vamana112 vs. 2-Level IVF-PQ2

Before selecting Vamana112, we also designed and evaluated a complete clustering-based engine (**2-Level IVF + 2-Stage Residual PQ**: $K_1 = 256 \to K_2 = 16{,}384$, 8-byte PQ8x8 coarse scan → 16-byte PQ16x4 refinement → exact float32 rerank, 535.23 MiB on disk). Head-to-head results on `test_1234` (500 queries):

| Recall Target | Vamana112 Recall | Vamana112 Cost / Q | 2-Level IVF-PQ2 Recall | 2-Level IVF-PQ2 Cost / Q | Cost Speedup (IVF / Vamana) |
| :---: | :---: | ---: | :---: | ---: | :---: |
| **0.75** | 0.7656 | 61,830 | 0.7592 | 488,640 | **7.9×** |
| **0.80** | 0.8112 | 72,635 | 0.8032 | 642,668 | **8.8×** |
| **0.85** | 0.8576 | 98,352 | 0.8610 | 1,077,483 | **11.0×** |
| **0.90** | 0.9090 | 129,903 | 0.9110 | 1,710,978 | **13.2×** |
| **0.95** | 0.9580 | 248,398 | 0.9572 | 3,924,544 | **15.8×** |
| **0.98** | 0.9844 | 518,905 | 0.9836 | 9,911,994 | **19.1×** |
| **0.99** | 0.9914 | 1,022,776 | 0.9924 | 18,723,148 | **18.3×** |
| **Final Score** | **7 / 7** | **52.684** | **7 / 7** | **63.750** | **−11.066 pts** |

**Key Trade-Off Insight:** While 2-Level IVF-PQ2 has a smaller disk footprint (535 MiB vs. 3.70 GiB) and 1.6×–3.5× faster wall-clock latency due to sequential NumPy cluster scans, reaching 0.98–0.99 recall forces it to scan hundreds of thousands of PQ codes and 680–1,150 raw float32 vectors. Vamana112 traverses the local proximity graph directly and needs only **60–80 exact float32 reads**, reducing total cost by **up to 19.1×**.

---

## Memory Management & Zero-Cache Guarantees

Peak retrieval RAM stays between **0.6 MB and 12.0 MB** (≤ 6% of the 200 MB cap) through four deliberate systems choices:

1. **Zero Persistent State:** `VecDB.__init__()` stores only path strings; zero arrays, centroids, graphs, or file handles persist on `self` or module scope across calls.
2. **Direct Unbuffered I/O (`os.pread`) for Multi-GB Files:** Large files (`OpenSubtitles_en_20M_emb_64.dat`, `graph_l0.p25`, `vecs.i8`, `graph_l1.u32`, `graph_l2.u32`) are opened with `os.open(..., os.O_RDONLY)` and read via exact byte-range `os.pread()` calls rather than `np.memmap`, avoiding 4 KB virtual-memory page-fault RSS bloat.
3. **Explicit Resource Teardown:** The compact bitplane memmaps (`vecs.b1`, `vecs.b2`, `vecs.lo2`) are opened fresh inside `retrieve_one()` and explicitly unmapped (`mm._mmap.close()`) alongside `os.close()` inside a `finally:` block before every query returns.
4. **Bounded Per-Query Buffers:** Even at `ef_search = 12200`, lookup tables take **32 KiB**, `int8` rerank buffers ≤ **51.6 KiB**, and `float32` rerank buffers ≤ **20.0 KiB**.

---

## Repository Structure & Quick Start

```text
ADB-vamana112-vectordb/
├── vec_db.py                # Zero-cache VecDB retrieval engine (3-layer Vamana + 1+1+2 cascade)
├── build_20m_vamana112.py   # 5-stage checkpointed out-of-core 20M graph builder
├── vamana112_index/         # 8 binary index files (~3.70 GiB, tracked via Git LFS)
├── Design_Document.pdf      # Complete technical report, derivations & benchmarks
├── requirements.txt         # Runtime dependencies (numpy)
└── README.md
```

### 1. Installation & Index Pull

Requires **Python 3.10+** and [Git LFS](https://git-lfs.com/).

```bash
git clone https://github.com/Hazem-Emam-404/ADB-vamana112-vectordb.git
cd ADB-vamana112-vectordb
git lfs pull
pip install -r requirements.txt
```

*(Runtime dependencies: `numpy` only. Ensure `vamana112_index/` resides in the same directory as `vec_db.py`.)*

### 2. Python Interface

```python
from vec_db import VecDB

# Load existing on-disk index (zero data loaded in __init__)
db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)

# Retrieve top-10 neighbors for a batch of (Q, 64) float32 queries
results, bytes_read, dist_bytes = db.retrieve(queries, ef_search=1050, top_k=10)
```

### 3. Recommended Operating Points (`ef_search`)

`ef_search` controls the Layer-0 beam width and smoothly scales patience, score-gap tolerance, prefix neighbor reads ($m_{\text{read}}$), upper-layer seeding, and `int8`/`float32` reranking depth:

```text
7 Tuned Knob Values: 280, 400, 680, 1050, 2750, 5600, 12200
```

---

## Documentation & Credits

- **Technical Design Document:** Full mathematical derivations, bit-packing layout, cost-accounting proofs, and experimental tables are detailed in [`Design_Document.pdf`](./Design_Document.pdf).
- **Course:** Advanced Database Systems — Computer Engineering Department, Faculty of Engineering, Cairo University (Fall 2026).
- **Authors (Team 7):** Hazem Ahmed, Ahmed Hazem, Mohamed Ayman, Hossam Mohamed.
