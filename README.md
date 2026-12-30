# Vamana112 — Disk-Based 20M-Vector Semantic Search Engine

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pure NumPy](https://img.shields.io/badge/Implementation-Pure%20Python%20%2B%20NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Scale](https://img.shields.io/badge/Scale-20M%20Vectors%20(5.12%20GB)-blueviolet)](#what-this-project-solves)
[![Official Rank](https://img.shields.io/badge/Official%20Rank-4th%20%2F%2018%20Teams-brightgreen)](#official-unseen-test-results)
[![Score](https://img.shields.io/badge/Final%20Score-52.784%20(7%2F7%20Targets)-success)](#official-unseen-test-results)
[![Peak RAM](https://img.shields.io/badge/Peak%20Retrieval%20RAM-%E2%89%A4%2012%20MB%20(Zero%20Cache)-orange)](#how-we-keep-ram-under-12-mb-zero-cache)

An on-disk Approximate Nearest Neighbor (ANN) vector search engine built **from scratch in pure Python and NumPy** (no FAISS, Annoy, HNSWlib, or C/C++ search libraries). It finds the top-10 most similar vectors across **20,000,000 sentence embeddings (5.12 GB)** while using **less than 12 MB of RAM**, running in **under 3 seconds per query**, and keeping **zero cache** between queries.

<p align="center">
  <img src="./assets/vamana112_flow.svg" alt="Vamana112 Live Query Pipeline: Hybrid HNSW + Vamana Graph and 1+1+2 Bitplane Cascade" width="100%" />
</p>

> **Key Highlights**
> - **Custom Hybrid Design (HNSW Layers + Vamana + 1+1+2 Bitplanes):** Combines fast HNSW-style upper layers (`L2 → L1`) with a disk-packed 20M Layer-0 Vamana graph and progressive 4-bit filtering.
> - **Ranked 4th out of 18 teams** on the official unseen test set with a score of **52.784** (brute force = **98.525**), hitting **all 7/7 recall targets (0.75 to 0.99)** — achieved by only 8 of 18 teams.
> - **6,961× to 98,024× lower query cost** than brute force on the official test set (up to **116,416×** across 3,000 benchmark queries), reading only **46.5 KB – 756.5 KB** per query out of 5.12 GB.
> - **≤ 12.0 MB peak RAM** (**6%** of the 200 MB limit) with strict zero caching — every query reads fresh from disk and closes all files when done.
> - **Smallest index among the Top 4 teams** (**3.70 GiB** across 8 binary files) and **7.9× – 19.1× cheaper** than our own 2-Level IVF-PQ2 baseline.

---

## Table of Contents

1. [What This Project Solves](#what-this-project-solves)
2. [System Architecture (Vamana112)](#system-architecture-vamana112)
   - [Our Hybrid Approach: Combining HNSW Layers with Vamana](#our-hybrid-approach-combining-hnsw-layers-with-vamana)
   - [How a Query Runs (Step by Step)](#how-a-query-runs-step-by-step)
3. [On-Disk Index Layout & Build Pipeline](#on-disk-index-layout--build-pipeline)
4. [Results & Benchmarks](#results--benchmarks)
   - [Official Unseen Test Results](#official-unseen-test-results)
   - [Stability Across 6 Test Sets (3,000 Queries)](#stability-across-6-test-sets-3000-queries)
   - [Bytes Read per Query Breakdown](#bytes-read-per-query-breakdown)
   - [Comparison Against Our 2-Level IVF-PQ2 Baseline](#comparison-against-our-2-level-ivf-pq2-baseline)
5. [How We Keep RAM Under 12 MB (Zero Cache)](#how-we-keep-ram-under-12-mb-zero-cache)
6. [Repository Structure & Quick Start](#repository-structure--quick-start)
7. [Documentation & Team](#documentation--team)

---

## What This Project Solves

The database holds $N = 20{,}000{,}000$ float32 sentence embeddings ($d = 64$, 256 bytes each, **5.12 GB** total). Scanning the whole file for every query is too slow and blows the memory limit. Our goal is to return the top-10 nearest neighbors by cosine similarity under strict database-systems rules:

| Rule | Limit / Definition |
| :--- | :--- |
| **Peak RAM During Search** | $\le 200\text{ MB}$ (~4% of the raw data size) |
| **Time per Query** | $\le 3.0\text{ seconds}$ |
| **No Caching** | `__init__()` only stores file paths; every query starts cold from disk and keeps nothing in memory for the next query |
| **Allowed Libraries** | Pure Python + NumPy/SciPy/scikit-learn only (**no** FAISS, Annoy, HNSWlib, or DBMS) |
| **Cost Formula** | $\text{cost} = B_{\text{read}} + \dfrac{100 \times B_{\text{dist}}}{256}$ &nbsp;(`bytes_read` and `dist_bytes`) |
| **Final Score (Lower is Better)** | Average of $10\log_{10}(\text{cost}(T))$ across 7 recall targets $T \in \lbrace 0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99 \rbrace$; missing a target adds brute-force penalty $7.12 \times 10^9$ ($98.525$) |

---

## System Architecture (Vamana112)

<p align="center">
  <img src="./assets/architecture.svg" alt="Vamana112 System Architecture (Square Diagram)" width="680" />
</p>

### Our Hybrid Approach: Combining HNSW Layers with Vamana

A key part of our design is combining **HNSW-style multi-layer navigation** with a **disk-based Vamana graph** and **progressive bitplane filtering**:

- **Why not plain Vamana alone?** Standard Vamana (DiskANN) uses a single flat graph and starts every search from one global entry node (the medoid). Walking across 20M vectors from a single point takes extra hops and disk reads just to reach the query's neighborhood.
- **Why not plain HNSW alone?** Standard HNSW is usually designed for RAM, uses uncompressed vectors, and lacks Vamana's angular diversity pruning (`RobustPrune`) and disk-friendly fixed-size layouts.
- **What we built instead (`Vamana112`):**
  1. **HNSW Upper Layers Built with Vamana Pruning (`L2 → L1`):** We added two tiny upper layers — `L2` (2,048 nodes, 0.27 MiB) and `L1` (65,536 nodes, 8.50 MiB), each with degree 16. They act like express highways: a query jumps quickly from `L2` to `L1` and drops directly into the right area of the 20M dataset using only a few small reads.
  2. **Disk-Packed Layer-0 Vamana Graph (`L0`):** Once in the right area, the search switches to our full 20M Vamana graph ($M_0 = 32$, pruned with $\alpha = 1.2$ for strong angular coverage). Since $20{,}000{,}000 < 2^{25}$, we pack each neighbor ID into **25 bits** instead of 32 bits (**100 bytes/node**, saving ~22% I/O). Because neighbors are sorted by quality, low-recall queries only read the first $m_{\text{read}} \in [25, 32]$ neighbors (prefix reads).
  3. **1 + 1 + 2 Progressive Bitplane Filter:** Instead of reading full vectors for every graph neighbor, we split 4-bit compressed vectors into three files: `b1` (8 B), `b2` (+8 B), and `lo2` (+16 B). Most bad neighbors are thrown away after reading just **8 bytes** (`b1`), so we rarely pay for `b2` or `lo2`.

### How a Query Runs (Step by Step)

1. **Normalize, Rotate & Build Tiny Lookup Tables (0 bytes read):**
   - We L2-normalize the query (so cosine similarity becomes a dot product) and apply a fixed Randomized Fast Walsh-Hadamard Transform (RFWHT, seed `2026`). This spreads values evenly across all 64 dimensions ($\sigma = 0.125$) for better compression without storing any rotation matrix on disk.
   - From the rotated query alone, we build 3 small lookup tables in RAM (**32 KiB total**).

2. **Fast Upper-Layer Descent (`L2 → L1`):**
   - Starting from the `L2` entry point, we run a quick beam search on `L2`, pass the best 1–4 nodes into `L1`, and pick the best 1–12 seed nodes to enter Layer 0. Upper layers use cheap 2-bit scoring (`b1 + b2`, 16 B/vec).

3. **Layer-0 Vamana Search + `1 + 1 + 2` Bitplane Cascade:**
   - Each rotated vector is compressed to 4 bits per dimension ($\Delta = 0.335/\sqrt{64} = 0.041875$) and split into three exact additive parts:

     $$
     (q_j - 7.5)\Delta = (2b_{3,j}-1)(4\Delta) + (2b_{2,j}-1)(2\Delta) + (l_j - 1.5)\Delta
     $$

   - For every unvisited neighbor, we check `vecs.b1` (8 B) first using a de-biased threshold ($\alpha_1 = 0.923$). Only survivors read `vecs.b2` (+8 B, $\alpha_2 = 1.017$), and only top survivors read `vecs.lo2` (+16 B) to get the exact 4-bit score.
   - Adaptive early stopping (`patience` and `gap_delta`) halts the search automatically once results stop improving.

4. **Two-Stage Reranking (`int8` → Exact `float32`):**
   - Top Layer-0 candidates (58–800 IDs) are rescored with compact **66-byte `int8`** vectors (`vecs.i8`).
   - Only the final **18–80 survivors** are read from the raw 5.12 GB `float32` file (256 B each) for exact cosine similarity and tie-broken ranking (`np.lexsort`).

---

## On-Disk Index Layout & Build Pipeline

### Index Files (`vamana112_index/`)

Every file has a fixed row size, so we can jump straight to any vector ID in $O(1)$ time without keeping an offset table in RAM:

| File | What It Stores | Rows | Row Size | Total Size |
| :--- | :--- | ---: | ---: | ---: |
| `vecs.b1` | 1st bitplane (MSB, `uint8[8]`) | 20,000,000 | 8 B | 152.59 MiB |
| `vecs.b2` | 2nd bitplane (`uint8[8]`) | 20,000,000 | 8 B | 152.59 MiB |
| `vecs.lo2` | Lower 2 bits (`uint8[16]`) | 20,000,000 | 16 B | 305.18 MiB |
| `vecs.i8` | 64 `int8` values + 1 `float16` scale | 20,000,000 | 66 B | 1,258.85 MiB |
| `graph_l0.p25` | 32 neighbor IDs packed in 25 bits each | 20,000,000 | 100 B | 1,907.35 MiB |
| `graph_l1.u32` | `L1` links (`down_idx`, `global_id`, 16 local + 16 global IDs) | 65,536 | 136 B | 8.50 MiB |
| `graph_l2.u32` | `L2` links (`down_idx`, `global_id`, 16 local + 16 global IDs) | 2,048 | 136 B | 0.27 MiB |
| `meta.u32` | Entry point & graph degree metadata | 1 | 16 B | 16 B |
| **Total** | **8 flat binary files** | — | — | **3,785.32 MiB (3.70 GiB)** |

### 5-Stage Checkpointed Build Pipeline

Building a 20M-node graph in pure NumPy cannot fit all raw vectors in standard RAM at once. [`build_20m_vamana112.py`](./build_20m_vamana112.py) solves this in 5 resumable stages using **~2.5 GB peak build RAM**:

1. **Encode Vectors (~130 MiB RAM):** Stream the 5.12 GB file in 200K chunks, rotate with RFWHT, and write `vecs.b1`, `vecs.b2`, `vecs.lo2`, and `vecs.i8`.
2. **Build Upper Layers (< 150 MiB RAM):** Build exact `L2` (2,048 nodes) and Vamana `L1` (65,536 nodes).
3. **Overlapping Shards (~150 MiB RAM):** Split the 20M vectors into $P = 32$ spherical $k$-means shards and assign each vector to its **top-2 nearest shards**. This overlap keeps neighboring clusters well connected after merging.
4. **Build Each Shard (~1.5–2.5 GB RAM/shard):** Build a Vamana graph ($M_{\text{shard}} = 24$) on each ~1.25M-node shard using 2-level $k$-means seeding, batched NN-Descent, and bitmask `RobustPrune` ($\alpha = 1.1 \to 1.2$). Shards run independently (~4.5–5 hours total across 4 parallel Colab sessions).
5. **Global Merge & 25-Bit Packing (~2.0 GB RAM):** Combine the 48 candidates per node from the 32 shards, use `vecs.i8` in batches of 2,048 to run final `RobustPrune` ($\alpha = 1.2$) down to $M_0 = 32$, and pack directly into `graph_l0.p25`.

---

## Results & Benchmarks

### Official Unseen Test Results

Tested by the course automated grading script on **500 unseen queries** over all 20M vectors (Team 7):

- **Official Rank:** **4th / 18 teams**
- **Official Final Score:** **`52.784`** (Brute force: `98.525`)
- **Recall Targets Hit:** **7 / 7** *(only 8 of 18 teams reached all 7 targets including 0.99)*
- **Index Size:** **3,785.3 MiB (3.70 GiB)** *(smallest index among the Top 4 teams: 6.04 GB, 5.57 GB, 4.39 GB, **3.79 GB**)*

| Recall Target | Knob Used (`ef_search`) | Recall@10 | Cost / Query | $10\log_{10}(\text{cost})$ | Cheaper vs. Brute Force |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.75** | `400`\* | 0.8112 | 72,635 | 48.611 | **98,024×** |
| **0.80** | `400` | 0.8112 | 72,635 | 48.611 | **98,024×** |
| **0.85** | `680` | 0.8576 | 98,352 | 49.928 | **72,393×** |
| **0.90** | `1050` | 0.9090 | 129,903 | 51.136 | **54,810×** |
| **0.95** | `2750` | 0.9584 | 248,398 | 53.951 | **28,664×** |
| **0.98** | `5600` | 0.9848 | 518,905 | 57.151 | **13,721×** |
| **0.99** | `12200` | 0.9918 | 1,022,776 | 60.098 | **6,961×** |
| **Overall** | **7 / 7 Reached** | **0.811 – 0.992** | — | **52.784** | **6,961× – 98,024×** |

*\*Note: On the official grading machine, Run 1 (`ef_search = 280`) reached `0.7656` recall, but 1 of 500 queries hit the 3.0 s cold-start timeout, so Target `0.75` automatically used Run 2 (`ef_search = 400`). Runs 2–7 finished with 0 timeouts and 0 errors.*

---

### Stability Across 6 Test Sets (3,000 Queries)

To make sure our knobs generalize well and are not tuned to just one query set, we tested Vamana112 on **6 separate 500-query sets** (`test_1234` to `test_6666`, 3,000 queries total). Every single run passed both the 200 MB RAM and 3.0 s/query limits:

- **Best Single Test Set (`test_3333`):** **`52.434`** (7/7 targets)
- **6-Set Average Score:** **`52.567`** (5-set 7/7 average: **`52.630`**, ±0.11 variation)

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

### Bytes Read per Query Breakdown

Averaged over all 3,000 queries, disk reads make up ~76–77.5% of total cost and distance computation makes up ~22.5–24%. Even at 0.99+ recall, we read **> 6,700× less data** than a brute-force scan:

| Step (Bytes / Query) | Low (`ef=280`, R≈0.77) | Mid (`ef=1050`, R≈0.91) | High (`ef=12200`, R≈0.99) |
| :--- | ---: | ---: | ---: |
| Metadata (`meta.u32`) | 16 B | 16 B | 16 B |
| Graph reads (`L2` + `L1` + `L0` prefix) | 9,095 B | 22,839 B | 193,728 B |
| Bitplane cascade (`b1` + `b2` + `lo2`) | 28,992 B | 60,429 B | 489,508 B |
| Stage 3a `int8` rerank ($r_{\text{i8}} \times 66\text{ B}$) | 3,828 B (58 vecs) | 8,910 B (135 vecs) | 52,800 B (800 vecs) |
| Stage 3b exact `float32` rerank ($r_{\text{f32}} \times 256\text{ B}$) | 4,608 B (18 vecs) | 5,376 B (21 vecs) | 20,480 B (80 vecs) |
| **Total `bytes_read` / Query** | **46.5 KB** | **97.6 KB** | **756.5 KB** |
| **Total `dist_bytes` / Query** | **37.4 KB** | **74.7 KB** | **562.8 KB** |
| **Total Cost / Query** | **61,160** | **126,756** | **976,371** |

---

### Comparison Against Our 2-Level IVF-PQ2 Baseline

Before choosing Vamana112, we also built and tested a full cluster-based index (**2-Level IVF + 2-Stage Residual PQ**: 256 → 16,384 clusters, 8-byte coarse PQ → 16-byte fine PQ → exact `float32` rerank, 535.23 MiB on disk). Here is how both designs compare on `test_1234` (500 queries):

| Recall Target | Vamana112 Recall | Vamana112 Cost / Q | 2-Level IVF-PQ2 Recall | 2-Level IVF-PQ2 Cost / Q | Cost Reduction (IVF / Vamana) |
| :---: | :---: | ---: | :---: | ---: | :---: |
| **0.75** | 0.7656 | 61,830 | 0.7592 | 488,640 | **7.9×** |
| **0.80** | 0.8112 | 72,635 | 0.8032 | 642,668 | **8.8×** |
| **0.85** | 0.8576 | 98,352 | 0.8610 | 1,077,483 | **11.0×** |
| **0.90** | 0.9090 | 129,903 | 0.9110 | 1,710,978 | **13.2×** |
| **0.95** | 0.9580 | 248,398 | 0.9572 | 3,924,544 | **15.8×** |
| **0.98** | 0.9844 | 518,905 | 0.9836 | 9,911,994 | **19.1×** |
| **0.99** | 0.9914 | 1,022,776 | 0.9924 | 18,723,148 | **18.3×** |
| **Final Score** | **7 / 7** | **52.684** | **7 / 7** | **63.750** | **−11.066 pts** |

**Why Vamana112 won:** IVF-PQ2 is smaller on disk (535 MiB vs. 3.70 GiB) and faster in raw wall-clock time because sequential scans are CPU-cache friendly. However, reaching 0.98–0.99 recall forces IVF-PQ2 to scan hundreds of thousands of compressed codes and 680–1,150 exact `float32` vectors. Vamana112 walks straight to the target neighborhood and needs only **60–80 exact `float32` reads**, cutting total query cost by **up to 19.1×**.

---

## How We Keep RAM Under 12 MB (Zero Cache)

Across all 42 test runs, peak search RAM stayed between **0.6 MB and 12.0 MB** (≤ 6% of the 200 MB limit):

1. **Nothing Saved Between Queries:** `VecDB.__init__()` only stores file paths — no arrays, graphs, or open handles stay in memory after a query ends.
2. **Direct `os.pread` on Multi-GB Files:** Large files (`graph_l0.p25`, `vecs.i8`, upper graphs, and the 5.12 GB raw DB) are read with exact byte-range `os.pread()` calls instead of `np.memmap`. This stops the OS from loading unused 4 KB memory pages into RAM.
3. **Immediate Cleanup:** The smaller bitplane memmaps (`vecs.b1`, `vecs.b2`, `vecs.lo2`) are opened fresh inside `retrieve_one()` and closed immediately in a `finally:` block before returning.
4. **Tiny Working Buffers:** Even at `ef_search = 12200`, lookup tables use **32 KiB**, `int8` buffers use ≤ **51.6 KiB**, and `float32` buffers use ≤ **20.0 KiB**.

---

## Repository Structure & Quick Start

```text
ADB-vamana112-vectordb/
├── vec_db.py                # Zero-cache search engine (HNSW layers + Vamana + 1+1+2 cascade)
├── build_20m_vamana112.py   # 5-stage checkpointed builder for the 20M-vector index
├── vamana112_index/         # 8 binary index files (~3.70 GiB, stored via Git LFS)
├── assets/
│   ├── architecture.svg     # Square 1:1 system architecture diagram
│   └── vamana112_flow.svg   # Animated query & bitplane cascade visual
├── Design_Document.pdf      # Full design report, math details & benchmarks
├── requirements.txt         # Runtime dependency (numpy)
└── README.md
```

### 1. Setup

Requires **Python 3.10+** and [Git LFS](https://git-lfs.com/).

```bash
git clone https://github.com/Hazem-Emam-404/ADB-vamana112-vectordb.git
cd ADB-vamana112-vectordb
git lfs pull
pip install -r requirements.txt
```

*(Keep `vamana112_index/` in the same folder as `vec_db.py`.)*

### 2. Usage

```python
from vec_db import VecDB

# Open existing on-disk index (loads nothing into RAM in __init__)
db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)

# Search top-10 neighbors for a batch of (Q, 64) float32 queries
results, bytes_read, dist_bytes = db.retrieve(queries, ef_search=1050, top_k=10)
```

### 3. Tuned Operating Points (`ef_search`)

`ef_search` sets the Layer-0 search width and automatically scales early stopping, prefix neighbor reads ($m_{\text{read}}$), upper-layer seeds, and `int8`/`float32` reranking size:

```text
7 Tuned Knob Values: 280, 400, 680, 1050, 2750, 5600, 12200
```

---

## Documentation & Team

- **Full Design Document:** All formulas, file layouts, cost-counting checks, and test tables are in [`Design_Document.pdf`](./Design_Document.pdf).
- **Course:** Advanced Database Systems — Computer Engineering Department, Faculty of Engineering, Cairo University (Fall 2026).
- **Team 7:** Hazem Ahmed, Ahmed Hazem, Mohamed Ayman, Hossam Mohamed.
