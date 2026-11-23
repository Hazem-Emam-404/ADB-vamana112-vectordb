# Advanced Database Systems (ADB) — 20M Vector Semantic Search

An on-disk Approximate Nearest Neighbor (ANN) search engine designed for **20,000,000 64-dimensional vectors** (5.12 GB) under a strict **200 MB memory limit** and a **3.0-second per-query latency constraint**, strictly following the course cost model:
$$\text{Cost} = \text{bytes\_read} + 100 \times \frac{\text{dist\_bytes}}{256}$$

---

## 1. Architecture Overview

Our solution implements a **2-Level Inverted File (IVF) + 2-Stage Residual Product Quantization (PQ)** architecture with exact $L_2$ normalized cosine re-ranking:

1. **Dimensional Decorrelation (FWHT):**
   - Applies an Orthonormal Fast Walsh-Hadamard Transform (FWHT) to spread vector energy evenly across all 64 dimensions, maximizing quantization efficiency.
2. **2-Level Hierarchical Clustering:**
   - **Level 1 (Coarse):** $K_1 = 256$ super-centroids quantized to `int8` with `float16` scaling (only 66 bytes per centroid).
   - **Level 2 (Fine):** $K_2 \approx 16,384$ sub-centroids quantized to `int8` with `float16` scaling.
3. **2-Stage Residual Product Quantization (PQ):**
   - **Stage 1 (Coarse Filter):** Rapidly scans candidates using 8-byte codes (`PQ8x8`) with native `float16` lookup tables and adaptive early stopping.
   - **Stage 2 (Fine Filter):** Refines surviving candidates using 16-byte residual codes (`PQ16x4`).
4. **Exact Float32 Re-ranking:**
   - Performs exact cosine similarity on the top surviving candidates using raw 64-dimensional `float32` vectors.
5. **Strict No-Caching & Low Memory:**
   - Zero in-memory state or caching between queries; all index blocks and raw vectors are read on-demand from disk. Peak RAM during retrieval remains **under 15 MB** (well below the 200 MB ceiling).

---

## 2. Installation & Requirements

Ensure you are using **Python 3.10+**. Install the dependencies using:

```bash
pip install -r requirements.txt
```

*(Dependencies: `numpy>=1.24.0`)*

---

## 3. Index Files & Git LFS

The index files are tracked and stored in the repository using **Git Large File Storage (Git LFS)** in the folder:  
`OpenSubtitles_en_20M_emb_64.dat.ivfpq2/`

If the LFS files were not pulled automatically during cloning, pull them using:
```bash
git lfs pull
```

> **Note:** The index folder `OpenSubtitles_en_20M_emb_64.dat.ivfpq2` must reside in the same directory as the database file (`OpenSubtitles_en_20M_emb_64.dat`).

---

## 4. Evaluation & The 7 Recommended Knobs

### Interface Call
The evaluation harness imports `VecDB` from `vec_db.py`:

```python
from vec_db import VecDB

# Initialize VecDB with database path
db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)

# Retrieve top-10 neighbors for batch of queries
results, bytes_read, dist_bytes = db.retrieve(queries, knob, top_k=10)
```

### The Tunable Parameter (`nprobe1`)
The second parameter of `retrieve_one(query, nprobe1, top_k=10)` and `retrieve()` is **`nprobe1`**: the number of Level-1 coarse super-clusters probed (out of 256). Probing more clusters widens the candidate pool, trading cost for higher accuracy.

### Recommended 7 Knob Values
To reach the 7 fixed recall targets ($0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99$), evaluate using the following 7 knob values:

| Target Recall | Knob Value (`nprobe1`) |
| :---: | :---: |
| **0.75** | `10` |
| **0.80** | `12` |
| **0.85** | `18` |
| **0.90** | `28` |
| **0.95** | `50` |
| **0.98** | `96` |
| **0.99** | `144` |

```text
7 Knob Values: 10, 12, 18, 28, 50, 96, 144
```