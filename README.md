# Advanced Database Systems (ADB) — 20M Vector Semantic Search

An on-disk Approximate Nearest Neighbor (ANN) search engine designed for **20,000,000 64-dimensional vectors** (5.12 GB) under a strict **200 MB memory limit** and a **3.0-second per-query latency constraint**.

---

## 1. Architecture Overview

Our solution (**Vamana112**) implements an on-disk **3-Layer HNSW/Vamana Graph + Unbiased 1+1+2 Bitplane Cascade** with two-stage reranking:

1. **Normalization & Decorrelation (RFWHT):**
   - L2-normalizes vectors and applies an Orthonormal Randomized Fast Walsh-Hadamard Transform (seed `2026`) to spread variance evenly across all 64 dimensions for low quantization error.
2. **3-Layer Navigable Graph (`L2 -> L1 -> L0`):**
   - Small upper layers (`L2`: 2,048 nodes, `L1`: 65,536 nodes, degree 16) guide the search into the full 20M Layer-0 Vamana graph (`M0 = 32`).
   - Layer-0 neighbor IDs are packed into **25 bits** (100 bytes/node) with prefix reads so low-recall queries only read the strongest neighbors.
3. **Unbiased 1+1+2 Bitplane Cascade:**
   - Stores 4-bit quantized vectors across three bitplane files (`vecs.b1`: 8 B, `vecs.b2`: 8 B, `vecs.lo2`: 16 B) and filters candidates progressively using query-only lookup tables alongside batched adaptive patience/gap early stopping.
4. **Two-Stage Reranking (`int8` -> Exact `float32`):**
   - Rescores top Layer-0 candidates with compact 66-byte `int8` vectors (`vecs.i8`), then computes exact cosine similarity on the final survivors using raw 64-dimensional `float32` vectors (256 bytes/vector).
5. **Strict No-Caching & Low Memory:**
   - Zero in-memory state or caching between queries; large files are read via `os.pread` and bitplane memmaps are opened fresh and unmapped inside every `retrieve_one()` call. Peak retrieval RAM stays **at or below 12 MB** (well below the 200 MB limit).

---

## 2. Installation & Requirements

Ensure you are using **Python 3.10+**. Install the dependencies using:

```bash
pip install -r requirements.txt
```

*(Dependencies: `numpy`)*

---

## 3. Index Files & Git LFS

The index files (~3.70 GiB across 8 binary files) are tracked and stored in the repository using **Git Large File Storage (Git LFS)** in the folder:  
`vamana112_index/`

If the LFS files were not pulled automatically during cloning, pull them using:
```bash
git lfs pull
```

> **Note:** The index folder `vamana112_index/` must reside in the **same directory as `vec_db.py`** (resolved automatically when `index_file_path=None`).

---

## 4. Evaluation & The 7 Recommended Knobs

### Interface Call
The evaluation harness imports `VecDB` from `vec_db.py`:

```python
from vec_db import VecDB

# Initialize VecDB with database path
db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)

# Retrieve top-10 neighbors for a batch of queries
results, bytes_read, dist_bytes = db.retrieve(queries, knob, top_k=10)
```

### The Tunable Parameter (`ef_search`)
The second parameter of `retrieve_one(query, ef_search, top_k=10)` and `retrieve()` is **`ef_search`**: the Layer-0 beam-search width cap. Larger `ef_search` widens the beam, increases patience and score-gap tolerance, expands prefix neighbor reads (up to `M0 = 32`), deepens `L2`/`L1` multi-seed entry, and scales `int8`/`float32` reranking, trading higher cost for higher recall.

### Recommended 7 Knob Values
To reach the 7 fixed recall targets ($0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99$), evaluate using the following 7 knob values:

| Target Recall | Knob Value (`ef_search`) |
| :---: | :---: |
| **0.75** | `280` |
| **0.80** | `400` |
| **0.85** | `680` |
| **0.90** | `1050` |
| **0.95** | `2750` |
| **0.98** | `5600` |
| **0.99** | `12200` |

```text
7 Knob Values: 280, 400, 680, 1050, 2750, 5600, 12200
```
