"""
vec_db.py  --  2-Level IVF + 2-Stage Residual PQ implementation (Advanced Databases project)

This file preserves the REQUIRED interface and the REQUIRED cost counting from
the reference brute-force template.

Two search functions
--------------------
retrieve_one(query, nprobe1, top_k=10)  <-- IMPLEMENTED WITH 2-LEVEL IVF + 2-STAGE PQ
    Answers ONE query. Returns (result, bytes_read, dist_bytes).
    NO CACHE, anywhere:
      - nothing may be loaded at import time / at module level either,
      - nothing may be stored on self and reused across calls,
      - no global variables, no functools.lru_cache, no on-disk OS cache
        assumptions.
    Everything it needs, including small files such as centroids, is read from
    disk inside this call, every time it is called.

retrieve(queries, skip, top_k=10)       <-- PROVIDED, DO NOT CHANGE
    Loops over the queries, calls retrieve_one for each, and sums the counters.
    Because of this, costs are automatically counted PER QUERY.

The second parameter (`nprobe1`) is the TUNABLE parameter: the number of
Level-1 super-clusters (out of K1=256) probed per query. Larger `nprobe1`
widens the coarse search and scales the adaptive early-stopping window and
refinement budgets, trading higher cost for higher recall.

Cost model (used for ranking):
    cost = bytes_read + C * dist_bytes / 256
    dist_bytes = distance_computations * bytes_per_vector_compared
where C = 100 and 256 = size in bytes of one float32 vector of dimension 64.
"""

import os
from typing import Annotated, List, Tuple

import numpy as np

DIMENSION = 64                                   # embedding size
FLOAT32_ELEMENT_SIZE = np.dtype(np.float32).itemsize     # 4 bytes
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE             # 256 bytes per stored vector

# Rows scored per chunk. Keeps peak RAM small (about 2 MB with the default)
# while avoiding one Python call per row.
CHUNK_ROWS = 2000

# ---- Index constants (pure configuration constants; no data cached) ----
FLOAT16_ELEMENT_SIZE = np.dtype(np.float16).itemsize     # 2 bytes
CENT_I8_BYTES = DIMENSION + FLOAT16_ELEMENT_SIZE         # 66 bytes (64 int8 + 2B f16 scale)
PQ8_M = 8
PQ8_SUB = DIMENSION // PQ8_M                             # 8 dims per sub-vector
PQ16_M = 16
PQ16_SUB = DIMENSION // PQ16_M                           # 4 dims per sub-vector
PQ_KS = 256
MAX_R = 4000
MIN_PROBES = 4

# Tuned operating profiles keyed by the meaningful parameter `nprobe1`
# (number of Level-1 super-clusters probed out of 256):
#   nprobe1 -> (delta, max_nprobe2, r_mid, r_exact)
# Any intermediate or out-of-range positive nprobe1 is smoothly interpolated.
_NPROBE1_PROFILES = {
    10:  (0.175,   30,  1600,  150),   # Recall@10 >= 0.75
    12:  (0.205,   42,  2000,  190),   # Recall@10 >= 0.80
    18:  (0.262,   75,  2800,  240),   # Recall@10 >= 0.85
    28:  (0.303,  122,  4200,  320),   # Recall@10 >= 0.90
    50:  (0.360,  320,  7500,  420),   # Recall@10 >= 0.95
    96:  (0.425,  850, 15000,  680),   # Recall@10 >= 0.98
    144: (0.498, 1480, 25000, 1150),   # Recall@10 >= 0.99
}


# ----------------------------------------------------------------------
# Pure stateless math / I/O helpers (no global state or caching)
# ----------------------------------------------------------------------
def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def _fwht(x: np.ndarray) -> np.ndarray:
    """Orthonormal Walsh-Hadamard Transform along the last axis (d=64)."""
    y = np.asarray(x, dtype=np.float32).copy()
    orig_shape = y.shape
    y = y.reshape(-1, DIMENSION)
    h = 1
    while h < DIMENSION:
        y = y.reshape(-1, DIMENSION // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :]
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    y = y.reshape(orig_shape)
    y *= np.float32(1.0 / np.sqrt(DIMENSION))
    return y


def _quantize_i8(vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    scales = (np.maximum(np.max(np.abs(vecs), axis=1), 1e-6) / 127.0).astype(np.float16)
    q = np.clip(np.round(vecs / scales.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    return q, scales


def _pread_rows(path: str, sorted_positions: np.ndarray, row_bytes: int, dtype) -> np.ndarray:
    """Reads exact scattered rows without faulting pages into mmap RSS (Linux & Windows)."""
    if sorted_positions.size == 0:
        return np.empty(0, dtype=dtype)
    pos_list = sorted_positions.tolist()
    if hasattr(os, "pread"):
        fd = os.open(path, os.O_RDONLY)
        try:
            raw = b"".join(os.pread(fd, row_bytes, p * row_bytes) for p in pos_list)
        finally:
            os.close(fd)
    else:
        chunks = []
        with open(path, "rb", buffering=0) as f:
            for p in pos_list:
                f.seek(p * row_bytes)
                chunks.append(f.read(row_bytes))
        raw = b"".join(chunks)
    return np.frombuffer(raw, dtype=dtype).copy()


def _assign_flat(x: np.ndarray, cent: np.ndarray, spherical: bool) -> np.ndarray:
    k = cent.shape[0]
    chunk = max(1024, 32_000_000 // k)
    out = np.empty(x.shape[0], dtype=np.int32)
    half_sq = None if spherical else 0.5 * (cent.astype(np.float64) ** 2).sum(1).astype(np.float32)
    for a in range(0, x.shape[0], chunk):
        s = x[a:a + chunk] @ cent.T
        if not spherical:
            s -= half_sq
        out[a:a + chunk] = np.argmax(s, axis=1)
    return out


def _kmeans(x: np.ndarray, k: int, iters: int, spherical: bool, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, d = x.shape
    if n <= k:
        cent = x.astype(np.float32).copy()
        return _normalize(cent) if spherical else cent
    cent = x[rng.choice(n, k, replace=False)].astype(np.float32).copy()
    for _ in range(iters):
        a = _assign_flat(x, cent, spherical)
        counts = np.bincount(a, minlength=k)
        new = np.zeros((k, d), dtype=np.float64)
        for j in range(d):
            new[:, j] = np.bincount(a, weights=x[:, j], minlength=k)
        empty = counts == 0
        counts[empty] = 1
        new /= counts[:, None]
        if empty.any():
            new[empty] = x[rng.choice(n, int(empty.sum()), replace=False)]
        cent = new.astype(np.float32)
        if spherical:
            cent = _normalize(cent)
    return cent


def _assign_two_level(x: np.ndarray, c1: np.ndarray, c2: np.ndarray,
                      c1_offs: np.ndarray, probe1: int = 4) -> np.ndarray:
    n = x.shape[0]
    k1 = c1.shape[0]
    p1 = min(probe1, k1)
    s1 = x @ c1.T
    if p1 < k1:
        top_g = np.argpartition(-s1, p1 - 1, axis=1)[:, :p1]
    else:
        top_g = np.broadcast_to(np.arange(k1, dtype=np.int32), (n, p1))

    flat_g = top_g.reshape(-1)
    flat_r = np.repeat(np.arange(n, dtype=np.int32), p1)
    ord_g = np.argsort(flat_g)
    flat_g = flat_g[ord_g]
    flat_r = flat_r[ord_g]
    g_counts = np.bincount(flat_g, minlength=k1)
    g_pos = np.zeros(k1 + 1, dtype=np.int64)
    g_pos[1:] = np.cumsum(g_counts)

    best_sim = np.full(n, -np.inf, dtype=np.float32)
    best_cl = np.zeros(n, dtype=np.int32)
    for g in range(k1):
        p0, p2 = int(g_pos[g]), int(g_pos[g + 1])
        if p0 == p2:
            continue
        a, b = int(c1_offs[g]), int(c1_offs[g + 1])
        rows = flat_r[p0:p2]
        sim = x[rows] @ c2[a:b].T
        loc = np.argmax(sim, axis=1)
        val = sim[np.arange(len(rows)), loc]
        better = val > best_sim[rows]
        if np.any(better):
            br = rows[better]
            best_sim[br] = val[better]
            best_cl[br] = a + loc[better]
    return best_cl


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        # Only simple values (strings, integers) may be stored here.
        # Do NOT read files or build arrays in __init__: that would be a cache.
        # index_file_path defaults to None because the evaluator does not pass
        # it: it only ever gives you database_file_path (the path to the raw
        # database it wants you to index). Decide your own index file name(s)
        # if index_file_path is None.
        self.db_path = database_file_path
        self.index_path = index_file_path
        if new_db:
            # a new database: build the index over the existing database file
            self._build_index()

    # ------------------------------------------------------------------
    # Provided utilities
    # ------------------------------------------------------------------
    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def insert_records(self, rows: Annotated[np.ndarray, (int, DIMENSION)]):
        """Appends new rows to the database file and rebuilds the index.
        OPTIONAL: the evaluator does not call this. Support it only if you
        want to; it is not required for the project."""
        num_old_records = self._get_num_records()
        num_new_records = len(rows)
        full_shape = (num_old_records + num_new_records, DIMENSION)
        mmap_vectors = np.memmap(self.db_path, dtype=np.float32, mode="r+", shape=full_shape)
        mmap_vectors[num_old_records:] = rows
        mmap_vectors.flush()
        # Insertions are optional. Rebuild the index (or update it incrementally).
        self._build_index()

    def get_one_row(self, row_num: int) -> np.ndarray:
        """Reads ONE row from disk without loading the whole file."""
        offset = row_num * ROW_BYTES
        mmap_vector = np.memmap(self.db_path, dtype=np.float32, mode="r",
                                shape=(1, DIMENSION), offset=offset)
        return np.array(mmap_vector[0])

    def get_all_rows(self) -> np.ndarray:
        """Loads the ENTIRE database into memory at once.

        DANGER: on the 20M-row database this is ~5.12 GB, which by itself
        blows the 200 MB retrieval memory limit many times over. Do not
        call this from _build_index() in a way that keeps the result
        alive into retrieve_one() (that would also be a cache), and never
        call it from retrieve_one() at all. It exists only as a debugging
        / offline-inspection convenience.
        """
        num_records = self._get_num_records()
        vectors = np.memmap(self.db_path, dtype=np.float32, mode="r",
                            shape=(num_records, DIMENSION))
        return np.array(vectors)

    def _build_index(self):
        # Your index building logic goes here: it reads the database and writes
        # index files to disk without keeping anything in memory afterwards.
        self._build_ivfpq2_index()

    # ------------------------------------------------------------------
    # Instrumented read: kept unchanged from the reference implementation.
    # ------------------------------------------------------------------
    def _read_rows(self, start_row: int, n_rows: int, step: int = 1) -> Tuple[np.ndarray, int]:
        """
        Reads `n_rows` rows starting at `start_row`, keeping every `step`-th row
        (step=1 -> contiguous read). Returns (rows, bytes_read).

        For step > 1 only the rows that are kept are counted as read; this
        models a system that seeks directly to each kept row.
        """
        mm = np.memmap(self.db_path, dtype=np.float32, mode="r",
                       offset=start_row * ROW_BYTES, shape=(n_rows, DIMENSION))
        rows = np.array(mm[::step])          # copies only the kept rows into RAM
        del mm
        return rows, rows.shape[0] * ROW_BYTES

    # ------------------------------------------------------------------
    # Additional helper methods for 2-Level IVF + 2-Stage Residual PQ
    # ------------------------------------------------------------------
    def _get_index_dir(self) -> str:
        """Resolves the index directory path without mutating self."""
        return self.index_path if self.index_path else self.db_path + ".ivfpq2"

    def _resolve_search_params(self, nprobe1: int, top_k: int) -> Tuple[int, float, int, int, int]:
        """Maps meaningful `nprobe1` (Level-1 super-clusters to probe) to search parameters."""
        nprobe1 = int(nprobe1)
        if nprobe1 < 1:
            raise ValueError(f"nprobe1 must be >= 1; got {nprobe1}")
        if nprobe1 in _NPROBE1_PROFILES:
            delta, max_nprobe2, r_mid, r_exact = _NPROBE1_PROFILES[nprobe1]
            return nprobe1, delta, max_nprobe2, r_mid, max(r_exact, top_k)

        anchors = sorted(_NPROBE1_PROFILES.keys())
        deltas = [_NPROBE1_PROFILES[k][0] for k in anchors]
        max_np2s = [_NPROBE1_PROFILES[k][1] for k in anchors]
        r_mids = [_NPROBE1_PROFILES[k][2] for k in anchors]
        r_exacts = [_NPROBE1_PROFILES[k][3] for k in anchors]

        if nprobe1 < anchors[0]:
            scale = nprobe1 / float(anchors[0])
            delta = max(0.05, deltas[0] * scale)
            max_nprobe2 = max(nprobe1, int(round(max_np2s[0] * scale)))
            r_mid = max(top_k, int(round(r_mids[0] * scale)))
            r_exact = max(top_k, int(round(r_exacts[0] * scale)))
        elif nprobe1 > anchors[-1]:
            scale = nprobe1 / float(anchors[-1])
            delta = min(1.0, deltas[-1] + 0.08 * np.log2(scale))
            max_nprobe2 = min(16384, int(round(max_np2s[-1] * scale)))
            r_mid = min(60000, int(round(r_mids[-1] * scale)))
            r_exact = min(MAX_R, max(top_k, int(round(r_exacts[-1] * scale))))
        else:
            delta = float(np.interp(nprobe1, anchors, deltas))
            max_nprobe2 = int(round(np.interp(nprobe1, anchors, max_np2s)))
            r_mid = int(round(np.interp(nprobe1, anchors, r_mids)))
            r_exact = max(top_k, int(round(np.interp(nprobe1, anchors, r_exacts))))

        return nprobe1, delta, max_nprobe2, r_mid, min(r_exact, MAX_R)

    def _build_ivfpq2_index(self):
        import time
        t0 = time.time()
        N = self._get_num_records()
        idx = self._get_index_dir()
        os.makedirs(idx, exist_ok=True)

        if N >= 10_000_000:
            K1, K2_target = 256, 16384
            n_sample = 1_500_000
        else:
            K1 = max(4, int(N ** 0.25))
            K2_target = max(K1 * 4, int(N ** 0.5))
            n_sample = N

        mm = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(N, DIMENSION))
        print(f"[build] N={N:,}  K1={K1}  K2_target={K2_target}")

        step = max(1, N // n_sample)
        sample = _fwht(_normalize(np.array(mm[::step])))

        c1 = _kmeans(sample, K1, iters=15, spherical=True, seed=1)
        s_assign = _assign_flat(sample, c1, spherical=True)
        s_counts = np.bincount(s_assign, minlength=K1)

        order_s = np.argsort(s_assign)
        s_offs = np.zeros(K1 + 1, dtype=np.int64)
        s_offs[1:] = np.cumsum(s_counts)
        k_per_g = np.maximum(1, np.round(s_counts * (K2_target / s_counts.sum())).astype(np.int32))
        k_per_g = np.minimum(k_per_g, np.maximum(1, s_counts))

        c2_parts = []
        c1_offs = np.zeros(K1 + 1, dtype=np.uint32)
        for g in range(K1):
            pts = sample[order_s[s_offs[g]:s_offs[g + 1]]]
            sub_c = (c1[g:g + 1] if len(pts) == 0
                     else _kmeans(pts, int(k_per_g[g]), iters=12, spherical=True, seed=100 + g))
            c2_parts.append(sub_c)
            c1_offs[g + 1] = c1_offs[g] + len(sub_c)

        c2 = np.vstack(c2_parts).astype(np.float32)
        K2 = c2.shape[0]
        del order_s, s_assign, c2_parts

        c1_i8, c1_s = _quantize_i8(c1)
        c2_i8, c2_s = _quantize_i8(c2)
        c2_q = c2_i8.astype(np.float32) * c2_s.astype(np.float32)[:, None]

        s2 = sample[:500_000]
        cl_s2 = _assign_two_level(s2, c1, c2, c1_offs, probe1=4)
        resid = s2 - c2_q[cl_s2]

        books8 = np.empty((PQ8_M, PQ_KS, PQ8_SUB), dtype=np.float32)
        for m in range(PQ8_M):
            books8[m] = _kmeans(np.ascontiguousarray(resid[:, m * PQ8_SUB:(m + 1) * PQ8_SUB]),
                                PQ_KS, iters=18, spherical=False, seed=20 + m)
        books16 = np.empty((PQ16_M, PQ_KS, PQ16_SUB), dtype=np.float32)
        for m in range(PQ16_M):
            books16[m] = _kmeans(np.ascontiguousarray(resid[:, m * PQ16_SUB:(m + 1) * PQ16_SUB]),
                                 PQ_KS, iters=15, spherical=False, seed=10 + m)
        del sample, s2, cl_s2, resid

        h8 = [0.5 * (books8[m].astype(np.float64) ** 2).sum(1).astype(np.float32) for m in range(PQ8_M)]
        h16 = [0.5 * (books16[m].astype(np.float64) ** 2).sum(1).astype(np.float32) for m in range(PQ16_M)]

        assign = np.empty(N, dtype=np.uint16 if K2 < 65536 else np.int32)
        tmp8_p = os.path.join(idx, "codes8.tmp")
        tmp16_p = os.path.join(idx, "codes16.tmp")
        tmp8 = np.memmap(tmp8_p, dtype=np.uint8, mode="w+", shape=(N, PQ8_M))
        tmp16 = np.memmap(tmp16_p, dtype=np.uint8, mode="w+", shape=(N, PQ16_M))
        CH = 65536
        for a in range(0, N, CH):
            b = min(N, a + CH)
            x = _fwht(_normalize(np.array(mm[a:b])))
            cl = _assign_two_level(x, c1, c2, c1_offs, probe1=4)
            r = x - c2_q[cl]
            assign[a:b] = cl
            for m in range(PQ8_M):
                s = r[:, m * PQ8_SUB:(m + 1) * PQ8_SUB] @ books8[m].T - h8[m]
                tmp8[a:b, m] = np.argmax(s, axis=1)
            for m in range(PQ16_M):
                s = r[:, m * PQ16_SUB:(m + 1) * PQ16_SUB] @ books16[m].T - h16[m]
                tmp16[a:b, m] = np.argmax(s, axis=1)
            if (a // CH) % 30 == 0 or b == N:
                print(f"[build] encoded {b:,}/{N:,} ({time.time()-t0:.0f}s)")
        tmp8.flush()
        tmp16.flush()

        order = np.argsort(assign, kind="stable")
        counts = np.bincount(assign, minlength=K2)
        c2_offs = np.zeros(K2 + 1, dtype=np.uint32)
        c2_offs[1:] = np.cumsum(counts, dtype=np.uint64).astype(np.uint32)

        with open(os.path.join(idx, "ids.i32"), "wb") as fi, \
                open(os.path.join(idx, "codes8.u8"), "wb") as f8, \
                open(os.path.join(idx, "codes.u8"), "wb") as f16:
            for a in range(0, N, 2_000_000):
                sl = order[a:a + 2_000_000]
                fi.write(sl.astype(np.int32).tobytes())
                f8.write(np.ascontiguousarray(tmp8[sl]).tobytes())
                f16.write(np.ascontiguousarray(tmp16[sl]).tobytes())

        del tmp8, tmp16
        os.remove(tmp8_p)
        os.remove(tmp16_p)

        c1_i8.tofile(os.path.join(idx, "c1.i8"))
        c1_s.tofile(os.path.join(idx, "c1_s.f16"))
        c1_offs.astype(np.uint32).tofile(os.path.join(idx, "c1_offs.u32"))
        c2_i8.tofile(os.path.join(idx, "c2.i8"))
        c2_s.tofile(os.path.join(idx, "c2_s.f16"))
        c2_offs.astype(np.uint32).tofile(os.path.join(idx, "c2_offs.u32"))
        books8.astype(np.float16).tofile(os.path.join(idx, "pq8.f16"))
        books16.astype(np.float16).tofile(os.path.join(idx, "pq.f16"))
        print(f"[build] done in {time.time()-t0:.0f}s.")

    def _shortlist(self, qn_rot: np.ndarray, nprobe1: int, delta: float,
                   max_nprobe2: int, r_mid: int, r_max: int):
        r_max = min(r_max, MAX_R)
        idx = self._get_index_dir()
        bytes_read = 0
        dist_bytes = 0

        # Quantize rotated query to int8 (for int8 centroid scans) and float16 (for f16 PQ LUTs)
        q_scale = np.float32(max(float(np.max(np.abs(qn_rot))), 1e-6) / 127.0)
        q_i32 = np.clip(np.round(qn_rot / q_scale), -127, 127).astype(np.int8).astype(np.int32)
        q16 = qn_rot.astype(np.float16)

        # ---- Stage 1a: Level-1 super-centroid scan (int8 dot product + f16 scale) ----
        c1 = np.fromfile(os.path.join(idx, "c1.i8"), dtype=np.int8).reshape(-1, DIMENSION)
        c1_s = np.fromfile(os.path.join(idx, "c1_s.f16"), dtype=np.float16)
        c1_offs = np.fromfile(os.path.join(idx, "c1_offs.u32"), dtype=np.uint32)
        bytes_read += c1.nbytes + c1_s.nbytes + c1_offs.nbytes
        K1 = c1.shape[0]
        if K1 == 0:
            return np.empty(0, dtype=np.int64), int(bytes_read), int(dist_bytes)

        s1 = (c1.astype(np.int32) @ q_i32).astype(np.float32) * (c1_s.astype(np.float32) * q_scale)
        dist_bytes += K1 * CENT_I8_BYTES
        np1 = min(nprobe1, K1)
        if np1 < K1:
            probe1 = np.sort(np.argpartition(-s1, np1 - 1)[:np1])
        else:
            probe1 = np.arange(K1, dtype=np.int64)

        # ---- Stage 1b: Level-2 fine-centroid scan (int8 dot product + f16 scale) ----
        f_sims, f_starts, f_ends = [], [], []
        with open(os.path.join(idx, "c2.i8"), "rb") as fc2, \
                open(os.path.join(idx, "c2_s.f16"), "rb") as fs2, \
                open(os.path.join(idx, "c2_offs.u32"), "rb") as fo2:
            for g in probe1:
                a, b = int(c1_offs[g]), int(c1_offs[g + 1])
                m = b - a
                if m == 0:
                    continue
                fc2.seek(a * DIMENSION)
                c2_g = np.fromfile(fc2, dtype=np.int8, count=m * DIMENSION).reshape(m, DIMENSION)
                fs2.seek(a * FLOAT16_ELEMENT_SIZE)
                s2_g = np.fromfile(fs2, dtype=np.float16, count=m)
                fo2.seek(a * 4)
                o2_g = np.fromfile(fo2, dtype=np.uint32, count=m + 1)
                bytes_read += c2_g.nbytes + s2_g.nbytes + o2_g.nbytes

                f_sims.append(
                    (c2_g.astype(np.int32) @ q_i32).astype(np.float32)
                    * (s2_g.astype(np.float32) * q_scale)
                )
                f_starts.append(o2_g[:-1])
                f_ends.append(o2_g[1:])
                dist_bytes += m * CENT_I8_BYTES

        if not f_sims:
            return np.empty(0, dtype=np.int64), int(bytes_read), int(dist_bytes)

        all_f_sims = np.concatenate(f_sims)
        all_f_starts = np.concatenate(f_starts)
        all_f_ends = np.concatenate(f_ends)

        np2 = min(max_nprobe2, len(all_f_sims))
        if np2 < len(all_f_sims):
            sel2 = np.argpartition(-all_f_sims, np2 - 1)[:np2]
        else:
            sel2 = np.arange(len(all_f_sims))
        sel2 = sel2[np.argsort(-all_f_sims[sel2])]

        # ---- Stage 1c: Build PQ8x8 lookup table (native float16 dot product) ----
        books8 = np.fromfile(os.path.join(idx, "pq8.f16"), dtype=np.float16).reshape(PQ8_M, PQ_KS, PQ8_SUB)
        bytes_read += books8.nbytes
        table8 = np.empty((PQ8_M, PQ_KS), dtype=np.float32)
        for m in range(PQ8_M):
            table8[m] = (books8[m] @ q16[m * PQ8_SUB:(m + 1) * PQ8_SUB]).astype(np.float32)
        dist_bytes += PQ8_M * PQ_KS * (PQ8_SUB * FLOAT16_ELEMENT_SIZE)

        flat8 = table8.reshape(-1)
        base8 = (np.arange(PQ8_M, dtype=np.uint16) * PQ_KS)

        # ---- Stage 1d: Adaptive PQ8 scan ----
        # r_mid > r_max enables Stage-2 PQ16 refinement; r_mid <= r_max skips Stage 2.
        use_stage2 = r_mid > r_max
        keep_k = r_mid if use_stage2 else r_max
        sc_buf, pos_buf, csim_buf = [], [], []
        buf_len = 0
        flush_thresh = max(4 * keep_k, 65536)
        top10 = np.full(10, -np.inf, dtype=np.float32)
        probed = 0

        with open(os.path.join(idx, "codes8.u8"), "rb") as fc:
            for idx2 in sel2:
                csim = float(all_f_sims[idx2])
                if probed >= MIN_PROBES and csim < top10[0] - delta:
                    break
                s = int(all_f_starts[idx2])
                e = int(all_f_ends[idx2])
                n = e - s
                if n == 0:
                    continue
                probed += 1
                fc.seek(s * PQ8_M)
                codes = np.fromfile(fc, dtype=np.uint8, count=n * PQ8_M).reshape(n, PQ8_M)
                bytes_read += n * PQ8_M
                dist_bytes += n * PQ8_M

                sc = flat8[codes + base8].sum(axis=1) + csim

                if n > 10:
                    local_top10 = np.partition(sc, n - 10)[n - 10:]
                else:
                    local_top10 = sc
                if local_top10.max() > top10[0]:
                    merged = np.concatenate([top10, local_top10])
                    top10 = np.partition(merged, merged.size - 10)[merged.size - 10:]
                    top10.sort()

                if n > keep_k:
                    sel = np.argpartition(-sc, keep_k - 1)[:keep_k]
                    sc_buf.append(sc[sel])
                    pos_buf.append(s + sel.astype(np.int64))
                    if use_stage2:
                        csim_buf.append(np.full(keep_k, csim, dtype=np.float32))
                    buf_len += keep_k
                else:
                    sc_buf.append(sc)
                    pos_buf.append(np.arange(s, e, dtype=np.int64))
                    if use_stage2:
                        csim_buf.append(np.full(n, csim, dtype=np.float32))
                    buf_len += n

                if buf_len >= flush_thresh:
                    all_sc = np.concatenate(sc_buf)
                    all_pos = np.concatenate(pos_buf)
                    sel = np.argpartition(-all_sc, keep_k - 1)[:keep_k]
                    sc_buf = [all_sc[sel]]
                    pos_buf = [all_pos[sel]]
                    if use_stage2:
                        csim_buf = [np.concatenate(csim_buf)[sel]]
                    buf_len = keep_k

        if not sc_buf:
            return np.empty(0, dtype=np.int64), int(bytes_read), int(dist_bytes)

        all_sc = np.concatenate(sc_buf)
        all_pos = np.concatenate(pos_buf)
        all_csim = np.concatenate(csim_buf) if use_stage2 else None

        if all_sc.size > keep_k:
            sel = np.argpartition(-all_sc, keep_k - 1)[:keep_k]
            all_sc = all_sc[sel]
            all_pos = all_pos[sel]
            if use_stage2:
                all_csim = all_csim[sel]

        # ---- Stage 2: PQ16 refinement via exact os.pread on top r_mid survivors ----
        if use_stage2 and all_pos.size > r_max:
            books16 = np.fromfile(os.path.join(idx, "pq.f16"), dtype=np.float16).reshape(PQ16_M, PQ_KS, PQ16_SUB)
            bytes_read += books16.nbytes
            table16 = np.empty((PQ16_M, PQ_KS), dtype=np.float32)
            for m in range(PQ16_M):
                table16[m] = (books16[m] @ q16[m * PQ16_SUB:(m + 1) * PQ16_SUB]).astype(np.float32)
            dist_bytes += PQ16_M * PQ_KS * (PQ16_SUB * FLOAT16_ELEMENT_SIZE)
            flat16 = table16.reshape(-1)
            base16 = (np.arange(PQ16_M, dtype=np.uint16) * PQ_KS)

            srt_p = np.argsort(all_pos, kind="stable")
            pos_sorted = all_pos[srt_p]
            codes16 = _pread_rows(
                os.path.join(idx, "codes.u8"), pos_sorted, PQ16_M, np.uint8
            ).reshape(-1, PQ16_M)
            bytes_read += codes16.nbytes
            dist_bytes += codes16.nbytes

            sc16 = flat16[codes16 + base16].sum(axis=1) + all_csim[srt_p]
            sel = np.argpartition(-sc16, r_max - 1)[:r_max]
            order = np.argsort(-sc16[sel], kind="stable")
            best_pos = pos_sorted[sel[order]]
        else:
            order = np.argsort(-all_sc, kind="stable")
            best_pos = all_pos[order]

        # ---- Stage 3a: Deferred ID read via exact os.pread ----
        srt = np.argsort(best_pos, kind="stable")
        cand_ids_sorted = _pread_rows(
            os.path.join(idx, "ids.i32"), best_pos[srt], 4, np.int32
        ).astype(np.int64)
        cand_ids = np.empty_like(cand_ids_sorted)
        cand_ids[srt] = cand_ids_sorted
        bytes_read += len(best_pos) * 4

        return cand_ids, int(bytes_read), int(dist_bytes)

    def _exact_scores(self, q32: np.ndarray, cand_ids: np.ndarray):
        """Stage 3b: exact float32 cosine scoring via os.pread (256 bytes/vector)."""
        if cand_ids.size == 0:
            return np.empty(0, dtype=np.float32), 0, 0
        srt = np.argsort(cand_ids, kind="stable")
        rows = _pread_rows(
            self.db_path, cand_ids[srt], ROW_BYTES, np.float32
        ).reshape(-1, DIMENSION)
        norms = np.linalg.norm(rows, axis=1)
        norms[norms == 0] = 1.0
        sc_sorted = (rows @ q32) / norms
        scores = np.empty_like(sc_sorted)
        scores[srt] = sc_sorted
        nb = len(cand_ids) * ROW_BYTES
        return scores, nb, nb

    def _retrieve_one_bruteforce(self, query: np.ndarray, skip: int, top_k: int) -> Tuple[List[int], int, int]:
        """Fallback brute-force scan used only when no index exists on disk (e.g. __main__ demo)."""
        q = query.reshape(-1).astype(np.float64)
        step = max(1, int(skip) + 1)
        num_records = self._get_num_records()

        best_scores = np.full(top_k, -np.inf, dtype=np.float64)
        best_ids = np.full(top_k, -1, dtype=np.int64)
        bytes_read = 0
        distance_computations = 0

        for chunk_start in range(0, num_records, CHUNK_ROWS * step):
            n_rows = min(CHUNK_ROWS * step, num_records - chunk_start)
            rows, nb = self._read_rows(chunk_start, n_rows, step)
            bytes_read += nb

            ids = chunk_start + np.arange(0, n_rows, step, dtype=np.int64)
            rows64 = rows.astype(np.float64)
            scores = rows64 @ q
            distance_computations += rows.shape[0]

            all_scores = np.concatenate([best_scores, scores])
            all_ids = np.concatenate([best_ids, ids])
            order = np.lexsort((all_ids, -all_scores))[:top_k]
            best_scores = all_scores[order]
            best_ids = all_ids[order]

        dist_bytes = distance_computations * ROW_BYTES
        result = [int(i) for i in best_ids if i >= 0]
        return result, int(bytes_read), int(dist_bytes)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     nprobe1: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        """
        Top-k cosine-similarity search for ONE query using 2-Level IVF (int8)
        + FWHT + 2-Stage Residual PQ (PQ8 -> PQ16) + exact float32 re-ranking.
        NO CACHE: nothing is stored on `self` or globally; all index and raw
        database files are read from disk on every call.

        Parameters
        ----------
        query   : one vector, shape (DIMENSION,) or (1, DIMENSION)
        nprobe1 : the TUNABLE parameter (2nd parameter): number of Level-1
                  super-clusters (out of 256) to probe. Larger nprobe1 widens
                  the search and increases recall at higher I/O & compute cost.
                  Tuned operating points: 10, 12, 18, 28, 50, 96, 144.
        top_k   : number of neighbours to return (3rd parameter, default 10)

        Returns
        -------
        result     : list of the top_k row ids, best first
                     (row number is the vector ID; ties -> lowest ID)
        bytes_read : bytes read from the database/index files for this query
        dist_bytes : distance_computations * bytes_per_vector_compared
                     for this query
        """
        query = np.asarray(query, dtype=np.float32)
        if query.size != DIMENSION:
            raise ValueError(f"retrieve_one takes ONE query of {DIMENSION} values; "
                             f"got shape {query.shape}")

        idx = self._get_index_dir()
        if not os.path.isfile(os.path.join(idx, "c1.i8")):
            if self._get_num_records() <= 50_000:
                return self._retrieve_one_bruteforce(query, nprobe1, top_k)
            raise FileNotFoundError(
                f"Index files not found in '{idx}'. Build the index first with new_db=True."
            )

        np1, delta, max_nprobe2, r_mid, r_exact = self._resolve_search_params(nprobe1, top_k)

        q32 = query.reshape(-1)
        nq = float(np.linalg.norm(q32))
        qn = (q32 / (nq if nq > 0 else 1.0)).astype(np.float32)
        qn_rot = _fwht(qn)

        cand, b1, d1 = self._shortlist(qn_rot, np1, delta, max_nprobe2, r_mid, r_exact)
        if cand.size == 0:
            return [], int(b1), int(d1)

        sc, b2, d2 = self._exact_scores(qn, cand)
        order = np.lexsort((cand, -sc))[:top_k]
        return [int(i) for i in cand[order]], int(b1 + b2), int(d1 + d2)

    def retrieve(self, queries: Annotated[np.ndarray, (int, DIMENSION)],
                 skip: int, top_k: int = 10) -> Tuple[List[List[int]], int, int]:
        """
        PROVIDED -- DO NOT CHANGE.
        Calls retrieve_one for every query and sums the counters, so costs are
        counted per query.

        Returns
        -------
        results    : list with one list of top_k row ids per query
        bytes_read : sum of bytes_read over all queries
        dist_bytes : sum of dist_bytes over all queries
        """
        queries = np.atleast_2d(np.asarray(queries, dtype=np.float32))
        results = []
        total_bytes_read = 0
        total_dist_bytes = 0
        for query in queries:
            result, bytes_read, dist_bytes = self.retrieve_one(query, skip, top_k)
            results.append(result)
            total_bytes_read += bytes_read
            total_dist_bytes += dist_bytes
        return results, total_bytes_read, total_dist_bytes

    # ------------------------------------------------------------------
    # Similarity measure (provided; kept for reference / checking)
    # ------------------------------------------------------------------
    def _cal_score(self, vec1, vec2):
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        return dot_product / (norm_vec1 * norm_vec2)


# ----------------------------------------------------------------------
# Cost and recall helpers (use them to check your own numbers)
# ----------------------------------------------------------------------
C = 100                     # exchange rate between computation and bytes
FLOAT32_VECTOR_BYTES = 256  # 64 * 4


def total_cost(bytes_read: int, dist_bytes: int) -> float:
    """cost = bytes_read + C * dist_bytes / 256"""
    return bytes_read + C * dist_bytes / FLOAT32_VECTOR_BYTES


def recall_at_k(results: List[List[int]], truth: List[List[int]]) -> float:
    """Mean fraction of the true top-k found, averaged over queries."""
    hits = [len(set(r) & set(t)) / len(t) for r, t in zip(results, truth)]
    return float(np.mean(hits))


if __name__ == "__main__":
    # Small, self-contained self-test: writes a RANDOM 10,000-row database to
    # a temp file, runs the brute-force reference over it, and cleans up.
    # This only exercises the interface and counting shown above -- it says
    # nothing about your own index's recall/cost on the real data.
    #
    # To try this against the real project data instead, point
    # database_file_path at the 20M-row embedding file you were given (see
    # the dataset-generation scripts), e.g.:
    #     db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)
    import time

    demo_path = "demo_db.dat"
    rng = np.random.default_rng(123)
    demo_rows = rng.random((10_000, DIMENSION)).astype(np.float32)
    mm = np.memmap(demo_path, dtype=np.float32, mode="w+", shape=demo_rows.shape)
    mm[:] = demo_rows[:]
    mm.flush()
    del mm

    db = VecDB(database_file_path=demo_path, new_db=False)
    rng = np.random.default_rng(456)
    Q = rng.random((20, DIMENSION)).astype(np.float32)

    truth, b0, d0 = db.retrieve(Q, 0, 10)
    print(f"skip=0  bytes_read={b0:,}  dist_bytes={d0:,}  cost={total_cost(b0, d0):,.0f}")
    for s in (10, 12, 18, 28, 50, 96, 144):
        t0 = time.time()
        res, b, d = db.retrieve(Q, s, 10)
        print(f"skip={s:<2d} recall={recall_at_k(res, truth):.3f}  bytes_read={b:,}  "
              f"dist_bytes={d:,}  cost={total_cost(b, d):,.0f}  10log(cost)={10 * np.log10(total_cost(b, d)):,.0f}  ({time.time()-t0:.2f}s)")
    os.remove(demo_path)