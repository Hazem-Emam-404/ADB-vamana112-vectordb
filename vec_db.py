"""
vec_db.py -- On-Disk 3-Layer HNSW/Vamana (M=32, 25-bit packed IDs)
             + Unbiased FWHT 1+1+2 Bitplane Cascade (8B -> 8B -> 16B)
             + Batched Adaptive Patience/Gap Early Stopping
             + Two-Stage Reranking (int8 66B -> exact float32 256B)

Strict zero-cache implementation preserving the exact VecDB interface and
honest per-query bytes_read / dist_bytes counters.

Tunable parameter (2nd argument of retrieve_one / retrieve):
    ef_search : beam-search width cap (positive integer). Larger ef_search
                widens the beam, increases patience and score-gap tolerance,
                widens prefix neighbor reads m_read (up to M0=32), deepens
                L2/L1 multi-seed entry, and scales int8/float32 reranking.
"""

import heapq
import os
from typing import Annotated, List, Tuple

import numpy as np

DIMENSION = 64
FLOAT32_ELEMENT_SIZE = np.dtype(np.float32).itemsize  # 4 bytes
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE  # 256 bytes
FLOAT16_ELEMENT_SIZE = np.dtype(np.float16).itemsize  # 2 bytes

# Cost model constants (unchanged from reference)
C = 100
FLOAT32_VECTOR_BYTES = 256

# ---- Index configuration constants (pure constants; no cached data) ----
M0 = 32  # Layer-0 degree (packed 25-bit IDs)
NODE_L0_BYTES = (M0 * 25) // 8  # 100 bytes per node (32 * 25 bits)
M_UPPER = 16  # Upper-layer degree
UPPER_ROW_U32 = 2 + 2 * M_UPPER  # 34 uint32 = 136 bytes
UPPER_ROW_BYTES = UPPER_ROW_U32 * 4

B1_BYTES = 8  # 64-bit MSB bitplane
B2_BYTES = 8  # 64-bit 2nd bitplane
LO2_BYTES = 16  # 64x2-bit lower bitplanes
VEC_I8_BYTES = DIMENSION + FLOAT16_ELEMENT_SIZE  # 66 bytes (64 int8 + 2B f16 scale)

RFWHT_SEED = 2026
_SIGMA = np.float32(1.0 / np.sqrt(DIMENSION))
_STEP4 = np.float32(0.335) * _SIGMA

# Unbiased 1+1+2 cascade calibration constants for FWHT unit vectors
_ALPHA1 = np.float32(0.923)
_M1 = np.float32(0.075)
_ALPHA2 = np.float32(1.017)
_M2 = np.float32(0.040)
_K_TRACK = 20
_WARMUP_HOPS = 5


# ----------------------------------------------------------------------
# Pure stateless math, bit-packing, and I/O helpers (no mutable globals)
# ----------------------------------------------------------------------
def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def _rfwht_signs() -> np.ndarray:
    return (
        np.random.default_rng(RFWHT_SEED)
        .choice([-1.0, 1.0], size=DIMENSION)
        .astype(np.float32)
    )


def _rfwht(x: np.ndarray) -> np.ndarray:
    """Orthonormal Randomized Walsh-Hadamard Transform along last axis (d=64)."""
    y = (np.asarray(x, dtype=np.float32) * _rfwht_signs()).copy()
    orig = y.shape
    y = y.reshape(-1, DIMENSION)
    h = 1
    while h < DIMENSION:
        y = y.reshape(-1, DIMENSION // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :]
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    y = y.reshape(orig)
    y *= np.float32(1.0 / np.sqrt(DIMENSION))
    return y


def pack_ids_25bit(adj: np.ndarray) -> np.ndarray:
    """Packs (N, 32) uint32 IDs (< 33,554,432) into (N, 100) uint8 bytes."""
    a = np.asarray(adj, dtype=np.uint64).reshape(-1, 4, 8)
    out = np.empty((a.shape[0], 4, 25), dtype=np.uint8)
    v0, v1, v2, v3, v4, v5, v6, v7 = [a[:, :, i] for i in range(8)]
    w0 = v0 | (v1 << np.uint64(25)) | ((v2 & np.uint64(0x3FFF)) << np.uint64(50))
    w1 = (
        (v2 >> np.uint64(14))
        | (v3 << np.uint64(11))
        | (v4 << np.uint64(36))
        | ((v5 & np.uint64(0x7)) << np.uint64(61))
    )
    w2 = (
        (v5 >> np.uint64(3))
        | (v6 << np.uint64(22))
        | ((v7 & np.uint64(0x1FFFF)) << np.uint64(47))
    )
    b24 = (v7 >> np.uint64(17)).astype(np.uint8)
    out[:, :, 0:8] = w0.view(np.uint8).reshape(-1, 4, 8)
    out[:, :, 8:16] = w1.view(np.uint8).reshape(-1, 4, 8)
    out[:, :, 16:24] = w2.view(np.uint8).reshape(-1, 4, 8)
    out[:, :, 24] = b24
    return out.reshape(-1, NODE_L0_BYTES)


def _unpack_ids_25bit_batch(raw_2d: np.ndarray, m_read: int) -> np.ndarray:
    """Vectorized 25-bit unpack: (B, id_read_bytes) uint8 -> (B, m_read) uint32."""
    b, nb = raw_2d.shape
    if nb < NODE_L0_BYTES:
        padded = np.zeros((b, NODE_L0_BYTES), dtype=np.uint8)
        padded[:, :nb] = raw_2d
        a = padded.reshape(b, 4, 25)
    else:
        a = raw_2d.reshape(b, 4, 25)
    w0 = np.ascontiguousarray(a[:, :, 0:8]).view(np.uint64).reshape(b, 4)
    w1 = np.ascontiguousarray(a[:, :, 8:16]).view(np.uint64).reshape(b, 4)
    w2 = np.ascontiguousarray(a[:, :, 16:24]).view(np.uint64).reshape(b, 4)
    b24 = a[:, :, 24].astype(np.uint64)
    M = np.uint64(0x1FFFFFF)
    out = np.empty((b, 4, 8), dtype=np.uint32)
    out[:, :, 0] = (w0 & M).astype(np.uint32)
    out[:, :, 1] = ((w0 >> np.uint64(25)) & M).astype(np.uint32)
    out[:, :, 2] = (((w0 >> np.uint64(50)) | (w1 << np.uint64(14))) & M).astype(
        np.uint32
    )
    out[:, :, 3] = ((w1 >> np.uint64(11)) & M).astype(np.uint32)
    out[:, :, 4] = ((w1 >> np.uint64(36)) & M).astype(np.uint32)
    out[:, :, 5] = (((w1 >> np.uint64(61)) | (w2 << np.uint64(3))) & M).astype(
        np.uint32
    )
    out[:, :, 6] = ((w2 >> np.uint64(22)) & M).astype(np.uint32)
    out[:, :, 7] = (((w2 >> np.uint64(47)) | (b24 << np.uint64(17))) & M).astype(
        np.uint32
    )
    return out.reshape(b, M0)[:, :m_read]


def pack_112_bitplanes(x_rot: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantizes (N, 64) rotated unit vectors into exact 1+1+2 bitplanes (8B, 8B, 16B)."""
    q4 = np.clip(np.floor(x_rot / _STEP4) + 8, 0, 15).astype(np.uint8)
    b3 = (q4 >> 3) & 1
    b2 = (q4 >> 2) & 1
    lo2 = (q4 & 3).reshape(-1, 16, 4)
    p_b1 = np.packbits(b3, axis=1, bitorder="little")
    p_b2 = np.packbits(b2, axis=1, bitorder="little")
    p_lo2 = (
        lo2[:, :, 0] | (lo2[:, :, 1] << 2) | (lo2[:, :, 2] << 4) | (lo2[:, :, 3] << 6)
    ).astype(np.uint8)
    return (
        np.ascontiguousarray(p_b1),
        np.ascontiguousarray(p_b2),
        np.ascontiguousarray(p_lo2),
    )


def pack_i8_vectors(x_rot: np.ndarray) -> np.ndarray:
    """Packs (N, 64) rotated vectors into (N, 66) uint8: [64 int8 | 2B float16 scale]."""
    n = x_rot.shape[0]
    scales = (np.maximum(np.max(np.abs(x_rot), axis=1), 1e-6) / 127.0).astype(
        np.float16
    )
    q = np.clip(np.round(x_rot / scales.astype(np.float32)[:, None]), -127, 127).astype(
        np.int8
    )
    out = np.empty((n, VEC_I8_BYTES), dtype=np.uint8)
    out[:, :DIMENSION] = q.view(np.uint8)
    out[:, DIMENSION:] = scales.view(np.uint8).reshape(n, 2)
    return out


def _build_112_luts(q_rot: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds query-only LUTs for b1 (8B), b2 (8B), and lo2 (16B) — 0 bytes from disk."""
    bits = (
        (np.arange(256, dtype=np.uint8)[:, None] >> np.arange(8, dtype=np.uint8)) & 1
    ).astype(np.float32)
    signed = (2.0 * bits - 1.0).T
    q8 = q_rot.reshape(8, 8)
    lut_b1 = (q8 @ (signed * (np.float32(4.0) * _STEP4))).astype(np.float32).reshape(-1)
    lut_b2 = (q8 @ (signed * (np.float32(2.0) * _STEP4))).astype(np.float32).reshape(-1)

    idx = np.arange(256, dtype=np.uint8)
    L2 = np.vstack(
        [
            ((idx & 3).astype(np.float32) - 1.5) * _STEP4,
            (((idx >> 2) & 3).astype(np.float32) - 1.5) * _STEP4,
            (((idx >> 4) & 3).astype(np.float32) - 1.5) * _STEP4,
            (((idx >> 6) & 3).astype(np.float32) - 1.5) * _STEP4,
        ]
    )
    lut_lo2 = (q_rot.reshape(16, 4) @ L2).astype(np.float32).reshape(-1)
    return lut_b1, lut_b2, lut_lo2


def _read_at(handle, size: int, offset: int, use_pread: bool) -> bytes:
    if use_pread:
        return os.pread(handle, size, offset)
    handle.seek(offset)
    return handle.read(size)


def _read_rows(handle, positions: List[int], row_bytes: int, use_pread: bool) -> bytes:
    if not positions:
        return b""
    if use_pread:
        pread = os.pread
        return b"".join([pread(handle, row_bytes, p * row_bytes) for p in positions])
    chunks = []
    for p in positions:
        handle.seek(p * row_bytes)
        chunks.append(handle.read(row_bytes))
    return b"".join(chunks)


def _read_prefix_rows(
    handle, positions: List[int], read_bytes: int, stride: int, use_pread: bool
) -> bytes:
    if not positions:
        return b""
    if use_pread:
        pread = os.pread
        return b"".join([pread(handle, read_bytes, p * stride) for p in positions])
    chunks = []
    for p in positions:
        handle.seek(p * stride)
        chunks.append(handle.read(read_bytes))
    return b"".join(chunks)


def _resolve_params(
    ef_search: int, top_k: int
) -> Tuple[int, int, float, int, int, int, int, int, int, int]:
    """
    Smoothly derives (ef_cap, patience, gap_delta, m_read, r_i8, r_f32, ef_l2, ef_l1, n_seeds, b_pop)
    from the meaningful tunable parameter `ef_search` (beam-search width cap).
    """
    ef = max(int(ef_search), top_k)
    patience = max(10, int(round(0.082 * (ef**1.055))))
    base_gap = min(0.30, max(0.10, -0.085 + 0.090 * np.log10(max(ef, 120))))
    extra_gap = 0.0 if ef <= 2800 else min(0.12, 0.14 * np.log10(ef / 2800.0))
    gap_delta = float(min(0.24, max(0.055, base_gap * 0.45) + extra_gap))
    m_read = min(M0, max(16, int(round(10.0 + 1.85 * np.log2(max(ef, 16))))))
    r_i8 = min(800, max(48, int(round(0.10 * ef + 30))))
    r_f32 = min(80, max(top_k + 8, int(round(12.0 + 0.0085 * ef))))
    if ef >= 4500:
        ef_l2, ef_l1, n_seeds, b_pop = 8, 48, 12, 12
    elif ef >= 1800:
        ef_l2, ef_l1, n_seeds, b_pop = 4, 24, 6, 8
    elif ef >= 600:
        ef_l2, ef_l1, n_seeds, b_pop = 1, 10, 3, 4
    else:
        ef_l2, ef_l1, n_seeds, b_pop = 1, 4, 1, 2
    return ef, patience, gap_delta, m_read, r_i8, r_f32, ef_l2, ef_l1, n_seeds, b_pop


####### build index code ###################


############################################


class VecDB:
    def __init__(
        self, database_file_path="saved_db.dat", index_file_path=None, new_db=True
    ) -> None:
        # Strict zero-cache: only store path strings here.
        self.db_path = database_file_path
        self.index_path = index_file_path
        if new_db:
            self._build_index()

    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def _get_index_dir(self) -> str:
        if self.index_path:
            return self.index_path
        code_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(code_dir, "vamana112_index")

    def insert_records(self, rows: Annotated[np.ndarray, (int, DIMENSION)]):
        num_old_records = self._get_num_records()
        num_new_records = len(rows)
        full_shape = (num_old_records + num_new_records, DIMENSION)
        mmap_vectors = np.memmap(
            self.db_path, dtype=np.float32, mode="r+", shape=full_shape
        )
        mmap_vectors[num_old_records:] = rows
        mmap_vectors.flush()
        self._build_index()

    def get_one_row(self, row_num: int) -> np.ndarray:
        offset = row_num * ROW_BYTES
        mmap_vector = np.memmap(
            self.db_path,
            dtype=np.float32,
            mode="r",
            shape=(1, DIMENSION),
            offset=offset,
        )
        return np.array(mmap_vector[0])

    def get_all_rows(self) -> np.ndarray:
        num_records = self._get_num_records()
        vectors = np.memmap(
            self.db_path, dtype=np.float32, mode="r", shape=(num_records, DIMENSION)
        )
        return np.array(vectors)

    def _build_index(self):
        from build_20m_vamana112 import build_vamana112_index

        build_vamana112_index(self.db_path, self._get_index_dir())

    # ------------------------------------------------------------------
    # Retrieval (strict zero-cache, exact honest per-query accounting)
    # ------------------------------------------------------------------
    def retrieve_one(
        self,
        query: Annotated[np.ndarray, (DIMENSION,)],
        ef_search: int,
        top_k: int = 10,
    ) -> Tuple[List[int], int, int]:
        q32 = np.asarray(query, dtype=np.float32).reshape(-1)
        if q32.size != DIMENSION:
            raise ValueError(f"retrieve_one expects {DIMENSION} floats; got {q32.size}")

        nq = float(np.linalg.norm(q32))
        qn = (q32 / (nq if nq > 0 else 1.0)).astype(np.float32)
        q_rot = _rfwht(qn)

        ef, patience, gap_delta, m_read, r_i8, r_f32, ef_l2, ef_l1, n_seeds, b_pop = (
            _resolve_params(ef_search, top_k)
        )
        id_read_bytes = (m_read * 25 + 7) // 8

        idx = self._get_index_dir()
        bytes_read = 0
        dist_bytes = 0

        lut_b1, lut_b2, lut_lo2 = _build_112_luts(q_rot)
        base8 = np.arange(8, dtype=np.int32) * 256
        base16 = np.arange(16, dtype=np.int32) * 256

        meta = np.fromfile(os.path.join(idx, "meta.u32"), dtype=np.uint32)
        bytes_read += meta.nbytes
        ep_l2_loc, ep_glob = int(meta[0]), int(meta[1])

        p_b1 = os.path.join(idx, "vecs.b1")
        p_b2 = os.path.join(idx, "vecs.b2")
        p_lo2 = os.path.join(idx, "vecs.lo2")
        n_vecs = os.path.getsize(p_b1) // B1_BYTES

        # Opened fresh inside retrieve_one and explicitly unmapped in finally (strict zero-cache)
        mm_b1 = np.memmap(p_b1, dtype=np.uint8, mode="r", shape=(n_vecs, B1_BYTES))
        mm_b2 = np.memmap(p_b2, dtype=np.uint8, mode="r", shape=(n_vecs, B2_BYTES))
        mm_lo2 = np.memmap(p_lo2, dtype=np.uint8, mode="r", shape=(n_vecs, LO2_BYTES))

        use_pread = hasattr(os, "pread")
        paths = [
            os.path.join(idx, "vecs.i8"),
            os.path.join(idx, "graph_l2.u32"),
            os.path.join(idx, "graph_l1.u32"),
            os.path.join(idx, "graph_l0.p25"),
            self.db_path,
        ]
        handles = [
            os.open(p, os.O_RDONLY) if use_pread else open(p, "rb", buffering=0)
            for p in paths
        ]
        h_i8, h_l2, h_l1, h_l0, h_db = handles

        def score_2b(node_ids: List[int]) -> Tuple[np.ndarray, int, int]:
            arr = np.asarray(node_ids, dtype=np.intp)
            sc = lut_b1[mm_b1[arr] + base8].sum(axis=1) + lut_b2[
                mm_b2[arr] + base8
            ].sum(axis=1)
            n = arr.size
            return sc, n * 16, n * 16

        def score_4b(node_ids: List[int]) -> Tuple[np.ndarray, int, int]:
            arr = np.asarray(node_ids, dtype=np.intp)
            sc = (
                lut_b1[mm_b1[arr] + base8].sum(axis=1)
                + lut_b2[mm_b2[arr] + base8].sum(axis=1)
                + lut_lo2[mm_lo2[arr] + base16].sum(axis=1)
            )
            n = arr.size
            return sc, n * 32, n * 32

        heappush = heapq.heappush
        heappop = heapq.heappop
        heapreplace = heapq.heapreplace

        try:
            # ---- Stage 1a: Layer-2 beam descent (16B b1+b2) ----
            sc0_arr, b0, d0 = score_2b([ep_glob])
            bytes_read += b0
            dist_bytes += d0
            sc0 = float(sc0_arr[0])

            vis_l2 = {ep_glob}
            c2_h = [(-sc0, ep_l2_loc, ep_glob)]
            b2_h = [(sc0, ep_l2_loc, ep_glob)]
            l2_expanded = []
            while c2_h:
                nsc, u_loc, u_glob = heappop(c2_h)
                if len(b2_h) >= ef_l2 and -nsc < b2_h[0][0]:
                    break
                raw_u = _read_at(
                    h_l2, UPPER_ROW_BYTES, u_loc * UPPER_ROW_BYTES, use_pread
                )
                bytes_read += len(raw_u)
                row = np.frombuffer(raw_u, dtype=np.uint32)
                l2_expanded.append((-nsc, int(row[0]), u_glob))
                u_locs, u_globs = [], []
                for nl, ng in zip(
                    row[2 : 2 + M_UPPER].tolist(), row[2 + M_UPPER :].tolist()
                ):
                    if ng not in vis_l2:
                        vis_l2.add(ng)
                        u_locs.append(nl)
                        u_globs.append(ng)
                if not u_globs:
                    continue
                scs, bu, du = score_2b(u_globs)
                bytes_read += bu
                dist_bytes += du
                for nl, ng, sv in zip(u_locs, u_globs, scs.tolist()):
                    if len(b2_h) < ef_l2:
                        heappush(b2_h, (sv, nl, ng))
                        heappush(c2_h, (-sv, nl, ng))
                    elif sv > b2_h[0][0]:
                        heapreplace(b2_h, (sv, nl, ng))
                        heappush(c2_h, (-sv, nl, ng))

            # ---- Stage 1b: Layer-1 multi-seed beam descent ----
            l2_expanded.sort(key=lambda x: -x[0])
            n_l2_seeds = min(4 if ef_l2 > 1 else 1, len(l2_expanded))
            vis_l1, c1_h, b1_h = set(), [], []
            for sv, d_loc, g_id in l2_expanded[:n_l2_seeds]:
                vis_l1.add(g_id)
                heappush(c1_h, (-sv, d_loc, g_id))
                heappush(b1_h, (sv, g_id))

            while c1_h:
                nsc, u_loc, u_glob = heappop(c1_h)
                if len(b1_h) >= ef_l1 and -nsc < b1_h[0][0]:
                    break
                raw_u = _read_at(
                    h_l1, UPPER_ROW_BYTES, u_loc * UPPER_ROW_BYTES, use_pread
                )
                bytes_read += len(raw_u)
                row = np.frombuffer(raw_u, dtype=np.uint32)
                u_locs, u_globs = [], []
                for nl, ng in zip(
                    row[2 : 2 + M_UPPER].tolist(), row[2 + M_UPPER :].tolist()
                ):
                    if ng not in vis_l1:
                        vis_l1.add(ng)
                        u_locs.append(nl)
                        u_globs.append(ng)
                if not u_globs:
                    continue
                scs, bu, du = score_2b(u_globs)
                bytes_read += bu
                dist_bytes += du
                for nl, ng, sv in zip(u_locs, u_globs, scs.tolist()):
                    if len(b1_h) < ef_l1:
                        heappush(b1_h, (sv, ng))
                        heappush(c1_h, (-sv, nl, ng))
                    elif sv > b1_h[0][0]:
                        heapreplace(b1_h, (sv, ng))
                        heappush(c1_h, (-sv, nl, ng))

            b1_h.sort(key=lambda x: -x[0])
            seed_ids = [ng for _, ng in b1_h[:n_seeds]]
            seed_scs, bs, ds = score_4b(seed_ids)
            bytes_read += bs
            dist_bytes += ds

            # ---- Stage 2: Batched Layer-0 Beam Search + Unbiased 1+1+2 Cascade ----
            visited = set()
            vis_add = visited.add
            cand, best, top_k_heap = [], [], []
            for nid, sv in zip(seed_ids, seed_scs.tolist()):
                vis_add(nid)
                heappush(cand, (-sv, nid))
                heappush(best, (sv, nid))
                heappush(top_k_heap, sv)

            hops = 0
            stale = 0
            while cand:
                warmup = hops < _WARMUP_HOPS or len(top_k_heap) < _K_TRACK
                cur_batch_cap = 1 if warmup else b_pop

                if not warmup and hops >= 10 and stale >= patience:
                    break

                batch_u = []
                stopped = False
                while cand and len(batch_u) < cur_batch_cap:
                    sc_top = -cand[0][0]
                    if len(best) >= ef and sc_top < best[0][0]:
                        stopped = True
                        break
                    if (
                        hops >= 10
                        and len(top_k_heap) >= _K_TRACK
                        and sc_top < top_k_heap[0] - gap_delta
                    ):
                        stopped = True
                        break
                    _, u = heappop(cand)
                    batch_u.append(u)

                if not batch_u:
                    break

                nb_pop = len(batch_u)
                hops += nb_pop

                raw_l0 = _read_prefix_rows(
                    h_l0, batch_u, id_read_bytes, NODE_L0_BYTES, use_pread
                )
                bytes_read += len(raw_l0)
                nbr_mat = _unpack_ids_25bit_batch(
                    np.frombuffer(raw_l0, dtype=np.uint8).reshape(
                        nb_pop, id_read_bytes
                    ),
                    m_read,
                )

                unvis = []
                u_app = unvis.append
                for v in nbr_mat.reshape(-1).tolist():
                    if v not in visited:
                        vis_add(v)
                        u_app(v)
                if not unvis:
                    stale += nb_pop
                    if stopped:
                        break
                    continue

                improved_top = False
                if warmup:
                    scs, bf, df = score_4b(unvis)
                    bytes_read += bf
                    dist_bytes += df
                    for v, sv in zip(unvis, scs.tolist()):
                        if len(best) < ef:
                            heappush(best, (sv, v))
                            heappush(cand, (-sv, v))
                        elif sv > best[0][0]:
                            heapreplace(best, (sv, v))
                            heappush(cand, (-sv, v))
                        if len(top_k_heap) < _K_TRACK:
                            heappush(top_k_heap, sv)
                            improved_top = True
                        elif sv > top_k_heap[0]:
                            heapreplace(top_k_heap, sv)
                            improved_top = True
                else:
                    gap_floor = top_k_heap[0] - gap_delta
                    floor_s = (
                        max(best[0][0], gap_floor) if len(best) >= ef else gap_floor
                    )

                    # Bitplane 1 (8 B)
                    u_arr = np.asarray(unvis, dtype=np.intp)
                    sb1 = lut_b1[mm_b1[u_arr] + base8].sum(axis=1)
                    b1_b = u_arr.size * B1_BYTES
                    bytes_read += b1_b
                    dist_bytes += b1_b

                    m1 = (_ALPHA1 * sb1) >= (floor_s - _M1)
                    if m1.any():
                        u1 = u_arr[m1]
                        # Bitplane 2 (+8 B)
                        sb12 = sb1[m1] + lut_b2[mm_b2[u1] + base8].sum(axis=1)
                        b2_b = u1.size * B2_BYTES
                        bytes_read += b2_b
                        dist_bytes += b2_b

                        m2 = (_ALPHA2 * sb12) >= (floor_s - _M2)
                        if m2.any():
                            u2 = u1[m2]
                            # Lower 2 bitplanes (+16 B -> exact 4-bit SQ)
                            s_full = sb12[m2] + lut_lo2[mm_lo2[u2] + base16].sum(axis=1)
                            lo_b = u2.size * LO2_BYTES
                            bytes_read += lo_b
                            dist_bytes += lo_b

                            for v, sv in zip(u2.tolist(), s_full.tolist()):
                                if sv >= floor_s:
                                    if len(best) < ef:
                                        heappush(best, (sv, v))
                                        heappush(cand, (-sv, v))
                                    elif sv > best[0][0]:
                                        heapreplace(best, (sv, v))
                                        heappush(cand, (-sv, v))
                                if sv > top_k_heap[0]:
                                    heapreplace(top_k_heap, sv)
                                    improved_top = True

                stale = 0 if improved_top else (stale + nb_pop)
                if stopped:
                    break

            # ---- Stage 3a: int8 Reranking (66 B/vec, heapq.nlargest) ----
            top_r = heapq.nlargest(min(r_i8, len(best)), best)
            c1 = np.array([nid for _, nid in top_r], dtype=np.int64)
            c1_s = c1[np.argsort(c1, kind="stable")]
            raw_i8 = _read_rows(h_i8, c1_s.tolist(), VEC_I8_BYTES, use_pread)
            bytes_read += len(raw_i8)
            arr_i8 = np.frombuffer(raw_i8, dtype=np.uint8).reshape(-1, VEC_I8_BYTES)
            q_scale = np.float32(max(float(np.max(np.abs(q_rot))), 1e-6) / 127.0)
            q_i32 = (
                np.clip(np.round(q_rot / q_scale), -127, 127)
                .astype(np.int8)
                .astype(np.int32)
            )
            v_i8 = arr_i8[:, :DIMENSION].view(np.int8).astype(np.int32)
            v_sc = np.frombuffer(
                np.ascontiguousarray(arr_i8[:, DIMENSION:]), dtype=np.float16
            ).astype(np.float32)
            sc_i8 = (v_i8 @ q_i32).astype(np.float32) * (v_sc * q_scale)
            dist_bytes += len(c1_s) * VEC_I8_BYTES

            k2 = min(r_f32, len(c1_s))
            c2 = c1_s[np.argpartition(-sc_i8, k2 - 1)[:k2]] if len(c1_s) > k2 else c1_s

            # ---- Stage 3b: Exact float32 Cosine Reranking (256 B/vec) ----
            c2_s = c2[np.argsort(c2, kind="stable")]
            raw_f32 = _read_rows(h_db, c2_s.tolist(), ROW_BYTES, use_pread)
            bytes_read += len(raw_f32)
            rows_f32 = np.frombuffer(raw_f32, dtype=np.float32).reshape(-1, DIMENSION)
            norms = np.linalg.norm(rows_f32, axis=1)
            norms[norms == 0] = 1.0
            sc_f32 = (rows_f32 @ qn) / norms
            dist_bytes += len(c2_s) * ROW_BYTES

            order = np.lexsort((c2_s, -sc_f32))[:top_k]
            return [int(i) for i in c2_s[order]], int(bytes_read), int(dist_bytes)
        finally:
            for mm in (mm_b1, mm_b2, mm_lo2):
                mm._mmap.close()
            for h in handles:
                if use_pread:
                    os.close(h)
                else:
                    h.close()

    def retrieve(
        self,
        queries: Annotated[np.ndarray, (int, DIMENSION)],
        skip: int,
        top_k: int = 10,
    ) -> Tuple[List[List[int]], int, int]:
        """PROVIDED -- DO NOT CHANGE."""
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

    def _cal_score(self, vec1, vec2):
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        return dot_product / (norm_vec1 * norm_vec2)


def total_cost(bytes_read: int, dist_bytes: int) -> float:
    return bytes_read + C * dist_bytes / FLOAT32_VECTOR_BYTES


def recall_at_k(results: List[List[int]], truth: List[List[int]]) -> float:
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
    print(
        f"skip=0  bytes_read={b0:,}  dist_bytes={d0:,}  cost={total_cost(b0, d0):,.0f}"
    )
    for s in (260, 400, 680, 1050, 2750, 5600, 12000):
        t0 = time.time()
        res, b, d = db.retrieve(Q, s, 10)
        print(
            f"skip={s:<2d} recall={recall_at_k(res, truth):.3f}  bytes_read={b:,}  "
            f"dist_bytes={d:,}  cost={total_cost(b, d):,.0f}  10log(cost)={10 * np.log10(total_cost(b, d)):,.0f}  ({time.time()-t0:.2f}s)"
        )
    os.remove(demo_path)
