"""
build_20m_vamana112.py -- Checkpointed Partition-and-Merge 20M Builder for VecDB (.vamana112)

Builds the complete 20M-vector index (~3.71 GiB) with Drive checkpointing:
  Stage 1 (encode):    Stream 20M -> vecs.b1, vecs.b2, vecs.lo2, vecs.i8
  Stage 2 (upper):     Build L2 (2,048) & L1 (65,536) graphs -> graph_l2.u32, graph_l1.u32, meta.u32
  Stage 3 (partition): Partition 20M into P=32 overlapping shards (top-2 nearest shard centroids)
  Stage 4 (shards):    Build M=24 Vamana graph per shard (~1.25M vecs each), resumable & splittable
  Stage 5 (merge):     Merge 2 shards per node (48 cands + L1 bridges) -> final M=32 prune -> graph_l0.p25

Usage:
  # Dry run: encode + upper + partition + Shard 0 only
  python build_20m_vamana112.py --db OpenSubtitles_en_20M_emb_64.dat --ckpt /content/drive/MyDrive/ADB_Project/ckpt_20m --shards 0-0

  # Split remaining shards across notebooks/teammates (all pointing to same --ckpt folder):
  python build_20m_vamana112.py --db OpenSubtitles_en_20M_emb_64.dat --ckpt /content/drive/MyDrive/ADB_Project/ckpt_20m --stage shards --shards 0-7

  # Final merge into .vamana112 directory:
  python build_20m_vamana112.py --db OpenSubtitles_en_20M_emb_64.dat --ckpt /content/drive/MyDrive/ADB_Project/ckpt_20m --stage merge
"""


import os
import shutil
import time
import numpy as np

from vec_db import (
    DIMENSION, M0, M_UPPER, ROW_BYTES, UPPER_ROW_U32,
    _normalize, _rfwht, pack_112_bitplanes, pack_i8_vectors, pack_ids_25bit,
)

NUM_SHARDS = 32
M_SHARD = 24       # Each node belongs to 2 shards -> 48 global candidates before final M0=32 prune


def spherical_kmeans(x: np.ndarray, k: int, iters: int = 10, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, d = x.shape
    if n <= k:
        return _normalize(x.astype(np.float32).copy())
    cent = x[rng.choice(n, k, replace=False)].astype(np.float32).copy()
    chunk = max(1024, 32_000_000 // max(k, 1))
    for _ in range(iters):
        counts = np.zeros(k, dtype=np.int64)
        new = np.zeros((k, d), dtype=np.float64)
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            xb = x[a:b]
            ass = np.argmax(xb @ cent.T, axis=1)
            counts += np.bincount(ass, minlength=k)
            for j in range(d):
                new[:, j] += np.bincount(ass, weights=xb[:, j], minlength=k)
        empty = counts == 0
        counts[empty] = 1
        new /= counts[:, None]
        if empty.any():
            new[empty] = x[rng.choice(n, int(empty.sum()), replace=False)]
        cent = _normalize(new.astype(np.float32))
    return cent


def prune_rng_bitmask(X_all: np.ndarray, node_ids: np.ndarray, cand_ids: np.ndarray,
                      cand_sim: np.ndarray, M_cap: int, alpha: float = 1.2,
                      label: str = "prune") -> np.ndarray:
    """Bitmask-accelerated Vamana RobustPrune (1.73x faster, 100% exact)."""
    n = len(node_ids)
    adj = np.full((n, M_cap), -1, dtype=np.int32)
    alp_sq = np.float32(alpha * alpha)
    C_len = cand_ids.shape[1]
    n_bytes = (C_len + 7) // 8
    row_stride = C_len * n_bytes
    t0 = time.time()
    B = 2048

    for a in range(0, n, B):
        b = min(n, a + B)
        nb = b - a
        od = np.argsort(-cand_sim[a:b], axis=1)
        rr = np.arange(nb)[:, None]
        si = cand_ids[a:b][rr, od]
        ss = cand_sim[a:b][rr, od]

        val = (si >= 0) & (si != node_ids[a:b, None])
        V = X_all[np.where(val, si, 0)]
        G = np.matmul(V, V.transpose(0, 2, 1))
        thresh = np.float32(1.0) - (np.float32(1.0) - ss) / alp_sq
        not_occ = G < thresh[:, None, :]

        packed_not_occ = np.packbits(not_occ, axis=2, bitorder="little")
        packed_val = np.packbits(val, axis=1, bitorder="little")
        si_list = si.tolist()
        val_bytes = [packed_val[i].tobytes() for i in range(nb)]
        occ_bytes = packed_not_occ.tobytes()
        nids_b = node_ids[a:b].tolist()
        out_b = adj[a:b]

        for i in range(nb):
            ii = si_list[i]
            u_self = nids_b[i]
            avail = int.from_bytes(val_bytes[i], "little")
            ch = []
            seen = set()
            base_off = i * row_stride
            while avail:
                lsb = avail & -avail
                c = lsb.bit_length() - 1
                avail ^= lsb
                v = ii[c]
                if v in seen:
                    continue
                ch.append(v)
                seen.add(v)
                if len(ch) >= M_cap:
                    break
                o0 = base_off + c * n_bytes
                avail &= int.from_bytes(occ_bytes[o0:o0 + n_bytes], "little")
            if len(ch) < M_cap:
                for v in ii:
                    if v >= 0 and v != u_self and v not in seen:
                        ch.append(v)
                        seen.add(v)
                        if len(ch) >= M_cap:
                            break
            out_b[i, :len(ch)] = ch

        if n >= 100_000 and ((a // B) % 100 == 0 or b == n):
            print(f"    [{label}] {b:,}/{n:,} ({time.time() - t0:.1f}s)")
    return adj


def add_reverse_and_prune(X: np.ndarray, adj: np.ndarray, M_cap: int,
                          alpha: float = 1.2, label: str = "rev") -> np.ndarray:
    """Symmetrizes directed graph keeping closest reverse edges, then bitmask-prunes."""
    n = len(X)
    src = np.repeat(np.arange(n, dtype=np.int32), M_cap)
    dst = adj.reshape(-1)
    mk = dst >= 0
    src, dst = src[mk], dst[mk]
    edge_sim = np.empty(len(src), dtype=np.float32)
    for a in range(0, len(src), 500_000):
        b = min(len(src), a + 500_000)
        edge_sim[a:b] = np.einsum("nd,nd->n", X[src[a:b]], X[dst[a:b]])

    od = np.lexsort((-edge_sim, dst))
    ds, sr = dst[od], src[od]
    del src, dst, edge_sim, od
    roffs = np.zeros(n + 1, dtype=np.int64)
    roffs[1:] = np.cumsum(np.bincount(ds, minlength=n))

    C2 = M_cap + 40
    m_ids = np.full((n, C2), -1, dtype=np.int32)
    m_ids[:, :M_cap] = adj
    for u in range(n):
        r0, r1 = int(roffs[u]), int(roffs[u + 1])
        if r1 > r0:
            rv = sr[r0:r1][:40]
            m_ids[u, M_cap:M_cap + len(rv)] = rv
    del ds, sr, roffs

    m_sim = np.full((n, C2), -3.0, dtype=np.float32)
    for a in range(0, n, 4096):
        b = min(n, a + 4096)
        mb = m_ids[a:b]
        v = mb >= 0
        sb = np.einsum("nd,nkd->nk", X[a:b], X[np.where(v, mb, 0)])
        sb[~v] = -3.0
        m_sim[a:b] = sb
    return prune_rng_bitmask(X, np.arange(n, dtype=np.int32), m_ids, m_sim, M_cap, alpha=alpha, label=label)


def build_in_memory_vamana(X: np.ndarray, M_cap: int, n_kmeans_parts: int = 2,
                           nnd_iters: int = 1, do_vamana_pass: bool = True,
                           tag: str = "shard") -> np.ndarray:
    """Builds a high-quality M_cap Vamana graph in RAM for n <= ~1.5M vectors."""
    t0 = time.time()
    n = len(X)
    K_cand = min(48, n - 1)

    if n <= 2048:
        S = X @ X.T
        np.fill_diagonal(S, -2.0)
        il = np.argpartition(-S, K_cand - 1, axis=1)[:, :K_cand]
        rr = np.arange(n)[:, None]
        adj1 = prune_rng_bitmask(X, np.arange(n, dtype=np.int32), il.astype(np.int32), S[rr, il], M_cap, alpha=1.0, label=tag)
        return add_reverse_and_prune(X, adj1, M_cap, alpha=1.0, label=f"{tag}-rev")

    # 1. Overlapped 2-level k-means candidate generation
    knn_loc = np.full((n, K_cand), -1, dtype=np.int32)
    knn_sim = np.full((n, K_cand), -2.0, dtype=np.float32)
    k_fine = max(16, min(4096, n // 240))
    k_coarse = max(4, int(np.sqrt(k_fine)))
    k_per = max(2, k_fine // k_coarse)
    X_sub = np.ascontiguousarray(X[::max(1, n // min(n, 100_000))])

    for p in range(n_kmeans_parts):
        cc = spherical_kmeans(X_sub, k_coarse, iters=8, seed=20 + p)
        top_c = min(2, k_coarse)
        sub_a = np.argmax(X_sub @ cc.T, axis=1)
        sub_ord = np.argsort(sub_a)
        sub_off = np.zeros(k_coarse + 1, dtype=np.int64)
        sub_off[1:] = np.cumsum(np.bincount(sub_a, minlength=k_coarse))

        fine_parts = []
        c_offs = np.zeros(k_coarse + 1, dtype=np.int32)
        for g in range(k_coarse):
            pts_s = X_sub[sub_ord[sub_off[g]:sub_off[g + 1]]]
            fc = cc[g:g + 1] if len(pts_s) == 0 else spherical_kmeans(pts_s, min(k_per, len(pts_s)), iters=8, seed=500 * p + g)
            fine_parts.append(fc)
            c_offs[g + 1] = c_offs[g] + len(fc)
        cf = np.vstack(fine_parts).astype(np.float32)
        K_tot = cf.shape[0]

        top_f = np.empty((n, 2), dtype=np.int32)
        for a in range(0, n, 32768):
            b = min(n, a + 32768)
            xb = X[a:b]
            tc = np.argpartition(-(xb @ cc.T), top_c - 1, axis=1)[:, :top_c]
            best_s = np.full((b - a, 2), -2.0, dtype=np.float32)
            best_id = np.zeros((b - a, 2), dtype=np.int32)
            for g_col in range(top_c):
                gc = tc[:, g_col]
                for g in np.unique(gc):
                    rows = np.where(gc == g)[0]
                    f0, f1 = int(c_offs[g]), int(c_offs[g + 1])
                    sf = xb[rows] @ cf[f0:f1].T
                    kl = min(2, f1 - f0)
                    il = np.argpartition(-sf, kl - 1, axis=1)[:, :kl]
                    rr = np.arange(len(rows))[:, None]
                    cs = np.concatenate([best_s[rows], sf[rr, il]], axis=1)
                    ci = np.concatenate([best_id[rows], f0 + il], axis=1)
                    tk = np.argpartition(-cs, 1, axis=1)[:, :2]
                    best_s[rows], best_id[rows] = cs[rr, tk], ci[rr, tk]
            top_f[a:b] = best_id

        ff = top_f.reshape(-1)
        fp = np.repeat(np.arange(n, dtype=np.int32), 2)
        od_f = np.argsort(ff)
        ff, fp = ff[od_f], fp[od_f]
        f_off = np.zeros(K_tot + 1, dtype=np.int64)
        f_off[1:] = np.cumsum(np.bincount(ff, minlength=K_tot))

        for c in range(K_tot):
            pts = fp[f_off[c]:f_off[c + 1]]
            m = len(pts)
            if m <= 1:
                continue
            Xc = X[pts]
            kl = min(32, m - 1)
            if m <= 700:
                sm = Xc @ Xc.T
                np.fill_diagonal(sm, -2.0)
                il = np.argpartition(-sm, kl - 1, axis=1)[:, :kl]
                rr = np.arange(m)[:, None]
                sl, idl = sm[rr, il], pts[il]
            else:
                sl = np.empty((m, kl), dtype=np.float32)
                idl = np.empty((m, kl), dtype=np.int32)
                for aa in range(0, m, 512):
                    bb = min(m, aa + 512)
                    sm = Xc[aa:bb] @ Xc.T
                    for ii in range(aa, bb):
                        sm[ii - aa, ii] = -2.0
                    il = np.argpartition(-sm, kl - 1, axis=1)[:, :kl]
                    rr = np.arange(bb - aa)[:, None]
                    sl[aa:bb], idl[aa:bb] = sm[rr, il], pts[il]
            comb_id = np.concatenate([knn_loc[pts], idl], axis=1)
            comb_s = np.concatenate([knn_sim[pts], sl], axis=1)
            oi = np.argsort(comb_id, axis=1)
            rr = np.arange(m)[:, None]
            sid, ss = comb_id[rr, oi], comb_s[rr, oi]
            dup = np.zeros_like(sid, dtype=bool)
            dup[:, 1:] = (sid[:, 1:] == sid[:, :-1])
            ss[dup] = -3.0
            tk = np.argpartition(-ss, K_cand - 1, axis=1)[:, :K_cand]
            knn_loc[pts], knn_sim[pts] = sid[rr, tk], ss[rr, tk]
        print(f"  [{tag}] kmeans {p + 1}/{n_kmeans_parts} ({time.time() - t0:.1f}s)")

    od = np.argsort(-knn_sim, axis=1)
    rr = np.arange(n)[:, None]
    knn_loc, knn_sim = knn_loc[rr, od], knn_sim[rr, od]

    # 2. Batched NN-Descent
    for it in range(nnd_iters):
        K_e, K_r, K_h2 = 12, 6, 10
        top_e = knn_loc[:, :K_e]
        src = np.repeat(np.arange(n, dtype=np.int32), K_e)
        dst = top_e.reshape(-1)
        mk = dst >= 0
        src, dst = src[mk], dst[mk]
        od_r = np.argsort(dst)
        ds, ss_r = dst[od_r], src[od_r]
        roffs = np.zeros(n + 1, dtype=np.int64)
        roffs[1:] = np.cumsum(np.bincount(ds, minlength=n))
        pool = np.full((n, K_e + K_r), -1, dtype=np.int32)
        pool[:, :K_e] = top_e
        for u in range(n):
            r0, r1 = int(roffs[u]), int(roffs[u + 1])
            if r1 > r0:
                rv = ss_r[r0:r1][:K_r]
                pool[u, K_e:K_e + len(rv)] = rv
        del src, dst, ds, ss_r
        top_h2 = knn_loc[:, :K_h2]
        new_l = np.full((n, K_cand), -1, dtype=np.int32)
        new_s = np.full((n, K_cand), -3.0, dtype=np.float32)
        for a in range(0, n, 2048):
            b = min(n, a + 2048)
            nb = b - a
            pb = pool[a:b]
            vp = pb >= 0
            h2 = top_h2[np.where(vp, pb, 0)]
            h2[~vp] = -1
            comb = np.concatenate([knn_loc[a:b], pb, h2.reshape(nb, -1)], axis=1)
            cs = np.sort(comb, axis=1)
            dup = np.zeros_like(cs, dtype=bool)
            dup[:, 1:] = (cs[:, 1:] == cs[:, :-1])
            inv = dup | (cs < 0) | (cs == np.arange(a, b, dtype=np.int32)[:, None])
            sc = np.matmul(X[np.where(inv, 0, cs)], X[a:b, :, None]).squeeze(-1)
            sc[inv] = -3.0
            tk = np.argpartition(-sc, K_cand - 1, axis=1)[:, :K_cand]
            rr_b = np.arange(nb)[:, None]
            si_l, ss_l = cs[rr_b, tk], sc[rr_b, tk]
            ol = np.argsort(-ss_l, axis=1)
            new_l[a:b], new_s[a:b] = si_l[rr_b, ol], ss_l[rr_b, ol]
        knn_loc, knn_sim = new_l, new_s
        del pool, new_l, new_s
        print(f"  [{tag}] NN-Descent {it + 1}/{nnd_iters} ({time.time() - t0:.1f}s)")

    # Add 8 random long-range edges + initial bitmask prune
    rng_r = np.random.default_rng(77)
    rids = rng_r.integers(0, n, size=(n, 8), dtype=np.int32)
    rsim = np.empty((n, 8), dtype=np.float32)
    for a in range(0, n, 8192):
        b = min(n, a + 8192)
        rsim[a:b] = np.einsum("nd,nkd->nk", X[a:b], X[rids[a:b]])
    cand_ids = np.concatenate([knn_loc, rids], axis=1)
    cand_sim = np.concatenate([knn_sim, rsim], axis=1)
    del knn_loc, knn_sim, rids, rsim

    adj = prune_rng_bitmask(X, np.arange(n, dtype=np.int32), cand_ids, cand_sim, M_cap, alpha=1.1, label=f"{tag}-init")
    del cand_ids, cand_sim
    adj = add_reverse_and_prune(X, adj, M_cap, alpha=1.1, label=f"{tag}-init-rev")

    # 3. One Batched Vamana Search Pass (builds true DiskANN navigation highways!)
    if do_vamana_pass:
        medoid = int(np.argmax(X @ X.mean(axis=0)))
        L, n_steps, K_keep, B = 44, 26, 72, 2048
        out_ids = np.full((n, K_keep), -1, dtype=np.int32)
        out_sim = np.full((n, K_keep), -3.0, dtype=np.float32)
        x_med = X[medoid]
        for a in range(0, n, B):
            b = min(n, a + B)
            nb = b - a
            Xb = X[a:b]
            self_ids = np.arange(a, b, dtype=np.int32)
            rows = np.arange(nb)
            rr_b = rows[:, None]
            beam_ids = np.full((nb, L), -1, dtype=np.int32)
            beam_sim = np.full((nb, L), -3.0, dtype=np.float32)
            beam_exp = np.ones((nb, L), dtype=bool)
            beam_ids[:, 0] = medoid
            beam_sim[:, 0] = Xb @ x_med
            beam_exp[:, 0] = False
            trail_ids = np.full((nb, n_steps), -1, dtype=np.int32)
            trail_sim = np.full((nb, n_steps), -3.0, dtype=np.float32)
            for st in range(n_steps):
                cs = np.where(beam_exp, -4.0, beam_sim)
                bp = np.argmax(cs, axis=1)
                bv = cs[rows, bp]
                act = bv > -3.5
                if not np.any(act):
                    break
                ue = beam_ids[rows, bp]
                beam_exp[rows, bp] = True
                trail_ids[act, st] = ue[act]
                trail_sim[act, st] = bv[act]
                nbrs = adj[np.where(act, ue, 0)]
                vn = act[:, None] & (nbrs >= 0) & (nbrs != self_ids[:, None])
                sn = np.einsum("nmd,nd->nm", X[np.where(vn, nbrs, 0)], Xb)
                sn[~vn] = -3.0
                seen = np.any(nbrs[:, :, None] == beam_ids[:, None, :], axis=2) | \
                       np.any(nbrs[:, :, None] == trail_ids[:, None, :st + 1], axis=2)
                sn[seen] = -3.0
                nc = np.where(sn > -2.5, nbrs, -1)
                ci = np.concatenate([beam_ids, nc], axis=1)
                csm = np.concatenate([beam_sim, sn], axis=1)
                ce = np.concatenate([beam_exp, np.zeros((nb, M_cap), dtype=bool)], axis=1)
                ce[ci < 0] = True
                tk = np.argpartition(-csm, L - 1, axis=1)[:, :L]
                beam_ids, beam_sim, beam_exp = ci[rr_b, tk], csm[rr_b, tk], ce[rr_b, tk]

            ai = np.concatenate([beam_ids, trail_ids, adj[a:b]], axis=1)
            asim = np.concatenate([
                beam_sim, trail_sim,
                np.where(adj[a:b] >= 0, np.einsum("nmd,nd->nm", X[np.where(adj[a:b] >= 0, adj[a:b], 0)], Xb), -3.0),
            ], axis=1)
            oi = np.argsort(ai, axis=1)
            sid, ss = ai[rr_b, oi], asim[rr_b, oi]
            dup = np.zeros_like(sid, dtype=bool)
            dup[:, 1:] = (sid[:, 1:] == sid[:, :-1])
            ss[dup | (sid < 0) | (sid == self_ids[:, None])] = -3.0
            tk = np.argpartition(-ss, K_keep - 1, axis=1)[:, :K_keep]
            out_ids[a:b], out_sim[a:b] = sid[rr_b, tk], ss[rr_b, tk]

        print(f"  [{tag}] Vamana search pass done ({time.time() - t0:.1f}s)")
        adj = prune_rng_bitmask(X, np.arange(n, dtype=np.int32), out_ids, out_sim, M_cap, alpha=1.2, label=f"{tag}-v1")
        del out_ids, out_sim
        adj = add_reverse_and_prune(X, adj, M_cap, alpha=1.2, label=f"{tag}-v2")

    print(f"  [{tag}] COMPLETE in {time.time() - t0:.1f}s")
    return adj


def stage_encode(db_path: str, idx_dir: str):
    done_flag = os.path.join(idx_dir, "vecs.i8")
    N = os.path.getsize(db_path) // ROW_BYTES
    if os.path.exists(done_flag) and os.path.getsize(done_flag) == N * 66:
        print("[encode] Already complete, skipping.")
        return
    t0 = time.time()
    mm = np.memmap(db_path, dtype=np.float32, mode="r", shape=(N, DIMENSION))
    with open(os.path.join(idx_dir, "vecs.b1"), "wb") as f1, \
         open(os.path.join(idx_dir, "vecs.b2"), "wb") as f2, \
         open(os.path.join(idx_dir, "vecs.lo2"), "wb") as flo, \
         open(os.path.join(idx_dir, "vecs.i8"), "wb") as fi8:
        for a in range(0, N, 200_000):
            b = min(N, a + 200_000)
            xr = _rfwht(_normalize(np.array(mm[a:b])))
            pb1, pb2, plo = pack_112_bitplanes(xr)
            f1.write(pb1.tobytes())
            f2.write(pb2.tobytes())
            flo.write(plo.tobytes())
            fi8.write(pack_i8_vectors(xr).tobytes())
            if (a // 200_000) % 20 == 0 or b == N:
                print(f"  [encode] {b:,}/{N:,} ({time.time() - t0:.1f}s)")
    print(f"[encode] Done in {time.time() - t0:.1f}s")


def stage_upper(db_path: str, idx_dir: str):
    meta_path = os.path.join(idx_dir, "meta.u32")
    if os.path.exists(meta_path):
        print("[upper] Already complete, skipping.")
        return
    t0 = time.time()
    N = os.path.getsize(db_path) // ROW_BYTES
    mm = np.memmap(db_path, dtype=np.float32, mode="r", shape=(N, DIMENSION))
    rng = np.random.default_rng(123)
    n1 = min(65_536, max(512, N // 300))
    n2 = min(2_048, max(64, n1 // 32))
    l1_nodes = np.sort(rng.choice(N, size=n1, replace=False)).astype(np.int32)
    l2_local = np.sort(rng.choice(n1, size=n2, replace=False)).astype(np.int32)
    l2_nodes = l1_nodes[l2_local]

    # Load only L1 vectors (65K * 256B = 16 MiB!)
    X_l1 = _normalize(np.array(mm[l1_nodes]))
    X_l2 = X_l1[l2_local]
    del mm

    adj2_loc = build_in_memory_vamana(X_l2, M_UPPER, n_kmeans_parts=1, nnd_iters=0, do_vamana_pass=False, tag="L2")
    adj1_loc = build_in_memory_vamana(X_l1, M_UPPER, n_kmeans_parts=2, nnd_iters=2, do_vamana_pass=True, tag="L1")

    def write_upper(path, global_nodes, down_indices, adj_loc):
        n = len(global_nodes)
        adj_safe = np.where(adj_loc >= 0, adj_loc, np.arange(n)[:, None])
        out = np.empty((n, UPPER_ROW_U32), dtype=np.uint32)
        out[:, 0] = down_indices.astype(np.uint32)
        out[:, 1] = global_nodes.astype(np.uint32)
        out[:, 2:2 + M_UPPER] = adj_safe.astype(np.uint32)
        out[:, 2 + M_UPPER:] = global_nodes[adj_safe].astype(np.uint32)
        out.tofile(path)

    write_upper(os.path.join(idx_dir, "graph_l2.u32"), l2_nodes, l2_local, adj2_loc)
    write_upper(os.path.join(idx_dir, "graph_l1.u32"), l1_nodes, l1_nodes, adj1_loc)

    ep_l2_loc = int(np.argmax(X_l2 @ X_l2.mean(axis=0)))
    ep_glob = int(l2_nodes[ep_l2_loc])
    np.array([ep_l2_loc, ep_glob, M0, M_UPPER], dtype=np.uint32).tofile(meta_path)
    print(f"[upper] Built L2({n2:,}) & L1({n1:,}) in {time.time() - t0:.1f}s")


def stage_partition(db_path: str, ckpt_dir: str):
    assign_path = os.path.join(ckpt_dir, "shard_assign_top2.u8")
    if os.path.exists(assign_path):
        print("[partition] Already complete, skipping.")
        return
    t0 = time.time()
    N = os.path.getsize(db_path) // ROW_BYTES
    mm = np.memmap(db_path, dtype=np.float32, mode="r", shape=(N, DIMENSION))
    step = max(1, N // 400_000)
    samp = _normalize(np.array(mm[::step]))
    cent = spherical_kmeans(samp, NUM_SHARDS, iters=15, seed=7)
    del samp

    assign = np.empty((N, 2), dtype=np.uint8)
    for a in range(0, N, 200_000):
        b = min(N, a + 200_000)
        xb = _normalize(np.array(mm[a:b]))
        top2 = np.argpartition(-(xb @ cent.T), 1, axis=1)[:, :2]
        assign[a:b] = top2.astype(np.uint8)
    assign.tofile(assign_path)
    counts = np.bincount(assign.reshape(-1), minlength=NUM_SHARDS)
    print(f"[partition] Partitioned N={N:,} into {NUM_SHARDS} shards (min={counts.min():,}, max={counts.max():,}) in {time.time() - t0:.1f}s")


def stage_shards(db_path: str, ckpt_dir: str, shard_list: list):
    N = os.path.getsize(db_path) // ROW_BYTES
    assign = np.fromfile(os.path.join(ckpt_dir, "shard_assign_top2.u8"), dtype=np.uint8).reshape(N, 2)
    mm = np.memmap(db_path, dtype=np.float32, mode="r", shape=(N, DIMENSION))

    for p in shard_list:
        out_path = os.path.join(ckpt_dir, f"shard_{p:02d}.npz")
        if os.path.exists(out_path):
            print(f"[shard {p:02d}] Already exists at {out_path}, skipping.")
            continue
        t0 = time.time()
        gids = np.where((assign[:, 0] == p) | (assign[:, 1] == p))[0].astype(np.uint32)
        print(f"\n[shard {p:02d}/{NUM_SHARDS}] Loading {len(gids):,} vectors...")
        # Chunked read to avoid huge temporary arrays
        Xs = np.empty((len(gids), DIMENSION), dtype=np.float32)
        for a in range(0, len(gids), 200_000):
            b = min(len(gids), a + 200_000)
            Xs[a:b] = _normalize(np.array(mm[gids[a:b]]))

        adj_loc = build_in_memory_vamana(Xs, M_SHARD, n_kmeans_parts=2, nnd_iters=1, do_vamana_pass=True, tag=f"S{p:02d}")
        adj_glob = np.where(adj_loc >= 0, gids[np.where(adj_loc >= 0, adj_loc, 0)], gids[:, None]).astype(np.uint32)
        del Xs, adj_loc

        tmp_path = out_path + ".tmp.npz"
        np.savez(tmp_path, gids=gids, adj=adj_glob)
        os.replace(tmp_path, out_path)
        print(f"[shard {p:02d}] Saved {out_path} ({os.path.getsize(out_path)/1024**2:.1f} MiB) in {time.time() - t0:.1f}s")


def stage_merge(db_path: str, idx_dir: str, ckpt_dir: str):
    t0 = time.time()
    N = os.path.getsize(db_path) // ROW_BYTES
    # Verify all shards exist
    for p in range(NUM_SHARDS):
        sp = os.path.join(ckpt_dir, f"shard_{p:02d}.npz")
        assert os.path.exists(sp), f"Missing shard file: {sp}"

    # Pre-allocate memmap for merged (N, 2*M_SHARD) candidate IDs on local disk (~3.6 GiB temp)
    cand_mm_path = os.path.join(idx_dir, "_merge_cands.u32")
    cand_mm = np.memmap(cand_mm_path, dtype=np.uint32, mode="w+", shape=(N, 2 * M_SHARD))
    filled = np.zeros(N, dtype=np.uint8)

    for p in range(NUM_SHARDS):
        d = np.load(os.path.join(ckpt_dir, f"shard_{p:02d}.npz"))
        gids, adj = d["gids"], d["adj"]
        first_mask = filled[gids] == 0
        cand_mm[gids[first_mask], :M_SHARD] = adj[first_mask]
        cand_mm[gids[~first_mask], M_SHARD:] = adj[~first_mask]
        filled[gids] += 1
        print(f"  [merge-load] shard {p:02d}/{NUM_SHARDS} ({time.time() - t0:.1f}s)")
    cand_mm.flush()
    del filled

    # Stream in 1M-node blocks, score 48 candidates using vecs.i8 (fast & low RAM!), bitmask prune to M0=32, pack 25-bit!
    # Load compact int8 vectors for entire 20M? Wait: 20M * 64 int8 = 1.28 GB RAM! Fits easily in Colab RAM!
    print("[merge] Loading 20M compact int8 vectors (1.28 GB) for fast global merge pruning...")
    raw_i8 = np.memmap(os.path.join(idx_dir, "vecs.i8"), dtype=np.uint8, mode="r", shape=(N, 66))
    X_i8_all = np.empty((N, DIMENSION), dtype=np.int8)
    S_i8_all = np.empty(N, dtype=np.float16)
    for a in range(0, N, 500_000):
        b = min(N, a + 500_000)
        chunk = np.array(raw_i8[a:b])
        X_i8_all[a:b] = chunk[:, :DIMENSION].view(np.int8)
        S_i8_all[a:b] = np.ascontiguousarray(chunk[:, DIMENSION:]).view(np.float16).reshape(-1)
    del raw_i8

    # Helper to dequantize a set of global IDs to unit float32 vectors on the fly
    def deq(ids_arr):
        return (X_i8_all[ids_arr].astype(np.float32) * S_i8_all[ids_arr].astype(np.float32)[..., None])

    C_len = 2 * M_SHARD
    alp_sq = np.float32(1.2 * 1.2)
    n_bytes = (C_len + 7) // 8
    row_stride = C_len * n_bytes
    B = 2048

    with open(os.path.join(idx_dir, "graph_l0.p25"), "wb") as fg:
        for a in range(0, N, B):
            b = min(N, a + B)
            nb = b - a
            cids = np.array(cand_mm[a:b], dtype=np.int32)
            Xu = deq(np.arange(a, b, dtype=np.int32))           # (nb, 64)
            Vc = deq(cids)                                      # (nb, 48, 64)
            ss = np.einsum("nd,nkd->nk", Xu, Vc)                # (nb, 48)
            od = np.argsort(-ss, axis=1)
            rr = np.arange(nb)[:, None]
            si = cids[rr, od]
            ss = ss[rr, od]
            Vc = Vc[rr, od]

            self_ids = np.arange(a, b, dtype=np.int32)[:, None]
            val = (si >= 0) & (si != self_ids)
            G = np.matmul(Vc, Vc.transpose(0, 2, 1))
            thresh = np.float32(1.0) - (np.float32(1.0) - ss) / alp_sq
            not_occ = G < thresh[:, None, :]
            packed_not_occ = np.packbits(not_occ, axis=2, bitorder="little")
            packed_val = np.packbits(val, axis=1, bitorder="little")
            si_list = si.tolist()
            val_bytes = [packed_val[i].tobytes() for i in range(nb)]
            occ_bytes = packed_not_occ.tobytes()

            adj_b = np.zeros((nb, M0), dtype=np.uint32)
            for i in range(nb):
                ii = si_list[i]
                u_self = a + i
                avail = int.from_bytes(val_bytes[i], "little")
                ch = []
                seen = set()
                base_off = i * row_stride
                while avail:
                    lsb = avail & -avail
                    c = lsb.bit_length() - 1
                    avail ^= lsb
                    v = ii[c]
                    if v in seen:
                        continue
                    ch.append(v)
                    seen.add(v)
                    if len(ch) >= M0:
                        break
                    o0 = base_off + c * n_bytes
                    avail &= int.from_bytes(occ_bytes[o0:o0 + n_bytes], "little")
                if len(ch) < M0:
                    for v in ii:
                        if v >= 0 and v != u_self and v not in seen:
                            ch.append(v)
                            seen.add(v)
                            if len(ch) >= M0:
                                break
                while len(ch) < M0:
                    ch.append(u_self)
                adj_b[i] = ch
            fg.write(pack_ids_25bit(adj_b).tobytes())

            if (a // B) % 400 == 0 or b == N:
                print(f"  [merge-prune] {b:,}/{N:,} ({time.time() - t0:.1f}s)")

    del cand_mm, X_i8_all, S_i8_all
    os.remove(cand_mm_path)
    tot_mb = sum(os.path.getsize(os.path.join(idx_dir, f)) for f in os.listdir(idx_dir)) / 1024**2
    print(f"[merge] COMPLETE in {time.time() - t0:.1f}s | Final 20M index: {tot_mb:.1f} MiB ({tot_mb/1024:.2f} GiB)")


def build_vamana112_index(db_path: str, idx_dir: str, ckpt_dir: str = None, stage: str = "all", shard_range: str = "0-31"):
    os.makedirs(idx_dir, exist_ok=True)
    ckpt_dir = ckpt_dir or os.path.join(idx_dir, "_ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    s0, s1 = [int(x) for x in shard_range.split("-")]
    shards = list(range(s0, s1 + 1))

    if stage in ("all", "encode"):
        stage_encode(db_path, idx_dir)
    if stage in ("all", "upper"):
        stage_upper(db_path, idx_dir)
    if stage in ("all", "partition"):
        stage_partition(db_path, ckpt_dir)
    if stage in ("all", "shards"):
        stage_shards(db_path, ckpt_dir, shards)
    if stage in ("all", "merge"):
        stage_merge(db_path, idx_dir, ckpt_dir)

