"""Optimized GPU implementation of matrix-form vanilla CFR (report Section 3.3).

Computes exactly the same iteration as ``cfr_matrix.MatrixCFR`` (simultaneous
updates, uniform averaging), but replaces the sparse matrix products with
custom CUDA kernels that follow the tree structure the matrices encode. The
optimizations can be enabled cumulatively for the ablation study:

    O1  structure-specialized kernels: one custom kernel per level instead of a
        cuSPARSE call; F and M_VN are never materialized
    O2  path-parallel traversal: one launch per pass instead of one per level
        (one thread per node / per terminal walks up to the root; atomicAdd)
    O3  fusion of the update phase into one kernel (one thread per infoset)
        and preallocation of every buffer
    O4  CUDA Graph: the whole iteration is captured once and replayed with a
        single launch (requires O3, since capture forbids allocation)

``opts`` is a string of optimization digits, e.g. '1' (O1), '12', '123',
'1234' or '134'. O1 is always on (it is what makes O2-O4 possible).
"""
import numpy as np

from cfr_matrix import EncodedGame

BLOCK = 256

KERNELS = r'''
typedef REAL real;

// s_v: probability of the edge into v (sigma of its infoset-action pair, or chance)
__device__ __forceinline__ real edge_prob(int v, const int* __restrict__ q_of,
                                          const real* __restrict__ sigma,
                                          const real* __restrict__ s0) {
    int q = q_of[v];
    return q >= 0 ? sigma[q] : s0[v];
}

__device__ __forceinline__ void bump_T(int* T, int bump) {
    if (bump && blockIdx.x == 0 && threadIdx.x == 0) T[0] += 1;
}

// ---------------------------------------------------------------- O1: level-wise
// Pi_{v,.} = Pi_{p(v),.} (.) F_{v,.}; Pi is (V, 2n): [check | hat]
extern "C" __global__ void reach_level(
        int b, int c, int n, const int* __restrict__ parent, const int* __restrict__ q_of,
        const int* __restrict__ owner, const real* __restrict__ sigma,
        const real* __restrict__ s0, real* __restrict__ Pi, int* T, int bump) {
    bump_T(T, bump);
    int v = b + blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= c) return;
    int p = parent[v], o = owner[v], w = 2 * n;
    real s = edge_prob(v, q_of, sigma, s0);
    for (int i = 0; i < n; ++i) {
        Pi[(size_t)v * w + i]     = Pi[(size_t)p * w + i]     * (o == i ? (real)1 : s);
        Pi[(size_t)v * w + n + i] = Pi[(size_t)p * w + n + i] * (o == i ? s : (real)1);
    }
}

// U_{v,.} += sum_{c in ch(v)} s_c U_{c,.}, for the nodes v of one level
extern "C" __global__ void value_level(
        int a, int b, int n, const int* __restrict__ child_ptr, const int* __restrict__ q_of,
        const real* __restrict__ sigma, const real* __restrict__ s0, real* __restrict__ U) {
    int v = a + blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= b) return;
    int c0 = child_ptr[v], c1 = child_ptr[v + 1];
    if (c0 == c1) return;
    for (int i = 0; i < n; ++i) {
        real acc = 0;
        for (int c = c0; c < c1; ++c) acc += edge_prob(c, q_of, sigma, s0) * U[(size_t)c * n + i];
        U[(size_t)v * n + i] += acc;
    }
}

// ---------------------------------------------------------------- O2: path-parallel
// one thread per node v entered by a player action: walk up path(v)
// R is (V, 2): R[v, 0] = check pi_v, R[v, 1] = hat pi_v
extern "C" __global__ void reach_path(
        int P, const int* __restrict__ pnodes, const int* __restrict__ parent,
        const int* __restrict__ q_of, const int* __restrict__ owner,
        const real* __restrict__ sigma, const real* __restrict__ s0,
        real* __restrict__ R, int* T, int bump) {
    bump_T(T, bump);
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= P) return;
    int v = pnodes[k], o = owner[v];
    real chk = 1, hat = 1;
    for (int x = v; x > 0; x = parent[x]) {
        real s = edge_prob(x, q_of, sigma, s0);
        if (owner[x] == o) hat *= s; else chk *= s;
    }
    R[2 * (size_t)v] = chk;
    R[2 * (size_t)v + 1] = hat;
}

// one thread per terminal z: walk up path(z), adding rho * u(z) to every ancestor.
// With `aggregate`, lanes of a warp whose current ancestor coincides first sum their
// contributions, so that e.g. the root does not receive one atomic per terminal.
// Terminals are in breadth-first order, so at every step the lanes' ancestors are
// nondecreasing in lane order and equal ancestors occupy contiguous lanes; a
// log-step segmented reduction then leaves each segment's sum in its first lane.
#define FULL 0xffffffffu
extern "C" __global__ void value_path(
        int Z, int n, const int* __restrict__ terminals, const int* __restrict__ parent,
        const int* __restrict__ q_of, const real* __restrict__ sigma,
        const real* __restrict__ s0, const real* __restrict__ Uterm, real* U, int aggregate) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    bool live = k < Z;
    int z = live ? terminals[k] : 0, x = z, lane = threadIdx.x & 31;
    real rho = 1;
    // every lane of the warp stays in the loop until all are done (shuffles need them)
    while (__any_sync(FULL, live && x > 0)) {
        bool act = live && x > 0;
        int p = -1;
        if (act) {
            rho *= edge_prob(x, q_of, sigma, s0);
            p = parent[x];
        }
        bool head = true;
        if (aggregate) {
            int prev = __shfl_up_sync(FULL, p, 1);
            head = lane == 0 || prev != p;
        }
        for (int i = 0; i < n; ++i) {
            real val = act ? rho * Uterm[(size_t)z * n + i] : (real)0;
            if (aggregate) {
                for (int offset = 1; offset < 32; offset *= 2) {
                    real other = __shfl_down_sync(FULL, val, offset);
                    int po = __shfl_down_sync(FULL, p, offset);
                    if (lane + offset < 32 && po == p) val += other;
                }
            }
            if (act && head) atomicAdd(&U[(size_t)p * n + i], val);
        }
        if (act) x = p;
    }
}

// ---------------------------------------------------------------- update phase
// reach access: check pi_v = R[v*rs + i*ro], hat pi_v = R[v*rs + rh + i*ro]
#define PCHK(v) R[(size_t)(v) * rs + i * ro]
#define PHAT(v) R[(size_t)(v) * rs + rh + i * ro]

// O1 (unfused), step 1, one thread per pair q: M_QV products and the regret average
extern "C" __global__ void update_pairs(
        int Q, int n, const int* __restrict__ q_player, const int* __restrict__ q_vptr,
        const int* __restrict__ q_nodes, const int* __restrict__ parent,
        const real* __restrict__ R, int rs, int rh, int ro, const real* __restrict__ U,
        const int* __restrict__ T, real* __restrict__ hat_q, real* __restrict__ r_bar) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Q) return;
    int i = q_player[q];
    real hat = 0, rt = 0;
    for (int k = q_vptr[q]; k < q_vptr[q + 1]; ++k) {
        int v = q_nodes[k];
        hat += PHAT(v);
        rt += PCHK(v) * (U[(size_t)v * n + i] - U[(size_t)parent[v] * n + i]);
    }
    hat_q[q] = hat;
    real rb = r_bar[q];
    r_bar[q] = rb + (rt - rb) / (real)T[0];
}

// O1 (unfused), step 2, one thread per infoset h: M_HQ products
extern "C" __global__ void update_infosets(
        int H, const int* __restrict__ h_qptr, const real* __restrict__ hat_q,
        const real* __restrict__ r_bar, real* __restrict__ pi_bar_sum,
        real* __restrict__ weight_h, real* __restrict__ rsum_h, real tiny) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    real w = 0, rsum = 0;
    for (int q = h_qptr[h]; q < h_qptr[h + 1]; ++q) {
        w += hat_q[q];
        rsum += r_bar[q] > 0 ? r_bar[q] : (real)0;
    }
    real S = pi_bar_sum[h] + w;
    pi_bar_sum[h] = S;
    weight_h[h] = w / (S > tiny ? S : tiny);
    rsum_h[h] = rsum;
}

// O1 (unfused), step 3, one thread per pair q: M_HQ^T broadcasts, average and regret matching
extern "C" __global__ void update_strategy(
        int Q, const int* __restrict__ q_infoset, const int* __restrict__ h_qptr,
        const real* __restrict__ weight_h, const real* __restrict__ rsum_h,
        const real* __restrict__ r_bar, real* __restrict__ sigma, real* __restrict__ sigma_bar) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Q) return;
    int h = q_infoset[q];
    real sg = sigma[q];
    sigma_bar[q] += weight_h[h] * (sg - sigma_bar[q]);
    real rsum = rsum_h[h], rp = r_bar[q] > 0 ? r_bar[q] : (real)0;
    sigma[q] = rsum > 0 ? rp / rsum : (real)1 / (real)(h_qptr[h + 1] - h_qptr[h]);
}

__device__ __forceinline__ real tile_sum(real v, int tile) {
    for (int offset = tile / 2; offset > 0; offset /= 2) v += __shfl_xor_sync(FULL, v, offset, tile);
    return v;
}

// O3: lines 7-9 fused. A tile of `tile` lanes (a power of two <= 32) handles one
// infoset h of player i, lane j taking actions j, j + tile, ...; sums over the
// infoset are tile reductions.
extern "C" __global__ void update_fused(
        int H, int n, int tile, const int* __restrict__ h_qptr, const int* __restrict__ h_player,
        const int* __restrict__ q_vptr, const int* __restrict__ q_nodes,
        const int* __restrict__ parent, const real* __restrict__ R, int rs, int rh, int ro,
        const real* __restrict__ U, const int* __restrict__ T, real* __restrict__ sigma,
        real* __restrict__ sigma_bar, real* __restrict__ r_bar,
        real* __restrict__ pi_bar_sum, real tiny) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int h = gid / tile, lane = gid % tile;
    bool live = h < H;  // no early return: every lane must take part in the shuffles
    int i = 0, q0 = 0, q1 = 0;
    if (live) { i = h_player[h]; q0 = h_qptr[h]; q1 = h_qptr[h + 1]; }

    real hat = 0;
    for (int q = q0 + lane; q < q1; q += tile)
        for (int k = q_vptr[q]; k < q_vptr[q + 1]; ++k) hat += PHAT(q_nodes[k]);
    real w = tile_sum(hat, tile), weight = 0;
    if (live && lane == 0) {
        real S = pi_bar_sum[h] + w;
        pi_bar_sum[h] = S;
        weight = w / (S > tiny ? S : tiny);
    }
    weight = __shfl_sync(FULL, weight, 0, tile);

    real Tr = (real)T[0], rplus = 0;
    for (int q = q0 + lane; q < q1; q += tile) {
        sigma_bar[q] += weight * (sigma[q] - sigma_bar[q]);
        real rt = 0;
        for (int k = q_vptr[q]; k < q_vptr[q + 1]; ++k) {
            int v = q_nodes[k];
            rt += PCHK(v) * (U[(size_t)v * n + i] - U[(size_t)parent[v] * n + i]);
        }
        real rb = r_bar[q] + (rt - r_bar[q]) / Tr;
        r_bar[q] = rb;
        rplus += rb > 0 ? rb : (real)0;
    }
    real rsum = tile_sum(rplus, tile);
    for (int q = q0 + lane; q < q1; q += tile) {
        real rp = r_bar[q] > 0 ? r_bar[q] : (real)0;
        sigma[q] = rsum > 0 ? rp / rsum : (real)1 / (real)(q1 - q0);
    }
}
'''

KERNEL_NAMES = [
    'reach_level', 'value_level', 'reach_path', 'value_path',
    'update_pairs', 'update_infosets', 'update_strategy', 'update_fused',
]


def tree_arrays(game: EncodedGame):
    """Integer arrays that replace the constant matrices (host side)."""
    V, H = game.num_nodes, game.num_infosets
    parent = game.parent
    counts = np.bincount(parent[1:], minlength=V)

    # breadth-first numbering makes the children of v the contiguous range
    # child_ptr[v]:child_ptr[v + 1]
    if not np.array_equal(parent[1:], np.repeat(np.arange(V), counts)):
        raise ValueError('children are not contiguous in node order')

    child_ptr = np.concatenate([[1], 1 + np.cumsum(counts)])
    M_QV = game.M_QV.tocsr()
    M_QV.sort_indices()
    qv = M_QV.tocoo()
    q_of = np.full(V, -1)
    q_of[qv.col] = qv.row
    owner = np.where(game.M_VI.sum(1) > 0, game.M_VI.argmax(1), -1)
    h_counts = np.bincount(game.q_infoset, minlength=H)

    if np.any(np.diff(game.q_infoset) < 0):
        raise ValueError('actions of an infoset are not contiguous')

    as32 = lambda a: np.ascontiguousarray(a, dtype=np.int32)

    return {
        'parent': as32(np.where(parent < 0, 0, parent)),
        'child_ptr': as32(child_ptr),
        'q_of': as32(q_of),
        'owner': as32(owner),
        'pnodes': as32(np.flatnonzero(owner >= 0)),
        'terminals': as32(np.flatnonzero(game.is_terminal)),
        'q_vptr': as32(M_QV.indptr),
        'q_nodes': as32(M_QV.indices),
        'q_infoset': as32(game.q_infoset),
        'q_player': as32(game.infoset_player[game.q_infoset]),
        'h_qptr': as32(np.concatenate([[0], np.cumsum(h_counts)])),
        'h_player': as32(game.infoset_player),
    }


_modules = {}


def _module(cupy, dtype):
    if dtype not in _modules:
        real = {np.dtype(np.float64): 'double', np.dtype(np.float32): 'float'}[dtype]
        _modules[dtype] = cupy.RawModule(code=KERNELS.replace('REAL', real), options=('-std=c++14',))

    return _modules[dtype]


def _blocks(count):
    return (max((count + BLOCK - 1) // BLOCK, 1),)


class OptimizedCFR:
    """Drop-in replacement for ``MatrixCFR(game, 'gpu', dtype)`` with O1-O4."""

    def __init__(self, game, dtype=np.float64, opts='1234', aggregate=True, tile=4):
        import cupy

        opts = set(opts) | {'1'}

        if not opts <= set('1234'):
            raise ValueError(f'unknown optimizations {opts!r}')
        if '4' in opts and '3' not in opts:
            raise ValueError('O4 (CUDA Graph) requires O3 (preallocation)')

        self.xp = cupy
        self.device = 'gpu'
        self.dtype = np.dtype(dtype)
        self.game = game
        self.path = '2' in opts
        self.fused = '3' in opts
        self.graph_mode = '4' in opts
        self.opts = ''.join(sorted(opts))
        self.stream = cupy.cuda.Stream()
        module = _module(cupy, self.dtype)
        self.k = {name: module.get_function(name) for name in KERNEL_NAMES}  # compiles and loads now

        with self.stream:
            self.a = {key: cupy.asarray(value) for key, value in tree_arrays(game).items()}
            self.s0 = cupy.asarray(game.s_chance, dtype=self.dtype)
            self.u_terminal = cupy.asarray(game.u_terminal, dtype=self.dtype)
            counts = np.bincount(game.q_infoset, minlength=game.num_infosets)
            self.sigma = cupy.asarray(1 / counts[game.q_infoset], dtype=self.dtype)
            self.sigma_bar = cupy.zeros(game.num_qs, dtype=self.dtype)
            self.r_bar = cupy.zeros(game.num_qs, dtype=self.dtype)
            self.pi_bar_sum = cupy.zeros(game.num_infosets, dtype=self.dtype)
            self.T_dev = cupy.zeros(1, dtype=np.int32)

            if self.fused:
                self.buffers = self._allocate()

        self.n = game.num_players
        self.levels = game.level_ptr.tolist()
        self.tiny = self.dtype.type(np.finfo(self.dtype).tiny)
        self.aggregate = np.int32(bool(aggregate))
        # lanes per infoset in update_fused (a power of two <= 32); a lane handles every
        # tile-th action. 4 was fastest for Leduc poker and Liar's Dice (mean 2.0-2.3
        # actions per infoset) in a sweep over 1, 2, ..., 32 on a TITAN RTX.
        if tile not in (1, 2, 4, 8, 16, 32):
            raise ValueError('tile must be a power of two <= 32')
        self.tile = np.int32(tile)
        self.T = 0
        self.graph = None

    # ---------------------------------------------------------------- buffers

    def _allocate(self):
        cupy, g = self.xp, self.game
        width = 2 if self.path else 2 * g.num_players
        R = cupy.empty((g.num_nodes, width), dtype=self.dtype)

        if not self.path:
            R[0] = 1  # root reach; never overwritten

        buffers = {'R': R, 'U': cupy.empty_like(self.u_terminal)}

        if not self.fused:
            buffers['hat_q'] = cupy.empty(g.num_qs, dtype=self.dtype)
            buffers['weight_h'] = cupy.empty(g.num_infosets, dtype=self.dtype)
            buffers['rsum_h'] = cupy.empty(g.num_infosets, dtype=self.dtype)

        return buffers

    # ---------------------------------------------------------------- passes

    def _reach(self, R, bump):
        a, i32 = self.a, np.int32

        if self.path:
            P = len(a['pnodes'])
            self.k['reach_path'](_blocks(P), (BLOCK,), (
                i32(P), a['pnodes'], a['parent'], a['q_of'], a['owner'],
                self.sigma, self.s0, R, self.T_dev, i32(bump)))
        else:
            lv = self.levels

            for l in range(1, len(lv) - 1):
                b, c = lv[l], lv[l + 1]
                self.k['reach_level'](_blocks(c - b), (BLOCK,), (
                    i32(b), i32(c), i32(self.n), a['parent'], a['q_of'], a['owner'],
                    self.sigma, self.s0, R, self.T_dev, i32(bump and l == 1)))

    def _value(self, sigma, U):
        a, i32 = self.a, np.int32

        if self.path:
            Z = len(a['terminals'])
            self.k['value_path'](_blocks(Z), (BLOCK,), (
                i32(Z), i32(self.n), a['terminals'], a['parent'], a['q_of'],
                sigma, self.s0, self.u_terminal, U, self.aggregate))
        else:
            lv = self.levels

            for l in range(len(lv) - 2, 0, -1):
                a0, b = lv[l - 1], lv[l]
                self.k['value_level'](_blocks(b - a0), (BLOCK,), (
                    i32(a0), i32(b), i32(self.n), a['child_ptr'], a['q_of'], sigma, self.s0, U))

    def _reach_layout(self):
        # check/hat reach of node v for player i: R[v*rs + i*ro] and R[v*rs + rh + i*ro]
        n = self.n
        return (np.int32(2), np.int32(1), np.int32(0)) if self.path else (np.int32(2 * n), np.int32(n), np.int32(1))

    def _update(self, R, U, buffers):
        a, i32, g = self.a, np.int32, self.game
        rs, rh, ro = self._reach_layout()
        Q, H = g.num_qs, g.num_infosets

        if self.fused:
            self.k['update_fused'](_blocks(H * int(self.tile)), (BLOCK,), (
                i32(H), i32(self.n), self.tile, a['h_qptr'], a['h_player'], a['q_vptr'], a['q_nodes'],
                a['parent'], R, rs, rh, ro, U, self.T_dev, self.sigma, self.sigma_bar,
                self.r_bar, self.pi_bar_sum, self.tiny))
        else:
            hat_q, weight_h, rsum_h = buffers['hat_q'], buffers['weight_h'], buffers['rsum_h']
            self.k['update_pairs'](_blocks(Q), (BLOCK,), (
                i32(Q), i32(self.n), a['q_player'], a['q_vptr'], a['q_nodes'], a['parent'],
                R, rs, rh, ro, U, self.T_dev, hat_q, self.r_bar))
            self.k['update_infosets'](_blocks(H), (BLOCK,), (
                i32(H), a['h_qptr'], hat_q, self.r_bar, self.pi_bar_sum, weight_h, rsum_h, self.tiny))
            self.k['update_strategy'](_blocks(Q), (BLOCK,), (
                i32(Q), a['q_infoset'], a['h_qptr'], weight_h, rsum_h, self.r_bar,
                self.sigma, self.sigma_bar))

    def _launch_iteration(self, tick):
        """Enqueue one iteration on ``self.stream`` (no host synchronization
        unless ``tick`` synchronizes)."""
        buffers = self.buffers if self.fused else self._allocate()
        R, U = buffers['R'], buffers['U']
        self._reach(R, bump=1)
        tick('traverse_down')
        U.data.copy_from_device_async(self.u_terminal.data, U.nbytes, self.stream)
        self._value(self.sigma, U)
        tick('traverse_up')
        self._update(R, U, buffers)
        tick('update')

    # ---------------------------------------------------------------- public API

    def iterate(self, tick=None):
        """Run one CFR iteration. With ``tick`` (profiling), the kernels are
        launched individually even in graph mode, so each phase can be timed."""
        self.T += 1

        with self.stream:
            if tick is not None or not self.graph_mode:
                self._launch_iteration(tick or (lambda phase: None))
                return

            if self.graph is None:
                self.stream.begin_capture()
                self._launch_iteration(lambda phase: None)
                self.graph = self.stream.end_capture()

            self.graph.launch(self.stream)

    def expected_utilities(self, sigma=None):
        """û(sigma, i) for every player (average strategy by default)."""
        cupy = self.xp

        with self.stream:
            sigma = self.sigma_bar if sigma is None else cupy.asarray(sigma, self.dtype)
            U = self.u_terminal.copy()
            self._value(sigma, U)
            out = U[0].get(stream=self.stream)

        return out.astype(np.float64)

    def average_strategy(self):
        return self.to_numpy(self.sigma_bar)

    def to_numpy(self, a):
        with self.stream:
            return a.get(stream=self.stream).astype(np.float64)

    def synchronize(self):
        self.stream.synchronize()
