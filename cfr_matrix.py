"""Matrix-form vanilla CFR on CPU (NumPy/SciPy) or GPU (CuPy).

Reproduces Section 3 of J. Kim, "GPU-Accelerated Counterfactual Regret
Minimization" (arXiv:2408.14778). The game tree is enumerated once (setup) and
encoded as sparse/dense matrices; every CFR iteration is then a fixed sequence
of sparse-dense products and element-wise operations, with no recursive tree
traversal. Equation numbers in comments refer to the paper.

Notation (paper -> code):
    V, Q+, H+, I+       nodes, player infoset-action pairs, player infosets, players
    G, L^(l)            G, L[l - 1] (only the nonzero (depth l-1) x (depth l) block)
    M^(Q+,V)            M_QV
    M^(H+,Q+)           M_HQ
    M^(V,I+)            M_VI
    s^(sigma_0)         s_chance
    sigma, sigma_bar    sigma, sigma_bar
    r_bar, pi_bar^(Σ)   r_bar, pi_bar_sum
"""
from dataclasses import dataclass, field
import time

import numpy as np
import scipy.sparse as sps
import pyspiel


@dataclass
class EncodedGame:
    """Host-side (NumPy/SciPy) matrix encoding of an extensive-form game.

    Nodes are numbered in breadth-first order, so the nodes of depth ``l``
    are the contiguous range ``level_ptr[l]:level_ptr[l + 1]``.
    """
    name: str
    num_players: int
    level_ptr: np.ndarray        # (D + 2,)
    parent: np.ndarray           # (V,) parent node, -1 for the root
    is_terminal: np.ndarray      # (V,) bool
    G: sps.csr_matrix            # (V, V) G[parent, child] = 1
    L: list                      # L[l - 1]: (n_{l-1}, n_l) block of L^(l)
    M_QV: sps.csr_matrix         # (Q+, V) node v is reached by (h, a)
    M_HQ: sps.csr_matrix         # (H+, Q+) (h, a) belongs to infoset h
    M_VI: np.ndarray             # (V, I+) node v is reached by player i's action
    s_chance: np.ndarray         # (V,) chance probability of the edge into v
    u_terminal: np.ndarray       # (V, I+) utilities at terminals, 0 elsewhere
    infoset_keys: list           # (player, information_state_string) per infoset
    infoset_player: np.ndarray   # (H+,)
    infoset_depth: np.ndarray    # (H+,) depth of the shallowest node in the infoset
    infoset_parent_seq: np.ndarray  # (H+,) owner's previous (h, a) index, -1 = empty
    q_infoset: np.ndarray        # (Q+,) nondecreasing: actions of an infoset are contiguous
    q_action: np.ndarray         # (Q+,) OpenSpiel action id
    last_seq: np.ndarray         # (V, I+) last (h, a) of each player on the path, -1 = empty
    setup_seconds: float
    cache: dict = field(default_factory=dict, repr=False)

    @property
    def num_nodes(self):
        return len(self.parent)

    @property
    def num_infosets(self):
        return len(self.infoset_player)

    @property
    def num_qs(self):
        return len(self.q_infoset)

    @property
    def depth(self):
        return len(self.level_ptr) - 2

    def stats(self):
        """Game size and sparsity of the constant matrices (cf. Tables 7 and 8)."""
        def sparsity(m):
            return 1 - m.nnz / (m.shape[0] * m.shape[1])

        V = self.num_nodes
        return {
            'game': self.name,
            'nodes': V,
            'terminals': int(self.is_terminal.sum()),
            'infosets': self.num_infosets,
            'infoset_actions': self.num_qs,
            'players': self.num_players,
            'depth': self.depth,
            'setup_s': self.setup_seconds,
            'sparsity_M_QV': sparsity(self.M_QV),
            'sparsity_M_HQ': sparsity(self.M_HQ),
            # L^(l) is V x V in the paper; its only nonzeros are the block we store.
            'sparsity_L_mean': float(np.mean([1 - B.nnz / V ** 2 for B in self.L])),
            'sparsity_G': sparsity(self.G),
        }


def encode_game(game):
    """Enumerate an OpenSpiel game tree once and build the paper's matrices
    (Section 3.1). This is the one-time setup cost (cf. Appendix D)."""
    name = game if isinstance(game, str) else str(game)

    if isinstance(game, str):
        game = pyspiel.load_game(game)
    game_type = game.get_type()
    if game_type.dynamics != pyspiel.GameType.Dynamics.SEQUENTIAL:
        raise ValueError('only sequential games are supported')

    start = time.perf_counter()
    n = game.num_players()
    parent = [-1]
    s_chance = [0.0]
    last_seq = [(-1,) * n]
    level_ptr = [0]
    terminal_nodes, terminal_utilities = [], []
    qv_rows, qv_cols, vi_rows, vi_cols = [], [], [], []
    infoset_index = {}
    infoset_keys, infoset_player, infoset_depth = [], [], []
    infoset_parent_seq, infoset_actions, infoset_q_start = [], [], []
    q_infoset, q_action = [], []

    frontier = [game.new_initial_state()]
    depth = 0

    while frontier:
        base = level_ptr[-1]
        next_frontier = []

        for k, state in enumerate(frontier):
            v = base + k

            if state.is_terminal():
                terminal_nodes.append(v)
                terminal_utilities.append(state.returns())
            elif state.is_chance_node():
                for action, probability in state.chance_outcomes():
                    parent.append(v)
                    s_chance.append(probability)
                    last_seq.append(last_seq[v])
                    next_frontier.append(state.child(action))
            else:
                i = state.current_player()
                key = (i, state.information_state_string(i))
                actions = state.legal_actions()
                h = infoset_index.get(key)

                if h is None:
                    h = infoset_index[key] = len(infoset_keys)
                    infoset_keys.append(key)
                    infoset_player.append(i)
                    infoset_depth.append(depth)
                    infoset_parent_seq.append(last_seq[v][i])
                    infoset_actions.append(actions)
                    infoset_q_start.append(len(q_infoset))
                    q_infoset.extend([h] * len(actions))
                    q_action.extend(actions)
                elif actions != infoset_actions[h]:
                    raise ValueError(f'inconsistent actions in infoset {key}')

                for j, action in enumerate(actions):
                    q = infoset_q_start[h] + j
                    c = len(parent)
                    seq = list(last_seq[v])
                    seq[i] = q
                    parent.append(v)
                    s_chance.append(0.0)
                    last_seq.append(tuple(seq))
                    qv_rows.append(q)
                    qv_cols.append(c)
                    vi_rows.append(c)
                    vi_cols.append(i)
                    next_frontier.append(state.child(action))

        level_ptr.append(base + len(frontier))
        frontier = next_frontier
        depth += 1

    V, Q, H = len(parent), len(q_infoset), len(infoset_keys)
    parent = np.array(parent, dtype=np.int64)
    level_ptr = np.array(level_ptr, dtype=np.int64)
    children = np.arange(1, V)

    G = sps.csr_matrix(
        (np.ones(V - 1), (parent[1:], children)), shape=(V, V),
    )
    L = []

    for l in range(1, len(level_ptr) - 1):
        a, b, c = level_ptr[l - 1], level_ptr[l], level_ptr[l + 1]
        nodes = np.arange(b, c)
        L.append(sps.csr_matrix(
            (np.ones(c - b), (parent[nodes] - a, nodes - b)),
            shape=(b - a, c - b),
        ))

    M_QV = sps.csr_matrix((np.ones(len(qv_rows)), (qv_rows, qv_cols)), shape=(Q, V))
    M_HQ = sps.csr_matrix((np.ones(Q), (q_infoset, np.arange(Q))), shape=(H, Q))
    M_VI = np.zeros((V, n))
    M_VI[vi_rows, vi_cols] = 1
    is_terminal = np.zeros(V, dtype=bool)
    is_terminal[terminal_nodes] = True
    u_terminal = np.zeros((V, n))
    u_terminal[terminal_nodes] = terminal_utilities

    return EncodedGame(
        name=name,
        num_players=n,
        level_ptr=level_ptr,
        parent=parent,
        is_terminal=is_terminal,
        G=G,
        L=L,
        M_QV=M_QV,
        M_HQ=M_HQ,
        M_VI=M_VI,
        s_chance=np.array(s_chance),
        u_terminal=u_terminal,
        infoset_keys=infoset_keys,
        infoset_player=np.array(infoset_player, dtype=np.int64),
        infoset_depth=np.array(infoset_depth, dtype=np.int64),
        infoset_parent_seq=np.array(infoset_parent_seq, dtype=np.int64),
        q_infoset=np.array(q_infoset, dtype=np.int64),
        q_action=np.array(q_action, dtype=np.int64),
        last_seq=np.array(last_seq, dtype=np.int64).reshape(V, n),
        setup_seconds=time.perf_counter() - start,
    )


def gpu_available():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _backend(device):
    if device == 'cpu':
        return np, sps
    elif device == 'gpu':
        import cupy
        import cupyx.scipy.sparse

        return cupy, cupyx.scipy.sparse
    raise ValueError(f'unknown device {device!r}')


class MatrixCFR:
    """Vanilla CFR (simultaneous updates, uniform averaging) as a series of
    matrix/vector operations (Section 3.2). ``device`` is 'cpu' or 'gpu'."""

    def __init__(self, game, device='cpu', dtype=np.float64):
        xp, sp = _backend(device)
        self.xp = xp
        self.device = device
        self.dtype = np.dtype(dtype)
        self.game = game

        def sparse(m):
            return sp.csr_matrix(m.astype(self.dtype))

        def dense(a):
            return xp.asarray(a, dtype=self.dtype)

        self.levels = game.level_ptr.tolist()
        self.L = [sparse(B) for B in game.L]
        self.LT = [sparse(B.T.tocsr()) for B in game.L]
        self.GT = sparse(game.G.T.tocsr())
        self.M_QV = sparse(game.M_QV)
        self.M_VQ = sparse(game.M_QV.T.tocsr())
        self.M_HQ = sparse(game.M_HQ)
        self.M_QH = sparse(game.M_HQ.T.tocsr())
        self.M_VI = dense(game.M_VI)
        self.M_VI_mask = xp.asarray(game.M_VI > 0)
        self.s_chance = dense(game.s_chance)
        self.u_terminal = dense(game.u_terminal)
        self.tiny = np.finfo(self.dtype).tiny

        # sigma^(T=1) = 1 ⊘ (M_HQᵀ (M_HQ 1)), i.e. uniform at every infoset
        ones = xp.ones(game.num_qs, dtype=self.dtype)
        self.sigma_uniform = 1 / (self.M_QH @ (self.M_HQ @ ones))
        self.sigma = self.sigma_uniform.copy()
        self.sigma_bar = xp.zeros(game.num_qs, dtype=self.dtype)
        self.r_bar = xp.zeros(game.num_qs, dtype=self.dtype)
        self.pi_bar_sum = xp.zeros(game.num_infosets, dtype=self.dtype)
        self.T = 0

    def _edge_probabilities(self, sigma):
        # s = (M_QV)ᵀ sigma + s^(sigma_0)
        return self.M_VQ @ sigma + self.s_chance

    def _expected_payoffs(self, s):
        # Eq. 11: Ǔ^(l) = (L^(l) ⊙ S) Ǔ^(l+1) + Ǔ^(l+1), bottom-up. (L ⊙ S) U equals
        # L (s ⊙ U), and only the rows of depth l - 1 change, so they are updated in place.
        U = self.u_terminal.copy()
        lv = self.levels

        for l in range(len(self.L), 0, -1):
            a, b, c = lv[l - 1], lv[l], lv[l + 1]
            U[a:b] += self.L[l - 1] @ (s[b:c, None] * U[b:c])

        return U

    def _reach_probabilities(self, s):
        # Eq. 12: Š (others' and chance's probabilities) and Ŝ (own probabilities)
        xp = self.xp
        s_col = s[:, None]
        S = xp.concatenate([
            xp.where(self.M_VI_mask, 1, s_col),
            xp.where(self.M_VI_mask, s_col, 1),
        ], axis=1)
        # Eq. 13: Π^(l) = ((L^(l))ᵀ Π^(l-1)) ⊙ S + Π^(l-1), top-down, Π̌ and Π̂ together
        Pi = xp.zeros((self.game.num_nodes, S.shape[1]), dtype=self.dtype)
        Pi[0] = 1
        lv = self.levels

        for l in range(1, len(self.L) + 1):
            a, b, c = lv[l - 1], lv[l], lv[l + 1]
            Pi[b:c] = (self.LT[l - 1] @ Pi[a:b]) * S[b:c]

        n = self.game.num_players

        return Pi[:, :n], Pi[:, n:]

    def iterate(self, tick=None):
        """Run one CFR iteration. ``tick(phase)`` is called after each phase
        (used for profiling)."""
        xp = self.xp
        tick = tick or (lambda phase: None)
        self.T += 1

        # 3.2.1 tree traversal
        s = self._edge_probabilities(self.sigma)
        U = self._expected_payoffs(s)
        tick('traverse_up')
        Pi_check, Pi_hat = self._reach_probabilities(s)
        pi_check = (self.M_VI * Pi_check).sum(1)
        pi_hat = (self.M_VI * Pi_hat).sum(1)
        tick('traverse_down')

        # 3.2.2 average strategy profile (Eq. 14)
        pi_bar = self.M_HQ @ (self.M_QV @ pi_hat)
        self.pi_bar_sum += pi_bar
        weight = self.M_QH @ (pi_bar / xp.maximum(self.pi_bar_sum, self.tiny))
        self.sigma_bar += weight * (self.sigma - self.sigma_bar)
        tick('average')

        # 3.2.3 next strategy profile: instantaneous regrets (Eq. 7), their
        # running average (Eq. 15), then regret matching (Eq. 9)
        node_regret = (self.M_VI * (U - self.GT @ U)).sum(1)
        r_tilde = self.M_QV @ (pi_check * node_regret)
        self.r_bar += (r_tilde - self.r_bar) / self.T
        r_plus = xp.maximum(self.r_bar, 0)
        r_plus_sum = self.M_QH @ (self.M_HQ @ r_plus)
        positive = r_plus_sum > 0
        self.sigma = xp.where(
            positive,
            r_plus / xp.where(positive, r_plus_sum, 1),
            self.sigma_uniform,
        )
        tick('regret')

    def expected_utilities(self, sigma=None):
        """û(sigma, i) for every player (average strategy by default)."""
        sigma = self.sigma_bar if sigma is None else self.xp.asarray(sigma, self.dtype)
        U = self._expected_payoffs(self._edge_probabilities(sigma))

        return self.to_numpy(U[0])

    def average_strategy(self):
        return self.to_numpy(self.sigma_bar)

    def to_numpy(self, a):
        return a.get().astype(np.float64) if self.device == 'gpu' else np.asarray(a, np.float64)

    def synchronize(self):
        if self.device == 'gpu':
            self.xp.cuda.Device().synchronize()


def _evaluator(game):
    if 'evaluator' not in game.cache:
        game.cache['evaluator'] = MatrixCFR(game, 'cpu', np.float64)

    return game.cache['evaluator']


def _best_response_groups(game, player):
    """Infosets of ``player`` grouped by depth, deepest first. A child infoset is
    always strictly deeper than its parent, so each group only depends on
    groups processed before it."""
    key = ('br_groups', player)

    if key not in game.cache:
        counts = np.bincount(game.q_infoset, minlength=game.num_infosets)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        mine = np.flatnonzero(game.infoset_player == player)
        groups = []

        for depth in sorted(set(game.infoset_depth[mine].tolist()), reverse=True):
            hs = mine[game.infoset_depth[mine] == depth]
            qs = np.concatenate([np.arange(starts[h], starts[h] + counts[h]) for h in hs])
            offsets = np.concatenate([[0], np.cumsum(counts[hs])[:-1]])
            groups.append((hs, qs, offsets))

        game.cache[key] = groups

    return game.cache[key]


def best_response_values(game, sigma):
    """Best-response value of every player against a behavioral profile
    ``sigma`` (over Q+), and the profile's own expected utilities. Computed on
    the host in float64 over the sequence form of each player."""
    ev = _evaluator(game)
    sigma = np.asarray(sigma, np.float64)
    s = ev._edge_probabilities(sigma)
    u = ev._expected_payoffs(s)[0]
    Pi_check, _ = ev._reach_probabilities(s)
    terminals = np.flatnonzero(game.is_terminal)
    Q = game.num_qs
    values = np.zeros(game.num_players)

    for i in range(game.num_players):
        # terminal utility weighted by the reach of chance and the other players,
        # summed per last sequence of player i (index 0 is the empty sequence)
        seq = game.last_seq[terminals, i] + 1
        w = Pi_check[terminals, i] * game.u_terminal[terminals, i]
        g = np.bincount(seq, weights=w, minlength=Q + 1)
        below = np.zeros(Q + 1)

        for hs, qs, offsets in _best_response_groups(game, i):
            best = np.maximum.reduceat(g[qs + 1] + below[qs + 1], offsets)
            np.add.at(below, game.infoset_parent_seq[hs] + 1, best)

        values[i] = g[0] + below[0]

    return values, u


def nash_conv(game, sigma):
    values, u = best_response_values(game, sigma)

    return float((values - u).sum())


def exploitability(game, sigma):
    """NashConv / number of players (OpenSpiel's definition)."""
    return nash_conv(game, sigma) / game.num_players


def to_openspiel_policy(game, sigma, openspiel_game=None):
    """Convert a behavioral profile over Q+ into an OpenSpiel TabularPolicy."""
    from open_spiel.python import policy as policy_lib

    openspiel_game = openspiel_game or pyspiel.load_game(game.name)
    policy = policy_lib.TabularPolicy(openspiel_game)
    rows = np.array([policy.state_lookup[key] for _, key in game.infoset_keys])
    policy.action_probability_array[rows] = 0
    policy.action_probability_array[rows[game.q_infoset], game.q_action] = sigma

    return policy


def from_openspiel_policy(game, policy):
    """Convert an OpenSpiel TabularPolicy into a behavioral profile over Q+."""
    rows = np.array([policy.state_lookup[key] for _, key in game.infoset_keys])

    return policy.action_probability_array[rows[game.q_infoset], game.q_action].copy()


if __name__ == '__main__':
    kuhn = encode_game('kuhn_poker')
    solver = MatrixCFR(kuhn)

    for _ in range(1000):
        solver.iterate()

    print(kuhn.stats())
    print('expected utilities:', solver.expected_utilities())
    print('exploitability:', exploitability(kuhn, solver.average_strategy()))
