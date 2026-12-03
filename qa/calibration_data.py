"""Balanced calibration and hold-out corpora for Ergo Compact Lab QA."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np

# 70% Coding corpus: Python & C (data structures, algorithms, CUDA/systems C, bitops, parsing)
_CODING_SNIPPETS: list[str] = [
    # 1. Fenwick Tree (Python)
    '''class FenwickTree:
    """Binary Indexed Tree supporting prefix sums and point updates in O(log n)."""
    def __init__(self, n: int) -> None:
        self.n = n
        self.tree = [0] * (n + 1)

    def add(self, idx: int, delta: int) -> None:
        i = idx + 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i

    def prefix_sum(self, idx: int) -> int:
        s = 0
        i = idx + 1
        while i > 0:
            s += self.tree[i]
            i -= i & -i
        return s

    def range_sum(self, left: int, right: int) -> int:
        if left > right:
            return 0
        return self.prefix_sum(right) - (self.prefix_sum(left - 1) if left > 0 else 0)
''',
    # 2. Segment Tree with lazy propagation (Python)
    '''class LazySegmentTree:
    def __init__(self, data: list[int]) -> None:
        self.n = len(data)
        self.tree = [0] * (4 * self.n)
        self.lazy = [0] * (4 * self.n)
        if self.n:
            self._build(1, 0, self.n - 1, data)

    def _build(self, node: int, l: int, r: int, data: list[int]) -> None:
        if l == r:
            self.tree[node] = data[l]
            return
        mid = (l + r) // 2
        self._build(2 * node, l, mid, data)
        self._build(2 * node + 1, mid + 1, r, data)
        self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]

    def _push(self, node: int, l: int, r: int) -> None:
        if self.lazy[node] != 0:
            mid = (l + r) // 2
            val = self.lazy[node]
            self.tree[2 * node] += val * (mid - l + 1)
            self.tree[2 * node + 1] += val * (r - mid)
            self.lazy[2 * node] += val
            self.lazy[2 * node + 1] += val
            self.lazy[node] = 0
''',
    # 3. Disjoint Set Union (Python)
    '''class DisjointSet:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.components = n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.components -= 1
        return True
''',
    # 4. Dijkstra (Python)
    '''import heapq

def dijkstra(adj: list[list[tuple[int, int]]], src: int) -> list[int]:
    inf = 10**18
    dist = [inf] * len(adj)
    dist[src] = 0
    pq: list[tuple[int, int]] = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist
''',
    # 5. Tarjan SCC (Python)
    '''def tarjan_scc(n: int, adj: list[list[int]]) -> list[list[int]]:
    idx_counter = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    sccs: list[list[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal idx_counter
        indices[v] = lowlink[v] = idx_counter
        idx_counter += 1
        stack.append(v)
        on_stack[v] = True
        for w in adj[v]:
            if indices[w] == -1:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif on_stack[w]:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in range(n):
        if indices[v] == -1:
            strongconnect(v)
    return sccs
''',
    # 6. KMP string search (Python)
    '''def kmp_search(text: str, pattern: str) -> list[int]:
    if not pattern:
        return list(range(len(text) + 1))
    lps = [0] * len(pattern)
    j = 0
    for i in range(1, len(pattern)):
        while j > 0 and pattern[i] != pattern[j]:
            j = lps[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
            lps[i] = j
    matches = []
    j = 0
    for i, ch in enumerate(text):
        while j > 0 and ch != pattern[j]:
            j = lps[j - 1]
        if ch == pattern[j]:
            j += 1
            if j == len(pattern):
                matches.append(i - len(pattern) + 1)
                j = lps[j - 1]
    return matches
''',
    # 7. LRU Cache (Python)
    '''class _Node:
    __slots__ = ("key", "val", "prev", "next")
    def __init__(self, key: int = 0, val: int = 0) -> None:
        self.key = key
        self.val = val
        self.prev: _Node | None = None
        self.next: _Node | None = None

class LRUCache:
    def __init__(self, capacity: int) -> None:
        self.cap = capacity
        self.map: dict[int, _Node] = {}
        self.head = _Node()
        self.tail = _Node()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: _Node) -> None:
        p, n = node.prev, node.next
        assert p is not None and n is not None
        p.next, n.prev = n, p

    def _insert_front(self, node: _Node) -> None:
        first = self.head.next
        assert first is not None
        node.prev = self.head
        node.next = first
        self.head.next = node
        first.prev = node
''',
    # 8. Trie with prefix count (Python)
    '''class TrieNode:
    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.prefix_count = 0
        self.end_count = 0

class Trie:
    def __init__(self) -> None:
        self.root = TrieNode()

    def insert(self, word: str) -> None:
        cur = self.root
        for ch in word:
            cur = cur.children.setdefault(ch, TrieNode())
            cur.prefix_count += 1
        cur.end_count += 1

    def count_prefix(self, prefix: str) -> int:
        cur = self.root
        for ch in prefix:
            if ch not in cur.children:
                return 0
            cur = cur.children[ch]
        return cur.prefix_count
''',
    # 9. Recursive-descent arithmetic parser (Python)
    '''class ExprParser:
    def __init__(self, src: str) -> None:
        self.src = src.replace(" ", "")
        self.pos = 0

    def parse(self) -> float:
        val = self._expr()
        if self.pos != len(self.src):
            raise ValueError(f"Unexpected char at {self.pos}")
        return val

    def _expr(self) -> float:
        val = self._term()
        while self.pos < len(self.src) and self.src[self.pos] in "+-":
            op = self.src[self.pos]
            self.pos += 1
            rhs = self._term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def _term(self) -> float:
        val = self._factor()
        while self.pos < len(self.src) and self.src[self.pos] in "*/":
            op = self.src[self.pos]
            self.pos += 1
            rhs = self._factor()
            val = val * rhs if op == "*" else val / rhs
        return val
''',
    # 10. Lock-free SPSC ring buffer (C)
    '''#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *buf;
    size_t mask;
    _Atomic size_t head;
    _Atomic size_t tail;
} spsc_ring_t;

bool spsc_push(spsc_ring_t *r, uint8_t byte) {
    size_t h = atomic_load_explicit(&r->head, memory_order_relaxed);
    size_t next = (h + 1) & r->mask;
    if (next == atomic_load_explicit(&r->tail, memory_order_acquire))
        return false;
    r->buf[h] = byte;
    atomic_store_explicit(&r->head, next, memory_order_release);
    return true;
}

bool spsc_pop(spsc_ring_t *r, uint8_t *out) {
    size_t t = atomic_load_explicit(&r->tail, memory_order_relaxed);
    if (t == atomic_load_explicit(&r->head, memory_order_acquire))
        return false;
    *out = r->buf[t];
    atomic_store_explicit(&r->tail, (t + 1) & r->mask, memory_order_release);
    return true;
}
''',
    # 11. Bit manipulation: SWAR popcount & Morton encoding (C)
    '''#include <stdint.h>

uint32_t popcount_swar(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0F0F0F0Fu;
    return (x * 0x01010101u) >> 24;
}

static inline uint32_t part1by1(uint32_t n) {
    n &= 0x0000FFFFu;
    n = (n ^ (n << 8)) & 0x00FF00FFu;
    n = (n ^ (n << 4)) & 0x0F0F0F0Fu;
    n = (n ^ (n << 2)) & 0x33333333u;
    n = (n ^ (n << 1)) & 0x55555555u;
    return n;
}

uint32_t morton_encode2d(uint16_t x, uint16_t y) {
    return part1by1(x) | (part1by1(y) << 1);
}
''',
    # 12. Arena / bump allocator (C)
    '''#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *base;
    size_t cap;
    size_t offset;
} arena_t;

void *arena_alloc(arena_t *a, size_t size, size_t align) {
    uintptr_t cur = (uintptr_t)(a->base + a->offset);
    uintptr_t aligned = (cur + align - 1) & ~(uintptr_t)(align - 1);
    size_t next_off = (size_t)(aligned - (uintptr_t)a->base) + size;
    if (next_off > a->cap) {
        return NULL;
    }
    a->offset = next_off;
    return (void *)aligned;
}
''',
    # 13. CUDA warp-level reduction & RMSNorm kernel (C/CUDA)
    '''__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__global__ void rmsnorm_f32(const float *x, const float *w, float *y, int cols, float eps) {
    int row = blockIdx.x;
    const float *xr = x + row * cols;
    float *yr = y + row * cols;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) shared[wid] = ss;
    __syncthreads();
    ss = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
    if (wid == 0) ss = warp_reduce_sum(ss);
    float inv_rms = rsqrtf(ss / (float)cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] = xr[i] * inv_rms * w[i];
    }
}
''',
    # 14. CRC32 table-free bitwise (C)
    '''#include <stddef.h>
#include <stdint.h>

uint32_t crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}
''',
    # 15. Intrusive doubly-linked list & hash table open addressing (C)
    '''#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

typedef struct {
    uint64_t key;
    uint64_t val;
    uint8_t state; /* 0=empty, 1=used, 2=tombstone */
} slot_t;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

bool ht_insert(slot_t *tab, size_t mask, uint64_t k, uint64_t v) {
    size_t idx = (size_t)splitmix64(k) & mask;
    size_t first_tomb = (size_t)-1;
    for (size_t step = 0; step <= mask; ++step) {
        size_t pos = (idx + step) & mask;
        if (tab[pos].state == 0) {
            size_t dst = (first_tomb != (size_t)-1) ? first_tomb : pos;
            tab[dst] = (slot_t){k, v, 1};
            return true;
        }
        if (tab[pos].state == 1 && tab[pos].key == k) {
            tab[pos].val = v;
            return true;
        }
        if (tab[pos].state == 2 && first_tomb == (size_t)-1) {
            first_tomb = pos;
        }
    }
    return false;
}
''',
    # 16. Topological sort Kahn's algorithm (Python)
    '''from collections import deque

def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != n:
        raise ValueError("Graph contains a cycle")
    return order
''',
    # 17. Monotonic stack histogram largest rectangle (Python)
    '''def largest_rectangle_area(heights: list[int]) -> int:
    stack: list[int] = []
    best = 0
    for i, h in enumerate(heights + [0]):
        while stack and heights[stack[-1]] > h:
            height = heights[stack.pop()]
            width = i if not stack else i - stack[-1] - 1
            best = max(best, height * width)
        stack.append(i)
    return best
''',
    # 18. Matrix exponentiation (Python)
    '''def mat_mul(a: list[list[int]], b: list[list[int]], mod: int) -> list[list[int]]:
    n = len(a)
    m = len(b[0])
    k = len(b)
    c = [[0] * m for _ in range(n)]
    for i in range(n):
        for p in range(k):
            if a[i][p] == 0:
                continue
            ap = a[i][p]
            for j in range(m):
                c[i][j] = (c[i][j] + ap * b[p][j]) % mod
    return c

def mat_pow(a: list[list[int]], exp: int, mod: int) -> list[list[int]]:
    n = len(a)
    res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = [row[:] for row in a]
    while exp > 0:
        if exp & 1:
            res = mat_mul(res, base, mod)
        base = mat_mul(base, base, mod)
        exp >>= 1
    return res
''',
    # 19. B-tree / binary search lower_bound + upper_bound (C)
    '''#include <stddef.h>

size_t lower_bound_i32(const int *arr, size_t n, int target) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (arr[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

size_t upper_bound_i32(const int *arr, size_t n, int target) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (arr[mid] <= target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}
''',
    # 20. Quicksort Lomuto/Hoare hybrid (C)
    '''#include <stddef.h>

static void swap_i32(int *a, int *b) {
    int t = *a;
    *a = *b;
    *b = t;
}

void quicksort_hoare(int *a, ptrdiff_t lo, ptrdiff_t hi) {
    if (lo >= hi) return;
    int pivot = a[lo + (hi - lo) / 2];
    ptrdiff_t i = lo - 1;
    ptrdiff_t j = hi + 1;
    for (;;) {
        do { ++i; } while (a[i] < pivot);
        do { --j; } while (a[j] > pivot);
        if (i >= j) break;
        swap_i32(&a[i], &a[j]);
    }
    quicksort_hoare(a, lo, j);
    quicksort_hoare(a, j + 1, hi);
}
''',
    # 21. JSON lexer in Python
    '''def lex_json_tokens(src: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch in " \\t\\r\\n":
            i += 1
        elif ch in "{}[]:,":
            tokens.append(("PUNCT", ch))
            i += 1
        elif ch == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\\\":
                    j += 2
                elif src[j] == '"':
                    break
                else:
                    j += 1
            tokens.append(("STR", src[i + 1 : j]))
            i = j + 1
        else:
            j = i
            while j < n and src[j] not in " \\t\\r\\n{}[]:,":
                j += 1
            tokens.append(("ATOM", src[i:j]))
            i = j
    return tokens
''',
    # 22. RoPE rotation in C
    '''#include <math.h>

void apply_rope_f32(float *q, float *k, int head_dim, int pos, float theta_base) {
    int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        float freq = powf(theta_base, -2.0f * (float)i / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float q0 = q[i], q1 = q[i + half];
        float k0 = k[i], k1 = k[i + half];
        q[i] = q0 * c - q1 * s;
        q[i + half] = q0 * s + q1 * c;
        k[i] = k0 * c - k1 * s;
        k[i + half] = k0 * s + k1 * c;
    }
}
''',
    # 23. Block-wise INT8 symmetric quantization (C)
    '''#include <math.h>
#include <stdint.h>

void quantize_q8_0_block(const float *x, int8_t *q, float *scale, int block_size) {
    float amax = 0.0f;
    for (int i = 0; i < block_size; ++i) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    float d = amax / 127.0f;
    float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
    *scale = d;
    for (int i = 0; i < block_size; ++i) {
        int v = (int)lroundf(x[i] * inv_d);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        q[i] = (int8_t)v;
    }
}
''',
    # 24. A* pathfinding on grid (Python)
    '''import heapq

def astar_grid(grid: list[list[int]], start: tuple[int, int], goal: tuple[int, int]) -> int:
    rows, cols = len(grid), len(grid[0])
    def h(p: tuple[int, int]) -> int:
        return abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    g_score = {start: 0}
    pq = [(h(start), 0, start)]
    while pq:
        _, g, cur = heapq.heappop(pq)
        if cur == goal:
            return g
        if g > g_score.get(cur, 10**9):
            continue
        r, c = cur
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
                nxt = (nr, nc)
                ng = g + 1
                if ng < g_score.get(nxt, 10**9):
                    g_score[nxt] = ng
                    heapq.heappush(pq, (ng + h(nxt), ng, nxt))
    return -1
''',
    # 25. Binary search tree validation & LCA (Python)
    '''class TreeNode:
    def __init__(self, val: int, left: "TreeNode | None" = None, right: "TreeNode | None" = None) -> None:
        self.val = val
        self.left = left
        self.right = right

def is_valid_bst(root: TreeNode | None, lo: int = -(10**18), hi: int = 10**18) -> bool:
    if root is None:
        return True
    if not (lo < root.val < hi):
        return False
    return is_valid_bst(root.left, lo, root.val) and is_valid_bst(root.right, root.val, hi)

def lca_bst(root: TreeNode | None, p: int, q: int) -> TreeNode | None:
    cur = root
    while cur is not None:
        if p < cur.val and q < cur.val:
            cur = cur.left
        elif p > cur.val and q > cur.val:
            cur = cur.right
        else:
            return cur
    return None
''',
    # 26. Bellman-Ford shortest paths with negative cycle detection (Python)
    '''def bellman_ford(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int] | None:
    inf = 10**18
    dist = [inf] * n
    dist[src] = 0
    for _ in range(n - 1):
        updated = False
        for u, v, w in edges:
            if dist[u] != inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                updated = True
        if not updated:
            break
    for u, v, w in edges:
        if dist[u] != inf and dist[u] + w < dist[v]:
            return None
    return dist
''',
    # 27. Edit distance Levenshtein with O(m) space (Python)
    '''def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]
''',
    # 28. Fused softmax kernel in CUDA (C/CUDA)
    '''#include <math.h>

__global__ void row_softmax_f32(const float *x, float *y, int cols) {
    int row = blockIdx.x;
    const float *xr = x + row * cols;
    float *yr = y + row * cols;
    float max_val = -1e38f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        max_val = fmaxf(max_val, xr[i]);
    }
    __shared__ float s_max;
    __shared__ float s_sum;
    if (threadIdx.x == 0) {
        s_max = max_val;
        s_sum = 0.0f;
    }
    __syncthreads();
    atomicMax((int *)&s_max, __float_as_int(max_val));
    __syncthreads();
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float e = expf(xr[i] - s_max);
        yr[i] = e;
        local_sum += e;
    }
    atomicAdd(&s_sum, local_sum);
    __syncthreads();
    float inv_sum = 1.0f / s_sum;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] *= inv_sum;
    }
}
''',
    # 29. UTF-8 decoder state machine (C)
    '''#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool utf8_next_codepoint(const uint8_t *buf, size_t len, size_t *pos, uint32_t *out_cp) {
    if (*pos >= len) return false;
    uint8_t b0 = buf[*pos];
    if (b0 < 0x80) {
        *out_cp = b0;
        *pos += 1;
        return true;
    }
    if ((b0 & 0xE0) == 0xC0 && *pos + 1 < len) {
        uint8_t b1 = buf[*pos + 1];
        if ((b1 & 0xC0) != 0x80) return false;
        *out_cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(b1 & 0x3F);
        *pos += 2;
        return *out_cp >= 0x80;
    }
    if ((b0 & 0xF0) == 0xE0 && *pos + 2 < len) {
        uint8_t b1 = buf[*pos + 1], b2 = buf[*pos + 2];
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return false;
        *out_cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) | (uint32_t)(b2 & 0x3F);
        *pos += 3;
        return *out_cp >= 0x800;
    }
    return false;
}
''',
    # 30. Consistent hashing ring (Python)
    '''import bisect
import hashlib

class ConsistentHashRing:
    def __init__(self, replicas: int = 64) -> None:
        self.replicas = replicas
        self._keys: list[int] = []
        self._nodes: dict[int, str] = {}

    def _hash(self, key: str) -> int:
        return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")

    def add_node(self, node: str) -> None:
        for r in range(self.replicas):
            h = self._hash(f"{node}#{r}")
            if h not in self._nodes:
                bisect.insort(self._keys, h)
                self._nodes[h] = node

    def get_node(self, item: str) -> str | None:
        if not self._keys:
            return None
        h = self._hash(item)
        idx = bisect.bisect_left(self._keys, h)
        if idx == len(self._keys):
            idx = 0
        return self._nodes[self._keys[idx]]
''',
]

# 30% Math & reasoning corpus: combinatorics, algebra, number theory, logic, proofs
_MATH_REASONING_SNIPPETS: list[str] = [
    # 1. Modular exponentiation & Fermat's Little Theorem
    (
        "Problem: Compute 7^2025 mod 13.\n"
        "Reasoning: Since 13 is prime and gcd(7, 13) = 1, Fermat's Little Theorem gives 7^12 ≡ 1 (mod 13). "
        "Dividing 2025 by 12: 2025 = 12 * 168 + 9. Thus 7^2025 ≡ 7^9 (mod 13). "
        "Now 7^2 = 49 ≡ 10 ≡ -3 (mod 13), 7^4 ≡ (-3)^2 = 9 (mod 13), 7^8 ≡ 81 ≡ 3 (mod 13). "
        "Therefore 7^9 ≡ 7^8 * 7 ≡ 3 * 7 = 21 ≡ 8 (mod 13)."
    ),
    # 2. Combinatorics: Stars and Bars with upper bounds
    (
        "Problem: Find the number of non-negative integer solutions to x1 + x2 + x3 = 12 with x1 <= 4.\n"
        "Reasoning: Total solutions without upper bound is C(12 + 3 - 1, 2) = C(14, 2) = 91. "
        "Solutions violating x1 <= 4 satisfy x1 >= 5. Let y1 = x1 - 5 >= 0; then y1 + x2 + x3 = 7, "
        "which has C(7 + 3 - 1, 2) = C(9, 2) = 36 solutions. "
        "Subtracting gives 91 - 36 = 55 valid solutions."
    ),
    # 3. Chinese Remainder Theorem
    (
        "Problem: Solve x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7).\n"
        "Reasoning: Notice x ≡ 2 (mod 3) and x ≡ 2 (mod 7) combine to x ≡ 2 (mod 21). "
        "Write x = 21k + 2. Substitute into x ≡ 3 (mod 5): 21k + 2 ≡ 3 (mod 5) -> k ≡ 1 (mod 5). "
        "Hence k = 5m + 1, so x = 21(5m + 1) + 2 = 105m + 23. Unique solution mod 105 is x = 23."
    ),
    # 4. Induction proof
    (
        "Theorem: For all integers n >= 1, sum_{k=1}^n k * k! = (n + 1)! - 1.\n"
        "Proof: Base case n = 1: LHS = 1 * 1! = 1, RHS = 2! - 1 = 1. "
        "Inductive step: assume sum_{k=1}^n k * k! = (n + 1)! - 1. Adding (n + 1) * (n + 1)! gives "
        "(n + 1)! - 1 + (n + 1)(n + 1)! = (n + 2)(n + 1)! - 1 = (n + 2)! - 1. QED."
    ),
    # 5. Eigenvalues of a 2x2 symmetric matrix
    (
        "Problem: Find the eigenvalues of A = [[5, 2], [2, 2]].\n"
        "Reasoning: The characteristic polynomial is det(A - λI) = (5 - λ)(2 - λ) - 4 = λ^2 - 7λ + 6 = (λ - 6)(λ - 1). "
        "The eigenvalues are λ1 = 6 and λ2 = 1. Check: trace = 5 + 2 = 7 = 6 + 1, det = 10 - 4 = 6 = 6 * 1."
    ),
    # 6. Propositional logic & contrapositive
    (
        "Problem: Prove that if n^2 is even, then n is even.\n"
        "Proof by contrapositive: Assume n is odd, so n = 2k + 1 for some integer k. "
        "Then n^2 = (2k + 1)^2 = 4k^2 + 4k + 1 = 2(2k^2 + 2k) + 1, which is odd. "
        "Since the contrapositive is true, the original implication holds."
    ),
    # 7. Pigeonhole principle
    (
        "Problem: Given 11 integers, show that at least two have the same remainder modulo 10.\n"
        "Reasoning: There are 10 possible remainders {0, 1, ..., 9} upon division by 10 (pigeonholes) "
        "and 11 integers (pigeons). By the Pigeonhole Principle, at least two integers map to the same remainder, "
        "so their difference is divisible by 10."
    ),
    # 8. Bayes' Theorem
    (
        "Problem: A test has 99% sensitivity and 95% specificity for a condition with 2% prevalence. "
        "Find P(condition | positive).\n"
        "Reasoning: P(+) = 0.99 * 0.02 + 0.05 * 0.98 = 0.0198 + 0.0490 = 0.0688. "
        "By Bayes' rule, P(C | +) = 0.0198 / 0.0688 = 198 / 688 = 99 / 344 ≈ 0.2878."
    ),
    # 9. AM-GM inequality
    (
        "Problem: Minimize f(x) = x + 9/x for x > 0.\n"
        "Reasoning: By AM-GM, (x + 9/x) / 2 >= sqrt(x * 9/x) = 3, so x + 9/x >= 6. "
        "Equality holds when x = 9/x, i.e., x = 3, yielding the minimum value 6."
    ),
    # 10. Linear recurrence
    (
        "Problem: Solve a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 1, a_1 = 4.\n"
        "Reasoning: Characteristic equation r^2 - 5r + 6 = 0 factors as (r - 2)(r - 3) = 0. "
        "General solution: a_n = A * 2^n + B * 3^n. Using a_0 = 1 -> A + B = 1; a_1 = 4 -> 2A + 3B = 4. "
        "Solving gives B = 2, A = -1, so a_n = 2 * 3^n - 2^n."
    ),
    # 11. Extended Euclidean algorithm & modular inverse
    (
        "Problem: Find the modular inverse of 17 modulo 43.\n"
        "Reasoning: Apply the Euclidean algorithm: 43 = 2 * 17 + 9; 17 = 1 * 9 + 8; 9 = 1 * 8 + 1. "
        "Back-substituting: 1 = 9 - 8 = 9 - (17 - 9) = 2 * 9 - 17 = 2 * (43 - 2 * 17) - 17 = 2 * 43 - 5 * 17. "
        "Thus -5 * 17 ≡ 1 (mod 43), so the inverse is 43 - 5 = 38. Check: 17 * 38 = 646 = 15 * 43 + 1."
    ),
    # 12. Inclusion-Exclusion for derangements
    (
        "Problem: How many permutations of 5 elements have no fixed points (derangements D_5)?\n"
        "Reasoning: By Inclusion-Exclusion, D_n = n! * sum_{k=0}^n (-1)^k / k!. "
        "For n = 5: D_5 = 120 * (1 - 1 + 1/2 - 1/6 + 1/24 - 1/120) = 60 - 20 + 5 - 1 = 44."
    ),
    # 13. Cauchy-Schwarz inequality
    (
        "Problem: If a^2 + b^2 + c^2 = 12, find the maximum value of a + 2b + 2c.\n"
        "Reasoning: By Cauchy-Schwarz, (a + 2b + 2c)^2 <= (1^2 + 2^2 + 2^2)(a^2 + b^2 + c^2) = 9 * 12 = 108. "
        "Taking square roots gives |a + 2b + 2c| <= sqrt(108) = 6 * sqrt(3), achieved when (a, b, c) is proportional to (1, 2, 2)."
    ),
    # 14. Expectation of geometric distribution
    (
        "Problem: A fair six-sided die is rolled until a 6 appears. Find the expected number of rolls.\n"
        "Reasoning: Let E be the expected number of rolls. On the first roll, with probability 1/6 we stop in 1 roll; "
        "with probability 5/6 we use 1 roll and restart, giving E = 1 + (5/6) * E. "
        "Solving (1/6) * E = 1 yields E = 6 rolls."
    ),
    # 15. Graph theory: Euler's formula for planar graphs
    (
        "Problem: A connected planar simple graph has 8 vertices and all faces are triangles. How many edges does it have?\n"
        "Reasoning: Each face has 3 edges and each edge borders 2 faces, so 3F = 2E, hence F = 2E / 3. "
        "By Euler's formula, V - E + F = 2 -> 8 - E + 2E / 3 = 2 -> E / 3 = 6 -> E = 18 edges."
    ),
    # 16. Definite integral by symmetry
    (
        "Problem: Evaluate I = integral from 0 to pi/2 of sin^2(x) dx.\n"
        "Reasoning: Substituting u = pi/2 - x gives I = integral from 0 to pi/2 of cos^2(x) dx. "
        "Adding both forms: 2I = integral from 0 to pi/2 of (sin^2(x) + cos^2(x)) dx = integral from 0 to pi/2 of 1 dx = pi/2. "
        "Therefore I = pi/4."
    ),
    # 17. Vieta's formulas
    (
        "Problem: Let r1, r2, r3 be roots of x^3 - 6x^2 + 11x - 6 = 0. Compute r1^2 + r2^2 + r3^2.\n"
        "Reasoning: By Vieta's formulas, r1 + r2 + r3 = 6 and r1*r2 + r2*r3 + r3*r1 = 11. "
        "Using the identity (r1 + r2 + r3)^2 = r1^2 + r2^2 + r3^2 + 2(r1*r2 + r2*r3 + r3*r1), "
        "we obtain r1^2 + r2^2 + r3^2 = 36 - 22 = 14."
    ),
    # 18. Markov chain stationary distribution
    (
        "Problem: A 2-state Markov chain has transition matrix P = [[0.7, 0.3], [0.4, 0.6]]. Find the stationary distribution pi.\n"
        "Reasoning: We need pi * P = pi and pi_1 + pi_2 = 1. From 0.7 pi_1 + 0.4 pi_2 = pi_1, we get 0.3 pi_1 = 0.4 pi_2, "
        "so pi_1 / pi_2 = 4 / 3. Normalizing gives pi = (4/7, 3/7)."
    ),
    # 19. Generating functions for Fibonacci numbers
    (
        "Problem: Derive the generating function F(x) = sum_{n>=0} F_n x^n with F_0 = 0, F_1 = 1, F_n = F_{n-1} + F_{n-2}.\n"
        "Reasoning: Multiply F_n = F_{n-1} + F_{n-2} by x^n and sum over n >= 2: "
        "F(x) - x = x F(x) + x^2 F(x). Rearranging gives F(x)(1 - x - x^2) = x, so F(x) = x / (1 - x - x^2)."
    ),
    # 20. Determinant of a 3x3 Vandermonde matrix
    (
        "Problem: Compute the determinant of V = [[1, 2, 4], [1, 3, 9], [1, 5, 25]].\n"
        "Reasoning: This is a Vandermonde matrix with nodes x1 = 2, x2 = 3, x3 = 5. "
        "Its determinant is (x2 - x1)(x3 - x1)(x3 - x2) = (3 - 2)(5 - 2)(5 - 3) = 1 * 3 * 2 = 6."
    ),
]

# 20% C4-like English prose + Italian prose/technical corpus (strictly disjoint from _HOLDOUT_PROSE)
_C4_IT_CALIBRATION_SNIPPETS: list[str] = [
    # English general prose & technical exposition (10)
    (
        "Modern distributed storage engines separate metadata coordination from bulk block replication. "
        "When a client writes an object, the coordinator assigns a sequence of storage nodes using a "
        "consistent ring while asynchronous background scrubbers verify checksums across cold partitions."
    ),
    (
        "During the late nineteenth century, municipal waterworks adopted cast-iron mains and slow sand "
        "filtration beds to curb waterborne disease. Engineers calibrated head loss across gravel layers "
        "so gravity-fed reservoirs could maintain steady pressure throughout growing industrial districts."
    ),
    (
        "Soil microbiologists studying temperate forests have found that fungal hyphae exchange phosphorus "
        "and nitrogen between neighboring root systems in response to seasonal shade. Measuring carbon "
        "isotopes in fallen needles reveals how deeply underground networks buffer drought stress."
    ),
    (
        "A well-designed command-line profiler samples stack frames at fixed intervals without pausing "
        "worker threads for long periods. By aggregating instruction pointers offline, developers isolate "
        "cache-miss hotspots and lock contention without distorting the timing of short-lived requests."
    ),
    (
        "In typographic history, punchcutters carved steel letterforms at actual reading size before "
        "striking copper matrices for molten lead casting. Subtle optical compensations in ink traps and "
        "ascender weights kept dense newspaper columns legible on coarse, absorbent rag paper."
    ),
    (
        "High-altitude weather balloons carry radiosondes that transmit temperature, humidity, and GPS "
        "wind vectors every second as they ascend past the tropopause. Those vertical profiles anchor "
        "numerical forecast models before dawn over oceanic regions lacking radar coverage."
    ),
    (
        "Battery management controllers balance series-connected lithium cells by bleeding milliamps from "
        "higher-voltage modules during the final stage of charging. Accurate state-of-charge estimation "
        "combines coulomb counting with open-circuit voltage curves measured across ambient temperatures."
    ),
    (
        "Museum conservators inspecting oil paintings under raking light can distinguish original "
        "brushwork from later varnish repairs. Multispectral infrared reflectography penetrates upper "
        "pigment glazes to reveal charcoal underdrawings and compositional changes made on the canvas."
    ),
    (
        "Relational query planners estimate join selectivity using histograms and hyperloglog sketches "
        "collected on indexed columns. When skewed keys invalidate independence assumptions, adaptive "
        "execution switches from broadcast hash joins to partitioned merge joins mid-flight."
    ),
    (
        "Botanical seed banks dry agricultural accessions to low moisture content before sealing them "
        "in laminated foil pouches at minus twenty degrees Celsius. Periodic germination tests on small "
        "subsamples ensure heirloom cereal varieties remain viable across multi-decade storage."
    ),
    # Italian prose & technical text (10)
    (
        "La progettazione di un sistema di telemetria industriale richiede protocolli compatti e tolleranti "
        "alle interruzioni temporanee della rete cellulare. I nodi periferici memorizzano le misure in "
        "buffer circolari locali e inviano pacchetti compressi non appena il collegamento torna stabile."
    ),
    (
        "Nelle biblioteche storiche italiane la catalogazione dei manoscritti cinquecenteschi integra "
        "descrizioni paleografiche con riproduzioni digitali ad alta fedelta. Gli studiosi possono cosi "
        "confrontare filigrane e legature a distanza senza esporre i volumi originali alla luce diretta."
    ),
    (
        "L'ottimizzazione dei consumi energetici nei centri di calcolo passa attraverso il raffreddamento "
        "a liquido diretto sui processori e il recupero del calore residuo per il teleriscaldamento urbano. "
        "Sensori termici distribuiti regolano la portata delle pompe in base al carico computazionale."
    ),
    (
        "Durante la vendemmia nelle colline del Piemonte, la raccolta manuale nelle ore fresche del "
        "mattino preserva gli aromi primari delle uve prima della pressatura soffice. Il controllo "
        "della temperatura in cantina guida una fermentazione lenta e regolare nei tini di acciaio."
    ),
    (
        "I sistemi di segnalamento ferroviario digitale scambiano messaggi autenticati tra i treni e le "
        "stazioni di controllo per calcolare dinamicamente le distanze di frenatura. Questa architettura "
        "aumenta la capacita della linea mantenendo margini di sicurezza elevati anche con visibilita ridotta."
    ),
    (
        "Nella lavorazione della ceramica artigianale, la scelta dell'argilla e la curva di cottura nel "
        "forno determinano la resistenza meccanica e la vetrificazione dello smalto. Piccole variazioni "
        "di ossigeno nella camera di combustione modificano le sfumature cromatiche dei manufatti."
    ),
    (
        "L'analisi acustica degli edifici storici consente di individuare cavita nascoste e distacchi "
        "di intonaco senza eseguire saggi invasivi sulle superfici affrescate. Trasduttori a bassa "
        "frequenza registrano la risposta elastica delle murature lungo griglie di misura regolari."
    ),
    (
        "Le cooperative agricole di montagna stanno sperimentando sensori di umidita del suolo alimentati "
        "a energia solare per programmare l'irrigazione a goccia nei frutteti terrazzati. Ridurre gli "
        "sprechi idrici diventa essenziale durante le estati caratterizzate da precipitazioni irregolari."
    ),
    (
        "Nel calcolo parallelo su architetture eterogenee, la sovrapposizione tra trasferimenti di memoria "
        "e calcolo sui core vettoriali riduce i tempi morti della pipeline. Profilare i flussi asincroni "
        "permette di individuare immediatamente eventuali sincronizzazioni superflue tra host e dispositivo."
    ),
    (
        "I sentieri costieri della Liguria attraversano terrazzamenti sorretti da muretti a secco costruiti "
        "nel corso di secoli con pietra locale. La manutenzione periodica di queste opere drena le acque "
        "piovane e protegge i versanti ripidi dall'erosione durante i temporali autunnali."
    ),
]

# Hold-out corpus: general English prose + Italian (news/technical/narrative)
_HOLDOUT_PROSE: list[str] = [
    # English prose
    (
        "Across coastal observatories, automated tide gauges record subtle oscillations in sea level "
        "every six minutes. Over decades, those quiet measurements reveal how regional winds, ocean "
        "currents, and thermal expansion interact along continental shelves."
    ),
    (
        "When an archive digitizes nineteenth-century ship logs, archivists pair high-resolution "
        "photography with careful transcription standards so that faded ink, marginalia, and barometric "
        "readings remain searchable without obscuring the physical history of the page."
    ),
    (
        "Urban planners increasingly treat street trees as critical infrastructure rather than "
        "ornament. Continuous soil trenches and permeable pavements allow root systems to mature, "
        "reducing summer asphalt temperatures and slowing stormwater runoff during intense cloudbursts."
    ),
    (
        "In acoustic engineering, small concert halls often rely on diffusive timber panels rather "
        "than heavy curtains. Scattering mid-frequency reflections preserves warmth and clarity for "
        "chamber ensembles without creating harsh slap-back echoes from the rear balcony."
    ),
    (
        "Long-distance migratory birds adjust their departure schedules using a combination of "
        "photoperiod cues and local barometric trends. Tail-wind assistance at two thousand meters "
        "altitude can cut metabolic expenditure across an entire nocturnal crossing."
    ),
    # Italian news / technical / narrative
    (
        "Nelle ultime settimane gli osservatori alpini hanno registrato un anticipo nello scioglimento "
        "del manto nevoso sopra i duemila metri. I tecnici dei bacini idrici stanno aggiornando i modelli "
        "di deflusso per calibrare le riserve destinate all'agricoltura nella pianura padana."
    ),
    (
        "La manutenzione delle linee ferroviarie regionali richiede finestre notturne coordinate tra "
        "squadre di armamento, segnalamento e trazione elettrica. Ogni intervento viene verificato "
        "con corse prova prima della riapertura al traffico mattutino dei pendolari."
    ),
    (
        "Nel laboratorio di restauro cartaceo, i fogli danneggiati dall'umidita vengono distesi su "
        "telai di lino e stabilizzati con carta giapponese a fibra lunga. Il controllo costante "
        "dell'igrometria evita deformazioni irreversibili lungo le pieghe originali."
    ),
    (
        "Quando il traghetto lascio il molo di ponente, la nebbia bassa copriva ancora i cantieri "
        "navali e le gru del porto vecchio. Solo il ritmo regolare del motore diesel rompeva il "
        "silenzio della baia mentre la costa scompariva dietro la scia."
    ),
    (
        "Le reti elettriche di distribuzione stanno integrando un numero crescente di impianti "
        "fotovoltaici residenziali. I trasformatori di cabina dotati di sensori bidirezionali "
        "consentono di mantenere la tensione entro i limiti nominali anche nelle ore di massima "
        "produzione solare."
    ),
]


def get_calibration_texts() -> list[str]:
    """Return balanced calibration corpus (70% coding, 30% math & reasoning)."""
    # Repeat/interleave deterministically to preserve exact 70/30 ratio (70 coding, 30 math)
    coding = [_CODING_SNIPPETS[i % len(_CODING_SNIPPETS)] for i in range(70)]
    math = [_MATH_REASONING_SNIPPETS[i % len(_MATH_REASONING_SNIPPETS)] for i in range(30)]
    # Interleave 7 coding + 3 math per block of 10
    combined: list[str] = []
    c_idx = 0
    m_idx = 0
    for _ in range(10):
        combined.extend(coding[c_idx : c_idx + 7])
        combined.extend(math[m_idx : m_idx + 3])
        c_idx += 7
        m_idx += 3
    return combined


def get_calibration_texts_d009() -> list[str]:
    """Return balanced calibration corpus in exact 20% C4/IT, 25% Math, 55% Code ratio."""
    # 100 items total: 20 C4/IT, 25 Math, 55 Code, interleaved in 5 blocks of 20 (4 + 5 + 11)
    c4_it = [_C4_IT_CALIBRATION_SNIPPETS[i % len(_C4_IT_CALIBRATION_SNIPPETS)] for i in range(20)]
    math = [_MATH_REASONING_SNIPPETS[i % len(_MATH_REASONING_SNIPPETS)] for i in range(25)]
    coding = [_CODING_SNIPPETS[i % len(_CODING_SNIPPETS)] for i in range(55)]
    combined: list[str] = []
    for blk in range(5):
        combined.extend(c4_it[blk * 4 : (blk + 1) * 4])
        combined.extend(math[blk * 5 : (blk + 1) * 5])
        combined.extend(coding[blk * 11 : (blk + 1) * 11])
    return combined


def get_holdout_texts() -> list[str]:
    """Return separate hold-out corpus (English prose + Italian text)."""
    return list(_HOLDOUT_PROSE)


def _fallback_encode(text: str, vocab_size: int = 4096) -> list[int]:
    """Deterministic byte + word-piece hash fallback tokenizer."""
    tokens: list[int] = []
    # Split into alphanumeric words, whitespace, and punctuation
    for chunk in re.findall(r"[A-Za-z0-9_]+|\s+|[^\w\s]", text):
        raw = chunk.encode("utf-8")
        if len(raw) == 1:
            tokens.append(raw[0])
        else:
            # Map multi-byte tokens deterministically to [256, vocab_size - 1]
            digest = hashlib.blake2b(raw, digest_size=4).digest()
            tok_id = 256 + (int.from_bytes(digest, "little") % (vocab_size - 256))
            tokens.append(tok_id)
    return tokens


def _texts_to_batches(
    texts: list[str],
    seq_len: int,
    n_batches: int,
    encode_fn: Any,
) -> np.ndarray:
    stream: list[int] = []
    for t in texts:
        stream.extend(encode_fn(t))
        stream.append(10)  # newline separator
    if not stream:
        raise ValueError("Cannot build token batches from empty corpus")
    needed = seq_len * n_batches
    while len(stream) < needed:
        stream.extend(stream[: needed - len(stream)])
    arr = np.asarray(stream[:needed], dtype=np.int64)
    return arr.reshape(n_batches, seq_len)


def _resolve_encode_fn(tokenizer_json_path: str | None = None) -> tuple[Any, str, int]:
    """Resolve tokenizer encode function, backend name, and vocab size."""
    backend = "fallback"
    vocab_size = 4096

    def fallback_fn(text: str) -> list[int]:
        return _fallback_encode(text, vocab_size=vocab_size)

    encode_fn: Any = fallback_fn

    if tokenizer_json_path is not None:
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            tok = Tokenizer.from_file(tokenizer_json_path)
            vocab_size = tok.get_vocab_size()
            backend = "tokenizers"

            def tok_fn(text: str) -> list[int]:
                return list(tok.encode(text).ids)

            encode_fn = tok_fn
        except ImportError:
            pass

    return encode_fn, backend, vocab_size


def _texts_to_token_stream(texts: list[str], budget: int, encode_fn: Any) -> list[int]:
    """Encode texts into a token stream of exact length `budget`."""
    stream: list[int] = []
    for t in texts:
        stream.extend(encode_fn(t))
        stream.append(10)  # newline separator
        if len(stream) >= budget:
            break
    if not stream:
        raise ValueError("Cannot build token stream from empty corpus")
    while len(stream) < budget:
        stream.extend(stream[: budget - len(stream)])
    return stream[:budget]


def build_token_batches(
    tokenizer_json_path: str | None = None,
    seq_len: int = 256,
    n_cal: int = 64,
    n_holdout: int = 16,
) -> dict[str, Any]:
    """Build calibration and hold-out token batches of shape (N, seq_len).

    Uses `tokenizers.Tokenizer.from_file(tokenizer_json_path)` when `tokenizers`
    is installed and `tokenizer_json_path` is provided; otherwise uses a
    deterministic byte/subword-hash fallback.
    """
    encode_fn, backend, vocab_size = _resolve_encode_fn(tokenizer_json_path)

    cal_batches = _texts_to_batches(get_calibration_texts(), seq_len, n_cal, encode_fn)
    holdout_batches = _texts_to_batches(get_holdout_texts(), seq_len, n_holdout, encode_fn)

    return {
        "calibration": cal_batches,
        "holdout": holdout_batches,
        "tokenizer_backend": backend,
        "vocab_size": vocab_size,
    }


def build_phase4_token_batches(
    tokenizer_json_path: str | None = None,
    cal_tokens: int = 8192,
    holdout_tokens: int = 1024,
    seq_len: int = 128,
) -> dict[str, Any]:
    """Build Phase 4 calibration (0.20 C4/IT : 0.25 Math : 0.55 Code) and hold-out batches.

    Every calibration sequence of length `seq_len` interleaves tokens from the
    three domains in the target 0.20 : 0.25 : 0.55 ratio, while matching the
    exact domain token budgets across the full calibration tensor.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if cal_tokens <= 0 or cal_tokens % seq_len != 0:
        raise ValueError(f"cal_tokens ({cal_tokens}) must be a positive multiple of seq_len ({seq_len})")
    if holdout_tokens <= 0 or holdout_tokens % seq_len != 0:
        raise ValueError(f"holdout_tokens ({holdout_tokens}) must be a positive multiple of seq_len ({seq_len})")

    n_cal_seqs = cal_tokens // seq_len
    n_hold_seqs = holdout_tokens // seq_len
    encode_fn, backend, vocab_size = _resolve_encode_fn(tokenizer_json_path)

    c4_it_budget = round(0.20 * cal_tokens)
    math_budget = round(0.25 * cal_tokens)
    code_budget = cal_tokens - c4_it_budget - math_budget

    c4_stream = _texts_to_token_stream(_C4_IT_CALIBRATION_SNIPPETS, c4_it_budget, encode_fn)
    math_stream = _texts_to_token_stream(_MATH_REASONING_SNIPPETS, math_budget, encode_fn)
    code_stream = _texts_to_token_stream(_CODING_SNIPPETS, code_budget, encode_fn)

    cal_rows: list[list[int]] = []
    c4_off = 0
    m_off = 0
    cd_off = 0
    for i in range(n_cal_seqs):
        next_c4 = round((i + 1) * c4_it_budget / n_cal_seqs)
        next_m = round((i + 1) * math_budget / n_cal_seqs)
        take_c4 = next_c4 - c4_off
        take_m = next_m - m_off
        take_cd = seq_len - take_c4 - take_m

        row = (
            c4_stream[c4_off : c4_off + take_c4]
            + math_stream[m_off : m_off + take_m]
            + code_stream[cd_off : cd_off + take_cd]
        )
        cal_rows.append(row)
        c4_off = next_c4
        m_off = next_m
        cd_off += take_cd

    cal_batches = np.asarray(cal_rows, dtype=np.int64)
    holdout_batches = _texts_to_batches(get_holdout_texts(), seq_len, n_hold_seqs, encode_fn)

    unique_ids, counts = np.unique(cal_batches, return_counts=True)
    token_freq = {int(tid): int(cnt) for tid, cnt in zip(unique_ids.tolist(), counts.tolist())}

    metadata = {
        "cal_tokens": cal_tokens,
        "holdout_tokens": holdout_tokens,
        "seq_len": seq_len,
        "n_cal_seqs": n_cal_seqs,
        "n_holdout_seqs": n_hold_seqs,
        "domain_token_counts": {
            "c4_it": c4_it_budget,
            "math": math_budget,
            "code": code_budget,
        },
        "domain_ratios": {
            "c4_it": c4_it_budget / cal_tokens,
            "math": math_budget / cal_tokens,
            "code": code_budget / cal_tokens,
        },
        "sha256": hashlib.sha256(cal_batches.tobytes()).hexdigest(),
        "holdout_sha256": hashlib.sha256(holdout_batches.tobytes()).hexdigest(),
        "unique_tokens": len(token_freq),
        "tokenizer_backend": backend,
        "vocab_size": vocab_size,
    }

    return {
        "calibration": cal_batches,
        "holdout": holdout_batches,
        "token_freq": token_freq,
        "metadata": metadata,
        "tokenizer_backend": backend,
        "vocab_size": vocab_size,
    }
