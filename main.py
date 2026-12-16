"""Exact minimum vertex cover for batches of graphs with at most 40 vertices.

The answer for a graph is N - alpha, where alpha is the size of a maximum
independent set.  Alpha is computed with a bitmask branch and bound:

* leaf reduction: a vertex of degree <= 1 can always be taken into some
  maximum independent set, so it and its neighbour are removed and counted
  (this alone solves trees, forests and pendant-heavy graphs);
* a vertex with a self-loop can never be in an independent set, so it is
  forced into the cover and removed from the search graph up front;
* connected components of the remaining graph are solved separately when
  the graph is sparse enough that it might be disconnected (branching on a
  disjoint union interleaves the components and explodes);
* irregular non-bipartite graphs are relabelled by increasing degree, which
  makes the greedy lower bound and the clique-cover bound much tighter
  (bipartite graphs keep their input order, where the parts are usually
  already separated);
* the core search is a MaxClique-style branch and bound on the complement
  graph, phrased directly on the original graph: the candidate set is
  partitioned greedily into cliques (a clique cover), the number of cliques
  bounds how many more independent vertices can be added, and vertices are
  branched on in reverse cover order, including a vertex first and then
  excluding it.  All sets are Python int bitmasks.

Input: the only file in /input (or $MAKEFUN_INPUT_DIR), holding T followed
by T graphs "N M" and M edge lines.  Output: one integer per graph, the
minimum vertex cover size, in /output/<id>.out (or $MAKEFUN_OUTPUT_DIR).
"""

import os

BIT = [1 << i for i in range(64)]


def leaf_reduce(n, adj, active=None):
    """Repeatedly take degree <= 1 vertices into the independent set.

    Returns (count taken, mask of remaining vertices, degree list).
    For a remaining vertex the degree entry is its degree inside the
    remaining graph.  `active` defaults to all vertices; callers pass a
    reduced mask when some vertices are already excluded (self-loops).
    """
    if active is None:
        active = (1 << n) - 1
    deg = [a.bit_count() for a in adj]
    queue = [i for i in range(n) if deg[i] <= 1 and (active >> i) & 1]
    queued = [d <= 1 for d in deg]
    count = 0
    while queue:
        v = queue.pop()
        if not (active >> v) & 1:
            continue
        nb = adj[v] & active
        if nb & (nb - 1):
            continue  # degree grew back above 1 cannot happen, but be safe
        count += 1
        rem = BIT[v] | nb
        r = rem
        while r:
            lsb = r & -r
            x = lsb.bit_length() - 1
            r ^= lsb
            m = adj[x] & active & ~rem
            while m:
                lsb2 = m & -m
                y = lsb2.bit_length() - 1
                m ^= lsb2
                deg[y] -= 1
                if deg[y] <= 1 and not queued[y]:
                    queued[y] = True
                    queue.append(y)
        active &= ~rem
    return count, active, deg


def components(adj, active):
    """Connected components of the subgraph induced by `active`, as masks."""
    comps = []
    rest = active
    while rest:
        lsb = rest & -rest
        comp = lsb
        frontier = lsb
        while frontier:
            nb = 0
            f = frontier
            while f:
                bit = f & -f
                v = bit.bit_length() - 1
                f ^= bit
                nb |= adj[v]
            frontier = nb & rest & ~comp
            comp |= frontier
        comps.append(comp)
        rest &= ~comp
    return comps


def is_bipartite(adj, active):
    seen = 0
    rest = active
    while rest:
        lsb = rest & -rest
        layer = lsb
        seen |= lsb
        side_a = lsb
        side_b = 0
        on_a = True
        while layer:
            nb = 0
            f = layer
            while f:
                bit = f & -f
                v = bit.bit_length() - 1
                f ^= bit
                nb |= adj[v]
            nb &= active
            if on_a:
                if nb & side_a:
                    return False
                layer = nb & ~seen
                side_b |= layer
            else:
                if nb & side_b:
                    return False
                layer = nb & ~seen
                side_a |= layer
            seen |= layer
            on_a = not on_a
        rest = active & ~seen
    return True


def permute_by_degree(n, adj, active, deg):
    """Relabel the active vertices by increasing degree (lowest = bit 0)."""
    verts = []
    q = active
    while q:
        lsb = q & -q
        verts.append(lsb.bit_length() - 1)
        q ^= lsb
    verts.sort(key=deg.__getitem__)
    pos = [0] * n
    for i, old in enumerate(verts):
        pos[old] = i
    new_adj = [0] * len(verts)
    for i, old in enumerate(verts):
        m = adj[old] & active
        mask = 0
        while m:
            lsb = m & -m
            mask |= BIT[pos[lsb.bit_length() - 1]]
            m ^= lsb
        new_adj[i] = mask
    return new_adj, (1 << len(verts)) - 1


def greedy_lower_bound(adj, active):
    """Size of a greedy maximal independent set, scanning bits both ways."""
    best = 0
    p = active
    while p:
        lsb = p & -p
        v = lsb.bit_length() - 1
        best += 1
        p &= ~(adj[v] | lsb)
    p = active
    count = 0
    while p:
        v = p.bit_length() - 1
        count += 1
        p &= ~(adj[v] | BIT[v])
    return best if best > count else count


def alpha_branch_and_bound(adj, active, best):
    """Exact maximum independent set size of the induced subgraph.

    `best` is a known lower bound.  Each node partitions the candidate set
    into cliques greedily; a vertex in the k-th clique can extend the
    current independent set to at most depth + k, which prunes the search.
    Only vertices whose clique index can beat `best` are recorded for
    branching (packed as vertex | clique_index << 6).
    """

    def expand(p, depth):
        nonlocal best
        if depth > best:
            best = depth
        need = best - depth
        if p.bit_count() <= need:
            return
        order = []
        append = order.append
        color = 0
        rest = p
        while rest:
            color += 1
            q = rest
            if color > need:
                while q:
                    lsb = q & -q
                    v = lsb.bit_length() - 1
                    append(v | (color << 6))
                    rest &= ~lsb
                    q &= adj[v]  # same clique: must neighbour every member
            else:
                while q:
                    lsb = q & -q
                    v = lsb.bit_length() - 1
                    rest &= ~lsb
                    q &= adj[v]
        for x in reversed(order):
            if (x >> 6) + depth <= best:
                return
            v = x & 63
            bit = BIT[v]
            expand(p & ~(bit | adj[v]), depth + 1)  # take v
            p &= ~bit  # then exclude v for the remaining branches

    expand(active, 0)
    return best


def solve_active(n, adj, active, deg):
    """Maximum independent set size of one connected remaining graph."""
    size = active.bit_count()
    if size >= 24:
        degs = []
        q = active
        while q:
            lsb = q & -q
            degs.append(deg[lsb.bit_length() - 1])
            q ^= lsb
        if (sum(degs) <= 12 * size and max(degs) - min(degs) >= 4
                and not is_bipartite(adj, active)):
            adj, active = permute_by_degree(n, adj, active, deg)
    return alpha_branch_and_bound(adj, active, greedy_lower_bound(adj, active))


def min_vertex_cover(n, adj, forced=0):
    if forced:
        # Self-loop vertices are in every cover and in no independent set:
        # strip them (and their incident edges, already covered) from the
        # search graph.  They still count in n, so n - alpha stays exact.
        keep = ~forced
        adj = [0 if (forced >> v) & 1 else adj[v] & keep for v in range(n)]
        count, active, deg = leaf_reduce(n, adj, ((1 << n) - 1) & keep)
    else:
        count, active, deg = leaf_reduce(n, adj)
    if not active:
        return n - count
    alpha = count
    # Branching on a disjoint union interleaves components and can explode,
    # so split when disconnection is plausible: something was reduced away,
    # or the graph is not dense.  Dense graphs are connected or have a
    # tight clique-cover bound either way.
    if count or sum(deg) <= 13 * n:
        comps = components(adj, active)
        if len(comps) > 1:
            for comp in comps:
                alpha += solve_active(n, adj, comp, deg)
            return n - alpha
    alpha += solve_active(n, adj, active, deg)
    return n - alpha


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = os.listdir(in_dir)
    name = names[0]
    for candidate in names:
        if candidate.endswith(".in"):
            name = candidate
            break
    with open(in_dir + "/" + name, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    answers = []
    i = 1
    for _ in range(nums[0]):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        forced = 0
        edges = iter(nums[i:i + 2 * m])
        i += 2 * m
        for u, v in zip(edges, edges):
            if u == v:
                forced |= BIT[u]
            else:
                adj[u] |= BIT[v]
                adj[v] |= BIT[u]
        answers.append(str(min_vertex_cover(n, adj, forced)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(out_dir + "/" + out_name, "wb") as fh:
        fh.write(("\n".join(answers) + "\n").encode())


main()
