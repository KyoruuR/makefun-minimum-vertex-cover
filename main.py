import os


def max_clique(comp_adj, n):
    # comp_adj[v]: bitmask of neighbours of v in the complement graph.
    # Vertices arrive ordered by increasing degree in the original graph,
    # i.e. decreasing degree here, which suits both the greedy clique
    # below and the greedy colouring bound.
    bits = [1 << i for i in range(n)]
    best = 0
    # Greedy cliques (greedy independent sets of the original graph) in
    # degree order and reverse degree order: a cheap lower bound.
    for order in (range(n), range(n - 1, -1, -1)):
        cand = (1 << n) - 1
        size = 0
        for v in order:
            if cand >> v & 1:
                size += 1
                cand &= comp_adj[v]
                if not cand:
                    break
        if size > best:
            best = size

    def expand(size, p):
        nonlocal best
        # Greedy colouring of p: order[] with non-decreasing colours[].
        # A clique inside p has at most colours[i] vertices among
        # order[0..i], which is the pruning bound.
        order = []
        colours = []
        oapp = order.append
        capp = colours.append
        uncoloured = p
        colour = 0
        while uncoloured:
            colour += 1
            avail = uncoloured
            while avail:
                v = (avail & -avail).bit_length() - 1
                oapp(v)
                capp(colour)
                b = bits[v]
                uncoloured &= ~b
                avail &= ~(comp_adj[v] | b)
        for i in range(len(order) - 1, -1, -1):
            if size + colours[i] <= best:
                return
            v = order[i]
            new_p = p & comp_adj[v]
            if new_p:
                expand(size + 1, new_p)
            elif size + 1 > best:
                best = size + 1
            p &= ~bits[v]

    expand(0, (1 << n) - 1)
    return best


def bipartite_cover(adj, left, vmask):
    # Koenig: minimum vertex cover = maximum matching.  Kuhn's algorithm
    # from the left part (a bitmask); n <= 40 so this is plenty.
    match_r = {}

    def try_khun(v, seen):
        nbrs = adj[v] & vmask
        while nbrs:
            u = (nbrs & -nbrs).bit_length() - 1
            nbrs &= nbrs - 1
            if u in seen:
                continue
            seen.add(u)
            if u not in match_r or try_khun(match_r[u], seen):
                match_r[u] = v
                return True
        return False

    matching = 0
    while left:
        v = (left & -left).bit_length() - 1
        left &= left - 1
        if try_khun(v, set()):
            matching += 1
    return matching


def component_cover(adj, verts):
    # verts: list of vertex ids forming one connected component (size >= 2,
    # no isolated vertices).  Returns the minimum vertex cover size.
    # Adjacency is always restricted to verts: after kernelisation a
    # sub-component's vertices still have edges to removed vertices.
    vmask = 0
    for v in verts:
        vmask |= 1 << v
    # Two-colouring by bitmask BFS levels, stopping at the first edge
    # inside one level (dense graphs fail this almost immediately).
    black = 1 << verts[0]
    white = 0
    frontier = black
    level_is_black = True
    bipartite = True
    while frontier:
        nbrs = 0
        f = frontier
        while f:
            v = (f & -f).bit_length() - 1
            f &= f - 1
            nbrs |= adj[v]
        nbrs &= vmask
        if nbrs & (black if level_is_black else white):
            bipartite = False
            break
        frontier = nbrs & ~black & ~white
        if level_is_black:
            white |= frontier
        else:
            black |= frontier
        level_is_black = not level_is_black
    if bipartite:
        return bipartite_cover(adj, black, vmask)
    # Kernelise: a leaf belongs to some maximum independent set (take it,
    # drop it and its neighbour); so does a degree-2 vertex whose
    # neighbours are adjacent (take it, drop all three); an isolated
    # vertex is taken for free.  Each take adds 1 to alpha.
    mask = 0
    for v in verts:
        mask |= 1 << v
    taken = 0
    reduced = False
    while True:
        move = None
        m = mask
        while m:
            v = (m & -m).bit_length() - 1
            m &= m - 1
            nbrs = adj[v] & mask
            deg = nbrs.bit_count()
            if deg <= 1:
                move = nbrs | (1 << v)
                break
            if deg == 2:
                a = (nbrs & -nbrs).bit_length() - 1
                b = (nbrs & (nbrs - 1)).bit_length() - 1
                if adj[a] >> b & 1:
                    move = nbrs | (1 << v)
                    break
        if move is None:
            break
        reduced = True
        taken += 1
        mask &= ~move
        if not mask:
            break
    if reduced:
        if not mask:
            return len(verts) - taken
        # Solve what is left component by component (it may have split,
        # and parts may now be bipartite), then convert back:
        # cover = cover_left + removed_vertices - taken.
        left = []
        m = mask
        while m:
            v = (m & -m).bit_length() - 1
            m &= m - 1
            left.append(v)
        cover_left = 0
        remaining = mask
        while remaining:
            start = (remaining & -remaining).bit_length() - 1
            comp = 0
            frontier = 1 << start
            while frontier:
                comp |= frontier
                nxt = 0
                f = frontier
                while f:
                    v = (f & -f).bit_length() - 1
                    f &= f - 1
                    nxt |= adj[v]
                frontier = nxt & remaining & ~comp
            remaining &= ~comp
            sub = []
            c = comp
            while c:
                v = (c & -c).bit_length() - 1
                c &= c - 1
                sub.append(v)
            if len(sub) == 1:
                pass  # isolated: never in a cover
            elif len(sub) == 2:
                cover_left += 1
            else:
                cover_left += component_cover(adj, sub)
        return cover_left + (len(verts) - len(left)) - taken
    # Non-bipartite: answer = |V| - alpha, alpha = max clique of complement.
    ordered = sorted(verts, key=lambda v: (adj[v] & vmask).bit_count())
    index = {v: i for i, v in enumerate(ordered)}
    n = len(ordered)
    full = (1 << n) - 1
    comp_adj = [0] * n
    for i, v in enumerate(ordered):
        mask = 0
        nbrs = adj[v] & vmask
        while nbrs:
            u = (nbrs & -nbrs).bit_length() - 1
            nbrs &= nbrs - 1
            mask |= 1 << index[u]
        comp_adj[i] = full & ~mask & ~(1 << i)
    return n - max_clique(comp_adj, n)


def solve_graph(n, adj):
    remaining = 0
    for v in range(n):
        if adj[v]:
            remaining |= 1 << v
    answer = 0
    while remaining:
        start = (remaining & -remaining).bit_length() - 1
        comp = 0
        frontier = 1 << start
        while frontier:
            comp |= frontier
            nxt = 0
            f = frontier
            while f:
                v = (f & -f).bit_length() - 1
                f &= f - 1
                nxt |= adj[v]
            frontier = nxt & remaining & ~comp
        remaining &= ~comp
        verts = []
        c = comp
        while c:
            v = (c & -c).bit_length() - 1
            c &= c - 1
            verts.append(v)
        if len(verts) == 2:
            answer += 1
        else:
            answer += component_cover(adj, verts)
    return answer


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out_lines.append(str(solve_graph(n, adj)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(out_lines) + "\n")


main()
