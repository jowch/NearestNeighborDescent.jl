# Array-based, multithreaded construction of the approximate kNN graph.
#
# The working graph is held in three `k × n` matrices whose columns are kept sorted by
# distance. Randomness comes from hashing a single seed drawn from the task's RNG, and
# every column is only ever written by one task in a fixed order, so for a given seed the
# result does not depend on the number of threads.

"Number of vertices whose local joins are computed by one task between scheduling points."
const JOIN_CHUNK = 256
"Number of chunks joined before their updates are applied to the graph."
const JOIN_CHUNKS_PER_BLOCK = 64

"""
Most new, and most old, candidates to compare around one vertex. High-dimensional data has
hubs that are neighbors of very many points; joining all of those is slow, but a low limit
costs accuracy.
"""
_max_candidates(k) = max(200, 10k)

# hashing

@inline function _mix(x::UInt64)
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end
@inline _mix(x::UInt64, y::Integer) = _mix(x ⊻ _mix(y % UInt64))

"Map a hash to `1:n`."
@inline _bounded(h::UInt64, n::Int) = Int((widen(h) * n) >> 64) + 1

"A hash of the unordered pair (u, v), so that u → v and v → u share a priority."
@inline _pair_hash(seed::UInt64, u::Int32, v::Int32) =
    _mix(seed, (UInt64(min(u, v)) << 32) | UInt64(max(u, v)))

# spaces: how to compute distances between points, given their indices

"Any metric on any data; distances are evaluated one pair at a time."
struct GenericSpace{U<:Real, D<:AbstractVector, M<:PreMetric}
    data::D
    metric::M
end
GenericSpace{U}(data::D, metric::M) where {U, D, M} = GenericSpace{U, D, M}(data, metric)

"""
Dense floating point data under the (squared) Euclidean metric. Distances are squared
while building, and points are compared to several others at once.
"""
struct EuclideanSpace{U<:Union{Float32, Float64}, A<:StridedMatrix{U}}
    points::A
end

Base.length(s::GenericSpace) = length(s.data)
Base.length(s::EuclideanSpace) = size(s.points, 2)
_dist_type(::GenericSpace{U}) where U = U
_dist_type(::EuclideanSpace{U}) where U = U
_issymmetric(s::GenericSpace) = s.metric isa SemiMetric
_issymmetric(::EuclideanSpace) = true

_space(data, points, metric::PreMetric, ::Type{U}) where U = GenericSpace{U}(points, metric)
function _space(data, points, metric::Union{Euclidean, SqEuclidean}, ::Type{U}) where U
    packed = _pack(data)
    return packed === nothing ? GenericSpace{U}(points, metric) : EuclideanSpace(packed)
end

"The points as columns of a strided matrix, or `nothing` if the data is not dense floats."
_pack(_) = nothing
_pack(data::StridedMatrix{<:Union{Float32, Float64}}) = data
function _pack(data::AbstractVector{<:StridedVector{T}}) where {T<:Union{Float32, Float64}}
    dim = length(first(data))
    packed = Matrix{T}(undef, dim, length(data))
    for (i, x) in enumerate(data)
        length(x) == dim || throw(DimensionMismatch("all points must have the same length"))
        copyto!(view(packed, :, i), x)
    end
    return packed
end

"Set `out[i]` to the distance from point `p` to point `qs[i]`, for `i` in `1:m`."
function _distances!(out, s::GenericSpace, p, qs, m)
    x = s.data[p]
    for i in 1:m
        out[i] = evaluate(s.metric, x, s.data[qs[i]])
    end
    return
end

function _distances!(out, s::EuclideanSpace{U}, p, qs, m) where U
    X = s.points
    i = 1
    @inbounds while i + 3 <= m
        a, b, c, d = qs[i], qs[i+1], qs[i+2], qs[i+3]
        sa = sb = sc = sd = zero(U)
        @simd for j in axes(X, 1)
            x = X[j, p]
            sa += (x - X[j, a])^2
            sb += (x - X[j, b])^2
            sc += (x - X[j, c])^2
            sd += (x - X[j, d])^2
        end
        out[i], out[i+1], out[i+2], out[i+3] = sa, sb, sc, sd
        i += 4
    end
    @inbounds while i <= m
        a = qs[i]
        sa = zero(U)
        @simd for j in axes(X, 1)
            sa += (X[j, p] - X[j, a])^2
        end
        out[i] = sa
        i += 1
    end
    return
end

# working graph

"""
Candidate neighbors of each point as `k × n` matrices, with each column sorted by distance.
An index of 0 marks an empty slot.
"""
struct NeighborTable{U<:Real}
    ids::Matrix{Int32}
    dists::Matrix{U}
    isnew::Matrix{Bool}
end
NeighborTable{U}(k::Int, n::Int) where U =
    NeighborTable{U}(zeros(Int32, k, n), fill(typemax(U), k, n), fill(true, k, n))

@inline _threshold(t::NeighborTable, v) = @inbounds t.dists[end, v]

@inline function _hasneighbor(t::NeighborTable, v, u::Int32)
    found = false
    @inbounds for i in axes(t.ids, 1)
        found |= t.ids[i, v] == u
    end
    return found
end

"Insert `u` into the neighbors of `v` if it is closer than the farthest and not yet there."
@inline function _insert!(t::NeighborTable, v, u::Int32, dist)
    (dist < _threshold(t, v) && !_hasneighbor(t, v, u)) || return false
    _shift_in!(t, v, u, dist)
    return true
end

@inline function _shift_in!(t::NeighborTable, v, u::Int32, dist)
    i = size(t.ids, 1)
    @inbounds while i > 1 && (t.ids[i-1, v] == 0 || isless(dist, t.dists[i-1, v]))
        t.ids[i, v] = t.ids[i-1, v]
        t.dists[i, v] = t.dists[i-1, v]
        t.isnew[i, v] = t.isnew[i-1, v]
        i -= 1
    end
    @inbounds t.ids[i, v] = u
    @inbounds t.dists[i, v] = dist
    @inbounds t.isnew[i, v] = true
    return
end

# initialization

_initialize!(table, space::GenericSpace, seed) = _fill_random!(table, space, seed)
function _initialize!(table, space::EuclideanSpace, seed)
    _join_leaves!(table, space, _mix(seed, 1))
    _fill_random!(table, space, _mix(seed, 2))
    return
end

"Fill the empty slots of each point with random neighbors."
function _fill_random!(table::NeighborTable, space, seed)
    n = length(space)
    Threads.@threads for v in 1:n
        dist = Vector{_dist_type(space)}(undef, 1)
        h = _mix(seed, v)
        while table.ids[end, v] == 0
            h = _mix(h)
            u = Int32(_bounded(h, n))
            (u == v || _hasneighbor(table, v, u)) && continue
            _distances!(dist, space, v, (u,), 1)
            _shift_in!(table, v, u, dist[1])
        end
    end
    return
end

"A set of points, `order[lo:hi]`, still to be split, with the seed of its splits."
struct TreeNode
    lo::Int
    hi::Int
    seed::UInt64
end

"""
Split the points into small groups of nearby points with random projection trees, then
compare all pairs within each group.
"""
function _join_leaves!(table::NeighborTable, space::EuclideanSpace{U}, seed) where U
    k, n = size(table.ids)
    leaf_size = max(100, 2k)
    n_trees = 6
    order = repeat(Int32(1):Int32(n), n_trees)
    leaves = _grow_trees!(order, space.points, n_trees, leaf_size, seed)
    # leaves of one tree share no points, so they can be joined at the same time
    for tree in 1:n_trees
        tree_leaves = filter(l -> (tree - 1) * n < l.lo <= tree * n, leaves)
        Threads.@threads for leaf in tree_leaves
            members = view(order, leaf.lo:leaf.hi)
            m = length(members)
            dists = Vector{U}(undef, m)
            for i in 1:m-1
                p = members[i]
                others = view(members, i+1:m)
                _distances!(dists, space, p, others, m - i)
                for j in 1:m-i
                    _insert!(table, p, others[j], dists[j])
                    _insert!(table, others[j], p, dists[j])
                end
            end
        end
    end
    return
end

"Reorder `order` so that each returned node is a leaf with at most `leaf_size` points."
function _grow_trees!(order, X, n_trees, leaf_size, seed)
    n = size(X, 2)
    nodes = [TreeNode((t - 1) * n + 1, t * n, _mix(seed, t)) for t in 1:n_trees]
    leaves = TreeNode[]
    while !isempty(nodes)
        append!(leaves, Iterators.filter(l -> l.hi - l.lo < leaf_size, nodes))
        filter!(l -> l.hi - l.lo >= leaf_size, nodes)
        splits = Vector{Int}(undef, length(nodes))
        _split_nodes!(splits, order, X, nodes)
        children = TreeNode[]
        for (node, mid) in zip(nodes, splits)
            push!(children, TreeNode(node.lo, mid, _mix(node.seed, 1)))
            push!(children, TreeNode(mid + 1, node.hi, _mix(node.seed, 2)))
        end
        nodes = children
    end
    return leaves
end

function _split_nodes!(splits, order, X, nodes)
    Threads.@threads for i in eachindex(nodes)
        splits[i] = _split!(order, X, nodes[i])
    end
    return
end

"""
Partition a node by which of two of its points each point is closer to. Returns the
position of the last point on the first side.
"""
function _split!(order, X::StridedMatrix{U}, node::TreeNode) where U
    m = node.hi - node.lo + 1
    normal = Vector{U}(undef, size(X, 1))
    for attempt in 1:3
        h = _mix(node.seed, 2 + attempt)
        a = order[node.lo - 1 + _bounded(h, m)]
        b = order[node.lo - 1 + _bounded(_mix(h), m)]
        offset = zero(U)
        @inbounds for j in axes(X, 1)
            normal[j] = X[j, a] - X[j, b]
            offset += normal[j] * (X[j, a] + X[j, b]) / 2
        end
        lo, hi = node.lo, node.hi
        @inbounds while lo <= hi
            v = order[lo]
            s = zero(U)
            @simd for j in axes(X, 1)
                s += normal[j] * X[j, v]
            end
            if s > offset
                lo += 1
            else
                order[lo], order[hi] = order[hi], v
                hi -= 1
            end
        end
        # lopsided splits (outliers, repeated points) would make the tree deep
        20 * min(hi - node.lo + 1, node.hi - hi) >= m && return hi
    end
    return node.lo + m ÷ 2 - 1
end

# descent

"""
Points to compare around each vertex. Those of `v` start at `points[starts[v]]`: first the
`n_new[v]` that have not yet taken part in a local join around `v`, then `n_old[v]` others.
"""
struct Candidates
    points::Vector{Int32}
    starts::Vector{Int}
    n_new::Vector{Int32}
    n_old::Vector{Int32}
end
Candidates(k::Int, n::Int) =
    Candidates(zeros(Int32, 2k * n), zeros(Int, n), zeros(Int32, n), zeros(Int32, n))

"Points that list each vertex as a neighbor: `sources[offsets[v]:offsets[v+1]-1]`."
function _reverse_neighbors(table::NeighborTable)
    k, n = size(table.ids)
    offsets = zeros(Int, n + 1)
    @inbounds for u in table.ids
        offsets[u + 1] += 1
    end
    offsets[1] = 1
    cumsum!(offsets, offsets)
    next = offsets[1:n]
    sources = Vector{Int32}(undef, k * n)
    sources_new = Vector{Bool}(undef, k * n)
    @inbounds for v in 1:n, i in 1:k
        u = table.ids[i, v]
        sources[next[u]] = v
        sources_new[next[u]] = table.isnew[i, v]
        next[u] += 1
    end
    return offsets, sources, sources_new
end

"""
Choose the candidates of every vertex among its neighbors and the points it is a neighbor
of, at random when there are too many, and mark the chosen new neighbors as old.
"""
function _choose_candidates!(cands::Candidates, table::NeighborTable, sample_rate, seed)
    k, n = size(table.ids)
    width = _max_candidates(k)
    offsets, sources, sources_new = _reverse_neighbors(table)
    cutoff = sample_rate >= 1 ? typemax(UInt64) : floor(UInt64, sample_rate * 2.0^64)
    Threads.@threads for chunk in collect(Iterators.partition(1:n, JOIN_CHUNK))
        news = Tuple{UInt64, Int32}[]
        olds = Tuple{UInt64, Int32}[]
        for v in chunk
            empty!(news)
            empty!(olds)
            for i in 1:k
                u = table.ids[i, v]
                h = _pair_hash(seed, Int32(v), u)
                if !table.isnew[i, v]
                    push!(olds, (h, u))
                elseif h <= cutoff
                    push!(news, (h, u))
                end
            end
            for i in offsets[v]:offsets[v+1]-1
                u = sources[i]
                h = _pair_hash(seed, Int32(v), u)
                h <= cutoff && push!(sources_new[i] ? news : olds, (h, u))
            end
            start = (v - 1) * k + offsets[v] # there are at most k + (number of sources)
            n_new, last_new = _keep_smallest!(cands.points, start, news, width)
            n_old, _ = _keep_smallest!(cands.points, start + n_new, olds, width)
            cands.starts[v], cands.n_new[v], cands.n_old[v] = start, n_new, n_old
            for i in 1:k
                if table.isnew[i, v] && _pair_hash(seed, Int32(v), table.ids[i, v]) <= min(last_new, cutoff)
                    table.isnew[i, v] = false
                end
            end
        end
    end
    return
end

"""
Store the distinct points with the `width` smallest hashes from `out[start]` on. Return how
many there are and the largest hash kept. Both copies of a mutual neighbor have the same
hash, so sorting puts them side by side.
"""
function _keep_smallest!(out, start, list, width)
    sort!(list)
    m = 0
    last_hash = zero(UInt64)
    for (h, u) in list
        m > 0 && out[start + m - 1] == u && continue
        m == width && break
        out[start + m] = u
        m += 1
        last_hash = h
    end
    return m, last_hash
end

"An update to propose: `source` at distance `dist` as a neighbor of `target`."
struct Update{U<:Real}
    target::Int32
    source::Int32
    dist::U
end

"Compare the candidates around every vertex, and return the number of graph updates."
function _join_candidates!(table::NeighborTable{U}, space, cands::Candidates) where U
    n = size(table.ids, 2)
    buffers = [Update{U}[] for _ in 1:JOIN_CHUNKS_PER_BLOCK]
    count = 0
    for block in Iterators.partition(1:n, JOIN_CHUNK * JOIN_CHUNKS_PER_BLOCK)
        _propose_updates!(buffers, table, space, cands, block)
        count += _apply_updates!(table, buffers)
    end
    return count
end

function _propose_updates!(buffers, table::NeighborTable{U}, space, cands, block) where U
    width = _max_candidates(size(table.ids, 1))
    Threads.@threads for c in eachindex(buffers)
        buffer = empty!(buffers[c])
        others = Vector{Int32}(undef, 2width)
        dists = Vector{U}(undef, 2width)
        first_v = first(block) + (c - 1) * JOIN_CHUNK
        for v in first_v:min(first_v + JOIN_CHUNK - 1, last(block))
            start = cands.starts[v]
            last_v = start + cands.n_new[v] + cands.n_old[v] - 1
            for i in start:start+cands.n_new[v]-1
                p = cands.points[i]
                m = 0
                for j in i+1:last_v
                    q = cands.points[j]
                    q == p || (others[m += 1] = q) # p can be both new and old
                end
                _distances!(dists, space, p, others, m)
                _propose!(buffer, table, space, p, others, dists, m)
            end
        end
    end
    return
end

function _propose!(buffer, table, space, p, others, dists, m)
    for j in 1:m
        q, dist = others[j], dists[j]
        dist < _threshold(table, p) && push!(buffer, Update(p, q, dist))
        rev_dist = _issymmetric(space) ? dist : _reverse_distance(space, p, q)
        rev_dist < _threshold(table, q) && push!(buffer, Update(q, p, rev_dist))
    end
    return
end
_reverse_distance(s::GenericSpace{U}, p, q) where U = convert(U, evaluate(s.metric, s.data[q], s.data[p]))
_reverse_distance(::EuclideanSpace, p, q) = error("unreachable: symmetric distance")

"Apply the updates in order; each task handles the targets in its own range of points."
function _apply_updates!(table, buffers)
    n = size(table.ids, 2)
    parts = collect(Iterators.partition(1:n, cld(n, Threads.nthreads())))
    counts = zeros(Int, length(parts))
    Threads.@threads for i in eachindex(parts)
        part = parts[i]
        count = 0
        for buffer in buffers, u in buffer
            if u.target in part
                count += _insert!(table, u.target, u.source, u.dist)
            end
        end
        counts[i] = count
    end
    return sum(counts)
end

"""
    _build_table(space, k; max_iters, sample_rate, precision) -> NeighborTable

Find the approximate `k` nearest neighbors of every point.
"""
function _build_table(space, k::Int; max_iters, sample_rate, precision)
    n = length(space)
    seed = rand(UInt64)
    table = NeighborTable{_dist_type(space)}(k, n)
    _initialize!(table, space, _mix(seed, 0))
    cands = Candidates(k, n)
    for iter in 1:max_iters
        _choose_candidates!(cands, table, sample_rate, _mix(seed, iter))
        c = _join_candidates!(table, space, cands)
        c <= precision * k * n && break
    end
    return table
end
