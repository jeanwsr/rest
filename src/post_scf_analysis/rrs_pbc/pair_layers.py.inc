"""Metric Wigner--Seitz cell layers for the REST symmetry helper.

The public function imports SciPy lazily, so the legacy symmetry-only helper
keeps its former dependency path.  No crystal point group is invented here:
face adjacency belongs to the translation lattice; the caller uses spglib's
actual crystal operations to map the decorated crystal and its AO blocks.
"""


def build_cell_layer_region(lattice, periodic_dim, cell_layers, tolerance=1.e-8):
    """Return a JSON-serializable, closed union of WS cells.

    Lattice vectors are rows in Cartesian units.  Only the first periodic_dim
    rows span the periodic subspace.  Out-of-plane components of displacements
    therefore do not change membership in a 1D/2D displacement region.

    Qhull builds the candidate WS cell.  An exhaustive QR sphere search checks
    every vertex for a closer lattice point and adds missing cutting planes.
    Once all vertices pass, no unseen lattice point can cut the polytope,
    because its bisector inequality is linear.  Construction continues until
    certification succeeds; numerical stagnation and unrepresentable lattice
    indices fail explicitly rather than accepting an incomplete cell.
    """
    import itertools
    import math
    from collections import deque

    import numpy as np
    from scipy.spatial import Voronoi, QhullError

    # The Rust geometry schema stores lattice translations in signed i32.
    # Inversion closure also needs the opposite index to be representable.
    translation_max = int(np.iinfo(np.int32).max)
    if isinstance(periodic_dim, bool) or int(periodic_dim) != periodic_dim or not 1 <= int(periodic_dim) <= 3:
        raise ValueError("cell layers require periodic_dim = 1, 2, or 3")
    dim = int(periodic_dim)
    if isinstance(cell_layers, bool) or int(cell_layers) != cell_layers or int(cell_layers) < 0:
        raise ValueError("cell_layers must be a nonnegative integer")
    layers = int(cell_layers)
    if layers > translation_max:
        raise ValueError("cell-layer support cannot fit signed i32 translation indices")
    tol = float(tolerance)
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("cell-layer geometry tolerance must be finite and positive")
    lattice = np.asarray(lattice, dtype=float)
    if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
        raise ValueError("cell-layer lattice must be a finite 3x3 row-vector matrix")
    _, singular, frame = np.linalg.svd(lattice[:dim], full_matrices=False)
    if singular[-1] <= 0 or singular[-1] / singular[0] < 1.e-12:
        raise ValueError("periodic lattice vectors are singular or too ill-conditioned for certified WS geometry")
    basis = lattice[:dim] @ frame.T
    scale = float(np.max(np.linalg.norm(basis, axis=1)))
    # A relative arithmetic floor is distinct from the requested length tolerance.
    arithmetic_tol = 128 * np.finfo(float).eps * scale
    effective_tol = max(tol, arithmetic_tol)
    if effective_tol >= float(singular[-1]) * 1.e-3:
        raise ValueError("cell-layer tolerance is too large relative to the shortest lattice scale")
    q, upper = np.linalg.qr(basis.T)
    search_nodes = [0]

    def nearest_lattice_point(vertex):
        """Exact bounded closest-vector enumeration in dimension at most 3."""
        target = q.T @ vertex
        chosen = np.zeros(dim, dtype=np.int64)
        # Babai supplies an upper bound only; all possible improvements are searched.
        for k in range(dim - 1, -1, -1):
            center = (target[k] - upper[k, k + 1:] @ chosen[k + 1:]) / upper[k, k]
            if not math.isfinite(float(center)) or abs(center) > translation_max:
                raise ValueError("cell-layer integer coordinates exceed the signed i32 translation range")
            chosen[k] = int(np.rint(center))
        initial = chosen @ basis - vertex
        best_sq = min(float(vertex @ vertex), float(initial @ initial))
        best_n = chosen.copy() if float(initial @ initial) < float(vertex @ vertex) else np.zeros(dim, dtype=np.int64)
        chosen[:] = 0
        # Cover roundoff in pruning; the final geometric acceptance uses length tol.
        pruning_pad = max(arithmetic_tol * scale * 8, np.finfo(float).eps * best_sq * 128)

        def search(k, partial_sq):
            nonlocal best_sq, best_n
            if k < 0:
                if partial_sq < best_sq:
                    best_sq = partial_sq
                    best_n = chosen.copy()
                return
            residual = target[k] - upper[k, k + 1:] @ chosen[k + 1:]
            remaining = best_sq + pruning_pad - partial_sq
            if remaining < 0:
                return
            center = float(residual / upper[k, k])
            radius = math.sqrt(max(0., remaining)) / abs(float(upper[k, k]))
            lo = math.ceil(center - radius - 1.e-10)
            hi = math.floor(center + radius + 1.e-10)
            if lo < -translation_max or hi > translation_max:
                raise ValueError("cell-layer closest-point search exceeds the signed i32 translation range")
            # Visit nearest integers first without allocating a potentially huge list.
            left = math.floor(center)
            right = left + 1
            while left >= lo or right <= hi:
                if left >= lo and (right > hi or center - left <= right - center):
                    n = left
                    left -= 1
                else:
                    n = right
                    right += 1
                search_nodes[0] += 1
                residual_k = float(residual - upper[k, k] * n)
                next_sq = partial_sq + residual_k * residual_k
                if next_sq <= best_sq + pruning_pad:
                    chosen[k] = n
                    search(k - 1, next_sq)
        search(dim - 1, 0.)
        return tuple(int(x) for x in best_n), math.sqrt(max(0., best_sq))

    if dim == 1:
        neighbors = [(-1,), (1,)]
        vertices = np.asarray([-.5 * basis[0], .5 * basis[0]])
        iteration_count = 0
        candidate_count = 3
    else:
        points = set(itertools.product((-1, 0, 1), repeat=dim))
        iteration_count = 0
        while True:
            iteration_count += 1
            ordered = sorted(points)
            origin = ordered.index((0,) * dim)
            cartesian = np.asarray(ordered, dtype=float) @ basis
            try:
                vor = Voronoi(cartesian / scale, qhull_options="Qbb Qc Qz")
            except QhullError as exc:
                raise ValueError("Qhull could not construct the periodic WS cell: %s" % str(exc).splitlines()[0]) from exc
            vertex_ids = vor.regions[vor.point_region[origin]]
            if not vertex_ids or -1 in vertex_ids:
                raise ValueError("WS construction produced an unbounded central cell")
            vertices = vor.vertices[vertex_ids] * scale
            missing = set()
            for vertex in vertices:
                closest, distance = nearest_lattice_point(vertex)
                if distance < float(np.linalg.norm(vertex)) - effective_tol:
                    missing.add(closest)
                    missing.add(tuple(-x for x in closest))
            if not missing:
                break
            if missing <= points:
                raise ValueError("WS certification stalled at numerical resolution; rescale lattice units or tighten conditioning")
            points.update(missing)
        neighbors = []
        for pair, ridge_ids in zip(vor.ridge_points, vor.ridge_vertices):
            if origin not in pair:
                continue
            if -1 in ridge_ids:
                raise ValueError("central WS cell has an infinite face")
            ridge = vor.vertices[ridge_ids] * scale
            if len(ridge) < dim:
                continue
            extents = np.linalg.svd(ridge - ridge[0], compute_uv=False)
            # Face adjacency excludes vertex/edge-only contacts at exact ties.
            if len(extents) < dim - 1 or extents[dim - 2] <= effective_tol:
                continue
            other = int(pair[0] if pair[1] == origin else pair[1])
            neighbors.append(ordered[other])
        candidate_count = len(points)
    neighbors = sorted(set(neighbors))
    if not neighbors or set(neighbors) != {tuple(-x for x in n) for n in neighbors}:
        raise ValueError("WS face-neighbor list failed inversion closure")
    # A missing rank would make the inferred face support unbounded.
    if np.linalg.matrix_rank(np.asarray(neighbors, dtype=float) @ basis) != dim:
        raise ValueError("WS face-neighbor list does not span the periodic lattice")
    depths = {(0,) * dim: 0}
    queue = deque([(0,) * dim])
    while queue:
        center = queue.popleft()
        depth = depths[center]
        if depth == layers:
            continue
        for neighbor in neighbors:
            target = tuple(x + y for x, y in zip(center, neighbor))
            if max(abs(x) for x in target) > translation_max:
                raise ValueError("cell-layer support exceeds the signed i32 translation range")
            if target not in depths:
                depths[target] = depth + 1
                queue.append(target)
    centers = sorted(depths)
    # Sort Cartesian vertices deterministically; Qhull's index ordering is arbitrary.
    vertices_cartesian = vertices @ frame
    vertices_cartesian = np.asarray(sorted(vertices_cartesian.tolist()))
    center_cartesian = np.asarray(centers, dtype=float) @ lattice[:dim]
    vertex_radius = float(np.max(np.linalg.norm(vertices_cartesian, axis=1)))
    max_radius = float(np.max(np.linalg.norm(center_cartesian, axis=1))) + vertex_radius
    pad = lambda vector: [int(x) for x in vector] + [0] * (3 - dim)
    return {
        "schema": "rrs_pbc.cell_layer_region.v1",
        "periodic_dim": dim,
        "cell_layers": layers,
        "neighbors": [pad(n) for n in neighbors],
        "centers": [pad(c) for c in centers],
        "center_layers": [depths[c] for c in centers],
        "vertices": vertices_cartesian.tolist(),
        "vertex_radius": vertex_radius,
        "max_radius": max_radius,
        "metadata": {
            "algorithm": "scipy.spatial.Voronoi with exhaustive closest-lattice-point vertex certification",
            "boundary_policy": "union of closed WS cells; include all boundary ties",
            "projection": "first periodic_dim lattice rows; Cartesian perpendicular components ignored",
            "symmetry": "translation-lattice face adjacency; decorated crystal operations supplied separately by spglib",
            "candidate_count": candidate_count,
            "certification_iterations": iteration_count,
            "certification_search_nodes": search_nodes[0],
            "tolerance": tol,
            "effective_tolerance": effective_tol,
            "finite_resource_limits": {},
            "translation_index_type": "signed i32 with representable inversion partners",
        },
    }
