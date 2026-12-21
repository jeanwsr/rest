"""Exact symmetry packing of finite-domain real Gaussian density coefficients.

Only a recorded affine involution which fixes *every* actual component and
auxiliary center pointwise is used for parity selection.  No axis, material,
coefficient threshold, local-density approximation, or nonzero-R exchange is
assumed.  The implementation uses NumPy and the Python standard library only,
so the same planner can be embedded in REST's export helper.

Transforms have columns ``native_from_adapted``.  A representative block obeys
``C_native = (U_left x U_right) C_adapted U_aux.T``.  Rows are in native AO-pair
order unless explicitly called adapted, and auxiliary transforms are shellwise.
"""

import math
import numpy as np

SCHEMA = "rest.rrs_pbc.coefficient_symmetry.v1"
MAX_ANGULAR = 12
POINTWISE_TOLERANCE = 1e-8
ORTHOGONAL_TOLERANCE = 2e-10


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _real(value, name, shape=None):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain finite real numbers")
    result = np.asarray(raw, dtype=np.float64)
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite real numbers")
    return result


def _r(value, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 3:
        raise ValueError(f"{name} must contain three integer lattice indices")
    result = []
    for item in value:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{name} must contain three integer lattice indices")
        result.append(int(item))
    return result


def _layout(value, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or not len(value):
        raise ValueError(f"{name} must be a nonempty contraction layout")
    result = [_integer(l, name) for l in value]
    if max(result) > MAX_ANGULAR:
        raise ValueError(f"{name} supports real spherical l=0..{MAX_ANGULAR}")
    return result


def _orthogonal(value, name):
    q = _real(value, name, (3, 3))
    if np.max(np.abs(q.T @ q - np.eye(3))) > ORTHOGONAL_TOLERANCE:
        raise ValueError(f"{name} is not Cartesian orthogonal")
    return q


def real_solid_harmonics(angular, vectors):
    """Normalized real r**l Y_lm in libcint order, with l=1 ordered x,y,z.

    For l>=2, m=-l..l uses sqrt(2)*(-1)**abs(m) times imaginary/real
    complex harmonics.  Associated Legendre recurrence includes the
    Condon--Shortley phase.  This matches auxiliary_1d without requiring SciPy.
    """
    l = _integer(angular, "angular momentum")
    if l > MAX_ANGULAR:
        raise ValueError(f"Real harmonics support l=0..{MAX_ANGULAR}")
    points = _real(vectors, "solid harmonic points")
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError("Solid harmonic points must end in three coordinates")
    radius = np.linalg.norm(points, axis=-1)
    if l == 0:
        return np.full(radius.shape + (1,), 1 / math.sqrt(4 * math.pi))
    if l == 1:
        return math.sqrt(3 / (4 * math.pi)) * points
    z = np.divide(points[..., 2], radius, out=np.ones_like(radius), where=radius > 0)
    z = np.clip(z, -1.0, 1.0)
    azimuth = np.arctan2(points[..., 1], points[..., 0])
    sine = np.sqrt(np.maximum(0.0, (1.0 - z) * (1.0 + z)))
    harmonics = {}
    pmm = np.ones_like(radius)
    for m in range(l + 1):
        if m:
            pmm = -(2 * m - 1) * sine * pmm
        if l == m:
            plm = pmm
        else:
            previous = pmm
            current = (2 * m + 1) * z * pmm
            for k in range(m + 2, l + 1):
                previous, current = current, ((2*k-1)*z*current - (k+m-1)*previous)/(k-m)
            plm = current
        normalization = math.sqrt((2*l+1)/(4*math.pi)
                                  * math.factorial(l-m)/math.factorial(l+m))
        harmonics[m] = normalization * plm
    result = []
    for m in range(-l, l + 1):
        am = abs(m)
        if m == 0:
            result.append(harmonics[0])
        else:
            trig = np.sin(am*azimuth) if m < 0 else np.cos(am*azimuth)
            result.append(math.sqrt(2) * (-1)**am * harmonics[am] * trig)
    return np.stack(result, axis=-1) * radius[..., None]**l


def _sphere_points(count, phase=0.0):
    index = np.arange(count, dtype=float) + 0.5
    z = 1.0 - 2.0*index/count
    azimuth = index * (math.pi * (3.0-math.sqrt(5.0))) + phase
    transverse = np.sqrt((1.0-z)*(1.0+z))
    return np.column_stack((transverse*np.cos(azimuth), transverse*np.sin(azimuth), z))


def harmonic_rotation(angular, cartesian):
    """Return D with h_l(Q r)=D h_l(r), including improper O(3) maps."""
    l = _integer(angular, "angular momentum")
    if l > MAX_ANGULAR:
        raise ValueError(f"Real harmonics support l=0..{MAX_ANGULAR}")
    q = _orthogonal(cartesian, "harmonic Cartesian operation")
    if l == 0:
        return np.ones((1, 1))
    if l == 1:
        return q.copy()
    points = _sphere_points(max(96, 6*(2*l+1)))
    native = real_solid_harmonics(l, points)
    moved = real_solid_harmonics(l, points @ q.T)
    transposed, _, rank, _ = np.linalg.lstsq(native, moved, rcond=None)
    d = transposed.T
    if rank != 2*l+1 or np.max(np.abs(d.T@d-np.eye(2*l+1))) > 2e-10:
        raise ValueError("Real spherical harmonic representation is unresolved")
    # Polar cleanup removes only fitting roundoff; an independent angular test
    # below prevents it from disguising a wrong convention or representation.
    left, _, right = np.linalg.svd(d)
    d = left @ right
    check = _sphere_points(max(113, 7*(2*l+1)), phase=0.731)
    expected = real_solid_harmonics(l, check @ q.T)
    actual = real_solid_harmonics(l, check) @ d.T
    if np.max(np.abs(expected-actual)) > 2e-10:
        raise ValueError("Real spherical harmonic rotation failed independent evaluation")
    return d


def _projector_basis(projector, rank):
    """Deterministic orthonormal basis of an exact parity projector's range."""
    vectors = []
    for column in projector.T:
        vector = column.copy()
        # Reorthogonalize: high-l nearly dependent projected coordinate axes
        # should not create an artificial extra vector.
        for _ in range(2):
            for previous in vectors:
                vector -= previous * np.dot(previous, vector)
        norm = np.linalg.norm(vector)
        if norm > 1e-9:
            vector /= norm
            pivot = int(np.argmax(np.abs(vector)))
            if vector[pivot] < 0:
                vector *= -1
            vectors.append(vector)
            if len(vectors) == rank:
                break
    if len(vectors) != rank:
        raise ValueError("Could not resolve a complete harmonic parity eigenspace")
    return np.column_stack(vectors) if vectors else np.empty((len(projector), 0))


def harmonic_eigenbasis(angular, cartesian):
    """Columns U are native-from-adapted and obey D U=U diag(parities)."""
    d = harmonic_rotation(angular, cartesian)
    size = len(d)
    if np.max(np.abs(d@d-np.eye(size))) > 2e-9:
        raise ValueError("Parity reduction requires an involution")
    d = (d+d.T)/2
    eigenvalues = np.linalg.eigvalsh(d)
    if np.max(np.abs(np.abs(eigenvalues)-1)) > 2e-9:
        raise ValueError("Harmonic involution has unresolved eigenvalues")
    minus = int(np.count_nonzero(eigenvalues < 0))
    negative = _projector_basis((np.eye(size)-d)/2, minus)
    positive = _projector_basis((np.eye(size)+d)/2, size-minus)
    transform = np.column_stack((negative, positive))
    parities = np.r_[-np.ones(minus, dtype=int), np.ones(size-minus, dtype=int)]
    if (np.max(np.abs(transform.T@transform-np.eye(size))) > 2e-10
            or np.max(np.abs(d@transform-transform*parities)) > 2e-9):
        raise ValueError("Harmonic parity eigenbasis failed its representation check")
    return transform, parities


def _block_diagonal(blocks):
    count = sum(len(block) for block in blocks)
    result = np.zeros((count, count))
    offset = 0
    for block in blocks:
        result[offset:offset+len(block), offset:offset+len(block)] = block
        offset += len(block)
    return result


def _validated_payload(payload):
    dimension = _integer(payload.get("periodic_dim"), "periodic_dim", 1)
    if dimension not in (1, 2):
        raise ValueError("Density symmetry packing supports periodic_dim=1 or 2")
    centers = _real(payload.get("centers"), "actual density centers")
    if centers.ndim != 2 or centers.shape[1] != 3 or not len(centers):
        raise ValueError("Actual density centers must have nonempty shape [N,3]")
    layouts = [_layout(row, f"orbital_layout[{i}]")
               for i, row in enumerate(payload.get("orbital_layout", []))]
    if not layouts:
        raise ValueError("orbital_layout must contain primitive atoms")
    auxiliary = []
    offset = 0
    for index, shell in enumerate(payload.get("auxiliary_shells", [])):
        start = _integer(shell.get("start"), f"auxiliary shell {index} start")
        angular = _integer(shell.get("angular"), f"auxiliary shell {index} angular")
        nctr = _integer(shell.get("nctr"), f"auxiliary shell {index} nctr", 1)
        center = _real(shell.get("center"), f"auxiliary shell {index} center", (3,))
        if angular > MAX_ANGULAR or start != offset:
            raise ValueError("Auxiliary shells require contiguous native order and l=0..12")
        auxiliary.append(dict(start=start, angular=angular, nctr=nctr, center=center.tolist()))
        offset += (2*angular+1)*nctr
    if not auxiliary:
        raise ValueError("auxiliary_shells must contain a nonempty finite density basis")
    pairs, keys = [], set()
    for index, block in enumerate(payload.get("pairs", [])):
        r = _r(block.get("r"), f"pair {index} r")
        a, b = (_integer(block.get(name), f"pair {index} {name}") for name in ("a", "b"))
        if a >= len(layouts) or b >= len(layouts):
            raise ValueError("Pair atom exceeds primitive orbital layout")
        key = (tuple(r), a, b)
        if key in keys:
            raise ValueError("Duplicate pair blocks cannot be packed unambiguously")
        keys.add(key)
        pairs.append(dict(r=r, a=a, b=b))
    if not pairs:
        raise ValueError("pairs must contain a nonempty finite support")
    for pair in pairs:
        if pair["r"] == [0, 0, 0] and pair["a"] != pair["b"]:
            if ((0, 0, 0), pair["b"], pair["a"]) not in keys:
                raise ValueError("R=0 exchange requires both directed atom-pair blocks")
    operations = []
    for index, operation in enumerate(payload.get("operations", [])):
        q = _orthogonal(operation.get("cartesian"), f"operation {index} Cartesian map")
        t = _real(operation.get("affine"), f"operation {index} affine shift", (3,))
        operations.append((index, q, t))
    all_centers = np.vstack((centers, np.array([s["center"] for s in auxiliary])))
    return dimension, layouts, auxiliary, pairs, operations, all_centers


def _build_plan(dimension, layouts, shells, pairs, operation):
    angulars = sorted({l for row in layouts for l in row} | {s["angular"] for s in shells})
    angular_basis = {}
    for l in angulars:
        angular_basis[l] = ((np.eye(2*l+1), np.ones(2*l+1, dtype=int)) if operation is None
                            else harmonic_eigenbasis(l, operation[1]))
    orbital = []
    for layout in layouts:
        transform = _block_diagonal([angular_basis[l][0] for l in layout])
        parities = np.concatenate([angular_basis[l][1] for l in layout])
        orbital.append(dict(transform=transform.tolist(), parities=parities.tolist()))
    auxiliary, aux_parities = [], []
    for shell in shells:
        unitary, parity = angular_basis[shell["angular"]]
        transform = np.kron(np.eye(shell["nctr"]), unitary)
        parities = np.tile(parity, shell["nctr"]).tolist()
        auxiliary.append(dict(start=shell["start"], size=len(parities),
                              transform=transform.tolist(), parities=parities))
        aux_parities.extend(parities)
    counts = {p: aux_parities.count(p) for p in (-1, 1)}
    index_by_pair = {(tuple(p["r"]), p["a"], p["b"]): i for i, p in enumerate(pairs)}
    blocks, first_row, packed_size = [], 0, 0
    for index, pair in enumerate(pairs):
        a, b, r = pair["a"], pair["b"], pair["r"]
        left, right = orbital[a]["parities"], orbital[b]["parities"]
        na, nb = len(left), len(right)
        reference = r == [0, 0, 0] and a > b
        representative = index_by_pair[((0, 0, 0), b, a)] if reference else index
        if reference:
            rows, count, offset = [], 0, 0
        else:
            rows = [i*nb+j for i in range(na) for j in range(nb)
                    if not (r == [0, 0, 0] and a == b and i > j)]
            count = sum(counts[left[row//nb]*right[row % nb]] for row in rows)
            offset = packed_size
            packed_size += count
        blocks.append(dict(r=r, a=a, b=b, first_row=first_row, nleft=na, nright=nb,
                           representative=representative, transpose=reference,
                           row_indices=rows, value_offset=offset, value_count=count))
        first_row += na*nb
    recorded = None if operation is None else dict(source_index=operation[0],
                        cartesian=operation[1].tolist(), affine=operation[2].tolist())
    return dict(schema=SCHEMA, periodic_dim=dimension, operation=recorded,
                orbitals=orbital, auxiliary_shells=auxiliary,
                auxiliary_parities=aux_parities, nrows=first_row, naux=len(aux_parities),
                packed_size=packed_size, blocks=blocks)


def make_plan(payload):
    """Plan exchange+parity packing for 1D/2D actual finite Gaussian supports.

    Of recorded pointwise stabilizing nonidentity involutions, choose one with
    the smallest packed size (source order breaks ties).  If none is available,
    exact same-cell pair exchange still applies with identity angular bases.
    A point-group operation that merely permutes centers is intentionally not
    eligible: it requires a different orbit representation and is not silently
    treated as a pointwise parity selection.
    """
    dimension, layouts, shells, pairs, operations, centers = _validated_payload(payload)
    best = _build_plan(dimension, layouts, shells, pairs, None)
    for operation in operations:
        _, q, t = operation
        if np.max(np.abs(q-np.eye(3))) <= ORTHOGONAL_TOLERANCE:
            continue
        if (np.max(np.abs(q@q-np.eye(3))) > ORTHOGONAL_TOLERANCE
                or np.max(np.abs(q@t+t)) > POINTWISE_TOLERANCE):
            continue
        residual = centers@q.T + t - centers
        # Absolute geometric tolerance in the payload's coordinate units; the
        # tiny roundoff term only allows representing a large common origin.
        tolerance = POINTWISE_TOLERANCE + 32*np.finfo(float).eps*max(1., np.max(np.abs(centers)))
        if np.max(np.abs(residual)) > tolerance:
            continue
        candidate = _build_plan(dimension, layouts, shells, pairs, operation)
        if candidate["packed_size"] < best["packed_size"]:
            best = candidate
    validate_plan(best)
    return best


def _checked_basis(row, name):
    parity = row.get("parities")
    if not isinstance(parity, (list, tuple, np.ndarray)) or not len(parity):
        raise ValueError(f"{name} parities must be a nonempty +/-1 sequence")
    values = []
    for p in parity:
        if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer)) or int(p) not in (-1, 1):
            raise ValueError(f"{name} parities must be integer +/-1")
        values.append(int(p))
    u = _real(row.get("transform"), f"{name} transform", (len(values), len(values)))
    if np.max(np.abs(u.T@u-np.eye(len(values)))) > 2e-9:
        raise ValueError(f"{name} transform is not orthogonal")
    return u, values


def validate_plan(plan):
    """Validate serialized shapes, canonical references, offsets and parity counts.

    Returns ``plan`` unchanged.  Validation never expands the coefficient array.
    Source geometry/basis binding is verified separately by the file consumer.
    """
    if not isinstance(plan, dict) or plan.get("schema") != SCHEMA:
        raise ValueError("Unsupported coefficient symmetry schema")
    if _integer(plan.get("periodic_dim"), "periodic_dim", 1) not in (1, 2):
        raise ValueError("Coefficient symmetry supports only 1D and 2D")
    operation = plan.get("operation")
    if operation is not None:
        q = _orthogonal(operation.get("cartesian"), "packed Cartesian operation")
        t = _real(operation.get("affine"), "packed affine shift", (3,))
        _integer(operation.get("source_index"), "operation source_index")
        if (np.max(np.abs(q@q-np.eye(3))) > ORTHOGONAL_TOLERANCE
                or np.max(np.abs(q@t+t)) > POINTWISE_TOLERANCE
                or np.max(np.abs(q-np.eye(3))) <= ORTHOGONAL_TOLERANCE):
            raise ValueError("Packed operation must be a nonidentity affine involution")
    orbital = []
    for index, row in enumerate(plan.get("orbitals", [])):
        u, p = _checked_basis(row, f"orbital {index}")
        if operation is None and (p != [1]*len(p) or not np.array_equal(u, np.eye(len(p)))):
            raise ValueError("No-operation plans require identity angular bases")
        orbital.append(p)
    if not orbital:
        raise ValueError("Packed plan has no orbital layout")
    aux_parities, offset = [], 0
    for index, shell in enumerate(plan.get("auxiliary_shells", [])):
        if _integer(shell.get("start"), f"auxiliary shell {index} start") != offset:
            raise ValueError("Packed auxiliary shells are not contiguous")
        u, parity = _checked_basis(shell, f"auxiliary shell {index}")
        if _integer(shell.get("size"), f"auxiliary shell {index} size", 1) != len(parity):
            raise ValueError("Auxiliary shell size disagrees with its transform")
        if operation is None and (parity != [1]*len(parity) or not np.array_equal(u, np.eye(len(parity)))):
            raise ValueError("No-operation plans require identity angular bases")
        aux_parities.extend(parity)
        offset += len(parity)
    if not offset or _integer(plan.get("naux"), "naux", 1) != offset:
        raise ValueError("Packed auxiliary dimension disagrees with shells")
    supplied = plan.get("auxiliary_parities")
    if not isinstance(supplied, list) or supplied != aux_parities:
        raise ValueError("Packed auxiliary parity labels disagree with shells")
    # Equality alone would accept bools or floats as integer parity labels.
    if any(isinstance(p, bool) or not isinstance(p, (int, np.integer)) for p in supplied):
        raise ValueError("Packed auxiliary parity labels must be integers")
    counts = {p: aux_parities.count(p) for p in (-1, 1)}
    blocks = plan.get("blocks", [])
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Packed plan has no pair blocks")
    first, offsets, keys = 0, 0, {}
    for index, block in enumerate(blocks):
        r = _r(block.get("r"), f"block {index} r")
        a, b = (_integer(block.get(name), f"block {index} {name}") for name in ("a", "b"))
        if a >= len(orbital) or b >= len(orbital):
            raise ValueError("Packed pair atom exceeds orbital layout")
        key = (tuple(r), a, b)
        if key in keys:
            raise ValueError("Packed plan contains duplicate pair blocks")
        keys[key] = index
        na, nb = len(orbital[a]), len(orbital[b])
        if (_integer(block.get("nleft"), "nleft", 1) != na
                or _integer(block.get("nright"), "nright", 1) != nb
                or _integer(block.get("first_row"), "first_row") != first):
            raise ValueError("Packed pair row dimensions disagree with orbital layout")
        first += na*nb
        representative = _integer(block.get("representative"), "representative")
        if representative >= len(blocks):
            raise ValueError("Packed pair representative is outside the block list")
        reference = r == [0, 0, 0] and a > b
        if type(block.get("transpose")) is not bool or block["transpose"] != reference:
            raise ValueError("Only canonical R=0 reverse blocks may be transpose references")
        rows = block.get("row_indices")
        if not isinstance(rows, list) or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in rows):
            raise ValueError("Packed row_indices must be an integer list")
        expected_rows = [] if reference else [i*nb+j for i in range(na) for j in range(nb)
                      if not (r == [0, 0, 0] and a == b and i > j)]
        if rows != expected_rows:
            raise ValueError("Packed rows do not match the exact canonical exchange selection")
        count = sum(counts[orbital[a][row//nb]*orbital[b][row % nb]] for row in rows)
        if (_integer(block.get("value_count"), "value_count") != count
                or _integer(block.get("value_offset"), "value_offset") != (0 if reference else offsets)):
            raise ValueError("Packed value counts or offsets disagree with parity selection")
        if not reference and representative != index:
            raise ValueError("Independent blocks must represent themselves")
        offsets += count
    for index, block in enumerate(blocks):
        if block["transpose"]:
            key = ((0, 0, 0), block["b"], block["a"])
            if key not in keys or block["representative"] != keys[key]:
                raise ValueError("Transpose reference is not its canonical R=0 partner")
    if _integer(plan.get("nrows"), "nrows", 1) != first:
        raise ValueError("Packed nrows disagrees with pair blocks")
    if _integer(plan.get("packed_size"), "packed_size") != offsets:
        raise ValueError("Packed size disagrees with its independent blocks")
    return plan


def _pair_transforms(plan, index):
    block = plan["blocks"][index]
    ua = np.asarray(plan["orbitals"][block["a"]]["transform"], dtype=float)
    ub = np.asarray(plan["orbitals"][block["b"]]["transform"], dtype=float)
    return block, ua, ub


def transform_pair_to_adapted(native, plan, index):
    """Transform one full native pair block to symmetry-adapted row/aux bases."""
    block, ua, ub = _pair_transforms(plan, index)
    naux = plan["naux"]
    values = _real(native, "native pair coefficients", (block["nleft"]*block["nright"], naux))
    values = values.reshape(block["nleft"], block["nright"], naux)
    moved = np.einsum("ia,ijp->ajp", ua, values, optimize=True)
    moved = np.einsum("jb,ajp->abp", ub, moved, optimize=True).reshape(-1, naux)
    result = np.empty_like(moved)
    for shell in plan["auxiliary_shells"]:
        start, size = shell["start"], shell["size"]
        result[:, start:start+size] = moved[:, start:start+size] @ np.asarray(shell["transform"])
    return result


def transform_pair_to_native(adapted, plan, index):
    """Transform one complete adapted pair block back to native AO ordering."""
    block, ua, ub = _pair_transforms(plan, index)
    naux = plan["naux"]
    values = _real(adapted, "adapted pair coefficients", (block["nleft"]*block["nright"], naux))
    moved = np.empty_like(values)
    for shell in plan["auxiliary_shells"]:
        start, size = shell["start"], shell["size"]
        moved[:, start:start+size] = values[:, start:start+size] @ np.asarray(shell["transform"]).T
    moved = moved.reshape(block["nleft"], block["nright"], naux)
    native = np.einsum("ia,abp->ibp", ua, moved, optimize=True)
    return np.einsum("jb,ibp->ijp", ub, native, optimize=True).reshape(-1, naux)


# Explicit alias useful for file readers; input still contains all adapted rows.
adapted_rows_to_native = transform_pair_to_native


def reconstruct_block(plan, index, values):
    """Decode one representative's contiguous packed slice to native rows.

    Only one atom-pair block is allocated.  Reference blocks must be handled
    with ``decode_block``, or by transposing their representative's native rows.
    ``validate_plan`` must be called once when opening an untrusted file.
    """
    block = plan["blocks"][index]
    if block["representative"] != index:
        raise ValueError("reconstruct_block requires a representative block")
    values = _real(values, "packed block coefficients", (block["value_count"],))
    aux = np.asarray(plan["auxiliary_parities"], dtype=int)
    left = plan["orbitals"][block["a"]]["parities"]
    right = plan["orbitals"][block["b"]]["parities"]
    allowed = {p: np.flatnonzero(aux == p) for p in (-1, 1)}
    nleft, nright = block["nleft"], block["nright"]
    adapted = np.zeros((nleft*nright, plan["naux"]))
    offset = 0
    for row in block["row_indices"]:
        indices = allowed[left[row//nright]*right[row % nright]]
        adapted[row, indices] = values[offset:offset+len(indices)]
        offset += len(indices)
    if block["r"] == [0, 0, 0] and block["a"] == block["b"]:
        cube = adapted.reshape(nleft, nright, -1)
        for i in range(nleft):
            for j in range(i):
                cube[i, j] = cube[j, i]
    return transform_pair_to_native(adapted, plan, index)


def decode_block(packed, plan, index):
    """Read/decode one block from a sliceable 1D array or HDF5 dataset."""
    block = plan["blocks"][index]
    representative = block["representative"]
    source = plan["blocks"][representative]
    first, count = source["value_offset"], source["value_count"]
    result = reconstruct_block(plan, representative, packed[first:first+count])
    if block["transpose"]:
        result = result.reshape(source["nleft"], source["nright"], plan["naux"]).transpose(1, 0, 2)
        result = result.reshape(block["nleft"]*block["nright"], plan["naux"])
    return result


def encode_block(native, plan, index, *, atol=1e-10, rtol=1e-10):
    """Pack one representative and reject nonnumerical symmetry violations.

    This helper is for small-format tests and explicitly controlled conversions.
    The production writer validates density moments and fit residuals as well.
    """
    if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("Packing tolerances must be finite and nonnegative")
    block = plan["blocks"][index]
    if block["representative"] != index:
        raise ValueError("Only representatives own packed values")
    adapted = transform_pair_to_adapted(native, plan, index)
    aux = np.asarray(plan["auxiliary_parities"])
    left = np.asarray(plan["orbitals"][block["a"]]["parities"])
    right = np.asarray(plan["orbitals"][block["b"]]["parities"])
    row_parity = (left[:, None]*right).ravel()
    threshold = atol + rtol*float(np.max(np.abs(adapted), initial=0.))
    forbidden = row_parity[:, None] != aux
    if np.max(np.abs(adapted[forbidden]), initial=0.) > threshold:
        raise ValueError("Coefficient block violates the selected exact spatial symmetry")
    if block["r"] == [0, 0, 0] and block["a"] == block["b"]:
        cube = adapted.reshape(block["nleft"], block["nright"], plan["naux"])
        if np.max(np.abs(cube-cube.transpose(1, 0, 2)), initial=0.) > threshold:
            raise ValueError("Same-cell equal-atom block violates real-AO exchange symmetry")
    result = np.empty(block["value_count"])
    offset = 0
    for row in block["row_indices"]:
        indices = aux == row_parity[row]
        count = np.count_nonzero(indices)
        result[offset:offset+count] = adapted[row, indices]
        offset += count
    return result


def pack_dense(native, plan, *, atol=1e-10, rtol=1e-10):
    """Small-test utility; pack and validate a complete native coefficient array."""
    validate_plan(plan)
    native = _real(native, "dense coefficients", (plan["nrows"], plan["naux"]))
    result = np.empty(plan["packed_size"])
    for index, block in enumerate(plan["blocks"]):
        if block["representative"] != index:
            continue
        first, count = block["first_row"], block["nleft"]*block["nright"]
        values = encode_block(native[first:first+count], plan, index, atol=atol, rtol=rtol)
        offset = block["value_offset"]
        result[offset:offset+len(values)] = values
    for index, block in enumerate(plan["blocks"]):
        if not block["transpose"]:
            continue
        first, count = block["first_row"], block["nleft"]*block["nright"]
        if not np.allclose(native[first:first+count], decode_block(result, plan, index), atol=atol, rtol=rtol):
            raise ValueError("Same-cell reverse pair disagrees with its canonical representative")
    return result


def unpack_dense(packed, plan):
    """Explicit small-test utility; production consumers stream with decode_block."""
    validate_plan(plan)
    if tuple(packed.shape) != (plan["packed_size"],):
        raise ValueError("Packed dataset size disagrees with metadata")
    result = np.empty((plan["nrows"], plan["naux"]))
    for index, block in enumerate(plan["blocks"]):
        first = block["first_row"]
        result[first:first+block["nleft"]*block["nright"]] = decode_block(packed, plan, index)
    return result
