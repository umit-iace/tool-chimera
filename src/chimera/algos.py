"""
Custom algorithms for the project
"""

import logging
from dataclasses import dataclass
from functools import reduce
from typing import Any

import sympy as sp
from sympy.polys.matrices import DomainMatrix

from .poly import echelon_form
from .qpoly import QuasiPolynomialElement, ShiftLattice, convert_poly, hermite_interpolants

__all__ = [
    "qpldv",
    "augment_boundary_matrix",
    "complete_reflection",
    "augmented_input_parametrisation",
    "eliminate_delays",
    "reduce_matrix_shifts",
    "HcfOperators",
    "hcf_operators",
]

logger = logging.getLogger(__name__)


def qpld(x, y) -> tuple[sp.Matrix, sp.Matrix]:
    """
    Perform quasipolynomial long division

    This function will compute quasipolynomials q and r
    for a pair (x, y) such that the degreee of r = x - q * y will
    be smaller than y.

    Note:
        Care is taken, such that the resulting components in
        q and r remain entire functions.

    Args:
        x (QuasiPolynomialElement): Divident
        y (QuasiPolynomialElement): Divisor

    Returns:
        Tuple (q,r) of quotient quasipolynomial and remainder.
    """
    q, r = x.div(y)
    qs, p = q.to_entire()
    rs = r + p * y
    return qs, rs


def _term_at_key(element, key, domain):
    """ Term of element at the lattice key ``key`` (zero if not present). """
    if key is None or not element or key not in element._numer:
        return domain.zero
    return element.new({key: element._numer[key]}, element._denom)


def _admissible_pivots(mat: DomainMatrix, rem: DomainMatrix, pivots: list, mode: str):
    """
    Select the pivots used in one step of :func:`qpldv`.

    Args:
        mat: Matrix whose row is reduced.
        rem: Current remainder, rem[k] belongs to the column of pivots[k].
        pivots: List of pairs (column, pivot row).
        mode: "leading" or "trailing".

    Candidates are the pivots k whose remainder r_k exceeds the pivot
    y_k = mat[row_k, col_k], i.e. deg r_k > deg y_k for leading terms
    (mode="leading") or deg r_k < deg y_k for trailing terms
    (mode="trailing"). The quotients contain no shifts in the wrong direction
    (no delays when reducing leading terms) if every remainder degree of the
    system is at least the leading degree L_l of every pivot row l over the
    columns of the system. Hence, pivots violating this condition are removed
    until the set is stable. Columns that are already reduced do not block the
    remaining ones.

    Returns:
        Tuple (indices, degrees) with the indices k of the admissible pivots
        and the keys of the leading (trailing) degrees L_l of their rows.
    """
    L = mat.domain.lattice
    sign = 1 if mode == "leading" else -1

    def ext(x):
        if not x:
            return None
        return x._lead_key() if mode == "leading" else x._trail_key()

    def worst(keys):
        """ smallest (leading) / largest (trailing) key """
        keys = [k for k in keys if k is not None]
        if not keys:
            return None
        return L.min_key(keys) if mode == "leading" else L.max_key(keys)

    def best(keys):
        """ largest (leading) / smallest (trailing) key """
        keys = [k for k in keys if k is not None]
        if not keys:
            return None
        return L.max_key(keys) if mode == "leading" else L.min_key(keys)

    n = len(pivots)
    rem_deg = [ext(rem[k, 0].element) for k in range(n)]
    piv_deg = [ext(mat[r, c].element) for c, r in pivots]
    idx = [
        k for k in range(n)
        if rem_deg[k] is not None and piv_deg[k] is not None
        and sign * L.compare(rem_deg[k], piv_deg[k]) > 0
    ]
    while idx:
        m = worst(rem_deg[k] for k in idx)
        row_deg = {l: best(ext(mat[pivots[l][1], pivots[k][0]].element) for k in idx)
                   for l in idx}
        keep = [l for l in idx
                if row_deg[l] is not None and sign * L.compare(m, row_deg[l]) >= 0]
        if keep == idx:
            return idx, row_deg
        idx = keep
    return [], {}


def qpldv(mat: DomainMatrix, row: int, pivots: list = None) -> tuple[sp.Matrix, sp.Matrix]:
    """
    Perform vectorised quasipolynomial long division

    This function will compute vectors of quasipolynomials q and r
    such that the elements x_k = mat[row, col_k] of one row of the given matrix
    are reduced by means of the pivots y_k = mat[row_k, col_k], i.e. by
    subtracting the pivot rows weighted with q.

    Note:
        Care is taken, such that the resulting components in
        q and r remain entire functions.

    Args:
        mat (Matrix of QPolys): Matrix to be "divided"
        row (int): Row of the matrix to be divided
        pivots: List of pairs (column, pivot row), defaults to the diagonal
            elements of the rows above ``row``.

    Returns:
        Tuple (q,r) of quotient quasipolynomial and remainder vectors, their
        k-th entries belong to pivots[k].
    """
    if pivots is None:
        pivots = [(j, j) for j in range(row)]
    n = len(pivots)

    if n == 1:
        # Single pivot: the scalar long division (see :func:`qpld`) only makes
        # the quotient entire once at the end instead of in every step, which
        # matters if the pivot has close shift degrees and many steps are
        # required.
        (c0, r0), = pivots
        try:
            q, r = qpld(mat[row, c0].element, mat[r0, c0].element)
        except ValueError as e:
            logger.debug(f"Scalar division not applicable ({e}), using vector form")
        else:
            dom = mat.domain.unify(q.ring).unify(r.ring)
            return (DomainMatrix([[q.lift(dom)]], (1, 1), dom),
                    DomainMatrix([[r.lift(dom)]], (1, 1), dom))

    x = DomainMatrix([[mat[row, c].element] for c, _ in pivots], (n, 1), mat.domain)
    y = DomainMatrix([[mat[r, c].element] for c, r in pivots], (n, 1), mat.domain)
    logger.debug(
        f"Degrees of divisors: {[(q.degmin().evalf(), q.degmax().evalf()) for q in y.flat()]}"
    )

    quo = DomainMatrix.zeros(x.shape, x.domain)
    rem = x.copy()
    while True:
        logger.debug(
            f"Degrees of remainder: {
                [(_r.degmin().evalf(), _r.degmax().evalf()) for _r in rem.flat()]
            }"
        )

        # Select the pivots (see _admissible_pivots): leading terms are
        # reduced first, trailing terms afterwards.
        mode = "leading"
        cols, ext_deg = _admissible_pivots(mat, rem, pivots, mode)
        if not cols:
            mode = "trailing"
            cols, ext_deg = _admissible_pivots(mat, rem, pivots, mode)

        # Each pivot row j only contributes its terms at its own leading
        # (trailing) degree w.r.t. the columns of the system, entries of lower
        # (higher) degree enter as zero. Thus, the system matrix reads
        # diag(sigma**d_j) * C with a shift-free C, its determinant is a
        # monomial and so are the quotients. The neglected terms only yield
        # remainder terms of lower degree, which are reduced in later
        # iterations.
        al = []
        bl = []
        cl = []
        rl = []
        for k, (c, _) in enumerate(pivots):
            # entries of all pivot rows in the column of pivot k
            cl.append([mat[r_l, c].element for _, r_l in pivots])
            if k not in cols:
                continue
            al.append([_term_at_key(mat[pivots[l][1], c].element, ext_deg[l], mat.domain)
                       for l in cols])
            r_k = rem[k, 0].element
            bl.append([r_k.LT() if mode == "leading" else r_k.TT()])
            rl.append([mat.domain.one if k == l else mat.domain.zero for l in range(n)])

        if not al:
            logger.debug("Remainder small enough")
            break

        a_mat = DomainMatrix(al, (len(al), len(al)), mat.domain)
        b_vec = DomainMatrix(bl, (len(bl), 1), mat.domain)
        rej_mat = DomainMatrix(rl, (len(rl), n), mat.domain).transpose()
        c_mat = DomainMatrix(cl, (n, n), mat.domain)

        q_num, den = solve_eq_system(a_mat, b_vec)
        q_e, _ = make_entire_vec(q_num, den)

        # follow a possible extension of the coefficient ring
        if q_e.domain != mat.domain:
            dom = q_e.domain
            mat, rem, quo = (x.convert_to(dom) for x in (mat, rem, quo))
            rej_mat, c_mat = (x.convert_to(dom) for x in (rej_mat, c_mat))

        q_e = rej_mat * q_e
        rem = rem - c_mat * q_e
        quo = quo + q_e

    return quo, rem


def solve_eq_system(
    a_mat: DomainMatrix, b_vec: DomainMatrix
) -> tuple[DomainMatrix, Any]:
    """
    Solve a_mat * x = b_vec fraction-free.

    The augmented matrix [a_mat | b_vec] is brought into fraction-free reduced
    row echelon form, whose pivot entries all equal ``den``. The system is
    inconsistent iff the column of b_vec is a pivot column. Free variables
    (non-pivot columns) are set to zero.

    Returns:
        Tuple (x_num, den) with x = x_num / den.
    """
    n = a_mat.shape[1]
    a_mat_rref, den, pivots = a_mat.hstack(b_vec).rref_den()

    if n in pivots:
        raise ValueError("System has no solution")

    # pivot variables from the rhs column, free variables zero
    x_num = [a_mat.domain.zero] * n
    for row, col in enumerate(pivots):
        x_num[col] = a_mat_rref[row, n].element

    return DomainMatrix([[x] for x in x_num], (n, 1), a_mat.domain), den


def make_entire_vec(
    num_vec: DomainMatrix,
    den: QuasiPolynomialElement,
) -> tuple[DomainMatrix, DomainMatrix]:
    """
    Split the vector num_vec / den into an entire part and a correction.

    All entries q_i = num_i / den are written over one common denominator D,
    hence their Hermite interpolants h_i (see
    :func:`~chimera.qpoly.hermite_interpolants`) share the reductions
    exp(tau*s) mod D, which are computed only once per delay.

    Args:
        num_vec: Column vector of quasipolynomial numerators.
        den: Common divisor, must be a monomial c(s) * sigma**tau_0.

    Returns:
        Tuple (e_vec, p_vec) with entire e_i = q_i - p_i and the corrections
        p_i = h_i / D. Their domain may be an extension of the domain of
        num_vec (see :class:`~chimera.qpoly.ExpMod`).
    """
    if not den.is_monomial:
        raise ValueError(f"Denominator must be a monomial, {den}")

    (tau_0, c_num), = den._numer.items()
    c_den = den._denom
    P = num_vec.domain.domain
    ring = num_vec.domain
    zk = ring.zero_key

    # q_i = num_i * c_den * sigma**(-tau_0) / (num_i.denom * c_num), unnormalised
    # (numerators keyed by lattice keys)
    numers = []
    denoms = []
    for num in num_vec.flat():
        numers.append({ShiftLattice.sub(k, tau_0): coeff * c_den
                       for k, coeff in num._numer.items()})
        denoms.append(num._denom * c_num)

    # common denominator D
    d = reduce(P.lcm, denoms, P.one)
    numers = [
        {tau: coeff * P.exquo(d, d_i) for tau, coeff in numer.items()}
        for numer, d_i in zip(numers, denoms)
    ]

    # Hermite interpolants of all entries at once
    hs = hermite_interpolants(numers, d, ring.lattice)

    # the interpolants may live in an extended coefficient ring
    P1 = hs[0].ring if hs else P.ring
    if P1 != P.ring:
        Q1 = num_vec.domain.extend(P1)
        den = den.lift(Q1)
        numers = [{tau: convert_poly(c, P1) for tau, c in numer.items()} for numer in numers]
        d = convert_poly(d, P1)
        P = Q1.domain
    else:
        Q1 = num_vec.domain

    e_vec = []
    p_vec = []
    for numer, h in zip(numers, hs):
        corr = den.new({zk: h}, d, normalize=True)
        e_numer = dict(numer)
        e_numer[zk] = e_numer.get(zk, P.zero) - h
        if not e_numer[zk]:
            del e_numer[zk]
        e_vec.append([den.new(e_numer, d, normalize=True)])
        p_vec.append([corr])

    e_vec = DomainMatrix(e_vec, num_vec.shape, Q1)
    p_vec = DomainMatrix(p_vec, num_vec.shape, Q1)

    return e_vec, p_vec


def _d_degree(e):
    """ Degree of the quasipolynomial e w.r.t. the coefficient generator. """
    return max(c.degree() for c in e._numer.values()) - e._denom.degree()


def _corner_coefficient(e, key, d_deg):
    """
    Coefficient of sigma**key * d**d_deg in e (an element of the ground
    domain of the coefficient ring), zero if not present.
    """
    P = e.ring.domain
    K = P.domain
    c = e._numer.get(key)
    if not c:
        return K.zero
    num = c.coeff(P.gens[0] ** (d_deg + e._denom.degree())) if d_deg + e._denom.degree() >= 0 else K.zero
    return K.quo(num, e._denom.LC) if num else K.zero


def shift_interval_order(mat: DomainMatrix) -> list:
    """
    Order in which the rows are reduced: ascending shift intervals (largest
    shift interval over the entries of each row), stable w.r.t. the row index.
    """
    L = mat.domain.lattice
    widths = []
    for i in range(mat.shape[0]):
        w = None
        for x in mat[i, :].to_ddm()[0]:
            if x:
                wk = L.sub(x._lead_key(), x._trail_key())
                w = wk if w is None or L.compare(wk, w) > 0 else w
        widths.append(w)
    order = list(range(mat.shape[0]))
    # insertion sort with the lattice comparison
    for i in range(1, len(order)):
        j = i
        while j > 0 and widths[order[j - 1]] is not None and widths[order[j]] is not None \
                and L.compare(widths[order[j - 1]], widths[order[j]]) > 0:
            order[j - 1], order[j] = order[j], order[j - 1]
            j -= 1
    return order


def select_pivots(mat: DomainMatrix) -> list:
    """
    Select a pivot row for every column of a square quasipolynomial matrix.

    A pivot y_j = mat[r_j, j] has to satisfy

    1. deg_d y_j = cdeg_d of column j, such that the quotients of the
       reduction have deg_d <= 0 and the column degrees w.r.t. d are preserved,
    2. its term with the highest shift also carries the highest derivative
       (lc_d = lc_sigma, "corner"), such that the leading coefficient matrices
       w.r.t. sigma and d commute after the reduction,
    3. its smallest shift is the smallest shift of its row, such that the
       trailing terms (delays) of the other rows can be reduced within the
       shift interval of the pivot. This is not required for the last row, as
       its pivot is never used for a reduction,

    and the r_j have to be pairwise different. The rows are reduced from top
    to bottom, each with the pivots of the rows above (see
    :func:`get_shift_reduction_transform`). To render all these reduction
    systems solvable, the corner coefficients of the pivots, taken in row
    order, must form a matrix with regular leading principal submatrices. The
    assignment is found by backtracking over the columns with the fewest
    candidates first.

    Returns:
        List of pairs (column, pivot row), sorted by the pivot rows.

    Raises:
        ValueError: If no admissible assignment exists.
    """
    from .utils import is_generically_regular

    n, m = mat.shape
    if n != m:
        raise ValueError("Pivots can only be selected for square matrices")
    L = mat.domain.lattice
    K = mat.domain.domain.domain

    a = mat.to_ddm()
    d_deg = [[_d_degree(a[r][c]) if a[r][c] else None for c in range(n)] for r in range(n)]
    c_deg = [max(d for d in (d_deg[r][c] for r in range(n)) if d is not None) for c in range(n)]

    row_trail = [L.min_key([x._trail_key() for x in a[r] if x]) for r in range(n)]

    def is_candidate(r, c):
        e = a[r][c]
        if not e or d_deg[r][c] != c_deg[c]:
            return False
        if r != n - 1 and e._trail_key() != row_trail[r]:
            return False
        return _corner_coefficient(e, e._lead_key(), c_deg[c]) != K.zero

    candidates = {c: [r for r in range(n) if is_candidate(r, c)] for c in range(n)}
    if any(not v for v in candidates.values()):
        raise ValueError(
            "No admissible pivot for columns "
            f"{[c for c, v in candidates.items() if not v]}, "
            "the matrix is probably not column reduced."
        )

    def regular_prefixes(assign):
        """ leading principal submatrices of the corner matrix, row order """
        piv = sorted(assign.items(), key=lambda cr: cr[1])
        for k in range(1, len(piv) + 1):
            sub = piv[:k]
            cols = [c for c, _ in sub]
            rows_lead = [L.max_key([a[r][c]._lead_key() for c in cols if a[r][c]])
                         for _, r in sub]
            T = DomainMatrix(
                [[_corner_coefficient(a[r][c], lk, c_deg[c]) if a[r][c] else K.zero
                  for (_, r), lk in zip(sub, rows_lead)] for c in cols],
                (k, k), K,
            )
            if not is_generically_regular(T):
                return False
        return True

    cols_sorted = sorted(range(n), key=lambda c: len(candidates[c]))

    def backtrack(i, assign, used):
        if i == n:
            return dict(assign) if regular_prefixes(assign) else None
        c = cols_sorted[i]
        for r in candidates[c]:
            if r in used:
                continue
            assign[c] = r
            used.add(r)
            res = backtrack(i + 1, assign, used)
            if res is not None:
                return res
            del assign[c]
            used.discard(r)
        return None

    assign = backtrack(0, {}, set())
    if assign is None:
        raise ValueError("No admissible pivot assignment found")
    return sorted(assign.items(), key=lambda cr: cr[1])


def get_shift_reduction_transform(mat, pivots: list = None):
    """
    Compute the input transformation L such that the shifts of L * mat are
    reduced.

    The rows are processed from top to bottom, each one is reduced by the
    pivots (pairs (column, pivot row)) of the rows above. Default: the
    diagonal elements as pivots.

    Returns:
        Tuple (L * mat, L).
    """
    n = mat.shape[0]
    if pivots is None:
        pivots = [(j, j) for j in range(n)]

    l_mat = DomainMatrix.eye(n, domain=mat.domain)
    red_mat = mat.copy()
    for row in range(1, n):
        avail = [(c, r) for c, r in pivots if r < row]
        if not avail:
            continue
        qe, _ = qpldv(red_mat, row, avail)
        # follow a possible extension of the coefficient ring by the division
        if qe.domain != red_mat.domain:
            red_mat, l_mat = red_mat.convert_to(qe.domain), l_mat.convert_to(qe.domain)
        li_mat = DomainMatrix.eye(n, domain=red_mat.domain)
        for idx, (_, r) in enumerate(avail):
            li_mat[row, r] = -qe[idx, 0].element
        red_mat = li_mat * red_mat
        l_mat = li_mat * l_mat
    return red_mat, l_mat


def _row_echelon_transform(mat: DomainMatrix) -> DomainMatrix:
    """
    Unit lower triangular transformation T such that the rows of T * mat
    form a row echelon form up to a permutation of the rows.

    The columns are processed from left to right. The pivot of a column is
    the topmost row that is not yet a pivot row and has a nonzero entry; this
    entry is eliminated in all remaining non-pivot rows below it. As all
    non-pivot rows above the pivot already vanish in this column, no row
    swaps are required and every row only receives multiples of rows above
    it, i.e. T is unit lower triangular. (In contrast to ``DomainMatrix.lu``,
    which uses row swaps and requires the pivot of column k to lie in row k.)
    If no swaps are necessary, T equals L^-1 of the LU decomposition.
    """
    F = mat.domain
    n, m = mat.shape
    a = [list(r) for r in mat.to_ddm()]
    t = [[F.one if i == j else F.zero for j in range(n)] for i in range(n)]
    is_pivot = [False] * n
    for col in range(m):
        piv = next((r for r in range(n) if not is_pivot[r] and a[r][col]), None)
        if piv is None:
            continue
        is_pivot[piv] = True
        for r in range(piv + 1, n):
            if not is_pivot[r] and a[r][col]:
                f = F.quo(a[r][col], a[piv][col])
                a[r] = [x - f * y for x, y in zip(a[r], a[piv])]
                t[r] = [x - f * y for x, y in zip(t[r], t[piv])]
        if all(is_pivot):
            break
    return DomainMatrix(t, (n, n), F)


def delay_echelon_transform(mat: DomainMatrix) -> tuple[DomainMatrix, DomainMatrix]:
    """
    Constant, unit lower triangular row transformation that brings the
    delays of the rows into a staircase form (up to a permutation of the
    rows): one row contains all delays, another one no longer the largest,
    ..., one only the smallest delay. Being lower triangular, it only adds
    multiples of rows to the rows below them, which preserves the leading
    predictions of the rows (sorted ascendingly in G).

    For G = P(rho) D(d) - Q_1 Delta(delta) H(d) this corresponds to the LU
    decomposition of Q_1 (columns ordered by decreasing delay), but only uses
    G: the coefficient of a delay delta**tau_j in G is the rank one matrix
    -Q_1[:, j] H_j(d), hence the coefficients of the highest derivative of its
    columns are multiples of Q_1[:, j]. These constant vectors are stacked in
    the order of decreasing delays and brought into row echelon form (see
    :func:`_row_echelon_transform`). As column scalings and multiples of
    already present columns do not alter the eliminations, the result equals
    the transformation obtained from Q_1 whenever its LU decomposition needs
    no row swaps. Delays are the negative shift exponents; for matrices
    without delays, T is the identity.

    Returns:
        Tuple (T * mat, T).
    """
    ring = mat.domain
    lat = ring.lattice
    P = ring.domain
    K = P.domain
    s = P.gens[0]
    n = mat.shape[0]
    a = mat.to_ddm()

    keys = {k for row in a for x in row if x for k in x._numer}
    delays = [k for k in keys if lat.compare(k, lat.zero) < 0]
    # largest delay (most negative exponent) first
    delays.sort(key=lambda k: float(lat.value(k)))
    if not delays:
        return mat, DomainMatrix.eye(n, ring)

    cols = []
    for k in delays:
        for c in range(n):
            entries = [a[r][c]._numer.get(k) if a[r][c] else None for r in range(n)]
            degs = [e.degree() for e in entries if e]
            if not degs:
                continue
            d_max = max(degs)
            cols.append([
                K.quo(e.coeff(s**d_max), a[r][c]._denom.LC) if e else K.zero
                for r, e in enumerate(entries)
            ])

    F = K if K.is_Field else K.get_field()
    m = DomainMatrix([[F.convert_from(cols[j][r], K) for j in range(len(cols))]
                      for r in range(n)], (n, len(cols)), F)
    t = _row_echelon_transform(m)
    t_mat = DomainMatrix(
        [[ring.ground_new(K.convert_from(x, F)) for x in row] for row in t.to_ddm()],
        (n, n), ring,
    )
    return t_mat * mat, t_mat


def align_row_offsets(mat: DomainMatrix) -> tuple[DomainMatrix, DomainMatrix]:
    """
    Shift the rows such that their smallest shifts coincide.

    Row i is multiplied by sigma**(o_max - o_i), where o_i is the smallest
    shift of row i and o_max the largest of them. Thus, only predictions are
    introduced and all shifts stay in the shift lattice of mat (in contrast
    to aligning the rows to the mean of the o_i). For matrices whose rows all
    start at the same shift (e.g. delay-free ones starting at 0), D is the
    identity.

    Returns:
        Tuple (D * mat, D) with the diagonal input transformation D.
    """
    ring = mat.domain
    lat = ring.lattice
    P = ring.domain
    offsets = [lat.min_key([x._trail_key() for x in row if x]) for row in mat.to_ddm()]
    o_max = lat.max_key(offsets)
    shifts = [ring.dtype(ring, {lat.sub(o_max, o): P.one}, P.one, False) for o in offsets]
    d_mat = DomainMatrix.diag(shifts, ring)
    if all(o == o_max for o in offsets):
        return mat, d_mat
    return d_mat * mat, d_mat


def reduce_matrix_shifts(mat: DomainMatrix) -> tuple[DomainMatrix, DomainMatrix]:
    """
    Homogenise the shifts of a square quasipolynomial matrix by an input
    transformation, i.e. compute L such that L * mat is reduced.

    No preliminary transformations are required, all row operations are
    collected in L:

    1. the delays of the rows are brought into a staircase form by the
       constant transformation T (:func:`delay_echelon_transform`),
    2. the smallest shifts of the rows are aligned by D
       (:func:`align_row_offsets`),
    3. the rows are sorted by their shift intervals via the permutation P
       (:func:`shift_interval_order`),
    4. the pivots are selected (:func:`select_pivots`) and the rows are
       reduced from top to bottom by L_r (:func:`get_shift_reduction_transform`).

    Hence, L = L_r P D T. The original row order is not restored, as the rows
    are transformed anyway. In particular, no column permutations (i.e. no
    transformations of the flat output) are applied.

    Returns:
        Tuple (L * mat, L).
    """
    n = mat.shape[0]
    ring = mat.domain

    # 1) staircase form of the delays
    mat_t, t_mat = delay_echelon_transform(mat)

    # 2) align the smallest shifts of the rows
    mat_a, d_mat = align_row_offsets(mat_t)

    # 3) sort the rows by their shift intervals
    order = shift_interval_order(mat_a)
    p_mat = DomainMatrix.eye(n, ring).extract(order, list(range(n)))   # row k = e_order[k]
    mat_p = p_mat * mat_a

    # 4) select the pivots and reduce
    pivots = select_pivots(mat_p)
    logger.debug(f"Row order: {order}, pivots (column, row) of the sorted matrix: {pivots}")
    red_p, l_r = get_shift_reduction_transform(mat_p, pivots)

    # follow a possible extension of the coefficient ring by the reduction
    if l_r.domain != ring:
        p_mat, d_mat, t_mat = (x.convert_to(l_r.domain) for x in (p_mat, d_mat, t_mat))
    return red_p, l_r * p_mat * d_mat * t_mat


def eliminate_predictions_ur_post(mat: DomainMatrix) -> tuple[DomainMatrix, DomainMatrix]:
    """
    Eliminate the predictions right of the main diagonal of an upper
    triangular quasipolynomial matrix by postmultiplication.

    Proceeding from the last row upwards, each element right of the diagonal
    is divided by the diagonal element of its row via quasipolynomial long
    division, where the quotient is made entire (see
    :meth:`~chimera.qpoly.QuasiPolynomialElement.to_entire`). Hence, the
    elements are replaced by remainders free of shifts. As column i only has
    nonzero entries in the rows k <= i, the operations of row i only modify
    the rows above it, which are treated afterwards.

    Args:
        mat: Upper triangular DomainMatrix over a QuasiPolynomialRing whose
            diagonal elements contain no shifts.

    Returns:
        Tuple (res, r_mat) with res = mat * r_mat. Their domain may be an
        extension of the domain of mat by the generators required to lift
        the poles of the quotients.
    """
    n = mat.shape[0]
    res = mat.to_dense()
    r_mat = DomainMatrix.eye(n, mat.domain).to_dense()
    for i in range(n - 2, -1, -1):
        pivot = res[i, i].element
        quotients = {}
        for j in range(i + 1, n):
            w_ij = res[i, j].element
            if not w_ij:
                continue
            q, _ = w_ij.div(pivot)
            q, _ = q.to_entire()
            quotients[j] = q
        if not quotients:
            continue

        # unify the domain with the (possibly extended) one of the quotients
        dom = res.domain
        for q in quotients.values():
            dom = dom.unify(q.ring)
        if dom != res.domain:
            res, r_mat = res.convert_to(dom), r_mat.convert_to(dom)

        c_mat = DomainMatrix.eye(n, dom).to_dense()
        for j, q in quotients.items():
            c_mat[i, j] = -q.lift(dom)
        res = res * c_mat
        r_mat = r_mat * c_mat

    return res, r_mat


def augment_boundary_matrix(
    d_mat: DomainMatrix, h_mat: DomainMatrix, q0_mat: DomainMatrix, delay_mat: DomainMatrix
) -> tuple[DomainMatrix, DomainMatrix, DomainMatrix]:
    """
    Augment the boundary matrix H = Q0 D + C N to a square matrix.

    With the annihilator Q0^perp of Q0 (basis of ker Q0 in reduced row echelon
    form), this yields

        W = [Q0^perp D; H],  S = [Q0^perp; Q0],  Delta* = blockdiag(I, Delta),

    such that Delta H = E Delta* W with E = [0 I] selecting the last rows.

    Args:
        d_mat: Input parametrisation D(d) of the ODE (n- x n-) over K[d].
        h_mat: Boundary matrix H(d) (n+ x n-) over K[d].
        q0_mat: Boundary coupling Q0 (n+ x n-) of full row rank over K.
        delay_mat: Diagonal delay matrix Delta (n+ x n+) over a
            quasipolynomial ring, delays sorted ascending.

    Returns:
        Tuple (W, S, Delta*) over the domains of D, Q0 and Delta.
    """
    n = d_mat.shape[0]
    n_pos = q0_mat.shape[0]
    if q0_mat.rank() != n_pos:
        raise ValueError("Q0 must have full row rank")
    K = q0_mat.domain
    if n > n_pos:
        q0_anh = q0_mat.to_field().nullspace().rref()[0].convert_to(K)
    else:
        q0_anh = DomainMatrix.zeros((0, n), K)
    s_mat = q0_anh.vstack(q0_mat)
    P = d_mat.domain
    w_mat = (q0_anh.convert_to(P) * d_mat).vstack(h_mat.convert_to(P))
    Q = delay_mat.domain
    delay_star = DomainMatrix.diag(
        list(DomainMatrix.eye(n - n_pos, Q).to_dense().diagonal())
        + list(delay_mat.to_dense().diagonal()), Q)
    return w_mat, s_mat, delay_star


def _kernel_basis(mat: DomainMatrix) -> DomainMatrix:
    """
    Basis of the (right) kernel of a constant matrix as the rows of a matrix
    in reduced row echelon form (zero rows if the kernel is trivial).
    """
    K = mat.domain
    n = mat.shape[1]
    if mat.rank() == n:
        return DomainMatrix.zeros((0, n), K)
    return mat.to_field().nullspace().rref()[0].convert_to(K)


def complete_reflection(q1_mat: DomainMatrix, n_perp: int) -> DomainMatrix:
    """
    Complete the reflection matrix Q1 (n- x n+) to a regular matrix
    Q1* = [Q1~, Q1 + Q1^] (n- x n-) with n_perp = n- - n+ additional columns.

    With the bases C of ker Q1^T (columns, a complement of im Q1) and K of
    ker Q1 (rows), both in reduced row echelon form, the first n_perp columns
    of C form Q1~, which reflects the directions dropped by Q0, while the
    remaining ones yield Q1^ = C_2 K, which reflects the parts of the plus
    system dropped by Q1. As im Q1 and the columns of C are complementary and
    K spans ker Q1, Q1* is regular.

    Args:
        q1_mat: Reflection matrix Q1 at z = 1 (n- x n+).
        n_perp: Number n- - n+ of directions dropped by Q0.

    Returns:
        Q1* over the domain of Q1.
    """
    n, n_pos = q1_mat.shape
    if n_perp != n - n_pos:
        raise ValueError("n_perp must equal n- - n+")
    K = q1_mat.domain
    c_mat = _kernel_basis(q1_mat.transpose()).transpose()      # n- x (n- - r)
    k_mat = _kernel_basis(q1_mat)                               # (n+ - r) x n+
    if n_pos:
        q1_hat = DomainMatrix.zeros((n, n_pos), K)
        if k_mat.shape[0]:
            c2 = c_mat.extract(list(range(n)), list(range(n_perp, c_mat.shape[1])))
            q1_hat = c2 * k_mat
        right = q1_mat + q1_hat
    if n_perp:
        q1_tilde = c_mat.extract(list(range(n)), list(range(n_perp)))
        return q1_tilde.hstack(right) if n_pos else q1_tilde
    return right


def augmented_input_parametrisation(
    pred_mat: DomainMatrix,
    d_mat: DomainMatrix,
    h_mat: DomainMatrix,
    q0_mat: DomainMatrix,
    q1_mat: DomainMatrix,
    delay_mat: DomainMatrix,
) -> tuple[DomainMatrix, DomainMatrix]:
    """
    Input parametrisation in which no parts of the system are dropped.

    The original parametrisation u = G y with G = Pi D - Q1 Delta H loses the
    directions of x-(0) in ker Q0 (dropped at z = 0) and the parts of the plus
    system in ker Q1 (dropped at z = 1). Both are reflected back by the
    fictitious input

        u_bar = u - (Q1* - [0 Q1]) x*,  x* = [Q0^perp x-(0); x+(1)],

    with the regular completion Q1* of Q1 (see :func:`complete_reflection`).
    With the augmented matrices W and Delta* (see
    :func:`augment_boundary_matrix`), this yields

        u_bar = G_a y,   G_a = Pi D - Q1* Delta* W,

    whose determinant spans the full shift interval
    sum(tau-) + sum(tau+). The original input is recovered by the static
    feedback u = u_bar + (Q1* - [0 Q1]) x* of boundary values.

    Args:
        pred_mat: Prediction matrix Pi (n- x n-) over a quasipolynomial ring.
        d_mat: Input parametrisation D(d) of the ODE (n- x n-) over K[d].
        h_mat: Boundary matrix H(d) = Q0 D + C N (n+ x n-) over K[d].
        q0_mat: Boundary coupling Q0 (n+ x n-) of full row rank over K.
        q1_mat: Reflection matrix Q1 (n- x n+) over K.
        delay_mat: Delay matrix Delta (n+ x n+) over a quasipolynomial ring.

    Returns:
        Tuple (G_a, Q1*).
    """
    n, n_pos = d_mat.shape[0], q0_mat.shape[0]
    Q = pred_mat.domain.unify(delay_mat.domain).unify(d_mat.domain)
    w_mat, _, delay_star = augment_boundary_matrix(d_mat, h_mat, q0_mat, delay_mat.convert_to(Q))
    q1_star = complete_reflection(q1_mat, n - n_pos)
    g_a = (pred_mat.convert_to(Q) * d_mat.convert_to(Q)
           - q1_star.convert_to(Q) * delay_star.convert_to(Q) * w_mat.convert_to(Q))
    return g_a, q1_star


def _unimodular_inverse(mat: DomainMatrix) -> DomainMatrix:
    """ Inverse of a matrix over a quasipolynomial ring with constant det. """
    adj, det = mat.adj_det()
    if not det:
        raise ValueError("Matrix is singular")
    return adj * det ** -1


def _unit_triangular_inverse(mat: DomainMatrix) -> DomainMatrix:
    """ Inverse of I + M with nilpotent M via the finite sum of (-M)**k. """
    n = mat.shape[0]
    eye = DomainMatrix.eye(n, mat.domain).to_dense()
    m_neg = eye - mat.to_dense()
    res, term = eye, eye
    for _ in range(n - 1):
        term = term * m_neg
        res = res + term
    return res


def eliminate_delays(
    w_mat: DomainMatrix, delay_mat: DomainMatrix, forward: bool = True
) -> tuple[DomainMatrix, DomainMatrix | None, DomainMatrix]:
    """
    Compute the output transformation R that eliminates the delays.

    Following the paper (delay elimination by output transformation), the
    delays are shifted to the right in Delta* W, i.e.

        Delta* W = W_bar R,   R = R_3 R_2 Delta* R_1,

    with a column reduced, shift-free W_bar. The steps are

    1. triangularisation: W_1 = W R_1^-1 upper triangular (over K[d]),
    2. transposition: Delta* W_1 = W_1* Delta* with the graded matrix
       W_1* = Delta* W_1 Delta*^-1, which only contains predictions,
    3. elimination of the predictions: W_2 = W_1* R_2^-1 by quasipolynomial
       long division by the diagonal elements (see
       :func:`eliminate_predictions_ur_post`),
    4. restoring column reducedness: W_bar = W_2 R_3^-1 (over K[d]).

    Hence, R only contains delays and R^-1 only predictions, and
    det R = c * det Delta*.

    Args:
        w_mat: Square, regular matrix W(d) over K[d], e.g. the augmented
            boundary matrix (see :func:`augment_boundary_matrix`).
        delay_mat: Diagonal delay matrix Delta* over a quasipolynomial ring
            with coefficient ring K[d], delays sorted ascending.
        forward: If False, R is not computed (None is returned instead). As
            det R_3 is in general a nontrivial element of the extended
            coefficient ring, R contains the scalar denominator 1 / det R_3,
            which renders its computation considerably more expensive than
            the one of R^-1.

    Returns:
        Tuple (W_bar, R, R^-1) over a common quasipolynomial ring, which may
        extend the coefficient ring by the generators required to render the
        quotients entire.
    """
    from .poly import column_reduce
    from .qpoly import lower_to_polynomial_matrix

    n = w_mat.shape[0]
    if w_mat.shape != (n, n) or delay_mat.shape != (n, n) or not delay_mat.is_diagonal:
        raise ValueError("Expected a square W and a diagonal delay matrix of equal size")
    Q = delay_mat.domain.unify(w_mat.domain)
    delay_mat = delay_mat.convert_to(Q)
    L = Q.lattice
    diag = list(delay_mat.to_dense().diagonal())
    if not all(e.is_monomial for e in diag):
        raise ValueError("The delay matrix must be diagonal with monomial entries")
    keys = [e._lead_key() for e in diag]
    if any(L.compare(k, Q.zero_key) > 0 for k in keys):
        raise ValueError("The delay matrix must only contain delays")
    if any(L.compare(keys[i + 1], keys[i]) > 0 for i in range(n - 1)):
        raise ValueError("The delays must be sorted in ascending order")

    # 1) triangularisation by unimodular column operations over K[d]
    P = w_mat.domain
    x = P.symbols[0]
    w1_mat, r1_inv = echelon_form(w_mat, x, domain=P.domain, mode="post")
    w1_mat, r1_inv = w1_mat.to_DM(P), r1_inv.to_DM(P)
    if not w1_mat.is_upper or any(not w1_mat[i, i].element for i in range(n)):
        raise ValueError("W is singular")

    # 2) transposition: W_1* = Delta* W_1 Delta*^-1 is graded
    delay_inv = DomainMatrix.diag([Q.one.quo_monom(e) for e in diag], Q)
    w1_star = delay_mat * w1_mat.convert_to(Q) * delay_inv

    # 3) elimination of the predictions
    w2_mat, r2_inv = eliminate_predictions_ur_post(w1_star)
    dom = w2_mat.domain

    # 4) restoring column reducedness over K[d]
    w2_poly, _ = lower_to_polynomial_matrix(w2_mat, x)
    w_bar, r3_inv, _, (r3_num, r3_den) = column_reduce(w2_poly, with_inverse=True)

    # combine the transformations over the common ring
    w_bar, r1_inv, r3_inv = (m.convert_to(dom) for m in (w_bar, r1_inv, r3_inv))
    delay, delay_inv = delay_mat.convert_to(dom), delay_inv.convert_to(dom)
    r_inv = r1_inv * delay_inv * r2_inv * r3_inv
    if not forward:
        return w_bar, None, r_inv

    # R = R_3 R_2 Delta* R_1 with R_3 = V / den, divided by den at the end
    r_num = (r3_num.convert_to(dom) * _unit_triangular_inverse(r2_inv)
             * delay * _unimodular_inverse(r1_inv))
    r3_den = dom.convert_from(w2_poly.domain.ring.ground_new(r3_den), w2_poly.domain)
    r_mat = r_num * r3_den ** -1
    return w_bar, r_mat, r_inv


@dataclass
class HcfOperators:
    """
    Operators of the HCF obtained from a homogenised input parametrisation.

    With the shifted flat output y_bar_j(t) = y_j(t + c_j), the input relation
    L u = G y reads

        L u = (Ghat M + A + A* diag(d^kappa)) y_bar,
        M = diag(sigma^tau_hat_j d^kappa_j),

    where Ghat is the (constant, regular) leading coefficient matrix, A the
    lumped part acting on the lumped HCF state (deg_d A_ij < kappa_j) and A*
    the distributed part acting on the distributed HCF state
    psi_j(tau) = y_bar_j^(kappa_j)(t + tau), tau in [0, tau_hat_j] (entire,
    proper, shifts in [0, tau_hat_j]).

    Attributes:
        col_shifts: Shifts c_j (the smallest shifts of the columns, i.e. delays
            for c_j < 0) of the flat output components.
        kappa: Column degrees w.r.t. d (lengths of the integrator chains).
        tau_hat: Column degrees w.r.t. the shifts (lengths of the transports).
        lccm: Ghat over the ground domain.
        lumped: A over the coefficient ring K[d].
        distributed: A* over the quasipolynomial ring.
        shifted: G diag(sigma^-c_j), i.e. the matrix acting on y_bar.
        input_trafo: The input transformation L.
    """
    col_shifts: list
    kappa: list
    tau_hat: list
    lccm: DomainMatrix
    lumped: DomainMatrix
    distributed: DomainMatrix
    shifted: DomainMatrix
    input_trafo: DomainMatrix

    def recompose(self) -> DomainMatrix:
        """ Ghat M + A + A* diag(d^kappa) over the ring of A*. """
        dom = self.distributed.domain
        P1 = dom.domain
        L = dom.lattice
        n = len(self.kappa)
        x = P1.gens[0]
        K = self.lccm.domain
        ghat = self.lccm.to_ddm()
        lumped = self.lumped.to_ddm()
        dist = self.distributed.to_ddm()
        rows = []
        for i in range(n):
            row = []
            for j in range(n):
                dk = x ** self.kappa[j]
                e = dist[i][j] * dom.ground_new(dk) + dom.ground_new(lumped[i][j])
                c = ghat[i][j]
                if c:
                    key = L.key(self.tau_hat[j])
                    e = e + dom.dtype(dom, {key: P1.convert(c, K) * dk})
                row.append(e)
            rows.append(row)
        return DomainMatrix(rows, (n, n), dom)


def _taylor_split(e, kappa: int, lattice):
    """
    Split an entire quasipolynomial e = N / b into e = a + a* d^kappa with a
    polynomial a of degree < kappa and an entire a*.

    The polynomial a is the Taylor polynomial of e at d = 0, i.e. the Hermite
    interpolant at the root 0 only. At d = 0, all exponentials evaluate
    exactly, such that no relations between the generators of the coefficient
    ring are required (in contrast to the interpolation at all roots of b).

    Returns:
        Tuple (a, a*), a as polynomial over the (possibly extended)
        coefficient ring, a* as quasipolynomial over the correspondingly
        extended ring.
    """
    R = e.ring
    P = R.domain
    PR = P.ring
    x = PR.gens[0]
    b = e._denom
    # multiplicity m of the root 0 of b, b = d^m b0 with b0(0) != 0
    m = min(mon[0] for mon in b.monoms())
    b0 = b.exquo(x ** m) if m else b

    # numerator mod d^(kappa + m), divisible by d^m as e is entire
    h = hermite_interpolants([dict(e._numer)], x ** (kappa + m), lattice)[0]
    P1 = h.ring
    if m:
        low = [c for mon, c in h.terms() if mon[0] < m]
        if any(low):
            raise ValueError(f"{e} is not entire at d = 0")
        h = h.exquo(P1.gens[0] ** m)

    # a = h * b0^-1 mod d^kappa, the inverse is computed over the field
    K1 = P1.domain
    Pf = P1.clone(domain=K1 if K1.is_Field else K1.get_field())
    dk = Pf.gens[0] ** kappa
    b0_inv, _, g = convert_poly(b0, Pf).gcdex(dk)
    a_f = (convert_poly(h, Pf) * b0_inv.quo_ground(g.LC)).rem(dk)
    a = convert_poly(a_f, P1)

    # a* = (e - a) / d^kappa with the denominator b d^kappa
    R1 = R.extend(P1.to_domain())
    e1 = e.lift(R1)
    b1 = convert_poly(b, P1)
    numer = {k: convert_poly(v, P1) for k, v in e1._numer.items()}
    zk = R1.zero_key
    numer[zk] = numer.get(zk, P1.zero) - a * b1
    a_star = R1.dtype(R1, {k: v for k, v in numer.items() if v},
                      b1 * P1.gens[0] ** kappa)
    return a, a_star


def hcf_operators(red: DomainMatrix, l_mat: DomainMatrix) -> HcfOperators:
    """
    Compute the operators of the HCF from a homogenised input parametrisation.

    The substitution of the HCF state into the explicit form, which classically
    requires repeated integration by parts, corresponds to a column-wise
    division by d^kappa_j: the remainder G_check = G - Ghat M is split into

        G_check_ij = A_ij(d) + A*_ij(sigma, d) d^kappa_j,  deg A_ij < kappa_j,

    where A_ij is the Taylor polynomial of G_check_ij at d = 0 (lumped part)
    and the entire A*_ij acts on the distributed part of the HCF state. Before,
    the columns are shifted such that each one starts at the shift 0, which
    amounts to delaying the components of the flat output.

    Args:
        red: Homogenised matrix L G (see :func:`reduce_matrix_shifts`).
        l_mat: The input transformation L.

    Returns:
        :class:`HcfOperators`.
    """
    n = red.shape[0]
    R = red.domain
    L = R.lattice
    P = R.domain
    K = P.domain
    x = P.gens[0]
    zk = R.zero_key
    a = [list(row) for row in red.to_ddm()]

    # 1) delay the flat output components such that every column starts at 0
    col_keys = []
    for j in range(n):
        lo = L.min_key([a[i][j]._trail_key() for i in range(n) if a[i][j]])
        col_keys.append(lo)
        mono = R.dtype(R, {L.sub(zk, lo): P.one})
        for i in range(n):
            if a[i][j]:
                a[i][j] = a[i][j] * mono
    shifted = DomainMatrix(a, (n, n), R)

    # 2) separation G = Ghat M + G_check
    kappa = [max(_d_degree(a[i][j]) for i in range(n) if a[i][j]) for j in range(n)]
    tau_hat = [L.max_key([a[i][j]._lead_key() for i in range(n) if a[i][j]])
               for j in range(n)]
    ghat = [[K.zero] * n for _ in range(n)]
    gcheck = [[R.zero] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            e = a[i][j]
            if not e:
                continue
            num = e._numer.get(tau_hat[j])
            if num and num.degree() - e._denom.degree() == kappa[j]:
                c = K.quo(num.LC, e._denom.LC)
                ghat[i][j] = c
                e = e - R.dtype(R, {tau_hat[j]: P.convert(c, K) * x ** kappa[j]})
            gcheck[i][j] = e
    ghat = DomainMatrix(ghat, (n, n), K)
    if ghat.rank() < n:
        raise ValueError("The matrix is not homogenised (singular LCCM)")

    # 3) column-wise split of the remainder into lumped and distributed parts
    parts = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            e = gcheck[i][j]
            if not e:
                continue
            if kappa[j] == 0:
                parts[i][j] = (None, e)
            else:
                parts[i][j] = _taylor_split(e, kappa[j], L)

    # common (possibly extended) rings
    dom = R
    for row in parts:
        for p in row:
            if p is not None:
                dom = dom.unify(p[1].ring)
    P1 = dom.domain
    lumped = [[P1.zero] * n for _ in range(n)]
    dist = [[dom.zero] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            p = parts[i][j]
            if p is None:
                continue
            if p[0] is not None:
                lumped[i][j] = convert_poly(p[0], P1.ring)
            dist[i][j] = p[1].lift(dom)

    return HcfOperators(
        col_shifts=[L.value(k) for k in col_keys],
        kappa=kappa,
        tau_hat=[L.value(k) for k in tau_hat],
        lccm=ghat,
        lumped=DomainMatrix(lumped, (n, n), P1),
        distributed=DomainMatrix(dist, (n, n), dom),
        shifted=shifted,
        input_trafo=l_mat,
    )
