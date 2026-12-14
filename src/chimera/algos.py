"""
Custom algorithms for the project
"""

import logging
from functools import reduce
from typing import Any, Union

import sympy as sp
from sympy.polys.matrices import DomainMatrix
from sympy.polys.matrices.domainscalar import DomainScalar

from .poly import column_reduced_form, echelon_form
from .qpoly import QuasiPolynomialElement, ShiftLattice, convert_poly, hermite_interpolants
from .utils import (
    factor_diag_post,
    get_lccm,
    get_leading_row_degrees,
    get_leading_term_matrix,
    get_matrix_terms,
    get_row_degrees,
)

__all__ = [
    "qpldv",
    "eliminate_delays",
    "canonical_form",
    "reduce_matrix_shifts",
]

logger = logging.getLogger(__name__)


def _extreme_degree(elements: list, func):
    """ Largest (func=max) or smallest (func=min) shift exponent of the
    nonzero elements, None if all elements vanish. """
    degs = [e.degmax() if func is max else e.degmin() for e in elements if e]
    return func(degs) if degs else None


def _term_at(element, exp, domain):
    """ Term of element at the shift exponent exp (zero if not present). """
    if exp is None or not element:
        return domain.zero
    k = element._key_or_none(exp)
    if k not in element._numer:
        return domain.zero
    return element.new({k: element._numer[k]}, element._denom)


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


def _admissible_pivots(mat: DomainMatrix, rem: DomainMatrix, row: int, mode: str):
    """
    Select the pivots (diagonal elements of the rows above ``row``) used in
    one step of :func:`qpldv`.

    Candidates are the columns i whose remainder r_i exceeds its pivot y_i,
    i.e. deg r_i > deg y_i for leading terms (mode="leading") or
    deg r_i < deg y_i for trailing terms (mode="trailing"). The quotients
    contain no shifts in the wrong direction (no delays when reducing leading
    terms) if every remainder degree of the system is at least the leading
    degree L_j of every pivot row j over the columns of the system. Hence,
    pivots violating this condition are removed until the set is stable.
    In contrast to requiring the condition for all columns of the remainder,
    columns that are already reduced do not block the remaining ones.

    Returns:
        Tuple (columns, degrees) with the admissible columns and the keys of
        the leading (trailing) degrees L_j of their pivot rows.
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

    rem_deg = [ext(rem[i, 0].element) for i in range(row)]
    piv_deg = [ext(mat[i, i].element) for i in range(row)]
    cols = [
        i for i in range(row)
        if rem_deg[i] is not None and piv_deg[i] is not None
        and sign * L.compare(rem_deg[i], piv_deg[i]) > 0
    ]
    while cols:
        m = worst(rem_deg[i] for i in cols)
        row_deg = {j: best(ext(mat[j, i].element) for i in cols) for j in cols}
        keep = [j for j in cols
                if row_deg[j] is not None and sign * L.compare(m, row_deg[j]) >= 0]
        if keep == cols:
            return cols, row_deg
        cols = keep
    return [], {}


def qpldv(mat: DomainMatrix, row: int) -> tuple[sp.Matrix, sp.Matrix]:
    """
    Perform vectorised quasipolynomial long division

    This function will compute vectors of quasipolynomials q and r
    such that the one row of the given matrix (called x in the following)
    will be reduced by means of the elements above it.

    Note:
        Care is taken, such that the resulting components in
        q and r remain entire functions.

    Args:
        mat (Matrix of QPolys): Matrix to be "divided"
        row (int): Row of the matrix to be divided

    Returns:
        Tuple (q,r) of quotient quasipolynomial and remainder vectors.
    """
    if row == 1:
        # Single pivot: the scalar long division (see :func:`qpld`) only makes
        # the quotient entire once at the end instead of in every step, which
        # matters if the pivot has close shift degrees and many steps are
        # required.
        try:
            q, r = qpld(mat[1, 0].element, mat[0, 0].element)
        except ValueError as e:
            logger.debug(f"Scalar division not applicable ({e}), using vector form")
        else:
            dom = mat.domain.unify(q.ring).unify(r.ring)
            return (DomainMatrix([[q.lift(dom)]], (1, 1), dom),
                    DomainMatrix([[r.lift(dom)]], (1, 1), dom))

    x = mat[row, :row].transpose()
    y = DomainMatrix.from_list([mat.diagonal()[:row]], mat.domain).transpose()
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
        cols, ext_deg = _admissible_pivots(mat, rem, row, mode)
        if not cols:
            mode = "trailing"
            cols, ext_deg = _admissible_pivots(mat, rem, row, mode)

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
        for i in range(row):
            cl.append([mat[j, i].element for j in range(row)])
            if i not in cols:
                continue
            al.append([_term_at_key(mat[j, i].element, ext_deg[j], mat.domain)
                       for j in cols])
            r_i = rem[i, 0].element
            bl.append([r_i.LT() if mode == "leading" else r_i.TT()])
            rl.append([mat.domain.one if i == j else mat.domain.zero for j in range(row)])

        if not al:
            logger.debug("Remainder small enough")
            break

        a_mat = DomainMatrix(al, (len(al), len(al)), mat.domain)
        b_vec = DomainMatrix(bl, (len(bl), 1), mat.domain)
        rej_mat = DomainMatrix(rl, (len(rl), row), mat.domain).transpose()
        c_mat = DomainMatrix(cl, (row, row), mat.domain)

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


def get_shift_reduction_transform(mat):
    l_mat = DomainMatrix.eye(mat.shape[0], domain=mat.domain)
    red_mat = mat.copy()
    for i in range(1, mat.shape[0]):
        qe, _ = qpldv(red_mat, i)
        # follow a possible extension of the coefficient ring by the division
        if qe.domain != red_mat.domain:
            red_mat, l_mat = red_mat.convert_to(qe.domain), l_mat.convert_to(qe.domain)
        li_mat = DomainMatrix.eye(mat.shape[0], domain=red_mat.domain)
        for j in range(i):
            li_mat[i, j] = -qe[j, 0].element
        red_mat = li_mat * red_mat
        l_mat = li_mat * l_mat
    return red_mat, l_mat


def reduce_matrix_shifts(mat: DomainMatrix, check_cform=True
                         ) -> tuple[sp.Matrix, sp.Matrix]:
    if check_cform:
        check_canonical_form(mat)

    red_mat, l_mat = get_shift_reduction_transform(mat)
    return red_mat, l_mat


def canonical_form(
    mat: sp.Matrix, p_gen: sp.Symbol, q_gen: sp.Symbol
) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """
    Apply row and colum permutations to bring mat into canonical form

    In Detail:
    * Sort rows such that the shift intervals are ascending
    * Sort columns such that the highest poly degrees appear on the main diagonal
    * Homogenise the leading row delays
    """
    m, l_mat = sort_shift_intervals(mat, q_gen)
    m, hom_trafo = homogenise_leading_shifts(m, q_gen, mode="delay")
    m, r_mat = move_col_degrees_on_diagonal(m, p_gen, q_gen)
    return hom_trafo * l_mat, m, r_mat


def sort_shift_intervals(
    mat: sp.Matrix, q_gen: sp.Symbol
) -> tuple[sp.Matrix, sp.Matrix]:
    """
    Compute a permutation that sorts the leading row degrees w.r.t shifts ascendingly
    """
    # extract row degrees
    (_, ld), (_, td) = get_matrix_terms(mat, q_gen)
    cd = ld - td
    r_degs = [max([cd[r, c] for c in range(cd.shape[1])]) for r in range(cd.shape[0])]

    # sort them
    r_pair = list(enumerate(r_degs))
    r_pair.sort(key=lambda x: x[1])
    r_order, _ = zip(*r_pair)

    # build permutation matrix
    perm = sp.combinatorics.Permutation(r_order)
    l_mat = sp.PermutationMatrix(perm).as_explicit()
    l_mat = DomainMatrix.from_Matrix(l_mat)

    return l_mat * mat, l_mat


def move_col_degrees_on_diagonal(
    mat: DomainMatrix,
    p_gen: sp.Symbol,
    q_gen: sp.Symbol,
) -> tuple[sp.Matrix, sp.Matrix]:
    """
    Compute a permutation that moves the highest derivatives from each column on the main diagonal
    """
    (qlc, qld), (qtc, qtd) = get_matrix_terms(mat, q_gen)
    qt_row_degs = [
        min([qtd[r, c] for c in range(mat.shape[1])]) for r in range(mat.shape[0])
    ]
    # ql_row_degs = [max(qld[r, :]) for r in range(mat.shape[0])]

    # make sure that we work with homogenised delays
    assert all([trd == qt_row_degs[0] for trd in qt_row_degs])

    # extract column degrees but only look at coefficients of largest predictions
    plc, pld = get_leading_term_matrix(qlc, p_gen)
    p_col_degs = [
        max([pld[r, c] for r in range(pld.shape[0])]) for c in range(pld.shape[1])
    ]

    # check compatibilities
    r_compat = [set() for c in range(pld.shape[1])]
    for r in range(pld.shape[0]):
        for c in range(pld.shape[1]):
            # element must have col degree
            if pld[r, c] != p_col_degs[c]:
                continue
            # element must have leading row delay-degree
            if r < pld.shape[0] - 1 and qtd[r, c] != qt_row_degs[r]:
                continue
            r_compat[c].add(r)
    if any([not s for s in r_compat]):
        raise ValueError(
            "Properties not obtainable by reordering, Matrix is probably not column reduced."
        )

    col_compat = list(zip(list(range(pld.shape[1])), r_compat))

    # sort entries first that only fit a few rows
    col_compat.sort(key=lambda x: len(x[1]))

    # select columns
    qlc_tent = qlc.copy() * 0
    new_cols = [None] * mat.shape[1]
    for i in range(mat.shape[1]):
        c, adm_rs = col_compat[i]
        for r in adm_rs:
            if new_cols[r] is None:
                # check if placement results in well posed system
                for _r in range(qlc_tent.shape[0]):
                    t_elem = qlc[_r, r]
                    qlc_tent[_r, i] = (
                        t_elem.element if isinstance(t_elem, DomainScalar) else t_elem
                    )
                if len(adm_rs) > 1 and qlc_tent[: i + 1, : i + 1].rank() < i + 1:
                    continue

                # fix the row
                new_cols[r] = c

                # remove row from compatibility list and sort again
                for j in range(len(col_compat)):
                    col_compat[j][1].discard(r)
                col_compat.sort(key=lambda x: len(x[1]))
                break
        else:
            raise ValueError
    assert all(
        [qlc_tent[:i, :i].rank() == i for i in range(1, min(qlc_tent.shape) + 1)]
    )

    # build permutation matrix
    perm = sp.combinatorics.Permutation(new_cols)
    r_mat = sp.PermutationMatrix(perm).as_explicit().T
    r_mat = DomainMatrix.from_Matrix(r_mat)
    return mat * r_mat, r_mat


def homogenise_leading_shifts(mat, q_gen, mode):
    (_, ld), (_, td) = get_matrix_terms(mat, q_gen)
    if mode == "delay":
        r_degs = [
            min([td[r, c] for c in range(mat.shape[1])]) for r in range(mat.shape[0])
        ]
    elif mode == "pred":
        r_degs = [
            max([ld[r, c] for c in range(mat.shape[1])]) for r in range(mat.shape[0])
        ]
    else:
        raise ValueError(f"Unknown mode {mode}")

    mean = sum(r_degs) / len(r_degs)
    # the shifts by the mean degree are in general not in the lattice of mat
    # (e.g. 1/3 of a lattice vector), hence the lattice is refined
    ring = mat.domain.with_shifts([mean - rd for rd in r_degs])
    mat = mat.convert_to(ring)
    shifts = [ring({mean - rd: 1}) for rd in r_degs]
    l_mat = DomainMatrix.diag(shifts, ring)
    mh = l_mat * mat
    # mh.simplify()
    return mh, l_mat


def check_canonical_form(mat: DomainMatrix):
    """
    Check if a matrix m is in canonical form

    This includes two checks:
    - the highest derivative degrees in each column must occur on the main diagonal
    - the shift diameters are increasing for each row
    """
    q_gen = mat.domain.symbols[0]
    p_gen = mat.domain.domain.symbols[0]
    
    # 1: highest derivatives on the main diagonal
    check_col_degrees_on_diagonal(mat, p_gen, q_gen)

    # 2: shifts
    (l_cffs, l_degs), (t_cffs, t_degs) = get_matrix_terms(mat, q_gen)
    s_degs = l_degs - t_degs
    row_degs = [
        max([s_degs[r, c] for c in range(mat.shape[1])]) for r in range(mat.shape[0])
    ]
    row_degs_m = [
        min([t_degs[r, c] for c in range(mat.shape[1])]) for r in range(mat.shape[0])
    ]

    # 2a: leading delays of each row must be the same
    if not all(row_degs_m[0] == rd for rd in row_degs_m):
        raise ValueError("Leading row delays are not equal. Homogenise first.")

    # 2b: leading shifts of each row must be ascending
    if row_degs != sorted(row_degs):
        raise ValueError("Leading row shift intervals must be ascending.")


def check_col_degrees_on_diagonal(
    mat: sp.Matrix, p_gen: sp.Symbol, q_gen: sp.Symbol = None
) -> Any:
    if q_gen is not None:
        q_cffs, q_degs = get_leading_term_matrix(mat, q_gen)
        lccm = get_lccm(q_cffs, p_gen)
    else:
        lccm = get_lccm(mat, p_gen)

    if not all([lccm[i, i] != 0 for i in range(lccm.shape[0])]):
        raise ValueError(
            f"Given matrix does not have highest degrees w.r.t {p_gen} on the main diagonal."
        )
    return True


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


def eliminate_delays(
    w_mat: sp.Matrix, del_mat: sp.Matrix, p_gen: sp.Symbol, q_gen: sp.Symbol
) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """
    Compute transformation that will eliminate all delays in a given system

    Parameters
    ----------
    w_mat
    del_mat
    p_gen
    q_gen

    Returns
    -------
    wt_mat, r_mat, ri_mat
    """
    # print("Step 0: Original matrices")
    # print(h_mat)
    # print(del_mat)

    # print("Step 1a: Echelon form")
    w1, r1i = echelon_form(w_mat, p_gen, mode="post")

    # print("Step 1b: Factor out delay matrix")
    w1p = factor_diag_post(del_mat @ w1, del_mat)

    # print("Step 2: Eliminate delays")
    w2, r2i = eliminate_predictions_ur_post(w1p)

    # print("Step 3: Col reduced form")
    wt, r3i = column_reduced_form(w2, p_gen)

    # print("Result: Transform for y:")
    ri_mat = r1i @ del_mat.inv() @ r2i @ r3i
    r_mat = r3i.inv() @ r2i.inv() @ del_mat @ r1i.inv()

    # check consistency
    # print("Error:")
    err = del_mat @ w_mat - wt @ r_mat
    err = err.applyfunc(sp.simplify)

    return wt, r_mat, ri_mat
