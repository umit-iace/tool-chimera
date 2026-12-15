import random as rd
from typing import Iterable

import sympy as sp
from sympy import Basic, Matrix, poly, random_poly
from sympy.polys.domains import EX, QQ
from sympy.polys.matrices import DomainMatrix
from sympy.polys.polytools import Poly

from .utils import (
    get_lccm,
    get_leading_column_degrees,
    is_col_reduced,
    random_partition_m_parts,
)

__all__ = ["echelon_form", "column_reduced_form"]


def row_hermite_form(A, x, domain=QQ):
    """
    TODO: Currently this does not work
    Compute the row Hermite normal form H of a matrix A with entries in F[x],
    where F is a field (default: QQ), and a unimodular U over F[x] such that:
        H = A * U

    Parameters
    ----------
    A : sp.Matrix
        Matrix with entries that are polynomials (or expressions) in x.
    x : sympy.Symbol
        The polynomial indeterminate.
    domain : sympy Domain, optional
        Base field domain for coefficients (default QQ). Must be a field.

    Returns
    -------
    H : sympy.Matrix  (entries are polynomial expressions in x)
    U : sympy.Matrix  (unimodular over F[x])

    Notes
    -----
    - The algorithm uses:
        1) row swaps,
        2) row addition by polynomial multiples,
        3) 2x2 unimodular transformations based on extended GCD to clear a column.
      These preserve unimodularity over F[x].
    - Pivots are normalized to be monic (allowed because domain is a field).
    """
    m, n = A.shape
    R = domain.poly_ring(x)

    # Convert input to DomainMatrix over R
    if isinstance(A, DomainMatrix):
        P = A if A.domain == R else A.convert_to(R)
    else:
        P = DomainMatrix.from_Matrix(Matrix(A)).convert_to(R)

    # Store transformation steps
    U = DomainMatrix.eye(n, R)

    c = 0  # current pivot col
    for r in range(m):
        if c >= n:
            break
        # Find a row with nonzero entry in c at or below r
        pivot_col = None
        for i in range(r, m):
            if not P[i, c].is_zero():
                pivot_col = i
                break
        if pivot_col is None:
            # all entries in this col are already zero
            continue

        # Swap to bring pivot candidate to col c
        if pivot_col != c:
            P = col_swap(P, c, pivot_col)
            U = col_swap(U, c, pivot_col)

        # Clear entries below the pivot in column c
        i = r + 1
        while i < m:
            if P[i, c].is_zero():
                i += 1
                continue

            # zero entry P[i,c]
            P, U = col_gcd(P, U, r, i, pivot_col)

            # Now P[i,c] should be zero
            i += 1

        # Normalize pivot to be monic: scale row r by 1/LC(pivot) (constant)
        pivot = P[r, c].element
        if pivot.is_zero:
            # Should not happen here, but guard anyway
            continue
        lc = pivot.LC  # constant in the base field
        if lc != 1:
            inv_lc = domain.convert(1) / lc
            P = col_scale_constant(P, r, inv_lc)
            U = col_scale_constant(U, r, inv_lc)

        # Reduce entries left the pivot in row c: make them zero using division
        pivot = P[r, c].element  # monic now
        for i in range(r):
            if P[r, i].is_zero():
                continue
            q, rem = P[r, i].element.div(pivot)  # P[r,i] = q*pivot + rem
            # col_i <- col_i - q * col_c, so entry becomes 'rem'
            if not q.is_zero:
                # Apply to P
                for j in range(m):
                    P[j, i] = P[j, i] - q * P[r, c]
                # Apply to U
                for j in range(n):
                    U[j, i] = U[j, i] - q * U[r, c]
        r += 1

    # return sympy matrices
    H = P.to_Matrix()
    Umat = U.to_Matrix()
    return H, Umat


def echelon_form(A, x, domain=None, mode: str = "pre"):
    """
    Compute the row echelon form of a matrix

    This method will yield an upper right triangular form either using
    pre oder post multiplication with a unimodular matrix.
    """
    M = A.copy()
    n, m = M.shape
    if domain is None:
        if M.free_symbols - {x}:
            domain = EX
        else:
            domain = QQ
    R = domain.poly_ring(x)

    # Convert input to DomainMatrix over R
    if isinstance(M, DomainMatrix):
        P = M if M.domain == R else M.convert_to(R)
    else:
        P = DomainMatrix.from_list(M.tolist(), domain=R).to_sparse()

    if mode == "pre":
        U = DomainMatrix.eye(n, R)

        # Eliminate row entries by pre-multiplication (row operations)
        r = 0
        for c in range(m):
            for i in range(r + 1, n):
                P, U = row_gcd(P, U, r, i, c)
            if not P[r, c].is_zero():
                r += 1

    elif mode == "post":
        U = DomainMatrix.eye(m, R)

        # Eliminate row entries by post-multiplication (col operations)
        c = m - 1
        for r in range(n - 1, -1, -1):
            for i in range(c - 1, -1, -1):
                P, U = col_gcd(P, U, c, i, r)
            if not P[r, c].is_zero():
                c -= 1

    else:
        raise ValueError(f"Mode '{mode}' not supported.")

    P_mat = P.to_Matrix()
    U_mat = U.to_Matrix()
    return P_mat, U_mat


def col_gcd(
    P: DomainMatrix, U: DomainMatrix, c: int, i: int, r: int
) -> tuple[DomainMatrix, DomainMatrix]:
    """
    Use the entry P[r,c] to zero the element P[r,i] using an unimodular right transform

    This will also set P[r,c] to the GCD of P[r,c] and P[r,i].
    """
    R = P.domain
    # pivot element
    a = P[r, c].element
    # element to zero
    b = P[r, i].element
    if not b:
        return P, U
    # Extended GCD: s*a + t*b = g
    s, t, g = R.gcdex(a, b)
    # Normalize g to be monic
    lc_g = g.LC
    s = R.quo(s, lc_g)
    t = R.quo(t, lc_g)
    g = R.quo(g, lc_g)

    # Compute a/g and b/g (exact division in the polynomial ring)
    v = a.quo(g)
    u = -b.quo(g)

    # 2x2 unimodular block T = [[s, u], [t, v]]
    T = DomainMatrix.eye(P.shape[1], R)
    T[c, c] = s
    T[c, i] = u
    T[i, c] = t
    T[i, i] = v
    P = P.matmul(T)
    U = U.matmul(T)
    return P, U


def row_gcd(
    P: DomainMatrix, U: DomainMatrix, r: int, i: int, c: int
) -> tuple[DomainMatrix, DomainMatrix]:
    """
    Use the entry P[r,c] to zero the element P[i,c] using an unimodular left transform

    This will also set P[r,c] to the GCD of P[r,c] and P[i,c].
    """
    R = P.domain
    # pivot element
    a = P[r, c].element
    # element to zero
    b = P[i, c].element
    if not b:
        return P, U
    # Extended GCD: s*a + t*b = g
    s, t, g = R.gcdex(a, b)
    # Normalize g to be monic
    # lc(g) is a nonzero constant in the field
    lc_g = g.LC
    s = R.quo(s, lc_g)
    t = R.quo(t, lc_g)
    g = R.quo(g, lc_g)

    # Compute a/g and b/g (exact division in the polynomial ring)
    v = a.quo(g)
    u = -b.quo(g)

    # 2x2 unimodular block T = [[s, t], [v, u]]
    T = DomainMatrix.eye(P.shape[0], R)
    T[r, r] = s
    T[r, i] = t
    T[i, r] = u
    T[i, i] = v
    P = T.matmul(P)
    U = T.matmul(U)
    return P, U


def row_swap(M: DomainMatrix, i: int, j: int):
    T = DomainMatrix.eye(M.shape[0], M.domain)
    T[i, i] = 0
    T[j, j] = 0
    T[i, j] = 1
    T[j, i] = 1
    return T.matmul(M)


def col_swap(M: DomainMatrix, i: int, j: int):
    T = DomainMatrix.eye(M.shape[1], M.domain)
    T[i, i] = 0
    T[j, j] = 0
    T[i, j] = 1
    T[j, i] = 1
    return M.matmul(T)


def row_add(M: DomainMatrix, U: DomainMatrix, r: int, i: int, c: Basic):
    """
    Add row r to row i after scaling it with c
    """
    T = DomainMatrix.eye(M.shape[0], M.domain)
    T[i, r] = M.domain.convert(c)
    return T.matmul(M), T.matmul(U)


def row_scale_constant(M: DomainMatrix, U: DomainMatrix, i: int, c: Basic):
    # scale by nonzero constant in the field
    if c == 0:
        raise ValueError("Scaling by zero is not allowed.")

    T = DomainMatrix.eye(M.shape[0], M.domain)
    T[i, i] = M.domain.convert(c)
    return T.matmul(M), T.matmul(U)


def col_scale_constant(M: DomainMatrix, i: int, c: Basic):
    # scale by nonzero constant in the field
    if c == 0:
        raise ValueError("Scaling by zero is not allowed.")

    T = DomainMatrix.eye(M.shape[1], M.domain)
    T[i, i] = M.domain.convert(c)
    return M.matmul(T)


def is_in_echelon_form(mat: Matrix):
    m, n = mat.shape
    for r in range(m):
        for c in range(r):
            if not mat[r, c].is_zero:
                return False
    return True


def is_in_row_hermite_form(H, x, domain=QQ):
    """
    Check whether a polynomial matrix H over F[x] (F a field) is in row Hermite normal form.

    Conditions checked:
      1) Zero rows (if any) are at the bottom.
      2) Each nonzero row has a pivot at its leftmost nonzero entry.
      3) Pivot columns strictly increase down the rows.
      4) Each pivot is monic.
      5) Entries to the left of the pivot in its row are zero.
      6) Entries below the pivot in its column are zero.
      7) Entries above the pivot in its column have degree < degree(pivot).

    Parameters
    ----------
    H : sympy.Matrix
        Matrix with polynomial entries (or expressions) in x.
    x : sympy.Symbol
        The polynomial indeterminate.
    domain : sympy Domain, optional
        Base field for coefficients (default QQ).

    Returns
    -------
    bool
        True if H satisfies the row Hermite normal form conditions, False otherwise.
    """
    m, n = H.shape

    # Convert to Poly objects
    def to_poly(a):
        if isinstance(a, Poly):
            if a.gens != (x,):
                a = Poly(a.as_expr(), x, domain=domain)
            else:
                a = a.set_domain(domain)
            return a
        return Poly(a, x, domain=domain)

    P = [[to_poly(H[i, j]) for j in range(n)] for i in range(m)]

    # Helper: polynomial degree (None for zero)
    def poly_deg(p):
        return None if p.is_zero else p.degree()

    pivot_cols = []
    zero_row_started = False

    for i in range(m):
        # Find pivot (leftmost nonzero) in row i
        pivot_j = None
        for j in range(n):
            if not P[i][j].is_zero:
                pivot_j = j
                break

        if pivot_j is None:
            # Zero row
            zero_row_started = True
            continue
        else:
            # If we saw a zero row earlier, nonzero row afterward violates HNF
            if zero_row_started:
                return False

        # Entries to the left of pivot must be zero
        for j in range(pivot_j):
            if not P[i][j].is_zero:
                return False

        pivot = P[i][pivot_j]
        # Pivot must be monic
        if pivot.LC() != domain.convert(1):
            return False

        # Pivot columns strictly increasing
        if pivot_cols and pivot_j <= pivot_cols[-1]:
            return False
        pivot_cols.append(pivot_j)

        # Check below-pivot zeros in the pivot column
        for k in range(i + 1, m):
            if not P[k][pivot_j].is_zero:
                return False

        # Check above-pivot reduction: degree(entry) < degree(pivot)
        dpiv = pivot.degree()
        for k in range(0, i):
            pk = P[k][pivot_j]
            if not pk.is_zero:
                dpk = pk.degree()
                if dpk >= dpiv:
                    return False

    return True


def column_reduced_form(
    mat: Matrix | DomainMatrix, sym: sp.Symbol, debug: bool = False
) -> tuple[Matrix | DomainMatrix, Matrix | DomainMatrix]:
    """
    Compute the column reduced form S of a matrix mat by using
    an unimodular right transformation :math:`M U = S`.

    Returns: Tuple(S, U)
    """
    if mat.rank() < min(*mat.shape):
        raise ValueError("Provided matrix has no full generic rank")

    if isinstance(mat, DomainMatrix):
        m = mat.copy()
    else:
        if sym not in mat.free_symbols:
            return mat, Matrix.eye(*mat.shape)
        m = DomainMatrix.from_Matrix(mat)
    u = DomainMatrix.eye(m.shape[1], m.domain)

    if not m.domain.is_PolynomialRing or sym not in m.domain.symbols:
        return m, u

    while not is_col_reduced(m, sym):
        # sort into decreasing column degrees
        cds = get_leading_column_degrees(m, sym)
        if sorted(cds, reverse=True) != cds:
            # indices for decreasing degrees (same as np.argsort(cds)[::-1])
            s_idxs = sorted(range(len(cds)), key=cds.__getitem__)[::-1]
            cds = [cds[i] for i in s_idxs]
            perm = sp.combinatorics.Permutation(s_idxs)
            p = sp.PermutationMatrix(perm).as_explicit().T
            p = DomainMatrix.from_list(p.tolist(), m.domain)
            m = m * p
            u = u * p

        # select pivot column index k by checking if column mh[k]
        # can be expressed as linear combination of columns mh[k+1:]
        mh = get_lccm(m, sym)
        for k in range(m.shape[1]):
            col = mh[:, k]
            sub = mh[:, k + 1 :]
            c_sym = sp.symbols(f"c_{k + 1}:{m.shape[1]}")
            c_sol = sp.linsolve((sub, col), *c_sym)
            if c_sol:
                # success, extract the coefficients
                triv_d = {c: 0 for c in c_sym}
                c_dict = {idx: 0 for idx in range(m.shape[1])}
                c_dict |= {
                    k + 1 + idx: cs.subs(triv_d) for idx, cs in enumerate(c_sol.args[0])
                }
                break
        else:
            raise ValueError(
                f"Could not express {k}th column as linear combination"
                f"of columns {k + 1} to {m.shape[1]}."
            )

        # eliminate kth column from mh
        rd = {}
        for i in range(m.shape[1]):
            rd[i] = {i: 1}
            if i != k:
                rd[i][k] = -c_dict[i] * sym ** (cds[k] - cds[i])
        r = DomainMatrix.from_dict_sympy(m.shape[1], m.shape[1], rd)

        # apply the transform
        m = m * r
        u = u * r

    if isinstance(mat, Matrix):
        return m.to_Matrix(), u.to_Matrix()
    return m, u



def column_reduce(m: DomainMatrix, max_iter: int = 100, verbose: bool = False,
                  with_inverse: bool = False):
    """
    Return (M U, U, cdegs) with M U column reduced.

    U is unimodular over K[d] (K = fraction field of K0): det U is a nonzero
    element of K0, i.e. a nonzero real constant.

    If ``with_inverse`` is set, the tuple (V, den) with U^-1 = V / den,
    V over K0[d] and den in K0, is appended. It is accumulated from the
    inverses of the elementary column operations and, thus, requires no
    division.
    """

    def _deg(p):
        return p.degree() if p else -1

    R = m.domain                               # K0[d]
    K0 = R.domain                              # QQ[E...]
    d = R.gens[0]
    rows, n = m.shape
    M = [list(r) for r in m.to_dense().rep.to_ddm()]
    U = [list(r) for r in DomainMatrix.eye(n, R).to_dense().rep.to_ddm()]
    V = [list(r) for r in DomainMatrix.eye(n, R).to_dense().rep.to_ddm()]
    den = K0.one
    for _ in range(max_iter):
        k = [max(_deg(M[i][j]) for i in range(rows)) for j in range(n)]
        lc = [[M[i][j].coeff(d**k[j]) if k[j] >= 0 else K0.zero for j in range(n)]
              for i in range(rows)]
        L = DomainMatrix(lc, (rows, n), K0)
        ns = L.nullspace()                     # fraction-free basis over K0
        if verbose:
            print("  k =", k, "max #terms in lccm:",
                  max(len(x.terms()) for r in lc for x in r if x), flush=True)
        if ns.shape[0] == 0:
            res = DomainMatrix(M, (rows, n), R), DomainMatrix(U, (n, n), R), k
            if with_inverse:
                res = res + ((DomainMatrix(V, (n, n), R), den),)
            return res
        a = ns.to_ddm()[0]
        js = max((j for j in range(n) if a[j]), key=lambda j: k[j])
        aj = R.ring.ground_new(a[js])

        # col_js <- a_js col_js + sum_j a_j d^(k_js - k_j) col_j
        for X, nr in ((M, rows), (U, n)):
            for i in range(nr):
                X[i][js] = aj * X[i][js]
        for j in range(n):
            if j == js or not a[j]:
                continue
            f = R.ring.ground_new(a[j]) * d**(k[js] - k[j])
            for X, nr in ((M, rows), (U, n)):
                for i in range(nr):
                    X[i][js] += f * X[i][j]

        # inverse: row_j <- a_js row_j - f_j row_js (j != js), den <- a_js den
        if with_inverse:
            for j in range(n):
                if j == js:
                    continue
                f = R.ring.ground_new(a[j]) * d**(k[js] - k[j]) if a[j] else R.zero
                V[j] = [aj * v - f * w for v, w in zip(V[j], V[js])]
            den = den * a[js]

        # remove the content (gcd over K0 of all coefficients) of column js
        g = K0.zero
        for X, nr in ((M, rows), (U, n)):
            for i in range(nr):
                for c in X[i][js].coeffs():
                    g = K0.gcd(g, c)
                    if g == K0.one:
                        break
        if g != K0.one and g:
            for X, nr in ((M, rows), (U, n)):
                for i in range(nr):
                    X[i][js] = X[i][js].quo_ground(g)
            if with_inverse:
                V[js] = [g * v for v in V[js]]
    raise RuntimeError("no convergence")


def random_poly_mat(n, m, order, c_min, c_max, p_gen):
    if isinstance(order, Iterable):
        assert len(order) == m
    else:
        order = [order] * m

    mat = sp.Matrix.zeros(n, m)
    for j in range(m):
        cd_max = order[j]
        # generate orders for all columns
        cds = [rd.randint(0, cd_max) for i in range(n)]
        if cd_max not in cds:
            # guarantee that the maximum degree is present
            cds[rd.randint(0, n - 1)] = cd_max
        for i in range(n):
            mat[i, j] = random_poly(p_gen, cds[i], c_min, c_max)
    return mat


def random_col_reduced_mat(m, n, coldeg_sum, c_min, c_max, p_gen):
    cds = random_partition_m_parts(coldeg_sum, n)
    mat = sp.Matrix.zeros(m, n)
    while mat.rank() < min(m, n):
        mat = random_poly_mat(m, n, cds, c_min, c_max, p_gen)
    mat, _ = column_reduced_form(mat, p_gen)
    return mat
