import logging
from functools import partial

import pytest
import sympy as sp
from sympy import Integer, Matrix, pprint, sqrt
from sympy.core.random import sample
from sympy.polys.matrices import DomainMatrix

from chimera.algos import (
    hcf_operators,
    augment_boundary_matrix,
    augmented_input_parametrisation,
    delay_echelon_transform,
    eliminate_delays,
    make_entire_vec,
    qpld, qpldv,
    get_shift_reduction_transform,
    reduce_matrix_shifts,
    solve_eq_system,
)
from chimera.poly import random_col_reduced_mat
from chimera.qpoly import ExpModCoefficient, QuasiPolynomialRing
from chimera.utils import (
    get_lccm,
    get_leading_column_degrees,
    is_generically_regular,
    get_matrix_terms,
    show_matrix_degree,
    show_matrix_degrees,
)
from tests.test_qpoly import sigma, s, qr

# debugging
lg = logging.getLogger("chimera.algos").setLevel(logging.DEBUG)

# generators
sigma = sp.Symbol("sigma", positive=True, real=True)
s = sp.Symbol("s")


def test_qpldv():
    # scalar case
    x = (-3 * s ** 2 / 94 + 17 * s / 94 + sp.Rational(70, 47)) / sigma ** (sp.log(2) / 4)
    y = -3 * s ** 3 + 29 * s ** 2 + 25 * s + 4

    # convert to domain system
    coeff_dom = sp.EX.poly_ring(s)
    qp_ring = QuasiPolynomialRing(coeff_dom, sigma).with_shifts_of(x, y)

    m = DomainMatrix.from_list([[y], [x]], qp_ring)
    qv, rv = qpldv(m, 1)
    qq = qv[0, 0]
    rq = rv[0, 0]

    pprint(qq.element.as_expr(), wrap_line=False)
    pprint(rq.element.as_expr(), wrap_line=False)

    test_r = m[1, 0] - qq * m[0, 0]
    err = (test_r - rq).element.as_expr().expand()
    # pprint(err, wrap_line=False)
    assert err == 0

    # check degrees of remainder
    assert rq.element.degmax() <= m[0, 0].element.degmax()
    assert rq.element.degree() <= m[0, 0].element.degree()

    assert qq.element.is_entire
    assert rq.element.is_entire


@pytest.mark.parametrize("a, b", [
    ([[2, 1], [1, 3]], [3, 5]),  # regular
    ([[0, 1], [0, 2]], [3, 6]),  # pivot not in the first column
    ([[1, 2, 0], [0, 0, 1]], [4, 5]),  # underdetermined, free variable
])
def test_solve_eq_system(a, b):
    a_mat = DomainMatrix([[sp.QQ(e) for e in row] for row in a], (len(a), len(a[0])), sp.QQ)
    b_vec = DomainMatrix([[sp.QQ(e)] for e in b], (len(b), 1), sp.QQ)
    x_num, den = solve_eq_system(a_mat, b_vec)
    assert a_mat * x_num == b_vec * den


def test_solve_eq_system_inconsistent():
    a_mat = DomainMatrix([[sp.QQ(1), sp.QQ(1)], [sp.QQ(2), sp.QQ(2)]], (2, 2), sp.QQ)
    b_vec = DomainMatrix([[sp.QQ(1)], [sp.QQ(3)]], (2, 1), sp.QQ)
    with pytest.raises(ValueError):
        solve_eq_system(a_mat, b_vec)


def test_solve_eq_system_qpoly():
    # monomial system as set up by qplde (leading terms)
    a = [[(s ** 2 - 2) * sigma ** sp.sqrt(3), s * sigma], [0, (s + 1) * sigma ** 2]]
    b = [[s * sigma ** sp.sqrt(5)], [3 * sigma ** 4]]
    qp_ring = QuasiPolynomialRing(sp.EX.poly_ring(s), sigma).with_shifts_of(
        *[e for row in a + b for e in row]
    )
    a_mat = DomainMatrix.from_list(a, qp_ring)
    b_vec = DomainMatrix.from_list(b, qp_ring)
    x_num, den = solve_eq_system(a_mat, b_vec)
    assert a_mat * x_num == b_vec * DomainMatrix([[den]], (1, 1), qp_ring)


@pytest.mark.parametrize("den", [
    s ** 2 * (s - 1),  # s^a part + simple root
    (s - 2) ** 2 * (s ** 2 + 1) * sigma ** sp.sqrt(2),  # multiple + complex roots, shift
])
def test_make_entire_vec(den):
    coeff_dom = sp.EX.poly_ring(s)

    nums = [
        s * sigma ** sp.sqrt(5) + 1,
        (s ** 2 + 2) * sigma + 3 * s,
        (2 * s + 1) * sigma ** sp.sqrt(5) - s * sigma ** (-sp.pi),
        # shares a factor with den: per-entry normalisation would alter its denominator
        s * (s - 2) * (s + 3) * sigma ** sp.sqrt(5),
        0,
    ]
    qp_ring = QuasiPolynomialRing(coeff_dom, sigma).with_shifts_of(*nums, den)
    num_vec = DomainMatrix.from_list([[n] for n in nums], qp_ring)
    den_q = qp_ring(den)

    e_vec, p_vec = make_entire_vec(num_vec, den_q)

    for num, e, p in zip(num_vec.flat(), e_vec.flat(), p_vec.flat()):
        # exact decomposition q = e + p
        assert not (e + p - num.quo_monom(den_q))
        assert e.is_entire

    # all entries share the reductions exp(tau*s) mod D: one set of atoms per delay
    atoms = set().union(*(p.as_expr().atoms(ExpModCoefficient) for p in p_vec.flat()))
    delays = {a.tau for a in atoms}
    deg_e = max((a.modulus.as_poly(s).degree() for a in atoms), default=0)
    assert len(atoms) <= len(delays) * deg_e


def test_get_shift_reduction_transform():
    coeff_dom = sp.EX.poly_ring(s)
    qp_ring = QuasiPolynomialRing(coeff_dom, sigma)

    # synthetic example for 2x3 case
    m = Matrix(
        [
            [
                -5 * sigma ** (sqrt(3))
                + 5 * (8 * s + 19) / sigma ** (sqrt(11))
                - 7 * (8 * s + 79) / sigma ** 3,
                3 * sigma ** (sqrt(3)) + 85 / sigma ** (sqrt(11)) - 70 / sigma ** 3,
                -3 * sigma ** (sqrt(3)) + 85 / sigma ** (sqrt(11)) - 378 / sigma ** 3,
            ],
            [
                sigma ** (sqrt(5)) * (-4 * s - 1)
                - 7 * (8 * s + 19) / sigma ** (sqrt(11))
                - 7 * (8 * s + 79) / sigma ** 3,
                -2 * sigma ** (sqrt(5)) - 119 / sigma ** (sqrt(11)) - 70 / sigma ** 3,
                -3 * sigma ** (sqrt(5)) - 119 / sigma ** (sqrt(11)) - 378 / sigma ** 3,
            ],
            [
                3 * sigma ** 3
                + 4 * (8 * s + 19) / sigma ** (sqrt(11))
                + 6 * (8 * s + 79) / sigma ** 3,
                4 * sigma ** 3 + 68 / sigma ** (sqrt(11)) + 60 / sigma ** 3,
                2 * sigma ** 3 + 68 / sigma ** (sqrt(11)) + 324 / sigma ** 3,
            ],
        ]
    )
    mq = qp_ring.from_matrix(m)
    mr, l_mat = get_shift_reduction_transform(mq)


def test_delay_echelon_transform():
    """
    The transformation is unit lower triangular (preserving the leading
    predictions of the rows) and yields a staircase form of the delays (up to
    a permutation of the rows), even if an LU decomposition of Q1 would
    require row swaps.
    """
    d_mat = Matrix([[4 * s - 1, s + 1, -5], [-1, -s - 4, -3], [3, 2 - 4 * s, -1]])
    q0_mat = Matrix([[-7, -9, 8], [3, 6, -8], [-6, 0, 4]])
    q1_mat = Matrix([[-9, -5, 0], [-10, 2, 9], [8, 6, -3]])
    tau_m = [sqrt(3), sqrt(5), 3]
    tau_p = [-sqrt(3), -sqrt(5), -3]
    assert q1_mat.to_DM().to_field()[:, ::-1].lu()[2], "LU should need a row swap"

    pred_mat = sp.Matrix.diag([sigma ** tau for tau in tau_m])
    delay_mat = sp.Matrix.diag([sigma ** tau for tau in tau_p])
    g_mat = pred_mat @ d_mat - q1_mat @ delay_mat @ q0_mat @ d_mat
    m = QuasiPolynomialRing(sp.QQ.poly_ring(s), sigma).from_matrix(g_mat)

    mt, t_mat = delay_echelon_transform(m)
    assert (t_mat * m - mt).is_zero_matrix

    # unit lower triangular
    t = t_mat.to_Matrix()
    n = t.shape[0]
    assert all(t[i, j] == (1 if i == j else 0) for i in range(n) for j in range(i, n))

    lat = m.domain.lattice

    def delays(mat, i):
        return {k for x in mat.to_ddm()[i] if x for k in x._numer
                if lat.compare(k, lat.zero) < 0}

    def lead(mat, i):
        return lat.max_key([x._lead_key() for x in mat.to_ddm()[i] if x])

    # staircase: the rows contain 3, 2 and 1 delays, the smallest delays first
    counts = sorted(len(delays(mt, i)) for i in range(n))
    assert counts == [1, 2, 3]
    nested = sorted((delays(mt, i) for i in range(n)), key=len)
    assert all(a <= b for a, b in zip(nested, nested[1:]))

    # leading predictions of the rows are preserved
    assert [lead(mt, i) for i in range(n)] == [lead(m, i) for i in range(n)]


def _generate_test_case(n, nm, np):
    """
    n: ODE state dimension
    nm: Negative transport systems cnt
    np: Positive transport systems cnt
    """
    # ODE
    d_mat = random_col_reduced_mat(nm, nm, n, -5, 5, s)
    n_mat = sp.Matrix.zeros(n, nm)

    # Coupling
    q0_mat = sp.Matrix.zeros(np, nm)
    while q0_mat.rank() < np:
        q0_mat = sp.randMatrix(np, nm, -10, 10)
    q1_mat = sp.Matrix.zeros(nm, np)
    while q1_mat.rank() < np:
        q1_mat = sp.randMatrix(nm, np, -10, 10)
    c_mat = sp.Matrix.zeros(np, n)

    # PDE
    tau_m = sorted([sp.sqrt(2 * s + 1) for s in sample(range(1, 6), nm)])
    tau_p = sorted([-sp.sqrt(2 * s + 1) for s in sample(range(1, 6), np)])[::-1]

    c = d_mat, n_mat, c_mat, q0_mat, q1_mat, tau_m, tau_p
    return c


def _run_reduction_test(case):
    print("----- Running reduction test ------")
    print(f" case = {case}")
    print("-----------------------------------")

    (d_mat, n_mat, c_mat, q0_mat, q1_mat, tau_m, tau_p) = case

    assert q0_mat.rank() == q1_mat.rank() == len(tau_p)

    pred_mat = sp.Matrix.diag([sigma ** tau for tau in tau_m])
    delay_mat = sp.Matrix.diag([sigma ** tau for tau in tau_p])

    des_state_dim = (sp.Add(*tau_m) - sp.Add(*tau_p)).simplify()
    print(f"System predictions: {tau_m} ({[sp.N(t) for t in tau_m]})")
    print(f"System delays: {tau_p} ({[sp.N(t) for t in tau_p]})")
    print(
        f"Original state dimensions {[(tm - tp, sp.N(tm - tp)) for tm, tp in zip(tau_m, tau_p)]}"
    )
    print(f"Original full state dim: {des_state_dim} ({des_state_dim.evalf()})")

    print("G Matrix:")
    h_mat = q0_mat @ d_mat + c_mat @ n_mat
    m = pred_mat @ d_mat - q1_mat @ delay_mat @ h_mat
    print(sp.python(m))
    # sp.pprint(m, wrap_line=False)

    # convert to domain system
    coeff_dom = sp.QQ.poly_ring(s)
    qp_ring = QuasiPolynomialRing(coeff_dom, sigma)
    m = qp_ring.from_matrix(m)
    qp_ring = m.domain
    show_matrix_degree(m)
    show_matrix_degrees(m)

    (_, l_cd), (_, t_cd) = get_matrix_terms(m, sigma)
    cds = l_cd - t_cd
    cd = [max(cds[:, c]) for c in range(cds.shape[1])]
    print("Initial Column degrees:")
    sp.pprint(cd)
    sp.pprint([c.as_expr().evalf() for c in cd])
    init_state_dim = sum(cd)
    print(f"Initial state dimension: {init_state_dim} ({init_state_dim.evalf()})")

    # the actual function call (no preliminary transformations required)
    mrg, lg = reduce_matrix_shifts(m)
    assert (lg * m - mrg).is_zero_matrix
    # sp.pprint(lg.to_Matrix())

    print("Reduction results:")
    show_matrix_degree(mrg)
    show_matrix_degrees(mrg)

    print("Checking results:")
    # 1) all elements should have same degrees in each column
    (_, l_cd), (_, t_cd) = get_matrix_terms(mrg, sigma)
    cds = l_cd - t_cd
    cd = [max([cds[r, c] for r in range(cds.shape[0])]) for c in range(cds.shape[1])]
    print("New column degrees:")
    sp.pprint(cd)
    new_state_dim = sum(cd)
    print(f"New state dimension {new_state_dim} ({new_state_dim.evalf()})")
    dim_err = new_state_dim - des_state_dim
    print(f"dimension error: {dim_err} ({dim_err.evalf()})")
    assert dim_err <= 0

    # 2) leading coefficient matrices wrt s and sigma must commute and have full rank
    lcms = get_lccm(mrg, s)
    lcme = get_lccm(mrg, sigma)
    lcmse = get_lccm(lcms, sigma)
    lcmes = get_lccm(lcme, s)
    assert lcmes == lcmse
    assert lcmes.rank() == m.shape[0]


# Reduction cases taking more than about 10 s; they are only run with
# --runslow (see conftest.py), as are all random cases. Cases are referenced
# by their ids.
SLOW_CASES = {"2x2-5", "3x2-1", "3x2-2", "3x3-4", "4x4-1"}


def _case(case, case_id, slow=None):
    """
    Reduction test case as pytest parameter, marked slow if listed.

    ``case`` is either the case tuple or a callable creating it (random cases,
    which are thus only generated when the test is run).
    """
    slow = case_id in SLOW_CASES or "random" in case_id if slow is None else slow
    return pytest.param(case, id=case_id, marks=[pytest.mark.slow] if slow else [])


def _cases_2x2():
    print("2 x 2 cases:")
    cs = []

    if 1:
        case = (
            Matrix([[5, 1], [-(s ** 2) + s + 4, -3]]),
            Matrix([[0, 0], [0, 0]]),
            Matrix([[0, 0], [0, 0]]),
            Matrix([[-3, -1], [1, 8]]),
            Matrix([[4, -8], [1, 10]]),
            [sqrt(3), 3],
            [-sqrt(5), -sqrt(11)],
        )
        cs.append(_case(case, "2x2-1"))
        case = (
            Matrix([[-s, -3], [3 * s, 4 * s + 4]]),
            Matrix([[0, 0], [0, 0]]),
            Matrix([[0, 0], [0, 0]]),
            Matrix([[-3, -8], [4, 9]]),
            Matrix([[10, 8], [5, 5]]),
            [sqrt(5), sqrt(11)],
            [-sqrt(5), -sqrt(11)],
        )
        cs.append(_case(case, "2x2-2"))
        case = (
            Matrix([[4 - s, -3], [4, -5]]),
            Matrix([[0, 0]]),
            Matrix([[0], [0]]),
            Matrix([[2, -7], [10, 3]]),
            Matrix([[1, 9], [-4, -3]]),
            [sqrt(5), 3],
            [-sqrt(7), -sqrt(11)],
        )
        cs.append(_case(case, "2x2-3"))
        case = (
            Matrix([[3 - 3 * s, -4], [-3 * s, 4]]),
            Matrix([[0, 0]]),
            Matrix([[0], [0]]),
            Matrix([[0, -1], [-10, -4]]),
            Matrix([[9, -10], [10, 8]]),
            [sqrt(7), sp.Integer(3)],
            [-sqrt(5), -sp.Integer(3)],
        )
        cs.append(_case(case, "2x2-4"))
    if 1:
        # pathological case: Due to the nearly similar predictions,
        # this will need several internal steps to reduce one entry
        case = (
            Matrix([[-4, -5 * s ** 2 + 5 * s - 3], [-5 * s - 3, -4 * s ** 2 + s + 2]]),
            Matrix([[0, 0], [0, 0], [0, 0]]),
            Matrix([[0, 0, 0], [0, 0, 0]]),
            Matrix([[-1, 5], [-3, 0]]),
            Matrix([[5, 2], [0, 3]]),
            [sqrt(159), sqrt(163)],
            [-sqrt(15), -sqrt(67)],
        )
        cs.append(_case(case, "2x2-5"))

    # add some random ones, too
    for d in range(1, 2):
        for k in range(3):
            cs.append(_case(partial(_generate_test_case, d, 2, 2), f"2x2-random-{len(cs) + 1}"))

    return cs


@pytest.mark.parametrize("case", _cases_2x2())
def test_reduce_matrix_shifts_2x2(case):
    _run_reduction_test(case() if callable(case) else case)


def _cases_3x2():
    print("3 x 2 cases:")
    cs = []
    if 1:
        case = (
            Matrix([
                [5 * s + 2, 4 - 3 * s, 1],
                [-4, 4 * s + 2, -3],
                [2 * s + 5, -5, 4]
            ]), Matrix([
            [0, 0, 0],
            [0, 0, 0]
        ]), Matrix([
            [0, 0],
            [0, 0]
        ]), Matrix([
            [0, -10, -6],
            [5, -3, -6]
        ]), Matrix([
            [-1, -1],
            [-3, 7],
            [-10, 8]
        ]), [sqrt(5), sqrt(7), 3], [-sqrt(5), -3]
        )
        cs.append(_case(case, "3x2-1"))

        case = (Matrix([
            [2, -3, -4],
            [-4, 3, -4],
            [3 - 4 * s, -3, 5]]), Matrix([[0, 0, 0]]), Matrix([
            [0],
            [0]]), Matrix([
            [-6, -2, 5],
            [-7, 1, -7]]), Matrix([
            [-6, -5],
            [7, -6],
            [-2, 4]]), [sqrt(5), sqrt(7), 3], [-sqrt(5), -sqrt(11)])
        cs.append(_case(case, "3x2-2"))

        case = (Matrix([
            [5 - 2 * s, -2, 4],
            [2 * s - 4, 5, 3],
            [-1, -5, 3]]), Matrix([[0, 0, 0]]), Matrix([
            [0],
            [0]]), Matrix([
            [-3, 10, -7],
            [-3, -4, 0]]), Matrix([
            [-4, 3],
            [10, -6],
            [-1, -6]]), [sqrt(7), 3, sqrt(11)], [-3, -sqrt(11)])
        cs.append(_case(case, "3x2-3"))
    if 0:
        # this one takes particularly long
        case = (
            Matrix([[1, 3 * s + 2, -4], [5, -2, -2], [-5, 4 - s, 2]]),
            Matrix([[0, 0, 0]]),
            Matrix([[0], [0]]),
            Matrix([[6, 3, 10], [-10, -5, -4]]),
            Matrix([[5, 7], [10, -8], [5, 1]]),
            [sqrt(5), sqrt(7), sqrt(11)],
            [-sqrt(5), -3],
        )
        cs.append(_case(case, "3x2-4"))

    for k in range(2):
        cs.append(_case(partial(_generate_test_case, 1, 3, 2), f"3x2-random-{len(cs) + 1}"))
        cs.append(_case(partial(_generate_test_case, 2, 3, 2), f"3x2-random-{len(cs) + 1}"))

    return cs


@pytest.mark.parametrize("case", _cases_3x2())
def test_reduce_matrix_shifts_3x2(case):
    _run_reduction_test(case() if callable(case) else case)


def _cases_3x3():
    print("3 x 3 cases:")
    cs = []
    if 1:
        # DomainError("Cannot compute half extended GCD over %s" % K)
        case = (Matrix([
            [-2 * s ** 2 + s + 5, -4 * s - 3, s + 5],
            [-5 * s ** 6 + 5 * s ** 5 - 4 * s ** 4 + 3 * s ** 3 + 2 * s ** 2 - s, -4 * s - 1, -1],
            [-1, 1 - s, 5 * s - 5]]), Matrix([
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]]), Matrix([
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0]]), Matrix([
            [10, -1, 0],
            [-7, -1, 9],
            [-10, -10, 5]]), Matrix([
            [-9, -5, 2],
            [-10, 2, 9],
            [8, 6, -3]]), [sqrt(3), sqrt(5), 3], [-sqrt(3), -sqrt(5), -3])
        cs.append(_case(case, "3x3-1"))

        case = (
            Matrix([[4 * s - 1, s + 1, -5], [-1, -s - 4, -3], [3, 2 - 4 * s, -1]]),
            Matrix([[0, 0, 0], [0, 0, 0]]),
            Matrix([[0, 0], [0, 0], [0, 0]]),
            Matrix([[-7, -9, 8], [3, 6, -8], [-6, 0, 4]]),
            Matrix([[3, 7, 2], [4, -3, -2], [2, 0, 2]]),
            [sqrt(5), sqrt(7), Integer(3)],
            [-sqrt(3), -sqrt(7), -Integer(3)],
        )
        cs.append(_case(case, "3x3-2"))

        case = (
            Matrix(
                [[-5, 3, 4], [-1, 4, -3 * s ** 2 + s - 2], [2, -3, -3 * s ** 2 + 5 * s - 4]]
            ),
            Matrix([[0, 0, 0], [0, 0, 0]]),
            Matrix([[0, 0], [0, 0], [0, 0]]),
            Matrix([[6, 6, 10], [1, -4, 7], [-1, -1, 8]]),
            Matrix([[-1, 4, 10], [5, -5, 2], [-4, 1, 5]]),
            [sqrt(3), sqrt(7), 3],
            [-sqrt(3), -3, -sqrt(11)],
        )
        cs.append(_case(case, "3x3-3"))
        case = (
            Matrix([[-3, -1, -2], [1, -5, 3 * s + 4], [-5, 2, 5 - s]]),
            Matrix([[0, 0, 0]]),
            Matrix([[0], [0], [0]]),
            Matrix([[5, -2, -5], [8, 0, -5], [3, -5, -2]]),
            Matrix([[3, 1, -10], [-6, -4, 3], [-5, -9, -4]]),
            [sqrt(3), sqrt(7), 3],
            [-sqrt(5), -sqrt(7), -sqrt(11)],
        )
        cs.append(_case(case, "3x3-4"))
        # highest degree wrt s not in highest coeff wrt sigma in orig G mat
        case = (
            Matrix([[-4, 2, 5], [-3, 4, 1], [5 * s + 3, -4, 1]]),
            Matrix([[0, 0, 0]]),
            Matrix([[0], [0], [0]]),
            Matrix([[9, 1, 10], [-4, -2, 1], [5, 0, -10]]),
            Matrix([[4, -4, 10], [2, 0, -10], [1, -8, 7]]),
            [sqrt(3), sqrt(7), sqrt(21)],
            [-sqrt(7), -sqrt(13), -sqrt(19)],
        )
        cs.append(_case(case, "3x3-5"))
        case = (
            Matrix([[-5, 5, -4], [-2, 5, -4], [-4, -2, -5]]),
            Matrix([[0, 0, 0]]),
            Matrix([[0], [0], [0]]),
            Matrix([[1, 1, -6], [-1, -2, 1], [1, 4, -5]]),
            Matrix([[0, -7, 5], [4, -7, 7], [3, 7, -4]]),
            [sqrt(5), sqrt(7), sqrt(11)],
            [-sqrt(5), -3, -sqrt(11)],
        )
        cs.append(_case(case, "3x3-6"))
        case = (
            Matrix([[-4, 2 * s - 5, -5], [-3, -3, -5], [-5, -2, -3]]),
            Matrix([[0, 0, 0]]),
            Matrix([[0], [0], [0]]),
            Matrix([[-1, 2, 2], [-2, 10, -10], [-8, 10, 1]]),
            Matrix([[6, 6, -5], [-9, 8, -10], [8, -4, -7]]),
            [sqrt(5), sqrt(7), sqrt(11)],
            [-sqrt(5), -3, -sqrt(11)],
        )
        cs.append(_case(case, "3x3-7"))
        case = (
            Matrix([[-4, -4, 4], [-5, 3, 5 * s - 2], [-3, 2, 2]]),
            Matrix([[0, 0, 0]]),
            Matrix([[0], [0], [0]]),
            Matrix([[-1, -10, -8], [2, -6, 5], [1, -5, 7]]),
            Matrix([[-7, 6, -5], [9, -5, 1], [1, 10, 9]]),
            [sqrt(3), sqrt(7), 3],
            [-sqrt(5), -sqrt(7), -sqrt(11)],
        )
        cs.append(_case(case, "3x3-8"))
        # Q1 with a zero on top of the column of the largest delay: an LU
        # decomposition of Q1 would require a row swap (see
        # test_delay_echelon_transform)
        case = (
            Matrix([[4 * s - 1, s + 1, -5], [-1, -s - 4, -3], [3, 2 - 4 * s, -1]]),
            Matrix([[0, 0, 0], [0, 0, 0]]),
            Matrix([[0, 0], [0, 0], [0, 0]]),
            Matrix([[-7, -9, 8], [3, 6, -8], [-6, 0, 4]]),
            Matrix([[-9, -5, 0], [-10, 2, 9], [8, 6, -3]]),
            [sqrt(3), sqrt(5), 3],
            [-sqrt(3), -sqrt(5), -3],
        )
        cs.append(_case(case, "3x3-9"))

    for k in range(10):
        cs.append(_case(partial(_generate_test_case, 8, 3, 3), f"3x3-random-{len(cs) + 1}"))

    return cs


@pytest.mark.parametrize("case", _cases_3x3())
def test_reduce_matrix_shifts_3x3(case):
    _run_reduction_test(case() if callable(case) else case)


def _cases_4x4():
    print("4 x 4 cases:")
    cs = []

    if 1:
        # failed dim check
        case = (
            Matrix([
                [-4, -4, 4, -5],
                [2 * s + 1, 5, -5, 2],
                [4 * s ** 2 + 5 * s, 5, 2, 4],
                [-4 * s ** 3 + 4 * s ** 2 - 5 * s + 3, 5, 2, 2]
            ]), Matrix([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0]
        ]), Matrix([
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ]), Matrix([
            [10, -8, -10, 6],
            [2, -4, 4, 4],
            [8, 2, 10, -2],
            [-4, -10, 7, 5]
        ]), Matrix([
            [-3, -1, -1, 0],
            [1, 10, 10, 7],
            [9, -5, 1, -4],
            [5, 2, -8, -5]
        ]), [sqrt(5), sqrt(7), 3, sqrt(11)], [-sqrt(3), -sqrt(5), -sqrt(7), -sqrt(11)]
        )
        cs.append(_case(case, "4x4-1"))

        # failed dim check
        case = (
            Matrix([
                [-2 * s ** 2 + s + 5, -4 * s - 3, s + 5],
                [
                    -5 * s ** 6 + 5 * s ** 5 - 4 * s ** 4 + 3 * s ** 3 + 2 * s ** 2 - s,
                    -4 * s - 1,
                    -1
                ],
                [-1, 1 - s, 5 * s - 5]
            ]), Matrix([
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ]), Matrix([
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0]
        ]), Matrix([
            [10, -1, 0],
            [-7, -1, 9],
            [-10, -10, 5]
        ]), Matrix([
            [-9, -5, 2],
            [-10, 2, 9],
            [8, 6, -3]
        ]), [sqrt(3), sqrt(5), 3], [-sqrt(3), -sqrt(5), -3]
        )
        cs.append(_case(case, "4x4-2"))

        # seems to be stuck in first qpldv call
        case = (
            Matrix([
                [-2 * s ** 2 + s + 5, -4 * s - 3, s + 5],
                [
                    -5 * s ** 6 + 5 * s ** 5 - 4 * s ** 4 + 3 * s ** 3 + 2 * s ** 2 - s,
                    -4 * s - 1,
                    -1
                ],
                [-1, 1 - s, 5 * s - 5]
            ]), Matrix([
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ]), Matrix([
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0]
        ]), Matrix([
            [10, -1, 0],
            [-7, -1, 9],
            [-10, -10, 5]
        ]), Matrix([
            [-9, -5, 2],
            [-10, 2, 9],
            [8, 6, -3]
        ]), [sqrt(3), sqrt(5), 3], [-sqrt(3), -sqrt(5), -3]
        )
        cs.append(_case(case, "4x4-3"))

        case = (
            Matrix(
                [[-5, -5, -3, -3], [-5, -5, 4, -1], [-4, -1, 2, 1], [-5, -5, -3, 2]]
            ),
            Matrix(0, 4, []),
            Matrix(4, 0, []),
            Matrix([[2, 9, -8, 9], [1, -6, 9, 0], [-1, 3, -4, 8], [-9, -6, 10, 1]]),
            Matrix([[7, -4, 4, -2], [6, 9, 8, 7], [6, -5, -10, 10], [-2, -10, -10, 3]]),
            [sqrt(3), sqrt(5), sqrt(7), sqrt(11)],
            [-sqrt(5), -sqrt(7), -3, -sqrt(11)],
        )
        cs.append(_case(case, "4x4-4"))

    for k in range(1, 10):
        cs.append(_case(partial(_generate_test_case, k, 4, 4), f"4x4-random-{len(cs) + 1}"))

    return cs


@pytest.mark.parametrize("case", _cases_4x4())
def test_reduce_matrix_shifts_4x4(case):
    _run_reduction_test(case() if callable(case) else case)


_QPLD_X = [
    3 * sigma ** sp.sqrt(5) + 1 * sigma + 5,
    5 + 2 * sigma ** (-2 * sp.pi),
    3 * sigma ** sp.sqrt(5) + 1 * sigma + 5 + 5 + 2 * sigma ** (-2 * sp.pi),
    (-3 * s ** 2 / 94 + 17 * s / 94 + sp.Rational(70, 47)) / sigma ** (sp.log(2) / 4),
    s * sigma ** sp.sqrt(5) + 1,
    (3 * s + 2 * s ** 2) * sigma ** sp.sqrt(5) + (s ** 2 + 2 * s) * sigma + 2 * s + 1,
    5 * s + (s + sp.Rational(1, 2)) * sigma ** (-2 * sp.pi),
    (3 * s + 2 * s ** 2) * sigma ** sp.sqrt(5)
    + (s ** 2 + 2 * s) * sigma
    + 2 * s
    + 1
    + 5 * s
    + (2 * s + 1) * sigma ** (-2 * sp.pi),
]

_QPLD_Y = [
    3 * sigma ** sp.sqrt(3) + 1 * sigma + 5,
    5 + 2 * sigma ** (-sp.pi),
    3 * sigma ** sp.sqrt(3) + 1 * sigma + 5 + 5 + 2 * sigma ** (-sp.pi),
    -3 * s ** 3 + 29 * s ** 2 + 25 * s + 4,
    (s ** 2 - 2) * sigma ** sp.sqrt(3) + 4,
    (3 * s ** 4 + 2 * s ** 2) * sigma ** sp.sqrt(2)
    + (s ** 2 + 2 * s) * sigma
    + 2 * s
    + 1,
    5 * s + s * (s + 1) * (s - 4) * sigma ** (-sp.pi),
    (3 * s + 2 * s ** 3) * sigma ** sp.sqrt(2)
    + (s ** 2 + 2 * s) * sigma
    + 2 * s
    + 1
    + 5 * s
    + (2 * s ** 2 + 1) * sigma ** (-sp.pi),
]

# division cases taking more than a few seconds (only run with --runslow)
QPLD_SLOW = {6, 8}


@pytest.mark.parametrize("x, y", [
    pytest.param(x, y, id=f"qpld-{k}",
                 marks=[pytest.mark.slow] if k in QPLD_SLOW else [])
    for k, (x, y) in enumerate(zip(_QPLD_X, _QPLD_Y), 1)
])
def test_qpld(x, y):
    print(f"Dividing")
    pprint(x, wrap_line=False)
    print(f"by")
    pprint(y, wrap_line=False)

    qr = QuasiPolynomialRing(sp.EX.poly_ring(s), sigma).with_shifts_of(x, y)
    xp = qr(x)
    yp = qr(y)
    qp, rp = qpld(xp, yp)
    q = qp.as_expr()
    r = rp.as_expr()

    print(f"Quotient:")
    pprint(q, wrap_line=False)
    print(f"Remainder:")
    pprint(r, wrap_line=False)

    # check degrees of remainder
    assert rp.is_entire
    assert rp.degmax() <= yp.degmax()
    assert rp.degree() <= yp.degree()

    # check quotient
    assert qp.is_entire

    # check consistency
    err = xp - qp * yp - rp
    print(f"error: {err}")
    assert err.is_zero


def _run_delay_elimination_test(case):
    """
    Eliminate the delays of the input parametrisation G of a reduction test
    case by the output transformation from the augmented boundary matrix and
    check that G R^-1 is delay-free and column reduced.
    """
    d_mat, n_mat, c_mat, q0_mat, q1_mat, tau_m, tau_p = case
    n, n_pos = d_mat.shape[0], q0_mat.shape[0]

    # delays (negative exponents tau_p) in ascending order, i.e. a consistent
    # permutation of the plus states
    order = sorted(range(n_pos), key=lambda i: -tau_p[i])
    q0_mat, c_mat, q1_mat = q0_mat[order, :], c_mat[order, :], q1_mat[:, order]
    tau_p = [tau_p[i] for i in order]

    pred_mat = sp.diag(*[sigma ** t for t in tau_m])
    delay_mat = sp.diag(*[sigma ** t for t in tau_p])
    h_mat = (q0_mat @ d_mat + c_mat @ n_mat).expand()
    g_mat = (pred_mat @ d_mat - q1_mat @ delay_mat @ h_mat).expand()

    P = sp.QQ[s]
    g_q = QuasiPolynomialRing(P, sigma).from_matrix(g_mat)
    Q = g_q.domain
    w, _, dstar = augment_boundary_matrix(
        d_mat.to_DM(P), h_mat.to_DM(P), q0_mat.to_DM(sp.QQ), delay_mat.to_DM(Q))
    w_bar, _, r_inv = eliminate_delays(w, dstar, forward=False)
    dom = r_inv.domain
    L, zero = dom.lattice, dom.zero_key

    # Delta* W = W_bar R, R^-1 only contains predictions
    assert (dstar.convert_to(dom) * w.convert_to(dom) * r_inv - w_bar).is_zero_matrix
    assert all(L.compare(e._trail_key(), zero) >= 0 for e in r_inv.to_dense().flat() if e)

    # G R^-1 is delay-free
    gt = g_q.convert_to(dom) * r_inv
    assert all(L.compare(e._trail_key(), zero) >= 0 for e in gt.to_dense().flat() if e)

    # ... and column reduced w.r.t. d with the column degree sum of D
    assert is_generically_regular(get_lccm(gt, s))
    cdegs_d = [max(sp.degree(e, s) for e in d_mat[:, j] if e != 0) for j in range(n)]
    assert sum(get_leading_column_degrees(gt, s)) == sum(cdegs_d)


# Delay elimination cases not finishing within a minute: shift lattices of
# rank 3 to 5 with moduli without rational roots yield 12 to 24 opaque
# generators, over which the column reduction (R_3) is expensive.
DELAY_SLOW_CASES = {"3x3-1", "4x4-1", "4x4-2", "4x4-3"}


def _cases_delay_elimination():
    """ Reduction test cases with own slow marks (random ones are slow). """
    cs = []
    for p in _cases_2x2() + _cases_3x2() + _cases_3x3() + _cases_4x4():
        slow = p.id in DELAY_SLOW_CASES or "random" in p.id
        cs.append(pytest.param(*p.values, id=p.id,
                               marks=[pytest.mark.slow] if slow else []))
    return cs


@pytest.mark.parametrize("case", _cases_delay_elimination())
def test_eliminate_delays(case):
    _run_delay_elimination_test(case() if callable(case) else case)


def _augmented_parametrisation(case):
    """ Original and augmented input parametrisation of a test case. """
    d_mat, n_mat, c_mat, q0_mat, q1_mat, tau_m, tau_p = case
    pred_mat = sp.diag(*[sigma ** t for t in tau_m])
    delay_mat = sp.diag(*[sigma ** t for t in tau_p])
    h_mat = (q0_mat @ d_mat + c_mat @ n_mat).expand()
    g_mat = (pred_mat @ d_mat - q1_mat @ delay_mat @ h_mat).expand()

    P = sp.QQ[s]
    Q = QuasiPolynomialRing(P, sigma).with_shifts(list(tau_m) + list(tau_p))
    g_a, q1_star = augmented_input_parametrisation(
        pred_mat.to_DM(Q), d_mat.to_DM(P), h_mat.to_DM(P),
        q0_mat.to_DM(sp.QQ), q1_mat.to_DM(sp.QQ), delay_mat.to_DM(Q))
    return g_mat, g_a, q1_star, pred_mat, delay_mat, h_mat


def _run_augmented_input_test(case):
    """
    Reduce the augmented input parametrisation G_a, in which no parts of the
    system are dropped, and check that the input transformation only contains
    predictions while the homogenised matrix has the full shift dimension
    sum(tau-) + sum(tau+).
    """
    d_mat, n_mat, c_mat, q0_mat, q1_mat, tau_m, tau_p = case
    n, n_pos = d_mat.shape[0], q0_mat.shape[0]
    g_mat, g_a, q1_star, pred_mat, delay_mat, h_mat = _augmented_parametrisation(case)

    # Q1* is regular and u_bar = u - (Q1* - [0 Q1]) x* with
    # x* = [Q0^perp x-(0); x+(1)] = [Q0^perp D; Delta H] y
    q1_star = q1_star.to_Matrix()
    assert q1_star.det() != 0
    if n > n_pos:
        q0_anh = sp.Matrix.hstack(*q0_mat.nullspace()).T.rref()[0]
    else:
        q0_anh = sp.zeros(0, n)
    x_star = sp.Matrix.vstack(q0_anh @ d_mat, delay_mat @ h_mat)
    feedback = q1_star - sp.Matrix.hstack(sp.zeros(n, n - n_pos), q1_mat)
    err = (g_mat - g_a.to_Matrix() - feedback @ x_star).expand()
    assert err.applyfunc(sp.powsimp).is_zero_matrix

    # reduction: no input delays, homogenised with the full dimension
    red, l_mat = reduce_matrix_shifts(g_a)
    assert (l_mat * g_a.convert_to(l_mat.domain) - red).is_zero_matrix
    L, zero = l_mat.domain.lattice, l_mat.domain.zero_key
    assert all(L.compare(e._trail_key(), zero) >= 0 for e in l_mat.to_dense().flat() if e)

    lcm_ds = get_lccm(get_lccm(red, s), sigma)
    lcm_sd = get_lccm(get_lccm(red, sigma), s)
    assert lcm_ds == lcm_sd
    assert lcm_ds.rank() == n

    (_, l_cd), (_, t_cd) = get_matrix_terms(red, sigma)
    cds = l_cd - t_cd
    cdeg = [max(cds[r, c] for r in range(n)) for c in range(n)]
    full = sp.Add(*tau_m) - sp.Add(*tau_p)
    assert sp.simplify(sp.Add(*cdeg) - full) == 0


def _rank_deficient_q1(case):
    """ Variant of a case whose Q1 drops parts of the plus system. """
    d_mat, n_mat, c_mat, q0_mat, q1_mat, tau_m, tau_p = case
    q1_mat = q1_mat.copy()
    q1_mat[:, -1] = q1_mat[:, :-1] @ sp.ones(q1_mat.shape[1] - 1, 1)
    assert q1_mat.rank() < q1_mat.shape[1]
    return d_mat, n_mat, c_mat, q0_mat, q1_mat, tau_m, tau_p


# Augmented input parametrisation cases taking more than about 10 s (the
# same ones as for the reduction of the original parametrisation)
AUGMENTED_SLOW_CASES = {"2x2-5", "3x2-2", "4x4-1"}
# cases with a rank deficient Q1 (derived from the ones with n+ >= 2)
RANK_DEFICIENT_Q1_CASES = ("2x2-1", "3x2-3", "3x3-6")


def _cases_augmented_input():
    """ All reduction cases (own slow marks) and rank deficient variants. """
    cs = []
    for p in _cases_2x2() + _cases_3x2() + _cases_3x3() + _cases_4x4():
        slow = p.id in AUGMENTED_SLOW_CASES or "random" in p.id
        marks = [pytest.mark.slow] if slow else []
        cs.append(pytest.param(*p.values, id=p.id, marks=marks))
        if p.id in RANK_DEFICIENT_Q1_CASES:
            cid = f"{p.id}-rkq1"
            marks = [pytest.mark.slow] if cid in AUGMENTED_SLOW_CASES else []
            cs.append(pytest.param(_rank_deficient_q1(p.values[0]), id=cid, marks=marks))
    return cs


@pytest.mark.parametrize("case", _cases_augmented_input())
def test_augmented_input_parametrisation(case):
    _run_augmented_input_test(case() if callable(case) else case)


def _run_hcf_operators_test(case):
    """
    Compute the HCF operators from the reduced augmented parametrisation and
    check the decomposition L G diag(sigma^-c) = Ghat M + A + A* diag(d^kappa).
    """
    n = case[0].shape[0]
    _, g_a, *_ = _augmented_parametrisation(case)
    red, l_mat = reduce_matrix_shifts(g_a)
    h = hcf_operators(red, l_mat)
    dom = h.distributed.domain
    L, zero = dom.lattice, dom.zero_key

    # shifted = L G diag(sigma^-c_j), every column starts at the shift 0
    sh = h.shifted.convert_to(dom).to_ddm()
    rd = red.convert_to(dom).to_ddm()
    for j in range(n):
        mono = dom.dtype(dom, {dom.key(-h.col_shifts[j]): dom.domain.one})
        assert all(sh[i][j] == rd[i][j] * mono for i in range(n))
        assert L.min_key([sh[i][j]._trail_key() for i in range(n) if sh[i][j]]) == zero

    # exact decomposition with a regular LCCM
    assert (h.recompose() - h.shifted.convert_to(dom)).is_zero_matrix
    assert h.lccm.rank() == n

    # lumped part: polynomials of degree < kappa_j
    lump = h.lumped.to_ddm()
    for i in range(n):
        for j in range(n):
            assert not lump[i][j] or lump[i][j].degree() < h.kappa[j]

    # distributed part: entire, proper, shifts in [0, tau_hat_j] and strictly
    # proper at tau_hat_j
    dist = h.distributed.to_ddm()
    for i in range(n):
        for j in range(n):
            e = dist[i][j]
            if not e:
                continue
            top = dom.key(h.tau_hat[j])
            assert e.is_entire
            assert L.compare(e._trail_key(), zero) >= 0
            assert L.compare(e._lead_key(), top) <= 0
            degs = {k: c.degree() - e._denom.degree() for k, c in e._numer.items()}
            assert max(degs.values()) <= 0
            assert degs.get(top, -1) < 0

    # no input delays
    assert all(L.compare(e._trail_key(), zero) >= 0
               for e in h.input_trafo.convert_to(dom).to_dense().flat() if e)


# HCF operator cases taking more than about 10 s, mainly due to the numerical
# check whether the distributed parts are entire (many generators)
HCF_SLOW_CASES = AUGMENTED_SLOW_CASES | {"3x2-1", "3x3-3"}


def _cases_hcf_operators():
    """ Cases of the augmented parametrisation with own slow marks. """
    cs = []
    for p in _cases_augmented_input():
        slow = p.id in HCF_SLOW_CASES or "random" in p.id
        cs.append(pytest.param(*p.values, id=p.id,
                               marks=[pytest.mark.slow] if slow else []))
    return cs


@pytest.mark.parametrize("case", _cases_hcf_operators())
def test_hcf_operators(case):
    _run_hcf_operators_test(case() if callable(case) else case)
