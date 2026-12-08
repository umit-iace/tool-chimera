import pytest
import sympy as sp
from sympy import EX, QQ, RR, ZZ, ExactQuotientFailed, pprint

from chimera.qpoly import (
    CachedPoly,
    QuasiPolynomialElement,
    QuasiPolynomialRing,
    hermite_interpolator,
)

# generators
sigma = sp.Symbol("sigma", positive=True)
s = sp.Symbol("s")

# fields and rings
cd = EX.poly_ring(s)
qr = QuasiPolynomialRing(cd, sigma)

# some symbols
a = sp.sqrt(2)
b = sp.pi


def case_0():
    # positive integer exponents
    f = sp.Integer(0)
    g = sp.Integer(666)
    print("Case 0:")
    print(f"f: {f}")
    print(f"g: {g}")
    return f, g


def case_1():
    # positive integer exponents
    f = sigma**3 + 5 + sigma**2 * 10
    g = sigma**2 + 10 * sigma + 6
    print("Case 1:")
    print(f"f: {f}")
    print(f"g: {g}")
    return f, g


def case_2():
    # positive rational exponents
    f = sigma ** sp.Rational(16, 5) + 5 + sigma ** sp.Rational(14, 5) * 10
    g = sigma ** (2 + sp.Rational(1, 3)) + 10 * sigma + 6
    print("Case 2:")
    print(f"f: {f}")
    print(f"g: {g}")
    return f, g


def case_3():
    # negative integer exponents and polynomial coefficients
    f = sp.Poly(s**2 + s, s) / (2 * sigma) + sigma ** (-2)
    g = sp.Poly(s / 2, s)
    print("Case 3:")
    print(f"f: {f}")
    print(f"g: {g}")
    return f, g


def case_4():
    # compound exponents
    f = (
        (s**2 + 2 * s + 1) * sigma ** (a + b) + (s**3) * sigma**-b
    ) * sigma**a
    g = (s**2 + 2 * s + 1) * sigma**-a + (s**3) * sigma**b
    print("Case 4:")
    print(f"f: {f}")
    print(f"g: {g}")
    return f, g


def case_5():
    # rational coefficients and real exponents
    f = (
        (s**2 + 2 * s + 1) / (s**3 - s) * sigma ** (a + b)
        + (s**3) * sigma**-b
    ) * sigma**a
    g = (
        (s**2 + 2 * s + 1) * sigma**-a
        + (s**3 + 1 * s) / (s**2 + 2) * sigma**b
    )
    print("Case 5:")
    print(f"f: {f}")
    print(f"g: {g}")
    return f, g


def case_6():
    f = (3 * s + 2 * s**2) * sigma ** sp.sqrt(5) + (s**2 + 2 * s) * sigma + 2 * s + 1
    g = (3 * s**4 + 2 * s**2) * sigma ** sp.sqrt(2) + (s**2 + 2 * s) * sigma + 2 * s + 1
    print("Case 6:")
    print(f"f: {f}")
    print(f"g: {g}")
    return f, g


def case_7():
    expr = sigma**(-3 - sp.sqrt(5) + 2*sp.sqrt(7))*(-QQ(36,5)*s**2 + s*QQ(72,5) - QQ(36,5))/(9*s)
    return expr,





def test_normalize_denominator():
    numer = {
        1: cd(2 * s**2 + 2*s + 2),
        2: cd(4 * s ** 5 + 4 * s**3 + 4 * s**2),
    }
    denom = cd(2*(s-2))
    n,d = QuasiPolynomialElement.normalize_denominator(cd, numer, denom)
    assert d.LC == 1
    assert n[1].LC == 1
    assert n[2].LC == 2


def test_normalize_fraction():
    # no elimination
    numer = {1: cd(2 * (s ** 2 + 1) * (s + 3))}
    denom = cd(2*(s-2))
    n,d = QuasiPolynomialElement.normalize_fraction(cd, numer, denom)

    assert n[1].degree() == 3
    assert n[1].LC == 1
    assert d.LC == 1

    # elimination
    numer = {2: cd(2 * (s + 2) * (s - 2))}
    denom = cd(2*(s-2))
    n,d = QuasiPolynomialElement.normalize_fraction(cd, numer, denom)

    assert n[2].degree() == 1
    assert n[2].LC == 1
    assert d.LC == 1


def test_from_expr():
    for c in [case_0, case_1, case_2, case_3, case_4, case_5, case_6, case_7]:
        for expr in c():
            q = QuasiPolynomialElement.from_expr(qr, expr)
            err = expr - q.as_expr()
            err = err.simplify()
            assert err == 0


def test_dict_from_expr():
    for c in [case_0, case_1, case_2, case_3, case_4, case_5, case_6, case_7]:
        for expr in c():
            s_dict = QuasiPolynomialElement.dict_from_expr(expr, qr)
            print(s_dict)
            test_expr = QuasiPolynomialElement.dict_to_expr(s_dict, *qr.symbols)
            print(test_expr)
            err = expr - test_expr
            err = err.simplify()
            assert err == 0


def test_add():
    f = QuasiPolynomialElement.from_expr(qr, 0)
    f += 1
    assert f == 1

    for c in [case_0, case_1, case_2, case_3, case_4, case_5]:
        f, g = c()
        fg = QuasiPolynomialElement.from_expr(qr, f)
        gg = QuasiPolynomialElement.from_expr(qr, g)
        rg = fg + gg
        err = f + g - rg.as_expr()
        assert err.simplify() == 0


def test_neg():
    for c in [case_0, case_1, case_2, case_3, case_4, case_5, case_6, case_7]:
        for expr in c():
            a = QuasiPolynomialElement.from_expr(qr, expr)
            am = -a
            assert am.as_expr().expand() == -a.as_expr().expand()


def test_sub():
    for c in [ case_0, case_1, case_2, case_3, case_4, case_5]:
        f, g = c()
        r = f - g

        fg = QuasiPolynomialElement.from_expr(qr, f)
        gg = QuasiPolynomialElement.from_expr(qr, g)
        rg = fg - gg

        err = r - rg.as_expr()
        assert err.simplify() == 0


def test_mul():
    for c in [case_0, case_1, case_2, case_3, case_4, case_5]:
        f, g = c()
        fg = QuasiPolynomialElement.from_expr(qr, f)
        gg = QuasiPolynomialElement.from_expr(qr, g)
        rg = fg * gg
        err = f * g - rg.as_expr()
        assert err.simplify() == 0


@pytest.mark.parametrize("f, g", [
    # exponent 1 is hit twice, exponent 2 three times
    (1 + sigma + sigma**2, 1 + sigma + sigma**2),
    # polynomial coefficients accumulating on the same exponent
    (s + (s**2 + 1) * sigma, 2 * s + 3 * s * sigma + sigma**2),
    # incommensurate exponents whose sums coincide: sqrt(2) + (1 - sqrt(2)) = 1
    (sigma**sp.sqrt(2) + sigma, sigma ** (1 - sp.sqrt(2)) + 1),
    # contributions that cancel: (1 + sigma)(1 - sigma) = 1 - sigma**2
    (1 + sigma, 1 - sigma),
    # rational coefficients (common denominator) on coinciding exponents
    (s / (s + 1) * sigma + 1, sigma + s / (s + 1)),
])
def test_mul_coinciding_exponents(f, g):
    """
    Several products f_i * g_j contributing to the same exponent must be
    summed exactly once; cancelled exponents must vanish.
    """
    fq = QuasiPolynomialElement.from_expr(qr, f)
    gq = QuasiPolynomialElement.from_expr(qr, g)
    f_numer, g_numer = dict(fq._numer), dict(gq._numer)

    rq = fq * gq

    # exact comparison with the expanded product
    expected = QuasiPolynomialElement.from_expr(qr, sp.expand(f * g))
    assert rq == expected
    assert sp.cancel(rq.as_expr() - f * g) == 0

    # no zero coefficients are stored
    assert all(rq._numer.values())

    # operands are not modified
    assert fq._numer == f_numer and gq._numer == g_numer


def test_div():
    # scalar case (div ground)
    x = (-3 * s ** 2 / 94 + 17 * s / 94 + sp.Rational(70, 47)) / sigma ** (sp.log(2) / 4)
    y = -3 * s ** 3 + 29 * s ** 2 + 25 * s + 4
    x = qr(x)
    y = qr(y)
    z = x / y
    assert not z.is_entire


def test_exquo():
    for c in [ case_0, case_1, case_2, case_3, case_4, case_5, case_6]:
        f, g = c()
        fg = QuasiPolynomialElement.from_expr(qr, f)
        gg = QuasiPolynomialElement.from_expr(qr, g)
        glm = gg.LM()
        rg = fg.exquo(glm)
        err = fg - glm * rg
        assert err.as_expr().simplify() == 0

        # with pytest.raises(ExactQuotientFailed):
        #     fg / gg
        # quo, rem = fg.__divmod__(gg)
        # err = f - quo.as_expr() * g - rem.as_expr()
        # assert err.simplify() == 0


def test_as_numer_denom():
    for c in [case_0, case_1, case_2, case_3, case_4, case_5, case_6, case_7]:
        for expr in c():
            xp = QuasiPolynomialElement.from_expr(qr, expr)
            num, den = xp.as_numer_denom()
            assert isinstance(num, QuasiPolynomialElement)
            assert num.denom == cd.one
            assert cd.of_type(den)
            err = num.as_expr() / den.as_expr() - expr
            assert err.simplify() == 0


def test_diff():
    for c in [ case_0, case_1, case_2, case_3, case_4, case_5, case_6, case_7 ]:
        for expr in c():
            expr_deriv = expr.subs(sigma, sp.exp(s))
            qp_deriv = QuasiPolynomialElement.from_expr(qr, expr)
            for k in range(5):
                expr_deriv = expr_deriv.diff(s)
                qp_deriv = qp_deriv.diff(s)

                err = expr_deriv - qp_deriv.as_expr().subs(sigma, sp.exp(s))
                assert err.simplify() == 0


def test_call():
    # single denominator zero at 0
    s_0 = (sigma ** sp.sqrt(2) - 1) / (s)
    # single denominator zero at 2
    s_2 = (sigma ** sp.sqrt(2) - sp.exp(2 * sp.sqrt(2))) / (s - 2)
    # double denominator zero at 3
    s_33 = (sigma ** sp.sqrt(2) - sp.exp(3 * sp.sqrt(2)))**2 / (s - 3)**2

    cases = [(s_0, 0), (s_2, 2), (s_33, 3)]

    for expr, pole in cases:
        qp = QuasiPolynomialElement.from_expr(qr, expr)

        # evaluate at some value
        val = 12334
        r = qp(val)
        err = r - expr.subs(sigma, sp.exp(s)).subs(s, val)
        assert err.simplify() == 0

        # evaluate at denom zero
        r = qp(pole)
        err = r - expr.subs(sigma, sp.exp(s)).limit(s, pole)
        assert err.simplify() == 0


def test_cached_poly():
    R = sp.PolynomialRing(sp.QQ, "x")
    x = R.symbols[0]
    p = R(4*x**3+2*x**2+3*x+17)
    sp.pprint(p)

    cp = CachedPoly(p)
    assert cp == p
    assert p.factor_list() == cp.factor_list()

    h = hash(cp)

    # manipulating the original poly should not matter
    p *= R(x)
    assert h == hash(cp)

    # manipulating the poly invalidates the factor list
    cp *= R(x)
    assert h != hash(cp)
    assert cp._factors is None
    # the entries should be updated on the next call
    assert p.factor_list() == cp.factor_list()


def test_hermite_interpolator():
    f, _ = case_6()
    roots = {
        1: 1,
        2: 1,
        3: 1,
    }
    fq = QuasiPolynomialElement.from_expr(qr, f)
    hp = hermite_interpolator(fq, roots)
    h = hp.as_expr()
    sp.pprint(hp, wrap_line=False)
    for r,k in roots.items():
        for j in range(k-1):
            assert j == 0
            assert f.diff(s,j).subs(s,r) == hp.diff(s).subs(s,r)

    sp.plot(f.subs(sigma, sp.exp(s)), (s, 0,5))
    sp.plot(h, (s, 0, 5))


def test_DM():
    m = sp.Matrix([
        [
            -3 * s ** 3 + 29 * s ** 2 + 25 * s + 4,
            (-3 * s ** 2 + 17 * s + 140) / (94 * sigma ** (sp.log(2) / 4))
        ],
        [0, 1]
    ])
    dm = m.to_DM(qr)
    print(dm)


def test_to_entire():
    exprs = (
        sigma**sp.pi / s,
        (sigma**sp.pi + 7 * s + 3) / (s**2 + 1 * s + 5),
        2 * s / s**3 * (3 * s + 4) * sigma**3 + 1 / (s**2 + 2) * sigma,
        1 / s**4 * sigma ** sp.sqrt(3),
        1 / (1 - s) ** 4 * sigma ** sp.sqrt(3),
        2 * s / (3 * s**2 - 5 * s + 4) * sigma**3 + (s**4 + 1) / s**2 * (s**2 - 2) * sigma,
    )
    for expr in exprs:
        sp.pprint(expr)
        q = QuasiPolynomialElement.from_expr(qr, expr)
        qs, p = q.to_entire()
        sp.pprint(qs.as_expr(), wrap_line=False)
        assert qs._check_for_singularities()


def test_qdiv():
    xl = [
        3 * sigma ** sp.sqrt(5) + 1 * sigma + 5,
        5 + 2 * sigma ** (-2 * sp.pi),
        3 * sigma ** sp.sqrt(5) + 1 * sigma + 5 + 5 + 2 * sigma ** (-2 * sp.pi),
        (-3 * s**2 / 94 + 17 * s / 94 + sp.Rational(70, 47)) / sigma ** (sp.log(2) / 4),
        s * sigma ** sp.sqrt(5) + 1,
        (3 * s + 2 * s**2) * sigma ** sp.sqrt(5) + (s**2 + 2 * s) * sigma + 2 * s + 1,
        5 * s + (s + sp.Rational(1, 2)) * sigma ** (-2 * sp.pi),
        (3 * s + 2 * s**2) * sigma ** sp.sqrt(5)
        + (s**2 + 2 * s) * sigma
        + 2 * s
        + 1
        + 5 * s
        + (2 * s + 1) * sigma ** (-2 * sp.pi),
    ]
    yl = [
        3 * sigma ** sp.sqrt(3) + 1 * sigma + 5,
        5 + 2 * sigma ** (-sp.pi),
        3 * sigma ** sp.sqrt(3) + 1 * sigma + 5 + 5 + 2 * sigma ** (-sp.pi),
        -3 * s**3 + 29 * s**2 + 25 * s + 4,
        (s**2 - 2) * sigma ** sp.sqrt(3) + 4,
        (3 * s**4 + 2 * s**2) * sigma ** sp.sqrt(2)
        + (s**2 + 2 * s) * sigma
        + 2 * s
        + 1,
        5 * s + s * (s + 1) * (s - 4) * sigma ** (-sp.pi),
        (3 * s + 2 * s**3) * sigma ** sp.sqrt(2)
        + (s**2 + 2 * s) * sigma
        + 2 * s
        + 1
        + 5 * s
        + (2 * s**2 + 1) * sigma ** (-sp.pi),
    ]

    for x, y in zip(xl, yl):
        print(f"Dividing")
        pprint(x, wrap_line=False)
        print(f"by")
        pprint(y, wrap_line=False)

        xp = qr(x)
        yp = qr(y)
        qp, rp = xp._qdiv(yp)
        q = qp.as_expr()
        r = rp.as_expr()

        print(f"Quotient:")
        pprint(q, wrap_line=False)
        print(f"Remainder:")
        pprint(r, wrap_line=False)

        # check degrees of remainder
        assert rp.degmax() <= yp.degmax()
        assert rp.degree() <= yp.degree()

        # check quotient
        assert qp.is_entire
        err = x - q * y - r
        err = err.simplify()
        print(f"error: {err}")
        assert err == 0
