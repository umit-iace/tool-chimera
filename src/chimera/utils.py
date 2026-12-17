"""
Utility functions
"""

import random as rd
from typing import Callable

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.core.random import shuffle
from sympy.matrices import Matrix
from sympy.polys.domains.domainelement import DomainElement
from sympy.polys.domains.expressiondomain import EX
from sympy.polys.fields import FracElement
from sympy.polys.matrices import DomainMatrix
from sympy.polys.matrices.domainscalar import DomainScalar
from sympy.polys.rings import PolyElement
from sympy.utilities.iterables import ordered_partitions

from .qpoly import ExpModCoefficient, QuasiPolynomialElement, QuasiPolynomialRing

__all__ = [
    "stieltjes_terms",
    "stieltjes_expressions",
    "check_singularities",
    "get_lccm",
    "get_matrix_terms",
    "is_col_reduced",
    "inverse_laplace_transform",
    "simplify_conv_integrals",
    "substitute_non_state_terms",
    "build_hcf_state",
    "substitute_hcf_state",
    "det_cofactor",
    "specialize_generators",
    "is_generically_regular",
]


def get_leading_term_matrix(mat, sym, subs=None):
    (lc, ld), _ = get_matrix_terms(mat, sym, subs)
    return lc, ld


def get_leading_row_degrees(mat, sym):
    (lc, ld), (tc, td) = get_matrix_terms(mat, sym)
    degs = ld - td
    lr_degs = [max(degs[r, :]) for r in range(mat.shape[0])]
    return lr_degs


def get_trailing_term_matrix(mat, sym, subs=None):
    _, (tc, td) = get_matrix_terms(mat, sym, subs)
    return tc, td


def get_matrix_terms(mat, sym, subs: dict = None):
    if subs is not None:
        mat = mat.subs(subs).expand()

    # l_degs = sp.MutableDenseMatrix.zeros(*mat.shape)
    # l_cffs = sp.MutableDenseMatrix.zeros(*mat.shape)
    # t_degs = sp.MutableDenseMatrix.zeros(*mat.shape)
    # t_cffs = sp.MutableDenseMatrix.zeros(*mat.shape)

    l_degs = []
    l_cffs = []
    t_degs = []
    t_cffs = []
    for e in mat.flat():
        (lc, ld), (tc, td) = get_term(e, sym)
        l_cffs.append(lc)
        l_degs.append(ld)
        t_cffs.append(tc)
        t_degs.append(td)

    l_degs = domain_matrix_from_flat_list(l_degs, mat.shape)
    l_cffs = domain_matrix_from_flat_list(l_cffs, mat.shape)
    t_degs = domain_matrix_from_flat_list(t_degs, mat.shape)
    t_cffs = domain_matrix_from_flat_list(t_cffs, mat.shape)

    return (l_cffs, l_degs), (t_cffs, t_degs)


def _has_opaque_generators(domain) -> bool:
    """ Check if any (nested) generator of domain is an ExpModCoefficient. """
    seen = set()
    while domain is not None and id(domain) not in seen:
        seen.add(id(domain))
        if any(isinstance(g, ExpModCoefficient) for g in getattr(domain, "symbols", ())):
            return True
        domain = getattr(domain, "domain", None)
    return False


def domain_matrix_from_flat_list(elements, shape):
    # the domain is determined by the first domain element, plain zeros (e.g.
    # vanishing trailing coefficients) are converted into it
    e = next((x for x in elements if isinstance(x, DomainElement)), None)
    if e is not None:
        if isinstance(e, (PolyElement, QuasiPolynomialElement)):
            domain = e.ring
        elif isinstance(e, FracElement):
            base_dom = e.field.domain
            syms = e.field.symbols
            fracs = [x for x in elements if isinstance(x, FracElement)]
            if all(x.numer.is_ground and x.denom.is_ground for x in fracs):
                # constant fractions (e.g. leading coefficients) are lowered
                # into the fraction field of the coefficient domain, such that
                # they end up in the same domain regardless of how they were
                # obtained
                domain = base_dom if base_dom.is_Field else base_dom.get_field()
                elements = [
                    domain.quo(domain.convert_from(x.numer.LC, base_dom),
                               domain.convert_from(x.denom.LC, base_dom))
                    if isinstance(x, FracElement) else x
                    for x in elements
                ]
            else:
                domain = base_dom.frac_field(*syms)
        elif EX.of_type(e):
            domain = EX
        else:
            domain = e.domain
        elements = [x if isinstance(x, DomainElement) else domain.convert(x)
                    for x in elements]
        dm = DomainMatrix.from_list_flat(elements, shape, domain)
    else:
        # construct nested list
        rows, cols = shape
        elems_nested = [elements[i * cols: (i + 1) * cols] for i in range(rows)]
        dm = DomainMatrix.from_list_sympy(rows, cols, elems_nested, extension=True)

    # opaque ExpMod generators have no free symbols, but conversion to
    # sympy expressions would make all further computations expensive
    if _has_opaque_generators(dm.domain):
        return dm

    m = dm.to_Matrix()
    if not m.free_symbols:
        return m

    return dm


def get_leading_column_degrees(
        mat: sp.Matrix, sym: sp.Symbol, subs: dict = None
) -> list:
    """
    Extract the highest degrees of each column
    """
    (coeffs, degs), _ = get_matrix_terms(mat, sym, subs)
    col_degs = _leading_col_degs(degs)
    return col_degs


def _leading_col_degs(degs: DomainMatrix | Matrix) -> list[DomainElement | sp.Expr]:
    return _col_degs(degs, max)


def _trailing_col_degs(degs: DomainMatrix | Matrix) -> list[DomainElement | sp.Expr]:
    return _col_degs(degs, min)


def _leading_row_degs(degs: DomainMatrix | Matrix) -> list[DomainElement | sp.Expr]:
    return _col_degs(degs.transpose(), max)


def _trailing_row_degs(degs: DomainMatrix | Matrix) -> list[DomainElement | sp.Expr]:
    return _col_degs(degs.transpose(), min)


def _col_degs(degs: DomainMatrix | Matrix, cmp: Callable) -> list[DomainElement | sp.Expr]:
    c_degs = []
    for c in range(degs.shape[1]):
        cd = []
        for r in range(degs.shape[0]):
            d = degs[r, c]
            cd.append(d.element if isinstance(d, DomainScalar) else d)
        c_degs.append(cmp(cd))
    return c_degs


def get_trailing_column_degrees(
        mat: sp.Matrix, sym: sp.Symbol, subs: dict = None
) -> list:
    """
    Extract the smallest degrees of each column
    """
    _, (coeffs, degs) = get_matrix_terms(mat, sym, subs)
    col_degs = [min(degs[:, c]) for c in range(mat.shape[1])]
    return col_degs


def get_column_degrees(mat: sp.Matrix, sym: sp.Symbol, subs: dict = None) -> list:
    """
    Extract the highest and smallest degrees of each column
    """
    (l_coeffs, l_degs), (t_coeffs, t_degs) = get_matrix_terms(mat, sym, subs)
    min_degs = [min(t_degs[:, c]) for c in range(mat.shape[1])]
    max_degs = [max(l_degs[:, c]) for c in range(mat.shape[1])]
    return max_degs, min_degs


def get_row_degrees(mat: sp.Matrix, sym: sp.Symbol) -> list:
    """
    Extract the highest and smallest degrees of each row
    """
    (_, l_degs), (_, t_degs) = get_matrix_terms(mat, sym)
    r_degs = [max(l_degs[r, :] - t_degs[r, :]) for r in range(mat.shape[0])]
    return r_degs


def get_term(
        e: sp.Expr, sym: sp.Symbol
) -> tuple[tuple[sp.Expr, sp.Expr], tuple[sp.Expr, sp.Expr]]:
    """
    Extract the leading coefficient of some expression

    At first classical polynomials with integer exponents are tried,
    if those don't work rational expressions are tested.
    Finally, the expression is treated as generalized polynomial with
    real exponents.

    Args:
        e (sp.Expr): Expression to parse
        sym (sp.Symbol): Generator whose leading term is sought

    Returns:
        Tuple of coefficient and exponent for the selected mode.
    """

    def _handle_qpoly(_qp: QuasiPolynomialElement):
        lc = _qp.LC()
        ld = _qp.degmax()
        tc = _qp.TC()
        td = _qp.degmin()
        return (lc, ld), (tc, td)

    def _handle_fracelement(_fe):
        syms = _fe.field.symbols
        if sym not in syms:
            return (_fe, 0), (_fe, 0)
        return _handle_rational(_fe.numer, _fe.denom)

    def _handle_rational(_np, _dp):
        if isinstance(_np, PolyElement):
            (lcn, ldn), (tcn, tdn) = _handle_polyelement(_np)
            (lcd, ldd), (tcd, tdd) = _handle_polyelement(_dp)

            # the coefficients are elements of the ground domain K of the
            # polynomial ring, their ratio is computed in its fraction field
            K = _np.ring.domain
            F = K if K.is_Field else K.get_field()
            # Raw elements of field domains (e.g. ANP of algebraic fields)
            # carry no reference to their domain, hence they are returned as
            # constant fractions in the polynomial generator, which
            # domain_matrix_from_flat_list lowers into F again.
            Fs = _np.ring.to_field() if K.is_Field else None

            def _div(a, b):
                q = F.quo(F.convert_from(a, K), F.convert_from(b, K))
                return Fs.ground_new(q) if Fs is not None else q
        else:
            (lcn, ldn), (tcn, tdn) = _handle_poly(_np)
            (lcd, ldd), (tcd, tdd) = _handle_poly(_dp)

            def _div(a, b):
                q = a / b
                return q.cancel() if isinstance(q, sp.Expr) else q

        lc = _div(lcn, lcd)
        ld = ldn - ldd
        if tdn == sp.S.NegativeInfinity:
            tdn = 0
        if tdd == sp.S.NegativeInfinity:
            tdd = 0
        tc = _div(tcn, tcd) if tcn else tcn
        td = tdn - tdd

        return (lc, ld), (tc, td)

    def _handle_polyelement(_pe):
        lc = _pe.LC
        ld = _pe.degree()
        td = _pe.tail_degree()
        if td == sp.S.NegativeInfinity:
            tc = 0
        else:
            tc = _pe.coeff(_pe.ring(_pe.ring.gens[0] ** td))
        return (lc, ld), (tc, td)

    def _handle_poly(_p: sp.Poly):
        lc = _p.LC()
        ld = _p.degree()
        td = sp.Poly(_p.EM().as_expr(), _p.gen).degree()
        tc = _p.coeff_monomial(_p.gen ** td)
        return (lc, ld), (tc, td)

    def _handle_qpoly_coefficients(_p, sym):
        # leading/trailing terms wrt the coefficient variable, collected as
        # {exponent: constant} and assembled once (constants of the
        # coefficient ring, no conversion through the fraction field)
        ground = _p.ring.domain.ring.ground_new
        ld = sp.S.NegativeInfinity
        td = sp.S.Infinity
        lc_terms = {}
        tc_terms = {}
        (d_lc, d_ld), (d_tc, d_td) = _handle_polyelement(_p.denom)
        for e, c in _p.numer_iterterms():
            (_lc, _ld), (_tc, _td) = _handle_polyelement(c)
            if _ld > ld:
                ld = _ld
                lc_terms = {}
            if _ld == ld:
                lc_terms[e] = ground(_lc)

            if _td < td:
                td = _td
                tc_terms = {}
            if _td == td:
                tc_terms[e] = ground(_tc)

        lc = _p.new(lc_terms, ground(d_lc), normalize=False)
        tc = _p.new(tc_terms, ground(d_tc), normalize=False)
        return (lc, ld - d_ld), (tc, td - d_td)

    # maybe it is a quasipolynomial?
    if isinstance(e, QuasiPolynomialElement):
        if e.gen == sym:
            return _handle_qpoly(e)
        else:
            return _handle_qpoly_coefficients(e, sym)

    # maybe it is a FracElement?
    if isinstance(e, FracElement):
        return _handle_fracelement(e)

    # maybe it is a PolyElement?
    if isinstance(e, PolyElement):
        return _handle_polyelement(e)

    # maybe it is an Expression?
    if EX.of_type(e):
        raise NotImplementedError

    # maybe it is a polynomial expression?
    if e.is_Poly:
        if e.gen == sym:
            return _handle_poly(e)
        # else:
        #     return _handle_qpoly_coefficients(e, sym)
    if e.is_polynomial(sym):
        p = sp.Poly(e, sym)
        return _handle_poly(p)

    # maybe it is a rational expression?
    if e.is_rational_function(sym):
        num, den = e.as_numer_denom()
        np, dp = [sp.Poly(expr, sym) for expr in (num, den)]
        return _handle_rational(np, dp)

    raise ValueError
    # last resort, try to parse as quasipolynomial
    p = QuasiPolynomialElement.from_expr(sym, e)
    return _handle_qpoly(p)


def get_lccm(mat: sp.Matrix, sym: sp.Symbol, subs: dict = None) -> sp.Matrix:
    """
    Compute the leading column coefficient matrix

    Args:
        mat (sp.Matrix): Matrix to analyse
        sym (sp.Symbol): Generator to extract the coefficients of
        subs (dict): Parameter dictionary to use.

    Returns:
        The Leading column coefficient matrix.

    """
    (coeffs, degs), _ = get_matrix_terms(mat, sym, subs)
    col_degs = [
        max([degs[i, c] for i in range(mat.shape[0])]) for c in range(mat.shape[1])
    ]

    if isinstance(coeffs, DomainMatrix):
        r = DomainMatrix.zeros(mat.shape, coeffs.domain)
    else:
        r = Matrix.zeros(*mat.shape)
    for c_idx in range(mat.shape[1]):
        for r_idx in range(mat.shape[0]):
            if degs[r_idx, c_idx] == col_degs[c_idx]:
                c = coeffs[r_idx, c_idx]
                if isinstance(c, DomainScalar):
                    c = c.element
                r[r_idx, c_idx] = c
    return r


def get_lctm(mat: sp.Matrix, sym: sp.Symbol, subs: dict = None) -> sp.Matrix:
    """
    Compute the leading column term matrix

    Args:
        mat (sp.Matrix): Matrix to analyse
        sym (sp.Symbol): Generator to extract the coefficients of
        subs (dict): Parameter dictionary to use.

    Returns:
        The Leading column term matrix.

    """
    (coeffs, degs), _ = get_matrix_terms(mat, sym, subs, "leading")
    col_degs = [max(degs[:, c]) for c in range(mat.shape[1])]

    r = sp.Matrix.zeros(*mat.shape)
    for c_idx in range(mat.shape[1]):
        for r_idx in range(mat.shape[0]):
            if degs[r_idx, c_idx] == col_degs[c_idx]:
                r[r_idx, c_idx] = coeffs[r_idx, c_idx] * sym ** degs[r_idx, c_idx]
    return r


def is_col_reduced(mat: sp.Matrix, sym: sp.Symbol, subs: dict = None):
    """
    Check if mat is column reduced, thus, if lccm(mat,sym) has full rank
    """
    lcm = get_lccm(mat, sym, subs)
    return lcm.rank() == min(mat.shape)


def check_derivative_condition(mat, diff_sym):
    return is_col_reduced(mat, diff_sym)


def check_prediction_condition(mat, pred_sym, diff_sym):
    cds = get_leading_column_degrees(mat, pred_sym)
    if sorted(cds) != cds:
        return False

    # Test structural identity
    lcms = get_lccm(mat, diff_sym)
    lcmse = get_lccm(lcms, pred_sym)
    lcme = get_lccm(mat, pred_sym)
    lcmes = get_lccm(lcme, diff_sym)
    if lcmse != lcmes:
        return False

    return True


def check_delay_condition(mat, delay_sym, diff_sym):
    if not is_col_reduced(mat, delay_sym):
        return False

    # Test structural identity
    lccm_s = get_lccm(mat, diff_sym)
    lccm_sd = get_lccm(lccm_s, delay_sym)
    lccm_d = get_lccm(mat, delay_sym)
    lccm_ds = get_lccm(lccm_d, diff_sym)
    if lccm_sd != lccm_ds:
        return False

    return True


def check_all_conds(mat, pred_sym, delay_sym, diff_sym):
    return (
            check_derivative_condition(mat, diff_sym)
            and check_prediction_condition(mat, pred_sym, diff_sym)
            and check_delay_condition(mat, delay_sym, diff_sym)
    )


def check_singularities(
        expr: sp.Expr,
        rat_sym: sp.Symbol,
        gp_sym: sp.Symbol,
        gp_expr: sp.Expr,
        verbose: bool = False,
):
    """
    Check if denominator zeroes are numerator zeroes as well

    Args:
        expr: Expression to check
        rat_sym: Generator of rational expressions
        gp_sym: Generator of generalised polynomials
        gp_expr: Expression to use for *gp_sym*
        verbose: Be verbose

    Returns:
        False if expr contains singularities, True otherwise.
    """
    num, den = expr.as_numer_denom()
    p_den = sp.Poly(den.as_expr(), rat_sym)
    poles = sp.roots(p_den, rat_sym)
    if verbose:
        print(f"{len(poles.items())} poles to check.")
    for p, m in poles.items():
        if verbose:
            print(f"Testing pole at s={p} with multiplicity {m}:")
        res = abs(num.as_expr().subs(gp_sym, gp_expr).evalf(subs={rat_sym: p}))
        if res > 1e-6:
            if verbose:
                print(f"Failure! Numerator yields residual of {res}")
            return False
    else:
        return True


def zero_lower_left(mat):
    res = sp.MutableDenseMatrix(mat)
    for r in range(mat.shape[0]):
        for c in range(0, r):
            res[r, c] = 0
    return res


def zero_upper_right(mat):
    res = sp.MutableDenseMatrix(mat)
    for r in range(mat.shape[0]):
        for c in range(r + 1, mat.shape[1]):
            res[r, c] = 0
    return res


def factor_diag_post(mat, diag_mat):
    assert mat.shape[0] == diag_mat.shape[0]
    assert diag_mat.is_diagonal()
    new_mat = sp.Matrix.zeros(*diag_mat.shape)
    new_diag = sp.Matrix.zeros(*mat.shape)

    skipped = 0
    for c in range(mat.shape[1]):
        if mat[:, c].is_zero_matrix:
            skipped += 1
            continue
        ct = c - skipped
        new_mat[:, ct] = mat[:, c] / diag_mat[ct, ct]
        new_diag[ct, c] = diag_mat[ct, ct]
    return new_mat, new_diag


def simplify_conv_integrals(expr):
    if isinstance(expr, sp.Integral):
        int_kernel = expr.args[0]
        int_var, lb, ub = expr.args[1]
        if lb == -sp.oo and ub == sp.oo:
            res = 0
            for r in _simplify_conv(int_kernel, int_var, lb, ub):
                res += expr.func(r[0], r[1])
            return res
        else:
            return expr

    # traverse the tree
    new_args = tuple(simplify_conv_integrals(arg) for arg in expr.args)
    if new_args != expr.args:
        try:
            expr = expr.func(*new_args).doit()
        except Exception as e:
            # Fallback: keep original node if reconstruction fails
            print(e)
            print(expr)
            print(expr.args)
            print(new_args)
            pass

    return expr


def _simplify_conv(kernel, var, lower, upper):
    results = []

    # identify applied undefined functions that are being convolved
    c_funcs = kernel.atoms(AppliedUndef)

    # treat each function separately
    for func in c_funcs:
        factor = kernel.expand().coeff(func)
        res = _simplify_conv_factor(factor, var, lower, upper)
        for r in res:
            results.append((r[0] * func, r[1]))

    return results


def _simplify_conv_factor(factor, var, lower, upper):
    res = []

    dir_factors = 0
    hea_factors = {}
    rem_factors = 0
    for term in sp.Add.make_args(factor.expand()):
        if term.has(sp.DiracDelta) and not term.has(sp.Heaviside):
            dir_factors += term
        elif term.has(sp.Heaviside):
            f = term.atoms(sp.Heaviside)
            assert len(f) == 1
            f = list(f)[0]
            c = (term / f).simplify()
            if c in hea_factors:
                hea_factors[c] += [f]
            else:
                if -c in hea_factors:
                    hea_factors[-c] += [-f]
                else:
                    hea_factors[c] = [f]
        else:
            rem_factors += term

    # just re-add the diracs, sympy will simplify them
    res.append((dir_factors, (var, lower, upper)))

    # continue with heavyside expressions
    for c, funcs in hea_factors.items():
        # order funcs by arg and correct the signs such that
        # expr = factor * (H(lb) - H(ub))

        # extract and order the bounds
        bounds = []
        for f in funcs:
            if not isinstance(f, sp.Heaviside):
                # ignore the minus sign
                if isinstance(f, sp.Mul):
                    for a in f.args:
                        if isinstance(a, sp.Heaviside):
                            f = a
                            break
                else:
                    raise NotImplementedError
            bounds.append(f.args[0].subs(var, 0))
        s_funcs, s_bounds = zip(*sorted(zip(funcs, bounds), key=lambda x: x[1]))

        # check for minus sign at the wrong place
        if not isinstance(s_funcs[0], sp.Heaviside):
            s_funcs = [-1 * f for f in s_funcs]
            c *= -1

        # append new factor with reduced bounds
        res.append((c, (var, *bounds)))

    # add the remainder
    res.append((rem_factors, (var, lower, upper)))
    return res


def substitute_non_state_terms(expr, var, order, lower, upper):
    """
    Substitute terms that will not be part of the controller form state

    var: Variable to look at
    order: Derivative order of the distributed state member
    lower:  Lower bound of the shift interval
    upper:  Upper bound of the shift interval
    """
    if var.name in str(expr.atoms(sp.core.function.AppliedUndef)):
        if isinstance(expr, sp.Integral):
            # distributed case
            return _substitute_non_state_distributed_term(expr, var, order)
        if isinstance(expr, (sp.core.function.AppliedUndef, sp.Subs)):
            # lumped case
            return _substitute_non_state_lumped_term(expr, var, order, lower, upper)

    new_args = tuple(
        substitute_non_state_terms(a, var, order, lower, upper) for a in expr.args
    )
    if new_args != expr.args:
        return expr.func(*new_args)
    return expr


def _substitute_non_state_lumped_term(expr, var, order, lower, upper):
    time_sym = var.args[0]
    if isinstance(expr, sp.core.function.AppliedUndef):
        func_term = expr
        der_order = 0
    elif isinstance(expr, sp.Subs):
        der_term = expr.args[0]
        if not isinstance(der_term, sp.Derivative):
            return expr
        func_term = der_term.args[0].subs(zip(*expr.args[1:]))
        assert len(der_term.args) == 2
        der_order = der_term.args[1][1]
    else:
        raise NotImplementedError(expr)

    # highest derivatives are allowed
    if der_order == order:
        return expr

    # extract the shift amplitude
    time_arg = func_term.args[0]
    shift_degree = time_arg - time_sym

    # lumped lower derivatives only allowed with minimum shift (lower shift boundary)
    if shift_degree == lower:
        return expr

    # substitute lumped term
    # print(f"Found incompatible term {expr}")
    return _substitute_lower_derivative_lumped_delay(
        var, shift_degree, der_order, order, (lower, upper)
    )


def _substitute_lower_derivative_lumped_delay(
        var, shift_degree, der_order, max_der_order, bounds
):
    time_sym = var.args[0]
    theta, sigma = sp.symbols("theta sigma")
    tau = shift_degree
    tau_lo, tau_hi = bounds
    i = der_order
    n = max_der_order

    res = 0
    for k in range(i, n):
        der = var.subs(time_sym, theta).diff(theta, k).subs(theta, time_sym - tau_lo)
        s1 = (tau + tau_lo) ** (k - i) / sp.factorial(k - i) * der

        int_kernel = (
                (tau - sigma) ** (n - i - 1)
                / sp.factorial(n - i - 1)
                * var.subs(time_sym, theta).diff(theta, n).subs(theta, time_sym + sigma)
        )

        s2 = sp.Integral(int_kernel, (sigma, -tau_lo, tau_hi))
        res += s1 + s2

    # print(f"Replacing with {res}")
    return res


def _substitute_non_state_distributed_term(expr, var, order):
    time_sym = var.args[0]
    int_arg, int_bounds = expr.args

    conv_kernel, func_part = int_arg.as_independent(time_sym)
    if isinstance(func_part, sp.core.function.AppliedUndef):
        # func_term = func_part
        der_order = 0
    elif isinstance(func_part, sp.Subs):
        der_term = func_part.args[0]
        if not isinstance(der_term, sp.Derivative):
            return expr
        # func_term = der_term.args[0].subs(zip(*func_part.args[1:]))
        assert len(der_term.args) == 2
        der_order = der_term.args[1][1]
    else:
        raise NotImplementedError(expr)

    # check the derivative order
    if der_order == order:
        # nothing to do
        return expr

    # substitute the integral
    # print(f"Found incompatible term {expr}")
    return _substitute_lower_derivative_distributed_delay(
        var, der_order, order, conv_kernel, int_bounds
    )


def _substitute_lower_derivative_distributed_delay(
        var, der_order, max_der_order, kernel, bounds
):
    theta, sigma = sp.symbols("theta sigma")
    time_sym = var.args[0]

    tau, tau_lo, tau_hi = bounds
    i = der_order
    n = max_der_order

    res = 0
    for k in range(i, n):
        int1 = (tau_hi - tau) ** (k - i) * kernel
        i1 = sp.Integral(int1, (tau, tau_lo, tau_hi))
        i1 *= (
                (-1)
                * +(k - i)
                / sp.factorial(k - i)
                * var.subs(time_sym, theta).diff(theta, k).subs(theta, time_sym + tau_hi)
        )

        int2 = (tau - sigma) ** (n - i - 1) * kernel.subs(tau, sigma)
        i2 = sp.Integral(int2, (sigma, tau_lo, tau))
        int3 = (
                i2
                * (-1) ** (n - 1)
                / sp.factorial(n - i - 1)
                * var.subs(time_sym, theta).diff(theta, n).subs(theta, time_sym + tau)
        )
        i3 = sp.Integral(int3, (tau, tau_lo, tau_hi))
        res += i1 + i3

    # print(f"Replacing with {res}")
    return res


def inverse_laplace_transform(expr: QuasiPolynomialElement, diff_sym, shift_sym, ana_sym):
    """
    Helper function to help sympy compute the inverse laplace transform
    """
    # extract the normalised common polynomial denominator
    nn_qp, dn_p = expr.as_numer_denom()
    dn = dn_p.as_expr()

    # perform partial fraction decomposition of the common poles
    d_pfd = (1 / dn).apart()

    res = 0
    for term in sp.Add.make_args(d_pfd):
        for exp, coeff in nn_qp.to_dict().items():
            """
            Sadly, sympy's inverse laplace transform  does not know how the handle 
            shifts, so instead of doing:
                s_expr = term * coeff * sp.exp(s * exp)
            we add the manually.
            """
            s_expr = term * coeff.as_expr()
            t_expr = sp.inverse_laplace_transform(s_expr, diff_sym, ana_sym).subs(
                ana_sym, ana_sym + exp
            )
            res += t_expr

    return res


def build_hcf_state(y_vec, derivative_orders, shift_intervals, temp_var, spat_var):
    """
    Compute the hyperbolic MIMO controller form state
    including the corresponding substitution maps to use it
    """
    y_eta_map = {}
    eta_y_map = {}
    hcf_vec = []
    for i in range(len(y_vec)):
        for j in range(1, derivative_orders[i] + 2):
            if j <= derivative_orders[i]:
                # lumped part
                eta = sp.Function(f"\\eta^O_{{{ {i + 1}, {j} }}}")(temp_var)
                y = y_vec[i].diff(temp_var, j - 1)
            else:
                # distributed part
                eta = sp.Function(f"\\eta^P_{{{i + 1}}}")(spat_var, temp_var)
                y = (
                    y_vec[i]
                    .diff(temp_var, j - 1)
                    .subs(temp_var, temp_var + shift_intervals[i][0] + spat_var)
                )

            eta_y_map[eta] = y
            y_eta_map[y] = eta
            hcf_vec.append(eta)

    return sp.Matrix(hcf_vec), y_eta_map, eta_y_map


def substitute_hcf_state(expr, mapping, temp_var, spat_var):
    """
    Substitute the hyperbolic MIMO controller form state into a FDE in the
    system input and flat output

    Basically this just helps sympy to recognise derivatives of functions with different
    argument names.
    """
    var_map = {}
    for var in mapping.keys():
        if isinstance(var, sp.Subs):
            var_map[(var.args[0].args[0].name, var.args[0].args[1][1])] = var.args[2][0]
        if isinstance(var, sp.Derivative):
            var_map[(var.args[0].name, var.args[1][1])] = var.args[0].args[0]
        if isinstance(var, AppliedUndef):
            var_map[(var.name, 0)] = var.args[0]

    def rec(_expr):
        func = None
        if isinstance(_expr, AppliedUndef):
            func = _expr
            der_order = 0
        if isinstance(_expr, sp.Subs):
            der = _expr.args[0]
            if isinstance(der, sp.Derivative):
                func = der.args[0].subs(zip(*_expr.args[1:]))
                der_order = der.args[1][1]

        if func is not None:
            orig_arg = func.args[0]
            subs_arg = var_map.get((func.name, der_order), None)
            if subs_arg is None:
                return _expr

            ref_func = (
                func.func(temp_var).diff(temp_var, der_order).subs(temp_var, subs_arg)
            )
            rep_func = mapping[ref_func]
            if len(rep_func.args) == 1:
                arg_map = {temp_var: orig_arg}
            elif len(rep_func.args) == 2:
                d = sp.Dummy()
                orig_arg = orig_arg.subs(spat_var, d)
                # resolve the argument shifts
                tb = sp.solve(subs_arg.subs(spat_var, 0), temp_var)[0]
                spat_expr = orig_arg.subs(temp_var, tb).subs(d, spat_var)
                arg_map = {spat_var: spat_expr}
            else:
                raise NotImplementedError

            return rep_func.subs(arg_map)

        new_args = tuple(rec(a) for a in _expr.args)
        if new_args != _expr.args:
            return _expr.func(*new_args)
        return _expr

    return rec(expr)


def random_partition_m_parts(n, m):
    """Generate a random partition of n into exactly m parts."""
    if m < 1:
        raise ValueError("m must be greater than 1")
    # pad the input as ordered partitions generates no zero entries
    n += m

    # form all possible partitions, choose one and shuffle it
    all_partitions = [list(p) for p in ordered_partitions(n, m)]
    part = rd.choice(all_partitions)
    shuffle(part)

    # remove padding
    part[:] = [p - 1 for p in part]

    return part


def show_matrix_degrees(m: DomainMatrix):
    sp.pprint(
        sp.Matrix(
            m.applyfunc(lambda x: (x.degmin().evalf(), x.degmax().evalf())).to_list()
        ),
        wrap_line=False,
    )


def show_matrix_degree(m: DomainMatrix):
    sp.pprint(
        sp.Matrix(m.applyfunc(lambda x: x.degree().as_expr().evalf()).to_list()),
        wrap_line=False,
    )


def det_cofactor(mat: DomainMatrix):
    """
    Determinant by cofactor expansion along the first row.

    Only ring operations (no divisions) are required, which makes it suitable
    for quasipolynomial rings where the fraction-free elimination used by
    ``DomainMatrix.det`` requires expensive exact divisions. The cost grows
    with n!, hence it is meant for small matrices.
    """
    n, m = mat.shape
    if n != m:
        raise ValueError("Matrix must be square")
    K = mat.domain
    a = mat.to_ddm()

    def _det(rows, cols):
        if len(rows) == 1:
            return a[rows[0]][cols[0]]
        r, rest = rows[0], rows[1:]
        res = K.zero
        for k, c in enumerate(cols):
            if not a[r][c]:
                continue
            minor = _det(rest, cols[:k] + cols[k + 1:])
            res = res + a[r][c] * minor if k % 2 == 0 else res - a[r][c] * minor
        return res

    return _det(list(range(n)), list(range(n)))


def _opaque_generators(domain) -> list:
    gens, seen = [], set()
    while domain is not None and id(domain) not in seen:
        seen.add(id(domain))
        gens += [g for g in getattr(domain, "symbols", ()) if isinstance(g, ExpModCoefficient)]
        domain = getattr(domain, "domain", None)
    return gens


def _specialize_domain(dom, point):
    """ Domain with the generators in ``point`` removed. """
    if isinstance(dom, QuasiPolynomialRing):
        return QuasiPolynomialRing(_specialize_domain(dom.domain, point), dom.symbols,
                                   lattice=dom.lattice)
    if dom.is_PolynomialRing or dom.is_FractionField:
        ground = _specialize_domain(dom.domain, point)
        syms = [g for g in dom.symbols if g not in point]
        if not syms:
            return ground
        return ground.poly_ring(*syms) if dom.is_PolynomialRing else ground.frac_field(*syms)
    return dom


def _specialize_poly(p, dom, new, point):
    """ Substitute ``point`` into a PolyElement p of the polynomial ring dom. """
    R = dom.ring
    subs = [(g, R.domain.convert(point[s])) for g, s in zip(R.gens, R.symbols) if s in point]
    if subs:
        p = p.evaluate(subs)
        if not isinstance(p, PolyElement):         # all generators substituted
            return new.convert_from(p, dom.domain) if new != dom.domain else p
        dom = p.ring.to_domain()
    # remaining generators: substitute into the coefficients
    if new.is_PolynomialRing or new.is_FractionField:
        inner_new = new.domain
        coeffs = {m: _specialize_elem(c, dom.domain, inner_new, point) for m, c in p.items()}
        return new.ring.from_dict(coeffs) if new.is_PolynomialRing else \
            new.field.from_dict(coeffs)
    return p


def _specialize_elem(x, dom, new, point):
    if isinstance(dom, QuasiPolynomialRing):
        P, P1 = dom.domain, new.domain
        numer = {e: _specialize_elem(c, P, P1, point) for e, c in x._numer.items()}
        denom = _specialize_elem(x._denom, P, P1, point)
        return new.dtype(new, numer, denom, normalize=True)
    if dom.is_PolynomialRing:
        return _specialize_poly(x, dom, new, point)
    if dom.is_FractionField:
        R = dom.field.ring.to_domain()
        Rn = _specialize_domain(R, point)
        num = _specialize_poly(x.numer, R, Rn, point)
        den = _specialize_poly(x.denom, R, Rn, point)
        return new.quo(new.convert_from(num, Rn), new.convert_from(den, Rn))
    return x


def specialize_generators(mat: DomainMatrix, point: dict = None, seed: int = None,
                          bound: int = 100):
    """
    Substitute rational values for the opaque ExpModCoefficient generators of
    the domain of mat (at any nesting level, e.g. QQ(E), QQ[E][d] or
    QQ[E][d]{sigma}).

    Args:
        mat: DomainMatrix.
        point: Dict {generator: rational value}. Random integers from
            [-bound, bound] are used for missing generators.
        seed: Seed for the random values.

    Returns:
        Tuple (specialized matrix, point).
    """
    gens = _opaque_generators(mat.domain)
    rng = rd.Random(seed)
    point = dict(point or {})
    for g in gens:
        point.setdefault(g, sp.Rational(rng.randint(-bound, bound)))
    new = _specialize_domain(mat.domain, point)
    rows = [[_specialize_elem(x, mat.domain, new, point) for x in row]
            for row in mat.to_ddm()]
    return DomainMatrix(rows, mat.shape, new), point


def is_generically_regular(mat: DomainMatrix, trials: int = 3, seed: int = 0) -> bool:
    """
    Check if det(mat) is nonzero as a function of the opaque ExpMod generators.

    The generators are replaced by random integers and the determinant of the
    result is computed exactly (cofactor expansion for quasipolynomial
    matrices, fraction-free elimination otherwise). A nonzero value proves
    that det(mat) does not vanish identically (Schwartz-Zippel), i.e. True is
    always correct. If all trials yield zero, det(mat) vanishes identically
    with high probability and False is returned.

    Note:
        Regularity "as a function of the generators" assumes that the opaque
        coefficients are algebraically independent; it does not exclude that
        the determinant vanishes for their actual values.
    """
    if not _opaque_generators(mat.domain):
        det = det_cofactor(mat) if isinstance(mat.domain, QuasiPolynomialRing) else mat.det()
        return bool(det)
    for k in range(trials):
        spec, _ = specialize_generators(mat, seed=seed + k)
        det = det_cofactor(spec) if isinstance(spec.domain, QuasiPolynomialRing) else spec.det()
        if det:
            return True
    return False


def stieltjes_terms(e: QuasiPolynomialElement, theta: sp.Symbol, n_digits: int = None):
    """
    Time domain form of an entire quasipolynomial operator e(sigma, d).

    Writing e = sum_tau n_tau(d) sigma^tau / b(d) and dividing
    n_tau = q_tau b + r_tau, the operator applied to a function f reads

        (e f)(t) = sum_tau sum_k c_{tau,k} f^(k)(t + tau)
                   + int h(theta) f(t + theta) dtheta,

    where the polynomial parts q_tau(d) = sum_k c_{tau,k} d^k yield lumped
    evaluations and the strictly proper parts the kernel

        h(theta) = sum_tau g_tau(tau - theta) H(tau - theta),
        g_tau = L^-1{r_tau / b},

    which is computed from the residues of r_tau(s) e^(s t) / b(s) at the roots
    of b. As e is entire, h vanishes outside [min tau, max tau] and is given
    piecewise between consecutive shifts.

    Args:
        e: Entire element of a quasipolynomial ring.
        theta: Symbol for the integration variable.
        n_digits: If given, the results (coefficients and kernels, including
            the opaque atoms) are evaluated numerically with this number of
            digits. The computation itself is carried out exactly.

    Returns:
        Tuple (lumped, pieces) with the lumped terms as list of
        (coefficient, derivative order, shift) and the kernel as list of
        (lower bound, upper bound, expression in theta).
    """
    if not e:
        return [], []
    R = e.ring
    L = R.lattice
    s = sp.Dummy("s")
    t = sp.Dummy("t", real=True)
    d_sym = R.domain.symbols[0]

    def to_expr(p):
        return p.as_expr().subs(d_sym, s)

    def num(expr):
        """ numerical evaluation of the results (after the exact computation) """
        return expr.evalf(n_digits) if n_digits else expr

    b = sp.Poly(to_expr(e._denom), s)
    terms = sorted(((L.value(k), c) for k, c in e._numer.items()),
                   key=lambda kc: float(kc[0]))

    # roots of the denominator (exact if possible, numerically otherwise)
    roots = sp.roots(b) if b.degree() > 0 else {}
    if b.degree() > 0 and sum(roots.values()) < b.degree():
        roots = {}
        for r in b.nroots():
            roots[r] = roots.get(r, 0) + 1

    def is_zero(x):
        """
        Zero test by a numerical evaluation with high precision, independent of
        n_digits, as coefficients that only vanish due to the relations
        between the opaque atoms are not recognised symbolically.
        """
        return x == 0 or abs(complex(sp.N(x, 30))) < 1e-20

    lumped = []
    kernels = []
    for tau, c in terms:
        q, r = sp.div(sp.Poly(to_expr(c), s), b)
        for (k,), coeff in q.terms():
            if not is_zero(coeff):
                lumped.append((num(coeff), k, tau))
        if r.is_zero:
            continue
        # g_tau(t) = sum_{lam, j} c_{lam, j} t^j e^(lam t) from the residues
        # of r(s) e^(s t) / b(s), c_{lam, j} = F^(m-1-j)(lam) / ((m-1-j)! j!)
        # with F = (s - lam)^m r / b
        coeffs = {}
        for lam, mult in roots.items():
            F = sp.cancel(r.as_expr() * (s - lam) ** mult / b.as_expr())
            dF = F
            for k in range(mult):
                j = mult - 1 - k
                coeffs[(lam, j)] = dF.subs(s, lam) / (sp.factorial(k) * sp.factorial(j))
                dF = sp.diff(dF, s)
        kernels.append((tau, coeffs))


    pieces = []
    shifts = sorted({tau for tau, _ in terms}, key=float)
    for lo, hi in zip(shifts[:-1], shifts[1:]):
        # on (lo, hi), all kernels with tau >= hi contribute g_tau(tau - theta),
        # collected in the coefficients of theta^i e^(-lam theta)
        acc = {}
        for tau, coeffs in kernels:
            if float(tau) < float(hi):
                continue
            for (lam, j), cj in coeffs.items():
                for i in range(j + 1):
                    key = (lam, i)
                    term = cj * sp.exp(lam * tau) * sp.binomial(j, i) * tau ** (j - i) * (-1) ** i
                    acc[key] = acc.get(key, 0) + term
        h = sp.S.Zero
        for (lam, i), cf in acc.items():
            cf = sp.expand(cf)
            if not is_zero(cf):
                h += num(cf) * theta ** i * sp.exp(-lam * theta)
        if h != 0:
            pieces.append((lo, hi, h))
    return lumped, pieces


def stieltjes_expressions(mat: DomainMatrix, funcs: list, theta: sp.Symbol,
                          n_digits: int = None) -> sp.Matrix:
    """
    Apply a matrix of entire quasipolynomial operators to functions.

    The i-th element of the result is sum_j (mat_ij f_j)(t) in time domain
    form (see :func:`stieltjes_terms`), where f_j is given by the callable
    ``funcs[j](theta, k)`` returning the k-th derivative of the j-th function,
    evaluated at the shift theta, e.g. ``lambda th, k: u_j(t + th).diff(t, k)``
    or ``lambda th, k: eta_j(th, t)`` for a distributed state.

    Args:
        mat: Matrix over a quasipolynomial ring with entire elements.
        funcs: Callables (theta, k) -> expression, one per column.
        theta: Symbol for the integration variable.
        n_digits: Number of digits for a numerical evaluation (optional).

    Returns:
        Column vector of expressions.
    """
    rows = []
    for row in mat.to_ddm():
        expr = sp.S.Zero
        for e, f in zip(row, funcs):
            lumped, pieces = stieltjes_terms(e, theta, n_digits)
            for coeff, k, tau in lumped:
                expr += coeff * f(tau, k)
            for lo, hi, h in pieces:
                expr += sp.Integral(h * f(theta, 0), (theta, lo, hi))
        rows.append(expr)
    return sp.Matrix(rows)
