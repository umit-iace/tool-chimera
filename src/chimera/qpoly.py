import hashlib
from collections import defaultdict
from functools import lru_cache, reduce
from operator import ge, gt, le, lt
from typing import Any, Union

import mpmath as mp
import sympy as sp
from sympy import (
    AtomicExpr,
    CoercionFailed,
    ExactQuotientFailed,
    Expr,
    Poly,
    PolynomialRing,
)
from sympy.core.numbers import S
from sympy.core.sympify import CantSympify, sympify
from sympy.polys.domains.domain import DomainElement
from sympy.polys.constructor import construct_domain
from sympy.polys.domains.ring import Ring
from sympy.polys.matrices import DomainMatrix
from sympy.polys.orderings import lex
from sympy.polys.polyerrors import DomainError, PolynomialError, UnificationFailed
from sympy.polys.rings import PolyElement, PolyRing
from sympy.printing.defaults import DefaultPrinting

__all__ = [
    "QuasiPolynomialElement",
    "QuasiPolynomialRing",
    "lower_to_polynomial_matrix",
    "opaque_coefficient_atoms",
]


class CachedPoly:
    """
    Thin wrapper around PolyElement that memorizes factor_list().

    It holds checks for dunders and __getattr__ to see when the underlying
    poly might change.
    """

    __slots__ = ('_poly', '_factors', "_roots")

    # Regular methods that mutate the underlying dict in place.
    _MUTATING_METHODS = frozenset({
        'strip_zero',  # del self[monom]          rings.py:1327
        'imul_num',  # in-place scalar mul      used at rings.py:2324
        '_iadd_poly_monom',  # p1[ka] = ... / del p1[ka] rings.py:2480
        # dict mutators reachable as bound methods:
        'update', 'pop', 'popitem', 'clear', 'setdefault',
    })

    def __init__(self, poly: PolyElement):
        self._poly = poly
        self._factors = None
        self._roots = None

    def __hash__(self):
        return hash(self._poly)  # reuse PolyElement.__hash__

    def __call__(self, *args, **kwargs):
        return self._poly(*args, **kwargs)

    def __eq__(self, other):
        return self._poly == (other._poly if isinstance(other, CachedPoly) else other)

    def _invalidate(self):
        self._factors = None
        self._roots = None
        self._poly._hash = None

    def factor_list(self):
        if self._factors is None:
            self._factors = self._poly.factor_list()  # -> ring.dmp_factor_list
        return self._factors
    
    def all_roots(self, multiple: bool = False):
        if self._roots is None:
            P = self._poly.ring
            p = Poly.from_dict(self._poly.to_dict(), *P.symbols, domain=P.domain)
            self._roots = dict(p.all_roots(multiple=multiple))
        return self._roots

    def __getattr__(self, name):
        attr = getattr(self._poly, name)
        if name in self._MUTATING_METHODS and callable(attr):
            def guarded(*args, **kwargs):
                self._invalidate()
                return attr(*args, **kwargs)

            return guarded
        return attr

    def __setitem__(self, k, v):
        self._invalidate()
        self._poly[k] = v

    def __delitem__(self, k):
        self._invalidate()
        del self._poly[k]

    def __iadd__(self, o):
        self._invalidate()
        self._poly += o
        return self

    def __isub__(self, o):
        self._invalidate()
        self._poly -= o
        return self

    def __imul__(self, o):
        self._invalidate()
        self._poly *= o
        return self

    def __ipow__(self, o):
        self._invalidate()
        self._poly **= o
        return self


class QuasiPolynomialElement(DomainElement, DefaultPrinting, CantSympify):
    """Element of univariate quasipolynomial ring."""

    __slots__ = (
        "ring",
        "_numer",
        "_denom",
        "_hash",
        "_degmin",
        "_degmax",
        "_poles",
        "_entire"
    )

    is_Poly = False
    is_QPoly = True

    def __init__(self, ring, numer, denom=None, normalize=True):
        self.ring = ring
        P = ring.domain  # Polynomial domain K[s]

        numer = {
            exp: P.convert(coeff)  # this will fail if a FractionElement is provided
            for exp, coeff in numer.items()
            if coeff  # this will filter zero coefficients
        }

        if denom is None:
            denom = P.one
        else:
            denom = P.convert(denom)

        if not denom:
            raise ZeroDivisionError("zero quasipolynomial denominator")
        if ring.symbols[0] in denom.ring.symbols:
            raise ValueError("Denominator must no contain any shift operators")

        if not numer:
            denom = P.one
        elif normalize:
            numer, denom = self.normalize_fraction(P, numer, denom)
        else:
            numer, denom = self.normalize_denominator(P, numer, denom)

        self._numer = numer
        self._denom = denom
        self._hash = None
        self._degmin = None
        self._degmax = None
        self._poles = None
        self._entire = None

    def new(self, numer, denom=None, normalize=True):
        """Create a new quasi polynomial element in the same ring."""
        return self.__class__(self.ring, numer, denom, normalize)

    def parent(self):
        return self.ring.to_domain()

    @staticmethod
    def is_polynomial(sym):
        return False

    @staticmethod
    def is_rational_function(sym):
        return False

    def is_proper(self):
        n_deg = max([max(n.degree, 0) for n in self._numer.values()])
        d_deg = max(self._denom.degree, 0)
        return d_deg >= n_deg

    def __hash__(self):
        # TODO
        _hash = self._hash
        if _hash is None:
            self._hash = _hash = hash((self.ring,
                                       frozenset(self._numer.items()),
                                       self._denom))
        return _hash

    def lift(self, ring) -> "QuasiPolynomialElement":
        """ Convert self into the (larger) quasipolynomial ring ``ring``. """
        if ring == self.ring:
            return self
        return ring.convert_from(self, self.ring)

    def _unified(f, g):
        """
        Bring f and g into a common ring if g is a quasipolynomial or
        polynomial from a different (e.g. extended) ring.
        """
        if isinstance(g, QuasiPolynomialElement):
            if g.ring == f.ring:
                return f, g
            R = f.ring.unify(g.ring)
            return f.lift(R), g.lift(R)
        if isinstance(g, PolyElement) and g.ring != f.ring.domain.ring:
            R = f.ring.extend(f.ring.domain.unify(g.ring.to_domain()))
            return f.lift(R), g.set_ring(R.domain.ring)
        return f, g

    def copy(self):
        """Return a copy of quasi polynomial self."""
        return self.new(self._numer, self._denom, normalize=False)

    def subs(self, x, a=None):
        # TODO
        raise NotImplementedError
        if isinstance(x, list) and a is None:
            f = self.copy()
            for X, a in x:
                f = f.subs(X, a)
            return f

        ring = self.ring
        a = ring.domain.convert(a)
        terms = {}
        for monom, coeff in self.iterterms():
            terms[monom.subs(x, a)] = coeff.subs(x, a)
        syms = [s.subs(x, a) for s in ring.symbols]

    def as_expr(self):
        den_expr = self._denom.as_expr()
        rat_coeffs = {
            exp: coeff.as_expr() / den_expr
            for exp, coeff in self._numer.items()
        }
        return self.dict_to_expr(rat_coeffs, *self.ring.symbols)

    def __bool__(f):
        return len(f._numer) > 0

    def __eq__(q1, q2):
        if not q2:
            return not q1

        try:
            q1, q2 = q1._unified(q2)
            q2 = q1.ring.convert(q2)
        except (CoercionFailed, UnificationFailed):
            # not comparable (e.g. float('inf'), which sympy's
            # Domain.__contains__ tests for), hence not equal
            return False
        if q1._numer == q2._numer and q1._denom == q2._denom:
            return True

        return False

    def sort_key(self):
        return (len(self), self.terms())

    def _cmp(q1, q2, op):
        if q1.ring.is_element(q2):
            return op(q1.degree(), q2.degree())
        else:
            return NotImplemented

    def __lt__(p1, p2):
        return p1._cmp(p2, lt)

    def __le__(p1, p2):
        return p1._cmp(p2, le)

    def __gt__(p1, p2):
        return p1._cmp(p2, gt)

    def __ge__(p1, p2):
        return p1._cmp(p2, ge)

    # def to_dict(self):
    #     return dict(self)

    @property
    def numer(self):
        """ Return the numerator as quasi polynomial. """
        return self.new(self._numer, self.ring.domain.one, normalize=False)

    @property
    def denom(self):
        """ Return the denominator polynomial. """
        return self._denom
    
    @property
    def poles(self):
        if self._poles is None:
            P = self._denom.ring
            p = Poly.from_dict(self._denom.to_dict(), *P.symbols, domain=P.domain)
            self._poles = dict(p.all_roots(multiple=False))
        return self._poles

    @property
    def is_monomial(self):
        return not self or len(self._numer) == 1

    @property
    def is_monic(self):
        return self.coeff_numer(self.degmax()) == self.ring.domain.one

    @property
    def is_primitive_monomial(self):
        return self.is_monomial and not self.is_monic

    @property
    def is_zero(f):
        return not f

    @property
    def is_one(f):
        return f == f.ring.one

    @classmethod
    def from_qpoly(cls, ring: Ring, expr):
        """ For backward compatibility """
        return cls.from_dict(ring, expr.as_dict())

    @classmethod
    def from_expr(cls, ring: Ring, expr: sp.Expr):
        return cls.from_dict(ring, cls.dict_from_expr(expr, ring))

    @classmethod
    def from_list(cls, ring: Ring, exp_coeff_list: list[tuple]):
        return cls.from_dict(ring, {k: v for k, v in exp_coeff_list})

    @classmethod
    def from_dict(cls, ring: Ring, exp_coeff_map: dict):
        P = ring.domain
        F = P.get_field()

        # convert everything to FractionElements
        rat_coeffs = {}
        for exp, coeff in exp_coeff_map.items():
            if not coeff :
                continue

            if not isinstance(coeff , DomainElement):
                coeff  = F.from_sympy(coeff)

            coeff  = F.convert(coeff)
            rat_coeffs[exp] = coeff
        return cls.from_fraction_coefficients(ring, rat_coeffs)

    @classmethod
    def from_fraction_coefficients(cls, ring: Ring, coeffs: dict):
        P = ring.domain

        if not coeffs:
            return ring.zero

        denom = P.one
        for frac in coeffs.values():
            denom = P.lcm(denom, frac.denom)

        numer = {}
        for exp, frac in coeffs.items():
            scale = P.exquo(denom, frac.denom)
            coeff = frac.numer * scale
            if coeff:
                numer[exp] = coeff

        return cls(ring, numer, denom, normalize=True)

    def __pos__(self):
        return self

    def __neg__(f):
        return f.neg()

    # The binary operators return NotImplemented for operands that cannot be
    # converted into the ring (e.g. a DomainMatrix), such that Python falls
    # back to the reflected operation of the other operand (as for sympy's
    # PolyElement).

    def __add__(f, g):
        try:
            return f.add(g)
        except CoercionFailed:
            return NotImplemented

    def __radd__(f, g):
        try:
            return f.add(g)
        except CoercionFailed:
            return NotImplemented

    def __sub__(f, g):
        try:
            return f.sub(g)
        except CoercionFailed:
            return NotImplemented

    def __rsub__(f, g):
        try:
            return f.neg().add(g)
        except CoercionFailed:
            return NotImplemented

    def __mul__(f, g):
        try:
            return f.mul(g)
        except CoercionFailed:
            return NotImplemented

    def __rmul__(f, g):
        try:
            return f.mul(g)
        except CoercionFailed:
            return NotImplemented

    def __divmod__(f, g):
        f, g = f._unified(g)
        g = f.ring.convert(g)
        return f.div(g)

    def __rdivmod__(f, g):
        f, g = f._unified(g)
        g = f.ring.convert(g)
        return g.div(f)

    def __mod__(f, g):
        return f.div(g)[1]

    def __rmod__(f, g):
        return g.div(f)[1]

    def __floordiv__(f, g):
        return f.__divmod__(g)[0]

    def __rfloordiv__(f, g):
        return g.__rdivmod__(f)[0]

    def __truediv__(f, g):
        f, g = f._unified(g)
        g = f.ring.convert(g)
        return f.exquo(g)

    def __rtruediv__(f, g):
        f, g = f._unified(g)
        g = f.ring.convert(g)
        return g.exquo(f)

    def __pow__(self, n):
        """
        Raise quasipolynomial to the integer power ``n``.

        Monomials c(s)/q(s) * sigma**tau may be raised to any integer power
        (negative powers invert them, which is possible as c contains no
        shifts), general quasipolynomials only to nonnegative powers.
        """
        if not isinstance(n, int):
            raise TypeError(f"Integer exponent expected, got {n!r}")
        ring = self.ring
        if not n:
            if self:
                return ring.one
            else:
                raise ValueError("0**0")
        if len(self._numer) == 1:
            (monom, coeff), = self._numer.items()
            if n > 0:
                return self.new({monom * n: coeff**n}, self._denom**n, normalize=True)
            return self.new({monom * n: self._denom**-n}, coeff**-n, normalize=True)
        if n < 0:
            raise ValueError("Only monomials can be raised to negative powers")

        # binary exponentiation
        result, base = ring.one, self
        while True:
            if n & 1:
                result = result * base
            n >>= 1
            if not n:
                return result
            base = base * base

    def __str__(self):
        return str(
            f"QuasiPolynomialElement({self.exponents()}, domain={self.ring.domain})"
        )

    def add_ground(f, g):
        f, g = f._unified(g)
        P = f.ring.domain
        if not P.of_type(g):
            raise TypeError("add_ground only allowed for elements from coefficient ring")

        numer = dict(f._numer)
        numer[0] = numer.get(0, P.zero) + P.convert(g)
        if not numer[0]:
            del numer[0]

        return f.new(numer, f._denom, normalize=False)

    def add(f, g):
        f, g = f._unified(g)
        ring = f.ring
        P = ring.domain

        if ring.domain.of_type(g):
            return f.add_ground(g)
        if not f:
            return g
        if not g:
            return f

        g = ring.convert(g)
        if f._denom == g._denom:
            # easy path
            numer = dict(f._numer)
            denom = f._denom
            g_scale = P.one
        else:
            denom = P.lcm(f._denom, g._denom)
            f_scale = P.exquo(denom, f._denom)
            g_scale = P.exquo(denom, g._denom)
            # scale f's part of new numerator
            numer = {
                exp: coeff * f_scale
                for exp, coeff in f._numer.items()
            }

        # add them together
        for exp, coeff in g._numer.items():
            coeff_new = numer.get(exp, P.zero) + coeff * g_scale
            if coeff_new:
                numer[exp] = coeff_new
            else:
                numer.pop(exp, None)

        # construct new qpoly
        return f.new(numer, denom, False)


    @staticmethod
    def _chop_coeff(cff):
        if cff.field.domain.is_Exact:
            return cff

        tol = 10 * cff.field.domain.dtype(2) ** -53  # ~1.1e-16, or just use 1e-16
        c_cff = cff.new(chop_poly(cff.numer, tol),
                        chop_poly(cff.denom, tol))
        return c_cff

    def neg(f):
        numer = {exp: -cff for exp, cff in f._numer.items()}
        return f.new(numer, f.denom, normalize=False)

    def sub(f, g):
        return f.add(-g)

    def mul(f, g):
        f, g = f._unified(g)
        ring = f.ring
        g = ring.convert(g)

        if not f or not g:
            return ring.zero

        P = ring.domain
        numer = {}
        for f_exp, f_coeff in f._numer.items():
            for g_exp, g_coeff in g._numer.items():
                exp = f_exp + g_exp

                # accumulate all contributions to the same exponent
                coeff_new = numer.get(exp, P.zero) + f_coeff * g_coeff
                if coeff_new:
                    numer[exp] = coeff_new
                else:
                    numer.pop(exp, None)

        denom = f._denom * g._denom
        return f.new(numer, denom, True)

    def _qdiv(f, g):
        """
        Quasipolynomial long division

        Warning this may result in qpolys that are not entire
        """
        if g.degree() > f.degree():
            raise ValueError("Ambiguous data: dividend has higher degree than divisor.")

        g_dmax = g.degmax()
        g_dmin = g.degmin()
        if g_dmax == g_dmin:
            q = f._monom_div(g)
            r = f.ring.zero
        else:
            q = f.ring.zero
            r = f
            while True:
                r_dmax = r.degmax()
                r_dmin = r.degmin()

                max_done = r_dmax <= g_dmax
                min_done = r_dmin >= g_dmin

                if not max_done:
                    mode = "leading"
                elif not min_done:
                    mode = "trailing"
                else:
                    break

                q_k = r.boundary_ratio(g, mode=mode)
                r = r - q_k * g
                q = q + q_k

        return q, r
        # q_star, p = q.to_entire()
        # r_star = r + p * g
        # return q_star, r_star

    def div(f, g):
        f, g = f._unified(g)
        R = f.ring
        P = R.domain

        if P.of_type(g):
            return f.new(f.numer, f.denom * g)
        if not R.is_element(g):
            g = R.convert(g)

        if g.is_zero:
            raise ZeroDivisionError()
        if g.is_one:
            return f, R.zero
        if g.is_monomial:
            return f.quo_monom(g), R.zero

        return f._qdiv(g)

    def rdiv(f, g):
        fi = f ** (-1)
        g = f.ring(g)
        return g.mul(fi)

    def _monom_div(f, g):
        """ Divide by a monomial """
        g_exp, g_coeff = list(g._numer.items())[0]
        g_den = g.denom

        denom = f.denom * g_coeff
        numer = {
            exp - g_exp: coeff * g_den
            for exp, coeff in f._numer.items()
        }
        return f.new(numer, denom, True)

    def quo_monom(f, g):
        if not g:
            raise ZeroDivisionError()
        if len(g._numer) != 1:
            raise ValueError(f"Expression '{g}' is not a monomial")
        if g.is_one:
            return f
        return f._monom_div(g)

    def exquo(f, g):
        q, r = f.div(g)
        if not r:
            return q
        else:
            raise ExactQuotientFailed(f, g)

    def _unify_coeffs(self, fc, gc) -> tuple[Any, Any]:
        new_dom = fc.field.to_domain().unify(gc.field.to_domain())
        fn = new_dom.convert_from(fc, fc.field.to_domain())
        gn = new_dom.convert_from(gc, gc.field.to_domain())
        return fn, gn

    def _eval_is_polynomial(self, gens):
        return False

    def as_numer_denom(self):
        """
        Return QuasiPolynomial with coefficient polynomials and their normalized common denominator
        """
        return self.numer, self.denom

    @property
    def is_entire(self):
        if self._entire is None:
            self._entire = self._check_for_singularities()
        return self._entire
    
    def _check_for_singularities(self, tol=1e-6, dps=30):
        """
        Check numerically whether every pole of the denominator is cancelled
        by a zero of the numerator with at least the same multiplicity.

        For a pole p of multiplicity m, the conditions

            n^(k)(p) = 0,  k = 0, ..., m-1

        are tested, where n(s) = sum_tau n_tau(s) exp(tau*s). Derivatives are
        evaluated via the Leibniz rule

            (n_tau e^{tau s})^(k) = e^{tau s} sum_j C(k,j) tau^j n_tau^(k-j)(s),

        so no symbolic derivatives or evaluations are required. Multiplicities
        are obtained exactly by a square-free factorisation of the
        denominator, the roots of each factor are computed numerically.

        Args:
            tol: Relative tolerance; a residual is considered zero if
                ``|sum of terms| <= tol * sum |terms|``.
            dps: Decimal digits used for the numerical computations.

        Returns:
            True if no singularities are present, False otherwise.
        """
        from math import comb

        import mpmath as mp

        if not self:
            return True

        P = self.ring.domain
        var = P.symbols[0]

        # exact square-free factorisation of the denominator -> multiplicities
        den = Poly(self._denom.as_expr(), var)
        if den.degree() <= 0:
            return True
        factors = den.sqf_list()[1]
        # cheap factors (e.g. s = 0) first, to fail early
        factors.sort(key=lambda fm: fm[0].degree())

        with mp.workdps(dps):
            prec = mp.mp.prec

            def to_mp(x):
                return mp.mpmathify(sp.sympify(x)._to_mpmath(prec))

            # lazily converted numerator: list of (tau, dense coeffs low->high)
            terms = None

            def convert_terms():
                res = []
                for tau, coeff in self._numer.items():
                    dense = [mp.mpf(0)] * (coeff.degree() + 1)
                    for (i,), c in coeff.terms():
                        dense[i] = to_mp(P.domain.to_sympy(c))
                    res.append((to_mp(tau), dense))
                return res

            def poly_deriv(c, n, x):
                # value of the n-th derivative of sum_i c_i x^i (Horner)
                acc = mp.mpf(0)
                for i in range(len(c) - 1, n - 1, -1):
                    f = 1
                    for t in range(n):
                        f *= i - t
                    acc = acc * x + f * c[i]
                return acc

            for fac, m in factors:
                if fac.degree() == 1:
                    # exact root, avoids the iterative root finder
                    a, b = fac.all_coeffs()
                    roots = [to_mp(-b / a)]
                else:
                    roots = [to_mp(r) for r in fac.nroots(n=dps, maxsteps=200)]

                if terms is None:
                    terms = convert_terms()

                for p in roots:
                    exps = [mp.exp(tau * p) for tau, _ in terms]
                    for k in range(m):
                        val = mp.mpf(0)
                        scale = mp.mpf(0)
                        for (tau, c), e in zip(terms, exps):
                            for j in range(k + 1):
                                t = comb(k, j) * tau**j * e * poly_deriv(c, k - j, p)
                                val += t
                                scale += abs(t)
                        if abs(val) > tol * scale:
                            return False

        return True

    def to_entire(self):
        """
        Compute a correction factor such that self + corr is entire

        Results are returned in the coefficient ring of self, extended by the
        generators required for the Hermite interpolant (see :class:`ExpMod`).
        """
        if self.is_entire:
            return self, self.ring.zero

        h = self.hermite_interpolator()

        # the interpolant may require an extended coefficient ring
        f = self.lift(self.ring.extend(h.ring))
        corr = f.new({0: h}, f.denom, normalize=False)

        entire = f - corr
        return entire, corr

    def to_ground(self) -> PolyElement:
        """
        Return the polynomial in the coefficient ring K[d] represented by self.

        Raises:
            CoercionFailed: If self contains shifts or is not polynomial in d.
        """
        if any(exp != 0 for exp in self._numer):
            raise CoercionFailed(f"{self} contains shifts and cannot be lowered to K[d]")
        P = self.ring.domain
        num = self._numer.get(S.Zero, P.zero)
        if not num:
            return P.zero
        den = self._denom
        if den == P.one:
            return num
        q, r = num.div(den)                   # exact division in K[d]
        if r:
            raise CoercionFailed(f"{self} is not polynomial in {P.symbols}")
        return q

    def hermite_interpolator(self) -> PolyElement:
        """
        Construct the unique polynomial h with deg(h) < D = deg(denom) such that

            h^(j)(lambda_i) = numer^(j)(lambda_i),  j = 0, ..., m_i - 1,

        for all roots lambda_i of the denominator with multiplicity m_i, i.e.
        (numer - h) / denom is entire.

        No roots are computed and no linear system is solved. Hermite
        interpolation at the roots of denom is the reduction modulo denom,
        extended to entire functions. It is compatible with sums and products,
        hence

            h = sum_tau (n_tau * r_tau) mod denom,   r_tau := exp(tau*s) mod denom,

        where r_tau is computed by :class:`ExpMod` (exact for the factor s^a of
        denom, opaque :class:`ExpModCoefficient` atoms for the rest).

        Returns:
            Hermite interpolation polynomial (element of the coefficient ring).
        """
        return hermite_interpolants([self._numer], self._denom)[0]

    @staticmethod
    def dict_to_expr(exp_coeff_map: dict, *gens: sp.Symbol) -> sp.Expr:
        """
        Helper function to build an expr from a dict
        """
        assert len(gens) == 1
        expr = S.Zero
        for k, v in exp_coeff_map.items():
            expr += v.as_expr() * gens[0] ** k
        return expr

    @staticmethod
    def list_to_expr(exp_coeff_pairs: list, *gens: sp.Symbol) -> sp.Expr:
        """
        Helper function to build an expr from a list
        """
        assert len(gens) == 1
        expr = 0
        for k, v in exp_coeff_pairs:
            expr += v * gens[0] ** k
        return expr

    @staticmethod
    def dict_from_expr(expr: sp.Expr, ring: Ring) -> dict[sp.Expr, sp.Expr]:
        """
        Variant of polyutils '_parallel_dict_from_expr_if_gens' that will
        work with rational powers of generators in an expression and thus
        create powers and coefficients of a generalized polynomial.
        """
        q_gen = ring.symbols[0]

        expr = sp.sympify(expr)
        if expr.is_Poly:
            if expr.gen == q_gen:
                return expr.as_dict()
            else:
                expr = expr.as_expr()

        w = sp.Wild("w")
        if not isinstance(q_gen, sp.Symbol):
            # fix issues with compound generators
            if isinstance(q_gen, sp.exp):
                r = q_gen.func(q_gen.exp * w)
                q_gen = sp.Dummy(positive=True)
                expr = expr.replace(r, q_gen ** w)
            else:
                print("Warning compound generators may cause problems")

        # convert to dict of fractions
        e_c_map = exponent_coeff_dict(expr, q_gen)
        return e_c_map

    @property
    def gen(self) -> sp.Symbol:
        return self.ring.symbols[0]

    def degree(self) -> sp.Expr:
        return self.degmax() - self.degmin()

    def degmin(self) -> sp.Expr:
        if self._degmin is None:
            self._degmin = self._smin(self.exponents(), default=sp.S.Infinity)
        return self._degmin

    def degmax(self) -> sp.Expr:
        if self._degmax is None:
            self._degmax = self._smax(self.exponents(), default=sp.S.Infinity)
        return self._degmax

    def _smax(self, args, default=0):
        m = None
        for a in args:
            if m is None or sp.assumptions.ask(a > m):
                m = a
        return default if m is None else m

    def _smin(self, args, default=0):
        m = None
        for a in args:
            if m is None or sp.assumptions.ask(a < m):
                m = a
        return default if m is None else m

    def LT(self):
        """ Return the leading term """
        dm = self.degmax()
        return self.new({dm: self._numer[dm]}, self._denom)

    def TT(self):
        """ Return the trailing term """
        dm = self.degmin()
        return self.new({dm: self._numer[dm]}, self._denom)

    def LM(self):
        """ Return the leading monom """
        return self.new({self.degmax(): 1})

    def TM(self):
        """Return the trailing monom"""
        return self.new({self.degmin(): 1})

    def LC(self) -> sp.Expr:
        """Return the Leading coefficient"""
        return self.coeff_fraction(self.degmax())

    def TC(self) -> sp.Expr:
        """Return the Trailing coefficient"""
        return self.coeff_fraction(self.degmin())

    def exponents(self) -> list[sp.Expr]:
        return list(self._numer.keys())

    def coefficients(self) -> list[tuple[sp.Expr, sp.Expr]]:
        return [self.coeff_pair(e) for e in self.exponents()]

    def coeff_numer(self, exp):
        return self._numer.get(exp, self.ring.domain.zero)

    def coeff_pair(self, exp):
        return self._numer.get(exp, self.ring.domain.zero), self._denom

    def coeff_fraction(self, exp):
        """ Return the coefficient of sigma**exp as reduced fraction. """
        P = self.ring.domain
        numer = self._numer.get(exp, P.zero)
        denom = self._denom
        if numer and denom.degree() > 0:
            gcd, (numer,) = self._coefficient_gcd(P, [numer], denom)
            if gcd != P.one:
                denom = P.exquo(denom, gcd)
        elif not numer:
            denom = P.one
        # already reduced, avoid the generic cancel of FracField.new
        return P.get_field().field.raw_new(numer, denom)

    def numer_iterterms(self):
        """Iterator over terms of a quasipolynomial. """
        return iter(self._numer.items())

    def diff(f, x):
        """Compute partial derivative w.r.t. ``x``.

        This will take into account that we have q_gen = exp(c_gen)

        With g = gcd(d, d'), u = d / g and v = d' / g the quotient rule reads

            (n / d)' = (n' u - n v) / (d u),

        so for d = prod p_i^m_i the new denominator is prod p_i^(m_i + 1)
        instead of d^2. If n / d is reduced, so is the result; only the gcd
        of the denominator and its derivative is required.
        """
        P = f.ring.domain
        x_gen = P.gens[P.symbols.index(x)]

        d = f.denom
        d_dx = d.diff(x_gen)
        if d_dx:
            g = P.gcd(d, d_dx)
            u, v = P.exquo(d, g), P.exquo(d_dx, g)
        else:
            u, v = P.one, P.zero

        numer_dx = {}
        for exp, coeff in f._numer.items():
            c_dx = (coeff.diff(x_gen) + coeff * exp) * u - coeff * v
            if c_dx:
                numer_dx[exp] = c_dx

        return f.new(numer_dx, d * u, normalize=False)

    def boundary_ratio(f, g, *, mode: str):
        ring = f.ring
        g = ring.convert(g)

        if mode == "leading":
            f_deg = f.degmax()
            g_deg = g.degmax()
        elif mode == "trailing":
            f_deg = f.degmin()
            g_deg = g.degmin()
        else:
            raise ValueError("Invalid mode")

        f_num = f.coeff_numer(f_deg)
        g_num = g.coeff_numer(g_deg)

        if not g_num:
            raise ZeroDivisionError("zero pivot coefficient")

        quotient_num = f_num * g._denom
        quotient_den = g_num * f._denom

        return f.new({f_deg - g_deg: quotient_num}, quotient_den, True)

    @staticmethod
    def normalize_fraction(poly_ring, numer: dict[sp.Expr, DomainElement], denom: DomainElement):
        """
        Perform a full normalisation
        """
        P = poly_ring

        if not numer:
            return {}, P.one

        gcd, coeffs = QuasiPolynomialElement._coefficient_gcd(P, list(numer.values()), denom)
        if gcd != P.one:
            denom = P.exquo(denom, gcd)
            numer = dict(zip(numer.keys(), coeffs))

        return QuasiPolynomialElement.normalize_denominator(P, numer, denom)

    @staticmethod
    def _coefficient_gcd(poly_ring, polys: list, denom):
        """
        Compute g = gcd(denom, *polys) and the quotients c / g of the polys.

        For coefficients containing opaque atoms the generic gcd (subresultants
        over EX) suffers from expression swell, hence trial division with the
        factors of denom is used in that case.
        """
        P = poly_ring
        res = QuasiPolynomialElement._gcd_ground_denominator(P, polys, denom)
        if res is not None:
            return res
        res = QuasiPolynomialElement._gcd_flattened(P, polys, denom)
        if res is not None:
            return res

        if denom.degree() > 0 and QuasiPolynomialElement._has_opaque_atoms(P, polys):
            res = QuasiPolynomialElement._gcd_by_trial_division(P, polys, denom)
            if res is not None:
                return res

        gcd = denom
        for coeff in polys:
            gcd = P.gcd(gcd, coeff)
            if gcd == P.one:
                break
        if gcd == P.one:
            return gcd, polys
        return gcd, [P.exquo(c, gcd) for c in polys]

    @staticmethod
    def _gcd_ground_denominator(poly_ring, polys: list, denom):
        """
        Fast path of :meth:`_coefficient_gcd` for coefficient rings
        P = K[d] with K = k[E_1, ..., E_m] a polynomial ring (e.g. the
        generators introduced by :class:`ExpMod`) and a denominator in k[d].

        Writing c = sum_e E^e c_e(d) with c_e in k[d], a polynomial g in k[d]
        divides c iff it divides all c_e. As every divisor of the E-free denom
        is E-free, gcd(denom, *polys) = gcd(denom, all c_e), which only
        requires univariate gcds over k instead of a multivariate gcd over K.

        Returns:
            Tuple (gcd, [c / gcd for c in polys]), or None if not applicable.
        """
        P = poly_ring
        K = P.domain
        if not getattr(K, "is_PolynomialRing", False) or denom.degree() <= 0:
            return None
        if not all(c.is_ground for c in denom.values()):
            return None                       # denom contains the E_i

        k = K.domain
        U = k.poly_ring(*P.symbols).ring      # k[d]
        Kr = K.ring

        g = U.from_dict({m: c.LC for m, c in denom.items()})
        components = []                       # per poly: {E-monom: element of k[d]}
        for c in polys:
            comp = defaultdict(dict)
            for d_monom, kc in c.items():
                for e_monom, q in kc.items():
                    comp[e_monom][d_monom] = q
            comp = {e: U.from_dict(v) for e, v in comp.items()}
            components.append(comp)
            for v in comp.values():
                if g.degree() > 0:
                    g = g.gcd(v)

        if g.degree() <= 0:
            return P.one, polys

        g = g.monic()
        quotients = []
        for comp in components:
            terms = defaultdict(dict)
            for e_monom, v in comp.items():
                for d_monom, q in v.exquo(g).items():
                    terms[d_monom][e_monom] = q
            quotients.append(P.ring.from_dict(
                {d_monom: Kr.from_dict(e_terms) for d_monom, e_terms in terms.items()}
            ))
        gcd = P.ring.from_dict({m: Kr.ground_new(c) for m, c in g.items()})
        return gcd, quotients

    @staticmethod
    def _gcd_flattened(poly_ring, polys: list, denom):
        """
        Fast path of :meth:`_coefficient_gcd` for coefficient rings
        P = K[d] with K = k[E_1, ..., E_m], k = QQ or ZZ, whose elements
        (including denom) contain the E_i.

        sympy treats K[d] recursively, i.e. as polynomials in d with
        coefficients in K, for which only the (slow) subresultant gcd is
        available. In the flat ring k[E_1, ..., E_m, d] the much faster
        heuristic gcd over ZZ is used instead.

        Returns:
            Tuple (gcd, [c / gcd for c in polys]), or None if not applicable.
        """
        P = poly_ring
        K = P.domain
        if not getattr(K, "is_PolynomialRing", False) or denom.degree() <= 0:
            return None
        k = K.domain
        if not (k.is_QQ or k.is_ZZ):
            return None

        F = k.poly_ring(*(K.symbols + P.symbols)).ring     # k[E, d]
        Kr = K.ring

        def flatten(p):
            return F.from_dict({e + m: q for m, c in p.items() for e, q in c.items()})

        def unflatten(f):
            n = len(K.symbols)
            terms = defaultdict(dict)
            for monom, q in f.items():
                terms[monom[n:]][monom[:n]] = q
            return P.ring.from_dict({m: Kr.from_dict(t) for m, t in terms.items()})

        g = flatten(denom)
        flat = [flatten(c) for c in polys]
        for f in flat:
            g = g.gcd(f)
            if g.is_ground:
                return P.one, polys

        # keep the gcd a polynomial in d (it divides denom), normalised as in K[d]
        gcd = unflatten(g)
        if gcd.degree() <= 0:
            return P.one, polys
        return gcd, [unflatten(f.exquo(g)) for f in flat]

    @staticmethod
    def _exact_quotient(poly_ring, c, f):
        """
        Return c / f if f divides c, None otherwise (f monic).

        Synthetic division on sympy expressions, normalised by ``expand``
        instead of the ``cancel`` that EX performs after every operation.
        This suffices as the coefficients are linear combinations of opaque
        atoms (and algebraic numbers). If a vanishing remainder is not
        recognised, None is returned, i.e. the caller keeps the fraction
        unreduced.
        """
        P = poly_ring
        K = P.domain
        n, m = c.degree(), f.degree()
        if n < m:
            return None if c else P.zero

        cc = [S.Zero] * (n + 1)
        for (i,), ci in c.terms():
            cc[i] = K.to_sympy(ci)
        fc = [S.Zero] * (m + 1)
        for (j,), fj in f.terms():
            fc[j] = K.to_sympy(fj)

        quo = {}
        for k in range(n - m, -1, -1):
            q_k = sp.expand(cc[k + m])
            if q_k != 0:
                quo[(k,)] = K.from_sympy(q_k)
                for j in range(m):
                    cc[k + j] -= q_k * fc[j]

        if any(sp.expand(r) != 0 for r in cc[:m]):
            return None
        return P.ring.from_dict(quo) if quo else P.zero

    @staticmethod
    def _vanish_numerically(poly_ring, polys: list, f_expr, x, dps: int = 30) -> bool:
        """
        Check numerically if all polys vanish at one root of f.

        Used as a cheap necessary condition before exact trial division: if
        the check fails, f cannot divide all polys. A wrong positive answer is
        harmless (the exact division decides), a wrong negative answer only
        leaves a fraction unreduced.
        """
        K = poly_ring.domain
        try:
            root = Poly(f_expr, x).nroots(n=dps)[0]
        except Exception:
            return True
        with mp.workdps(dps):
            prec = mp.mp.prec
            r = mp.mpmathify(sympify(root)._to_mpmath(prec))
            for c in polys:
                val = mp.mpf(0)
                scale = mp.mpf(0)
                for (i,), ci in c.terms():
                    t = mp.mpmathify(K.to_sympy(ci)._to_mpmath(prec)) * r**i
                    val += t
                    scale += abs(t)
                if abs(val) > mp.mpf(10) ** (-dps // 2) * scale:
                    return False
        return True

    @staticmethod
    def _has_opaque_atoms(poly_ring, polys) -> bool:
        """
        Check if any coefficient contains opaque
        :class:`ExpModCoefficient` values.
        """
        K = poly_ring.domain
        if not K.is_EX:
            return False
        for p in polys:
            for c in p.values():
                if K.to_sympy(c).has(ExpModCoefficient):
                    return True
        return False

    @staticmethod
    def _gcd_by_trial_division(poly_ring, polys: list, denom):
        """
        Compute gcd(denom, *polys) by trial division with the factors of denom.

        Since the gcd divides denom, it is the product of the factors f of
        denom, each raised to the highest power (up to its multiplicity in
        denom) that divides all polys. Only ``rem`` by (usually rational) monic
        factors is required, which avoids the expression swell of the
        subresultant gcd for coefficients containing opaque atoms.

        Factors are computed by :func:`sympy.factor_list` and may therefore
        miss splittings that require an algebraic extension. In that case the
        result is a common divisor that is not maximal, i.e. the fraction is
        correct but possibly not fully reduced.

        Returns:
            Tuple (gcd, [c / gcd for c in polys]), or None if denom cannot be
            factored.
        """
        P = poly_ring
        x = P.symbols[0]
        try:
            _, factors = sp.factor_list(P.to_sympy(denom), x)
        except (PolynomialError, DomainError, CoercionFailed, NotImplementedError):
            return None

        gcd = P.one
        for f_expr, mult in factors:
            f = P.from_sympy(f_expr)
            if f.degree() <= 0:
                continue
            f = f.monic()

            # cheap necessary condition: f | c requires c(root of f) = 0
            if not QuasiPolynomialElement._vanish_numerically(P, polys, f_expr, x):
                continue

            # highest k <= mult such that f^k divides all polys
            k = 0
            current = polys
            while k < mult:
                quotients = []
                for c in current:
                    q = QuasiPolynomialElement._exact_quotient(P, c, f)
                    if q is None:
                        break
                    quotients.append(q)
                else:
                    current = quotients
                    k += 1
                    continue
                break

            if k:
                gcd *= f**k
                polys = current
        return gcd, polys

    @staticmethod
    def normalize_denominator(poly_ring: Ring, numer: dict[sp.Expr, DomainElement], denom: DomainElement):
        K = poly_ring.domain
        d_lc = denom.LC

        if d_lc == K.one:
            return numer, denom

        if K.is_Field:
            lc_inv = K.exquo(K.one, d_lc)
            numer = {exp: coeff.mul_ground(lc_inv) for exp, coeff in numer.items()}
            denom = denom.mul_ground(lc_inv)

        return numer, denom


class QuasiPolynomialRing(Ring):
    """Domain for quasipolynomials"""

    is_PolynomialRing = is_Poly = False
    is_QuasiPolynomialRing = is_QPoly = True

    is_Composite = True
    is_Field = False

    has_assoc_Ring = True
    has_assoc_Field = False

    dtype = QuasiPolynomialElement

    def __init__(self, coefficient_ring, shift_symbol, order=lex):
        # Note: sympy's Domain.unify_composite constructs unified domains as
        # cls(K0.dom.unify(K1.dom), symbols, order). Hence ``dom`` is the
        # coefficient ring (as for PolynomialRing) and ``shift_symbol`` may
        # also be given as a tuple of symbols.
        if isinstance(shift_symbol, (tuple, list)):
            symbols = tuple(shift_symbol)
        else:
            symbols = (shift_symbol,)
        if len(symbols) != 1 or not getattr(coefficient_ring, "symbols", ()):
            raise UnificationFailed(
                f"Cannot construct a quasipolynomial ring in {symbols} "
                f"over {coefficient_ring}, a polynomial coefficient ring and "
                f"a single shift symbol are required."
            )

        self.domain = self.dom = coefficient_ring
        self.symbols = symbols
        self.order = sp.polys.orderings.monomial_key(order)

    def __eq__(self, other):
        return (
            isinstance(other, QuasiPolynomialRing)
            and self.domain == other.domain
            and self.symbols == other.symbols
        )

    def __hash__(self):
        return hash((self.__class__.__name__, self.domain, self.symbols))

    def __str__(self):
        return str(self.domain) + "{" + ",".join(map(str, self.symbols)) + "}"

    @property
    def zero(self):
        return self.dtype(self, {})

    @property
    def one(self):
        return self.dtype(self, {0: self.domain.one})

    def characteristic(self):
        return self.domain.characteristic()

    def is_element(self, element):
        """True if ``element`` is an element of this ring. False otherwise."""
        return isinstance(element, self.dtype) and element.ring == self

    def domain_new(self, element, orig_domain=None):
        return self.domain.convert(element, orig_domain)

    def ground_new(self, coeff):
        coeff = self.domain_new(coeff)
        return self.dtype(self, {0: coeff}, self.domain.one, False)

    def ring_new(self, element):
        P = self.domain
        K = P.domain
        if self.is_element(element):
            return element
        elif (
                isinstance(P, PolynomialRing) and P.of_type(element)
            or
                isinstance(P, PolyRing) and P.is_element(element)
            ):
            return self.ground_new(element)
        elif K.of_type(element):
            return self.ground_new(element)
        elif isinstance(element, str):
            raise NotImplementedError("parsing")
        elif isinstance(element, dict):
            return self.dtype.from_dict(self, element)
        elif isinstance(element, list):
            return self.dtype.from_list(self, element)
        elif isinstance(element, sp.Expr):
            return self.dtype.from_expr(self, element)
        else:
            return self.ground_new(element)

    __call__ = ring_new

    def from_sympy(self, a):
        return self.dtype.from_expr(self, a)

    def from_ZZ(K1, a, K0):
        """Convert a Python `int` object to `dtype`. """
        return K1(K1.domain.convert(a, K0))

    def from_QQ(K1, a, K0):
        """Convert a rational number to `dtype`. """
        return K1.ground_new(K1.domain.convert(a, K0))

    def from_PolynomialRing(K1, a, K0):
        """Convert a polynomial (coefficient of sigma**0) to `dtype`. """
        return K1.ground_new(K1.domain.convert(a, K0))

    def from_QuasiPolynomialRing(K1, a, K0):
        """
        Convert an element of another quasipolynomial ring.

        If both rings share the shift symbol, the conversion is carried out
        coefficient-wise in the coefficient rings (exact, no sympy expressions
        involved), e.g. from QQ[d]{sigma} to QQ[E_0, ...][d]{sigma}.
        """
        if K1 == K0:
            return a
        if K1.symbols != K0.symbols:
            return K1.from_sympy(K0.to_sympy(a))
        P1, P0 = K1.domain, K0.domain
        numer = {exp: P1.convert_from(c, P0) for exp, c in a._numer.items()}
        denom = P1.convert_from(a._denom, P0)
        return K1.dtype(K1, numer, denom, normalize=False)

    def unify(K0, K1, symbols=None):
        """
        Unify with another domain.

        Two quasipolynomial rings in the same shift symbol are unified by
        unifying their coefficient rings, e.g. QQ[d]{sigma} and
        QQ[log(2)][d]{sigma} yield QQ[log(2)][d]{sigma}. Domains that can be
        embedded into the coefficient ring are unified with the latter.
        """
        if symbols is not None:
            return super().unify(K1, symbols)
        if isinstance(K1, QuasiPolynomialRing):
            if K0 == K1:
                return K0
            if K0.symbols != K1.symbols:
                raise UnificationFailed(f"Cannot unify {K0} with {K1}")
            return K0.__class__(K0.domain.unify(K1.domain), K0.symbols)
        P = K0.domain.unify(K1)
        if P == K0.domain:
            return K0
        return K0.__class__(P, K0.symbols)

    def extend(self, P) -> "QuasiPolynomialRing":
        """ Quasipolynomial ring with the (larger) coefficient ring P. """
        if isinstance(P, PolyRing):
            P = P.to_domain()
        if P == self.domain:
            return self
        return self.__class__(P, self.symbols)

    def to_domain(self):
        return self

    def to_sympy(self, a):
        return a.as_expr()


def to_base_exponent(term, gen):
    """
    Attempt to write `term` as coeff * gen**exp where coeff and exp do not
    contain `gen`.

    Note:
        The splitting is conservative:
      - Only factors that are exactly `sym` or `sym**e` (with e independent of `sym`)
        are pulled into the exponent.
      - Any other occurrence of `sym` in a factor causes failure.

    Returns: Tuple(coeff, exp, ok), where ok is True on success.
    """
    # quick exit
    if term == gen:
        return sp.Integer(1), sp.Integer(1), True

    # term is a pure power of the generator
    if term.is_Pow and term.base == gen:
        e = term.exp
        if gen in e.free_symbols:
            return None, None, False
        return sp.Integer(1), e, True

    # term is an atom (symbol/number) and not gen
    if term.is_Atom:
        # it either equals gen (already handled) or is independent of gen
        if gen in term.free_symbols:
            # atom involves sym in a non-power way (unlikely except sym itself)
            return None, None, False
        return term, sp.Integer(0), True

    # a product, scan factors
    if term.is_Mul:
        coeff = sp.Integer(1)
        exp = sp.Integer(0)
        for f in sp.Mul.make_args(term):
            if f == gen:
                exp += 1
                continue
            if f.is_Pow and f.base == gen:
                e = f.exp
                if gen in e.free_symbols:
                    return (None, None, False)
                exp += e
                continue
            # a one-over term, parse the denominator and return its inverse
            if f.is_Pow and f.exp == sp.S.NegativeOne and gen in f.base.free_symbols:
                _c, _e, _ok = to_base_exponent(sp.factor_terms(f.base), gen)
                coeff /= _c
                exp -= _e
                continue
            # any other factor that contains gen makes it invalid
            if gen in f.free_symbols:
                return None, None, False
            coeff *= f
        return sp.simplify(coeff), sp.simplify(exp), True

    # a power with non-sym base or other composite:
    # - If it contains gen anywhere, we reject it
    if gen in term.free_symbols:
        return None, None, False

    # Otherwise independent of sym -> constant term
    return term, sp.Integer(0), True


def exponent_coeff_dict(expr, gen, *, strict=True, expand=True):
    """
    Parse `expr` as a quasi polynomial in `sym`, collecting coefficients
    by exponent: sum of c*sym**e with c,e independent of `sym`.

    Parameters
    ----------
    expr : sp.Expr
    gen : sp.Symbol
    strict : bool (default True)
        - If True, any term that cannot be written as c*sym**e with c,e
          independent of `sym` raises ValueError.
        - If False, such terms are accumulated in a remainder and returned.
    expand : bool (default True)
        - If True, expands `expr` before collecting. Set to False if you already
          control the addends.

    Returns
    -------
    dict[Expr, Expr]  (or tuple if strict=False)
        Mapping exponent -> coefficient. Exponent 0 is the constant term.
        If strict=False, also returns the symbolic remainder.

    Notes
    -----
    - Combination is by SymPy structural equality of exponents.
    - Only collects explicit factors whose base is exactly `sym`.
    """
    expr = sp.expand(expr) if expand else expr
    terms = expr.as_ordered_terms() if expr.is_Add else [expr]

    out = defaultdict(lambda: sp.Integer(0))
    other = sp.Integer(0)

    for t in terms:
        tf = sp.factor_terms(t, fraction=True)
        coeff, exp, ok = to_base_exponent(tf, gen)
        if not ok:
            if strict:
                raise ValueError(
                    f"Term {t} is not a separable c*{gen}**e with c,e independent of {gen}."
                )
            else:
                other += t
                continue
        out[exp] += coeff

    # Prune zeros and simplify coefficients
    out = {e: sp.ratsimp(c) for e, c in out.items()}

    if strict:
        return out
    else:
        return out, other


def chop_poly(p, tol):
    ring = p.ring
    d = {m: c for m, c in p.terms() if abs(c) >= tol}
    return ring.from_dict(d)


class ExpMod:
    """
    Reduction r_tau = exp(tau*s) mod d for a fixed monic polynomial d, i.e. the
    Hermite interpolant of exp(tau*s) at the roots of d.

    With d = s^a * e, gcd(s^a, e) = 1:

    - mod s^a  : truncated Taylor series sum_{k<a} tau^k s^k / k! (exact),
    - mod e    : sum_k E_k s^k with opaque atoms E_k = [exp(tau*C_e)]_{k,0},
                 C_e being the companion matrix of e,

    combined by the Chinese remainder theorem. Everything depending on d only
    (splitting, coefficients of e, CRT inverse) is computed once, the results
    are cached per delay.
    """

    def __init__(self, d: PolyElement):
        P = self.ring = d.ring
        K = P.domain
        s = P.gens[0]
        self.d = d = d.monic()

        # split off s^a
        self.a = a = min(m[0] for m in d.monoms())
        e = d.exquo(s**a) if a else d
        self.e = e = e.monic()

        e_terms = {m[0]: c for m, c in e.terms()}
        self.e_coeffs = tuple(
            K.to_sympy(e_terms.get(k, K.zero)) for k in range(e.degree(), -1, -1)
        )

        # CRT inverse of s^a modulo e: u * s^a + _ * e = g, g constant
        self.s_a = s**a
        if a and e.degree() > 0:
            u, _, g = self.s_a.gcdex(e)
            self.u = u.quo_ground(g.LC)

        self._cache = {}

    def __call__(self, tau) -> PolyElement:
        tau = sympify(tau)
        r = self._cache.get(tau)
        if r is None:
            r = self._cache[tau] = self._compute(tau)
        return r

    def _compute(self, tau) -> PolyElement:
        """
        Compute r_tau = exp(tau*s) mod d.

        The coefficients of r_tau are in general not elements of the ground
        domain K of d (powers of tau for the factor s^a, opaque atoms for the
        rest). Hence, the result lives in K'[s], where K' is K extended by the
        required generators. Zero tests in K' are exact under the assumption
        that these generators are algebraically independent.
        """
        P = self.ring
        var = P.symbols[0]

        if tau.is_zero:
            return P.one

        taylor_c = [tau**k / sp.factorial(k) for k in range(self.a)]
        atoms = [
            ExpModCoefficient(tau, self.e_coeffs, k, var)
            for k in range(max(self.e.degree(), 0))
        ]
        # extend the ground domain K of P by the required generators, e.g.
        # QQ[s] -> QQ[log(2), ExpMod(...)][s] (keeps the arithmetic exact)
        K_c, _ = construct_domain([c for c in taylor_c + atoms if not c.is_zero])
        P1 = P.clone(domain=P.domain.unify(K_c))
        K1 = P1.domain
        s = P1.gens[0]

        # exact Taylor part
        taylor = P1.zero
        for k, c in enumerate(taylor_c):
            taylor += K1.from_sympy(c) * s**k

        if not atoms:
            return taylor

        # opaque part
        r_e = P1.zero
        for k, c in enumerate(atoms):
            r_e += K1.from_sympy(c) * s**k

        if not self.a:
            return r_e

        # CRT: r = T + s^a * ((r_e - T) * (s^a)^{-1} mod e)
        s_a, u, e = (x.set_ring(P1) for x in (self.s_a, self.u, self.e))
        return taylor + s_a * ((r_e - taylor) * u).rem(e)


def hermite_interpolants(numers: list, d: PolyElement) -> list:
    """
    Hermite interpolants of several quasipolynomial numerators sharing the
    denominator d.

    For each numerator n = sum_tau n_tau(s) exp(tau*s) (given as dict
    {tau: n_tau}) the unique polynomial h with deg(h) < deg(d) and
    (n - h) / d entire is computed as

        h = (sum_tau n_tau * r_tau) mod d,   r_tau = exp(tau*s) mod d.

    The reductions r_tau (and their opaque atoms) depend on d and tau only and
    are therefore shared by all numerators.

    Args:
        numers: List of dicts {tau: coefficient polynomial}.
        d: Common denominator (element of the coefficient ring).

    Returns:
        List of interpolation polynomials. They are elements of the
        coefficient ring of d, extended by the generators required for the
        reductions r_tau (see :class:`ExpMod`), and share a common ring.
    """
    P = d.ring
    if d.degree() <= 0:
        return [P.zero for _ in numers]

    exp_mod = ExpMod(d)
    rs = {tau: exp_mod(tau) for numer in numers for tau in numer}

    # all interpolants are returned in one common, possibly extended, ring
    P1 = P
    for r in rs.values():
        P1 = P1.to_domain().unify(r.ring.to_domain()).ring
    d1 = exp_mod.d.set_ring(P1)

    hs = []
    for numer in numers:
        h = P1.zero
        for tau, n_tau in numer.items():
            h += n_tau.set_ring(P1) * rs[tau].set_ring(P1)
        hs.append(h.rem(d1))
    return hs


def _exp_companion_column(tau, coeffs: tuple, prec: int) -> tuple:
    """
    First column of exp(tau * C), C being the companion matrix of the monic
    polynomial with coefficients ``coeffs`` (highest degree first), i.e. the
    coefficients of exp(tau*s) mod p(s) w.r.t. 1, s, ..., s^(D-1).
    """
    D = len(coeffs) - 1
    with mp.workprec(prec + 30):
        wp = mp.mp.prec
        a = [mp.mpmathify(sympify(c)._to_mpmath(wp)) for c in coeffs]
        # multiplication by s on the basis 1, s, ..., s^(D-1) modulo p
        M = mp.zeros(D, D)
        for i in range(1, D):
            M[i, i - 1] = 1
        for i in range(D):
            M[i, D - 1] = -a[D - i]
        E = mp.expm(mp.mpmathify(tau._to_mpmath(wp)) * M)
        return tuple(E[i, 0] for i in range(D))


class ExpModCoefficient(AtomicExpr):
    """
    Opaque k-th coefficient of exp(tau*s) mod p(s), i.e. of the Hermite
    interpolant of exp(tau*s) at the roots of the monic polynomial p:

        exp(tau*s) mod p(s) = sum_k E_k s^k,   E_k = [exp(tau*C_p)]_{k,0},

    with C_p the companion matrix of p.

    This is an atom without args that sympy treats like a symbol
    (``is_number`` is False), so it never sees or simplifies the value behind
    it. Its numerical value is
    obtained via a (cached) matrix exponential of the companion matrix, no
    roots of p are required. The value is real whenever tau and p are real.
    """

    is_commutative = True
    is_number = False

    __slots__ = ("_tau", "_coeffs", "_k", "_var", "_str", "_key")

    def __new__(cls, tau, coeffs, k: int, var: sp.Symbol = None):
        obj = AtomicExpr.__new__(cls)
        obj._str = None
        obj._key = None
        obj._tau = sympify(tau)
        obj._coeffs = tuple(sympify(c) for c in coeffs)
        obj._k = int(k)
        obj._var = var if var is not None else sp.Symbol("s")
        if not 0 <= obj._k < len(obj._coeffs) - 1:
            raise ValueError("Coefficient index out of range")
        return obj

    def _hashable_content(self):
        # sympy objects only (Tuple instead of tuple), as Basic.compare
        # compares the entries pairwise and plain tuples of sympy numbers
        # would yield BooleanAtoms instead of bools
        return (self._tau, sp.Tuple(*self._coeffs), sp.Integer(self._k))

    def __getnewargs__(self):
        return (self._tau, self._coeffs, self._k, self._var)

    @property
    def tau(self):
        return self._tau

    @property
    def index(self):
        return self._k

    @property
    def modulus(self) -> sp.Expr:
        """ The polynomial p as expression. """
        D = len(self._coeffs) - 1
        return sp.Add(*(c * self._var ** (D - i) for i, c in enumerate(self._coeffs)))

    def _eval_is_extended_real(self):
        if self._tau.is_extended_real and all(c.is_extended_real for c in self._coeffs):
            return True
        return None

    def _eval_evalf(self, prec):
        v = _exp_companion_column(self._tau, self._coeffs, prec)[self._k]
        return Expr._from_mpmath(v, prec)

    def doit(self, **hints):
        return self

    def sort_key(self, order=None):
        """
        Sort key based on the full representation including the modulus.

        sympy's default for atoms sorts by ``str(self)``, which only shows an
        abbreviated hash of the modulus (see :meth:`_sympystr`). Sorting by the
        full representation keeps the order independent of the hash. The key
        is cached as sorting happens very often.
        """
        if self._key is None:
            full = "ExpMod({}, {}, {})".format(self._tau, self.modulus, self._k)
            self._key = (self.class_key(), (1, (full,)), S.One.sort_key(), S.One)
        return self._key

    @property
    def modulus_hash(self) -> str:
        """
        Short, deterministic identifier of the modulus (first 7 hex digits of
        the SHA-1 hash of its coefficients, similar to abbreviated git commit
        hashes). Python's built-in hash is not used as it is randomised per
        process for strings.
        """
        content = ",".join(sp.srepr(c) for c in self._coeffs)
        return hashlib.sha1(content.encode()).hexdigest()[:7]

    def _sympystr(self, printer):
        """ Compact form identifying the modulus by a short hash. """
        if self._str is None:
            self._str = "ExpMod({}, #{}, {})".format(
                printer._print(self._tau), self.modulus_hash, self._k
            )
        return self._str

    def _latex(self, printer):
        return r"\left[e^{{{} {}}} \bmod {}\right]_{{{}}}".format(
            printer._print(self._tau), printer._print(self._var),
            printer._print(self.modulus), self._k
        )

    def _print_numeric(self, printer):
        """ Code printers (lambdify, plot, ...) get the numerical value. """
        dps = 30 if printer.printmethod == "_mpmathcode" else 17
        return printer._print(self.evalf(dps))

    _pythoncode = _mpmathcode = _lambdacode = _tensorflowcode = _ccode = \
        _print_numeric



def opaque_coefficient_atoms(mat) -> list:
    """
    Sorted list of the ExpModCoefficient atoms occurring in the coefficients
    of a DomainMatrix over a polynomial ring K[d] (e.g. K = EX).
    """
    K = mat.domain.domain
    atoms = set()
    for p in mat.to_ddm().flat():
        for c in (p.coeffs() if p else ()):
            atoms |= K.to_sympy(c).atoms(ExpModCoefficient)
    return sorted(atoms, key=lambda a: (sp.default_sort_key(a.tau), a.index))


def lower_to_polynomial_matrix(mat, sym=None):
    """
    Lower a shift-free DomainMatrix over a QuasiPolynomialRing K[d]{sigma}.

    First, every element is converted to the coefficient ring K[d]. Then the
    opaque ExpModCoefficient atoms E_0, ..., E_m occurring in the coefficients
    are collected and the matrix is converted to ``K[E_0, ..., E_m][d]``,
    such that the atoms become polynomial generators over the ground
    domain K of the supplied matrix. If the atoms already are generators of
    K (as produced by :meth:`QuasiPolynomialElement.to_entire`), no conversion
    is necessary.

    Args:
        mat: DomainMatrix over a QuasiPolynomialRing.
        sym: Polynomial generator, defaults to the one of K[d].

    Returns:
        Tuple (lowered matrix, list of the atoms used as generators).

    Raises:
        CoercionFailed: If an element contains shifts or is not polynomial
            in d.
    """
    Q = mat.domain
    if not getattr(Q, "is_QuasiPolynomialRing", False):
        raise TypeError(f"Expected a matrix over a QuasiPolynomialRing, got {Q}")
    P = Q.domain                              # coefficient ring K[d]
    ground = P.domain                         # ground domain K
    if sym is None:
        sym = P.symbols[0]

    rows = [[e.to_ground() for e in row] for row in mat.to_ddm()]
    m = DomainMatrix(rows, mat.shape, P)

    # opaque atoms that are not yet generators of the ground domain (e.g. EX)
    gens = set(getattr(ground, "symbols", ()))
    atoms = [a for a in opaque_coefficient_atoms(m) if a not in gens]
    if not atoms:
        return m, sorted((g for g in gens if isinstance(g, ExpModCoefficient)),
                         key=lambda a: (sp.default_sort_key(a.tau), a.index))
    target = ground[tuple(atoms)].poly_ring(sym)
    return m.convert_to(target), atoms
