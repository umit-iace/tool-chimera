import hashlib
import logging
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
    "ShiftLattice",
    "ExpValue",
    "OpaqueAtom",
    "lower_to_polynomial_matrix",
    "opaque_coefficient_atoms",
]

logger = logging.getLogger(__name__)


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
    """
    Element of univariate quasipolynomial ring.

    The element is stored as numerator dict {key: coefficient polynomial} and
    a common denominator polynomial. The keys are the integer coordinates of
    the shift exponents w.r.t. the basis of the ring's
    :class:`ShiftLattice`, i.e. a key n denotes sigma**(sum_i n_i b_i). The
    public interface (degmax, exponents, coeff_*, from_dict, ...) works with
    the exponents themselves.
    """

    __slots__ = (
        "ring",
        "_numer",
        "_denom",
        "_hash",
        "_kmin",
        "_kmax",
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
        self._kmin = None
        self._kmax = None
        self._poles = None
        self._entire = None

    def new(self, numer, denom=None, normalize=True):
        """
        Create a new quasi polynomial element in the same ring.

        Note: ``numer`` is keyed by lattice keys (see :meth:`from_dict` for
        exponents).
        """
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
            return f.lift(R), convert_poly(g, R.domain.ring)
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
            self.ring.value(k): coeff.as_expr() / den_expr
            for k, coeff in self._numer.items()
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
        """
        Create an element from a dict {shift exponent: coefficient}.

        Raises:
            CoercionFailed: If an exponent is not in the ring's shift lattice.
        """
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
            k = ring.key(exp)
            rat_coeffs[k] = rat_coeffs[k] + coeff if k in rat_coeffs else coeff
        return cls.from_fraction_coefficients(ring, rat_coeffs)

    @classmethod
    def from_fraction_coefficients(cls, ring: Ring, coeffs: dict):
        """ Create an element from a dict {key: FracElement}. """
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
            k = ShiftLattice.scale(monom, n)
            if n > 0:
                return self.new({k: coeff**n}, self._denom**n, normalize=True)
            return self.new({k: self._denom**-n}, coeff**-n, normalize=True)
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

        zk = f.ring.zero_key
        numer = dict(f._numer)
        numer[zk] = numer.get(zk, P.zero) + P.convert(g) * f._denom
        if not numer[zk]:
            del numer[zk]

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
        add = ShiftLattice.add
        for f_exp, f_coeff in f._numer.items():
            for g_exp, g_coeff in g._numer.items():
                exp = add(f_exp, g_exp)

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
        L = f.ring.lattice
        if f and L.compare(L.sub(g._lead_key(), g._trail_key()),
                           L.sub(f._lead_key(), f._trail_key())) > 0:
            raise ValueError("Ambiguous data: dividend has higher degree than divisor.")

        g_kmax = g._lead_key()
        g_kmin = g._trail_key()
        if g_kmax == g_kmin:
            q = f._monom_div(g)
            r = f.ring.zero
        else:
            q = f.ring.zero
            r = f
            logger.debug( f"Degree of divisor: {g.degmin().evalf(), g.degmax().evalf()}" )
            while True:
                logger.debug(f"Degree of remainder: {r.degmin().evalf(), r.degmax().evalf()}")
                if not r:
                    break
                max_done = L.compare(r._lead_key(), g_kmax) <= 0
                min_done = L.compare(r._trail_key(), g_kmin) >= 0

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
            return f.new(dict(f._numer), f._denom * g)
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
        sub = ShiftLattice.sub
        numer = {
            sub(exp, g_exp): coeff * g_den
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
                    res.append((to_mp(self.ring.value(tau)), dense))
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
        corr = f.new({f.ring.zero_key: h}, f.denom, normalize=False)

        entire = f - corr
        return entire, corr

    def to_ground(self) -> PolyElement:
        """
        Return the polynomial in the coefficient ring K[d] represented by self.

        Raises:
            CoercionFailed: If self contains shifts or is not polynomial in d.
        """
        zk = self.ring.zero_key
        if any(k != zk for k in self._numer):
            raise CoercionFailed(f"{self} contains shifts and cannot be lowered to K[d]")
        P = self.ring.domain
        num = self._numer.get(zk, P.zero)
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
        return hermite_interpolants([self._numer], self._denom, self.ring.lattice)[0]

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

    def _lead_key(self):
        """ Key of the largest shift exponent (None for zero). """
        if self._kmax is None and self._numer:
            self._kmax = self.ring.lattice.max_key(self._numer)
        return self._kmax

    def _trail_key(self):
        """ Key of the smallest shift exponent (None for zero). """
        if self._kmin is None and self._numer:
            self._kmin = self.ring.lattice.min_key(self._numer)
        return self._kmin

    def degree(self) -> sp.Expr:
        return self.degmax() - self.degmin()

    def degmin(self) -> sp.Expr:
        k = self._trail_key()
        return sp.S.Infinity if k is None else self.ring.value(k)

    def degmax(self) -> sp.Expr:
        k = self._lead_key()
        return sp.S.Infinity if k is None else self.ring.value(k)

    def LT(self):
        """ Return the leading term """
        k = self._lead_key()
        return self.new({k: self._numer[k]}, self._denom)

    def TT(self):
        """ Return the trailing term """
        k = self._trail_key()
        return self.new({k: self._numer[k]}, self._denom)

    def LM(self):
        """ Return the leading monom """
        return self.new({self._lead_key(): self.ring.domain.one})

    def TM(self):
        """Return the trailing monom"""
        return self.new({self._trail_key(): self.ring.domain.one})

    def LC(self) -> sp.Expr:
        """Return the Leading coefficient"""
        return self._coeff_fraction_key(self._lead_key())

    def TC(self) -> sp.Expr:
        """Return the Trailing coefficient"""
        return self._coeff_fraction_key(self._trail_key())

    def exponents(self) -> list[sp.Expr]:
        return [self.ring.value(k) for k in self._numer.keys()]

    def coefficients(self) -> list[tuple[sp.Expr, sp.Expr]]:
        return [self.coeff_pair(e) for e in self.exponents()]

    def _key_or_none(self, exp):
        try:
            return self.ring.key(exp)
        except CoercionFailed:
            return None

    def coeff_numer(self, exp):
        return self._numer.get(self._key_or_none(exp), self.ring.domain.zero)

    def coeff_pair(self, exp):
        return self._numer.get(self._key_or_none(exp), self.ring.domain.zero), self._denom

    def coeff_fraction(self, exp):
        """ Return the coefficient of sigma**exp as reduced fraction. """
        return self._coeff_fraction_key(self._key_or_none(exp))

    def _coeff_fraction_key(self, key):
        """ Return the coefficient of the key as reduced fraction. """
        P = self.ring.domain
        numer = self._numer.get(key, P.zero)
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
            tau = f.ring.value(exp)
            c_dx = (coeff.diff(x_gen) + coeff * tau) * u - coeff * v
            if c_dx:
                numer_dx[exp] = c_dx

        return f.new(numer_dx, d * u, normalize=False)

    def boundary_ratio(f, g, *, mode: str):
        ring = f.ring
        g = ring.convert(g)

        if mode == "leading":
            f_deg = f._lead_key()
            g_deg = g._lead_key()
        elif mode == "trailing":
            f_deg = f._trail_key()
            g_deg = g._trail_key()
        else:
            raise ValueError("Invalid mode")

        f_num = f._numer.get(f_deg, ring.domain.zero)
        g_num = g._numer.get(g_deg, ring.domain.zero)

        if not g_num:
            raise ZeroDivisionError("zero pivot coefficient")

        quotient_num = f_num * g._denom
        quotient_den = g_num * f._denom

        return f.new({ShiftLattice.sub(f_deg, g_deg): quotient_num}, quotient_den, True)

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


def normalize_exponent(tau) -> sp.Expr:
    """
    Normal form of a shift exponent: logarithms of rational numbers are split
    into logarithms of primes (e.g. log(10) -> log(2) + log(5)), such that
    equal exponents have equal coefficients w.r.t. the remaining atoms.
    """
    tau = sympify(tau)

    def _split(x):
        q = sp.Rational(x.args[0])
        res = S.Zero
        for p, e in sp.factorint(q.p).items():
            res += e * sp.log(p)
        for p, e in sp.factorint(q.q).items():
            res -= e * sp.log(p)
        return res

    tau = tau.replace(
        lambda x: isinstance(x, sp.log) and x.args[0].is_Rational and x.args[0] > 0,
        _split,
    )
    return sp.expand(tau)


class ShiftLattice:
    """
    Lattice of all integer combinations of a set of shift exponents.

    All lumped shifts occurring in a system are integer combinations of its
    delays (cf. the generators Sigma in the paper). A basis b_1, ..., b_r of
    this lattice yields the generators sigma**b_i of a quasipolynomial ring,
    whose elements are stored w.r.t. the integer coordinates n of their
    exponents tau = sum_i n_i b_i (the keys). Commensurate exponents
    (e.g. log(2)/4 and log(2)/2) share a common basis element.

    The exponents are decomposed w.r.t. the (assumed rationally independent)
    atoms of their normal form (see :func:`normalize_exponent`), e.g.
    3 + sqrt(5) -> {1: 3, sqrt(5): 1}.
    """

    _PREC = 60          # decimal digits of the basis values used for ordering

    def __init__(self, exponents=()):
        vecs = [self._coeff_vector(t) for t in exponents]
        keys = sorted({k for v in vecs for k in v}, key=sp.default_sort_key)
        self._keys = tuple(keys)
        self._key_cache = {}
        self._value_cache = {}
        self._float_cache = {}
        self._embeddings = {}

        if not keys or not any(vecs):
            self.basis = ()
            self._W = None
            self._scale = 1
        else:
            # integer generator matrix (columns), its HNF yields a lattice basis
            scale = reduce(sp.ilcm, (c.q for v in vecs for c in v.values()), 1)
            cols = [[v.get(k, 0) * scale for k in keys] for v in vecs if v]
            from sympy.matrices.normalforms import hermite_normal_form
            W = hermite_normal_form(sp.Matrix(cols).T)
            self._W = W
            self._scale = scale
            self.basis = tuple(
                sp.Add(*(W[i, j] / scale * k for i, k in enumerate(keys)))
                for j in range(W.shape[1])
            )
        with mp.workdps(self._PREC):
            self._basis_float = tuple(mp.mpf(sp.N(b, self._PREC)) for b in self.basis)

    @staticmethod
    def _coeff_vector(tau) -> dict:
        terms = normalize_exponent(tau).as_coefficients_dict()
        vec = {}
        for k, c in terms.items():
            if not c:
                continue
            if not sympify(c).is_Rational:
                raise ValueError(f"Exponent {tau} has a non-rational coefficient {c}")
            vec[k] = sp.Rational(c)
        return vec

    @property
    def rank(self) -> int:
        return len(self.basis)

    def coefficient_domain(self):
        """
        Exact domain containing all exponents of the lattice (and thus all
        polynomials in them): an algebraic number field for the algebraic
        atoms (e.g. QQ<sqrt(5) + sqrt(7)>) with the transcendental atoms
        (e.g. log(2), pi) as polynomial generators over it. Computed once.
        """
        dom = getattr(self, "_coeff_dom", None)
        if dom is None:
            atoms = [k for k in self._keys if k != 1]
            alg = [a for a in atoms if a.is_algebraic]
            trans = [a for a in atoms if not a.is_algebraic]
            dom = construct_domain(alg, extension=True)[0] if alg else sp.QQ
            if not (dom.is_QQ or dom.is_ZZ or dom.is_AlgebraicField):
                dom = sp.EX
            elif dom.is_ZZ:
                dom = sp.QQ
            if trans:
                dom = dom[tuple(trans)]
            self._coeff_dom = dom
        return dom

    @property
    def zero(self) -> tuple:
        """ Key of the exponent 0. """
        return (0,) * self.rank

    def coordinates(self, tau) -> tuple:
        """
        Integer coordinates n (the key) with tau = sum_i n_i * basis[i].

        Raises:
            ValueError: If tau is not an element of the lattice.
        """
        tau = sympify(tau)
        res = self._key_cache.get(tau)
        if res is not None:
            return res
        vec = self._coeff_vector(tau)
        if any(k not in self._keys for k in vec):
            raise ValueError(f"{tau} is not an element of the shift lattice {self}")
        if self._W is None:
            res = ()
        else:
            b = sp.Matrix([vec.get(k, 0) * self._scale for k in self._keys])
            W = self._W
            n = (W.T * W).solve(W.T * b)
            if W * n != b or not all(x.is_integer for x in n):
                raise ValueError(f"{tau} is not an element of the shift lattice {self}")
            res = tuple(int(x) for x in n)
        self._key_cache[tau] = res
        return res

    key = coordinates

    def value(self, key: tuple) -> sp.Expr:
        """ Exponent tau = sum_i key_i * basis[i]. """
        res = self._value_cache.get(key)
        if res is None:
            res = sp.Add(*(n * b for n, b in zip(key, self.basis)))
            self._value_cache[key] = res
        return res

    def _float(self, key: tuple):
        res = self._float_cache.get(key)
        if res is None:
            with mp.workdps(self._PREC):
                res = mp.fsum(n * b for n, b in zip(key, self._basis_float))
            self._float_cache[key] = res
        return res

    def compare(self, k1: tuple, k2: tuple) -> int:
        """
        Compare the exponents of two keys, returns -1, 0 or 1.

        Distinct keys denote distinct exponents (the basis is rationally
        independent), hence only their order has to be determined. This is
        done with high-precision values of the basis, an exact comparison is
        used if these do not suffice.
        """
        if k1 == k2:
            return 0
        diff = self._float(k1) - self._float(k2)
        if abs(diff) > mp.mpf(10) ** (-self._PREC // 2):
            return 1 if diff > 0 else -1
        d = self.value(k1) - self.value(k2)
        return 1 if sp.ask(sp.Q.positive(d)) else -1

    def max_key(self, keys):
        res = None
        for k in keys:
            if res is None or self.compare(k, res) > 0:
                res = k
        return res

    def min_key(self, keys):
        res = None
        for k in keys:
            if res is None or self.compare(k, res) < 0:
                res = k
        return res

    @staticmethod
    def add(k1: tuple, k2: tuple) -> tuple:
        return tuple(a + b for a, b in zip(k1, k2))

    @staticmethod
    def sub(k1: tuple, k2: tuple) -> tuple:
        return tuple(a - b for a, b in zip(k1, k2))

    @staticmethod
    def scale(k: tuple, n: int) -> tuple:
        return tuple(n * a for a in k)

    def __contains__(self, tau):
        try:
            self.coordinates(tau)
        except ValueError:
            return False
        return True

    def contains_lattice(self, other: "ShiftLattice") -> bool:
        return all(b in self for b in other.basis)

    def embedding(self, other: "ShiftLattice"):
        """
        Map converting keys of this lattice into keys of the (larger) lattice
        other, computed once per pair.

        Raises:
            ValueError: If this lattice is not contained in other.
        """
        if other == self:
            return lambda k: k
        M = self._embeddings.get(other)
        if M is None:
            M = self._embeddings[other] = tuple(other.coordinates(b) for b in self.basis)
        zero = other.zero

        def _map(k):
            res = list(zero)
            for n, col in zip(k, M):
                if n:
                    for i, c in enumerate(col):
                        res[i] += n * c
            return tuple(res)

        return _map

    def __eq__(self, other):
        return isinstance(other, ShiftLattice) and self.basis == other.basis

    def __hash__(self):
        return hash((self.__class__.__name__, self.basis))

    def __repr__(self):
        return f"ShiftLattice({list(self.basis)})"

    def union(self, other: "ShiftLattice") -> "ShiftLattice":
        """ Smallest lattice containing both lattices. """
        if other is None or other == self or self.contains_lattice(other):
            return self
        if other.contains_lattice(self):
            return other
        return ShiftLattice(self.basis + other.basis)


class _LatticeOrder:
    """
    Monomial order of a :class:`QuasiPolynomialRing` that also carries its
    shift lattice.

    sympy's ``Domain.unify_composite`` (used e.g. for ``QQ.unify(ring)``)
    rebuilds a composite domain as ``cls(domain, symbols, order)`` with the
    order of the composite domain, i.e. this is the only way the lattice is
    handed back to the ring's constructor.
    """

    __slots__ = ("order", "lattice")

    def __init__(self, order, lattice):
        self.order = order
        self.lattice = lattice

    def __call__(self, *args, **kwargs):
        return self.order(*args, **kwargs)


class QuasiPolynomialRing(Ring):
    """Domain for quasipolynomials"""

    is_PolynomialRing = is_Poly = False
    is_QuasiPolynomialRing = is_QPoly = True

    is_Composite = True
    is_Field = False

    has_assoc_Ring = True
    has_assoc_Field = False

    dtype = QuasiPolynomialElement

    def __init__(self, coefficient_ring, shift_symbol, order=lex, lattice=None):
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

        if isinstance(order, _LatticeOrder):
            if lattice is None:
                lattice = order.lattice
            order = order.order
        # lattice of the shift exponents, its basis b_i yields the generators
        # sigma**b_i of the ring (see :class:`ShiftLattice`)
        self.lattice = lattice if lattice is not None else ShiftLattice()

        self.domain = self.dom = coefficient_ring
        self.symbols = symbols
        self.order = _LatticeOrder(sp.polys.orderings.monomial_key(order), self.lattice)

    def __eq__(self, other):
        return (
            isinstance(other, QuasiPolynomialRing)
            and self.domain == other.domain
            and self.symbols == other.symbols
            and self.lattice == other.lattice
        )

    def __hash__(self):
        return hash((self.__class__.__name__, self.domain, self.symbols, self.lattice))

    @property
    def gens(self) -> tuple:
        """ The generators sigma**b_i of the ring as ring elements. """
        r = self.lattice.rank
        P = self.domain
        return tuple(
            self.dtype(self, {tuple(int(i == j) for j in range(r)): P.one}, P.one, False)
            for i in range(r)
        )

    @property
    def zero_key(self) -> tuple:
        """ Key of the exponent 0, i.e. of the shift-free terms. """
        return self.lattice.zero

    def key(self, exp) -> tuple:
        """
        Key (lattice coordinates) of the shift exponent ``exp``.

        Raises:
            CoercionFailed: If exp is not an element of the shift lattice.
        """
        try:
            return self.lattice.coordinates(exp)
        except ValueError as e:
            raise CoercionFailed(
                f"{e}. Use with_shifts() or from_matrix() to obtain a ring "
                f"whose lattice contains all required shifts."
            ) from None

    def value(self, key: tuple) -> sp.Expr:
        """ Shift exponent of the key ``key``. """
        return self.lattice.value(key)

    def with_shifts(self, exponents) -> "QuasiPolynomialRing":
        """
        Ring whose shift lattice contains the given exponents (and the current
        lattice). Typically called once with all shifts of the system, e.g.
        the exponents of the input parametrisation.
        """
        lattice = self.lattice.union(ShiftLattice(list(exponents)))
        if lattice == self.lattice:
            return self
        return self.__class__(self.domain, self.symbols, lattice=lattice)

    def with_shifts_of(self, *exprs) -> "QuasiPolynomialRing":
        """ Ring whose shift lattice contains all shifts of the expressions. """
        exps = set()
        for expr in exprs:
            exps |= set(QuasiPolynomialElement.dict_from_expr(expr, self).keys())
        return self.with_shifts(exps)

    def from_matrix(self, mat) -> DomainMatrix:
        """
        Convert a matrix into a ring with the shift lattice spanned by all
        shifts occurring in it (and the current lattice).
        """
        if isinstance(mat, DomainMatrix):
            if isinstance(mat.domain, QuasiPolynomialRing):
                return mat.convert_to(self.unify(mat.domain))
            mat = mat.to_Matrix()
        ring = self.with_shifts_of(*[e for e in mat if e != 0])
        return mat.to_DM(ring)

    def __str__(self):
        gens = ", ".join(f"{self.symbols[0]}**({b})" for b in self.lattice.basis)
        return f"{self.domain}{{{gens}}}" if gens else f"{self.domain}{{{self.symbols[0]}}}"

    @property
    def zero(self):
        return self.dtype(self, {})

    @property
    def one(self):
        return self.dtype(self, {self.zero_key: self.domain.one})

    def characteristic(self):
        return self.domain.characteristic()

    def is_element(self, element):
        """True if ``element`` is an element of this ring. False otherwise."""
        return isinstance(element, self.dtype) and element.ring == self

    def domain_new(self, element, orig_domain=None):
        return self.domain.convert(element, orig_domain)

    def ground_new(self, coeff):
        coeff = self.domain_new(coeff)
        return self.dtype(self, {self.zero_key: coeff}, self.domain.one, False)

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
        try:
            emb = K0.lattice.embedding(K1.lattice)
        except ValueError:
            return None                       # lattice not contained
        P1, P0 = K1.domain, K0.domain
        numer = {emb(k): convert_poly(c, P1.ring) for k, c in a._numer.items()}
        denom = convert_poly(a._denom, P1.ring)
        return K1.dtype(K1, numer, denom, normalize=False)

    def unify(K0, K1, symbols=None):
        """
        Unify with another domain.

        Two quasipolynomial rings in the same shift symbol are unified by
        unifying their coefficient rings (e.g. QQ[d]{sigma} and
        QQ[log(2)][d]{sigma} yield QQ[log(2)][d]{sigma}) and their shift
        lattices. Domains that can be embedded into the coefficient ring are
        unified with the latter.
        """
        if symbols is not None:
            return super().unify(K1, symbols)
        if isinstance(K1, QuasiPolynomialRing):
            if K0 == K1:
                return K0
            if K0.symbols != K1.symbols:
                raise UnificationFailed(f"Cannot unify {K0} with {K1}")
            lattice = K0.lattice.union(K1.lattice)
            return K0.__class__(K0.domain.unify(K1.domain), K0.symbols, lattice=lattice)
        P = K0.domain.unify(K1)
        if P == K0.domain:
            return K0
        return K0.__class__(P, K0.symbols, lattice=K0.lattice)

    def extend(self, P) -> "QuasiPolynomialRing":
        """ Quasipolynomial ring with the (larger) coefficient ring P. """
        if isinstance(P, PolyRing):
            P = P.to_domain()
        if P == self.domain:
            return self
        return self.__class__(P, self.symbols, lattice=self.lattice)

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


@lru_cache(maxsize=None)
def _generator_positions(src: tuple, dst: tuple) -> tuple:
    """ Positions of the generators src within dst (cached per pair). """
    pos = {g: i for i, g in enumerate(dst)}
    return tuple(pos[g] for g in src)


def convert_poly(p: PolyElement, R1: PolyRing) -> PolyElement:
    """
    Convert p into the ring R1, which has the same generators as p.ring but a
    possibly larger ground domain (e.g. QQ[E_1][d] -> QQ[E_1, E_2][d]).

    Equivalent to ``p.set_ring(R1)``. However, if the ground domains are
    polynomial rings, sympy looks up the position of every generator for every
    term, comparing the (expensive) opaque ExpMod generators each time. Here,
    the positions are computed once per pair of ground domains.
    """
    R0 = p.ring
    if R0 == R1:
        return p
    K0, K1 = R0.domain, R1.domain
    if R0.symbols != R1.symbols or not K1.is_PolynomialRing:
        return p.set_ring(R1)

    Kr = K1.ring
    if K0.is_PolynomialRing and K0.domain == K1.domain:
        idx = _generator_positions(K0.symbols, K1.symbols)
        n1 = len(K1.symbols)

        def conv(c):
            terms = {}
            for m, q in c.items():
                nm = [0] * n1
                for i, e in zip(idx, m):
                    nm[i] = e
                terms[tuple(nm)] = q
            return Kr.from_dict(terms)
    elif K0 == K1.domain:
        conv = Kr.ground_new
    else:
        return p.set_ring(R1)

    return R1.from_dict({m: conv(c) for m, c in p.items()})


# Lattice basis values converted into a domain, shared by all ExpMod instances
# (the conversion into algebraic number fields of high degree is expensive).
_LATTICE_BASIS_VALUES = {}


class ExpMod:
    """
    Reduction r_tau = exp(tau*s) mod d for a fixed monic polynomial d, i.e. the
    Hermite interpolant of exp(tau*s) at the roots of d.

    Root form (used if a shift lattice is given and d has rational
    coefficients and at least one rational root): with the factorisation
    d = prod_j (s - lam_j)^m_j * R over QQ (R without rational roots),

    - mod (s - lam)^m : exp(tau*lam) * sum_{k<m} tau^k (s - lam)^k / k!
                        (exact), where exp(tau*lam) = prod_i w_i^n_i is a
                        monomial in the generators w_i = exp(+-lam*b_i)
                        (:class:`ExpValue`) for the lattice basis b_i and the
                        key n of tau,
    - mod R           : opaque atoms (see below),

    combined by the Chinese remainder theorem. Thus, a rational root requires
    2*rank generators in total instead of m new ones per exponent, and the
    relations exp((tau + tau')*s) = exp(tau*s) * exp(tau'*s) are preserved.

    Opaque form (otherwise): with d = s^a * e, gcd(s^a, e) = 1,

    - mod s^a  : truncated Taylor series sum_{k<a} tau^k s^k / k! (exact),
    - mod e    : sum_k E_k s^k with opaque atoms E_k = [exp(tau*C_e)]_{k,0},
                 C_e being the companion matrix of e,

    combined by the Chinese remainder theorem. Everything depending on d only
    (splitting, coefficients, CRT idempotents) is computed once, the results
    are cached per delay.

    With a lattice, the reduction for an exponent tau = n*b_i, i.e. a
    multiple of a single basis vector b_i, is the power
    exp(sign(n)*b_i*s)^|n| mod e of the reduction for +-b_i. Thus, all
    multiples of a basis vector share the same generators and their relations
    are preserved (except for exp(b_i*s) * exp(-b_i*s) = 1, as for the
    generators of the root form). Exponents combining several basis vectors
    get atoms of their own, as the products of the reductions for the
    individual basis vectors render the coefficients polynomials of high degree
    in many atoms.
    """

    def __init__(self, d: PolyElement, lattice: "ShiftLattice" = None):
        # with a lattice, the reductions are requested and cached by the
        # lattice keys of the exponents, otherwise by the exponents themselves
        self.lattice = lattice
        self.ring = d.ring
        self.d = d.monic()
        self._cache = {}
        self._atom_cache = {}
        self._lattice_cache = {}
        self._root_rings = {}
        self._blocks = self._init_root_blocks() if lattice is not None else None
        if self._blocks is None:
            self._init_opaque_form()

    def _init_opaque_form(self):
        """ Splitting d = s^a * e and CRT inverse for the opaque form. """
        P = self.ring
        K = P.domain
        s = P.gens[0]
        d = self.d

        # split off s^a
        self.a = a = min(m[0] for m in d.monoms())
        e = d.exquo(s**a) if a else d
        self.e = e = e.monic()

        e_terms = {m[0]: c for m, c in e.terms()}
        self.e_coeffs = tuple(
            K.to_sympy(e_terms.get(k, K.zero)) for k in range(e.degree(), -1, -1)
        )

        # CRT inverse of s^a modulo e: u * s^a + _ * e = g, g constant. The
        # extended gcd requires a field, hence it is computed over QQ if e has
        # rational coefficients (the usual case) and over K if K is a field.
        self.s_a = s**a
        if a and e.degree() > 0:
            if all(K.to_sympy(c).is_Rational for c in e.coeffs()):
                Pq = P.clone(domain=sp.QQ)
                eq = Pq.from_dict({m: sp.QQ.from_sympy(K.to_sympy(c)) for m, c in e.items()})
                u, _, g = (Pq.gens[0] ** a).gcdex(eq)
                self.u = convert_poly(u.quo_ground(g.LC), P)
            elif K.is_Field:
                u, _, g = self.s_a.gcdex(e)
                self.u = u.quo_ground(g.LC)
            else:
                raise NotImplementedError(
                    f"Hermite interpolation for the modulus {d} with a factor "
                    f"s^{a} and coefficients in the ring {K} is not supported."
                )

    def _init_root_blocks(self):
        """
        CRT blocks of d for the root form, or None if it is not applicable
        (d with non-rational coefficients or without rational roots).
        """
        P = self.ring
        K = P.domain
        var = P.symbols[0]
        if not all(K.to_sympy(c).is_Rational for c in self.d.coeffs()):
            return None

        dq = sp.Poly(self.d.as_expr(), var, domain=sp.QQ)
        _, factors = dq.factor_list()
        roots = [(-f.nth(0) / f.nth(1), m) for f, m in factors if f.degree() == 1]
        if not roots:
            return None
        rest = sp.Poly(1, var, domain=sp.QQ)
        for f, m in factors:
            if f.degree() > 1:
                rest *= f**m

        blocks = []
        moduli = [(("root", lam, m), sp.Poly((var - lam)**m, var, domain=sp.QQ))
                  for lam, m in roots]
        if rest.degree() > 0:
            rest = rest.monic()
            moduli.append((("opaque", tuple(rest.all_coeffs())), rest))
        for info, M in moduli:
            N = sp.Poly(sp.quo(dq, M), var, domain=sp.QQ)
            # idempotent: c = 1 mod M, c = 0 mod d / M
            c = (N * sp.Poly(sp.invert(N.as_expr(), M.as_expr(), var), var, domain=sp.QQ)).rem(dq)
            blocks.append((info, c))
        return blocks

    def _root_ring(self, lam) -> PolyRing:
        """
        Coefficient ring for the root lam: the ring of d extended by the
        coefficient domain of the lattice (exponents) and the generators
        exp(+-lam*b_i). Computed once per root.
        """
        P1 = self._root_rings.get(lam)
        if P1 is None:
            P = self.ring
            Kt = self.lattice.coefficient_domain()
            atoms = () if lam == 0 else tuple(
                ExpValue(sgn * lam * b) for b in self.lattice.basis for sgn in (1, -1)
            )
            if Kt.is_PolynomialRing:
                Kc = Kt.domain[tuple(Kt.symbols) + atoms] if atoms else Kt
            else:
                Kc = Kt[atoms] if atoms else Kt
            P1 = self._root_rings[lam] = P.clone(domain=P.domain.unify(Kc))
        return P1

    def _lattice_value(self, key, K):
        """
        The exponent with the lattice key ``key`` as element of the domain K.

        Converting the exponents individually into an algebraic number field
        requires a field isomorphism each time, which is expensive for fields
        of high degree (e.g. several square roots). Hence, only the basis
        vectors are converted (once per domain) and the exponent is obtained
        as their integer combination.
        """
        ck = (K, tuple(self.lattice.basis))
        basis = _LATTICE_BASIS_VALUES.get(ck)
        if basis is None:
            basis = _LATTICE_BASIS_VALUES[ck] = [K.from_sympy(b) for b in self.lattice.basis]
        val = K.zero
        for b, n in zip(basis, key):
            if n:
                val += K.convert(n) * b
        return val

    def _root_reduction(self, key, tau, lam, m) -> PolyElement:
        """ exp(tau*s) mod (s - lam)^m in the root form. """
        P1 = self._root_ring(lam)
        K1 = P1.domain
        s = P1.gens[0]
        x = s - P1.ground_new(K1.from_sympy(sympify(lam)))
        t = P1.ground_new(self._lattice_value(key, K1))

        # sum_{k<m} tau^k (s - lam)^k / k!
        taylor, term, xk = P1.zero, P1.one, P1.one
        for k in range(m):
            taylor += term * xk
            term = term * t * P1.ground_new(K1.convert(sp.QQ(1, k + 1)))
            xk = xk * x

        if lam == 0:
            return taylor
        # exp(tau*lam) = prod_i exp(sign(n_i)*lam*b_i)^|n_i|
        w = P1.one
        for b, n in zip(self.lattice.basis, key):
            if n:
                g = K1.from_sympy(ExpValue((1 if n > 0 else -1) * lam * b))
                w = w * P1.ground_new(g) ** abs(n)
        return w * taylor

    def _compute_root_form(self, key, tau) -> PolyElement:
        pieces = []
        for info, c in self._blocks:
            if info[0] == "root":
                _, lam, m = info
                r = self._root_reduction(key, tau, lam, m)
            else:
                r = self._opaque_reduction(key, tau, info[1])
            pieces.append((r, c))

        Pf = self.ring
        for r, _ in pieces:
            Pf = Pf.to_domain().unify(r.ring.to_domain()).ring
        res = Pf.zero
        for r, c in pieces:
            cf = Pf.from_dict({m: v for m, v in c.as_dict().items()}, sp.QQ)
            res += convert_poly(r, Pf) * cf
        return res.rem(convert_poly(self.d, Pf))

    def __call__(self, key) -> PolyElement:
        """
        r_tau = exp(tau*s) mod d for the exponent tau with the lattice key
        ``key`` (or for the exponent ``key`` itself if no lattice is given).
        """
        r = self._cache.get(key)
        if r is None:
            tau = self.lattice.value(key) if self.lattice is not None else sympify(key)
            if tau.is_zero:
                r = self.ring.one
            elif self._blocks is not None:
                r = self._compute_root_form(key, tau)
            else:
                r = self._compute(tau, key)
            self._cache[key] = r
        return r

    def _compute(self, tau, key=None) -> PolyElement:
        """
        Compute r_tau = exp(tau*s) mod d.

        The coefficients of r_tau are in general not elements of the ground
        domain K of d (powers of tau for the factor s^a, opaque atoms for the
        rest). Hence, the result lives in K'[s], where K' is K extended by the
        required generators. Zero tests in K' are exact under the assumption
        that these generators are algebraically independent.
        """
        P = self.ring

        if tau.is_zero:
            return P.one

        taylor_c = [tau**k / sp.factorial(k) for k in range(self.a)]
        if self.e.degree() > 0:
            r_e = self._opaque_reduction(key, tau)
            P1 = r_e.ring
        else:
            r_e = None
            P1 = P

        # exact Taylor part, extend the ground domain by its coefficients
        if taylor_c:
            K_c, _ = construct_domain([c for c in taylor_c if not c.is_zero])
            P1 = P1.clone(domain=P1.domain.unify(K_c))
            r_e = convert_poly(r_e, P1) if r_e is not None else None
        K1 = P1.domain
        s = P1.gens[0]
        taylor = P1.zero
        for k, c in enumerate(taylor_c):
            taylor += K1.from_sympy(c) * s**k

        if r_e is None:
            return taylor

        if not self.a:
            return r_e

        # CRT: r = T + s^a * ((r_e - T) * (s^a)^{-1} mod e)
        s_a, u, e = (convert_poly(x, P1) for x in (self.s_a, self.u, self.e))
        return taylor + s_a * ((r_e - taylor) * u).rem(e)

    def _opaque_atoms(self, tau, coeffs=None) -> PolyElement:
        """
        exp(tau*s) mod e with one opaque atom per coefficient, where e is the
        monic polynomial with the coefficients ``coeffs`` (highest first,
        default: the factor e of d).
        """
        coeffs = self.e_coeffs if coeffs is None else tuple(coeffs)
        r = self._atom_cache.get((tau, coeffs))
        if r is None:
            P = self.ring
            var = P.symbols[0]
            atoms = [ExpModCoefficient(tau, coeffs, k, var)
                     for k in range(len(coeffs) - 1)]
            # extend the ground domain K of P by the atoms as generators, e.g.
            # QQ[s] -> QQ[ExpMod(...)][s] (keeps the arithmetic exact)
            K_c, _ = construct_domain(atoms)
            P1 = P.clone(domain=P.domain.unify(K_c))
            K1, s = P1.domain, P1.gens[0]
            r = P1.zero
            for k, c in enumerate(atoms):
                r += K1.from_sympy(c) * s**k
            r = self._atom_cache[(tau, coeffs)] = r
        return r

    def _opaque_reduction(self, key, tau, coeffs=None) -> PolyElement:
        """
        exp(tau*s) mod e for the monic polynomial e with the coefficients
        ``coeffs`` (highest first, default: the factor e of d).

        One opaque atom per coefficient is introduced for tau, unless tau is
        a multiple n*b_i of a single lattice basis vector b_i: then, the
        result is the power exp(sign(n)*b_i*s)^|n| mod e of the reduction for
        +-b_i (see :class:`ExpMod`).
        """
        if self.lattice is None or key is None or sum(1 for n in key if n) != 1:
            return self._opaque_atoms(tau, coeffs)
        coeffs = self.e_coeffs if coeffs is None else tuple(coeffs)
        r = self._lattice_cache.get((key, coeffs))
        if r is not None:
            return r

        factors = [
            (self._opaque_atoms((1 if n > 0 else -1) * b, coeffs), abs(n))
            for b, n in zip(self.lattice.basis, key) if n
        ]
        Pf = self.ring
        for g, _ in factors:
            Pf = Pf.to_domain().unify(g.ring.to_domain()).ring
        Kf, s = Pf.domain, Pf.gens[0]
        deg = len(coeffs) - 1
        e = Pf.zero
        for k, c in enumerate(coeffs):
            e += Kf.from_sympy(sympify(c)) * s**(deg - k)

        r = Pf.one
        for g, n in factors:
            g = convert_poly(g, Pf)
            for _ in range(n):
                r = (r * g).rem(e)
        self._lattice_cache[(key, coeffs)] = r
        return r


def hermite_interpolants(numers: list, d: PolyElement, lattice: "ShiftLattice" = None) -> list:
    """
    Hermite interpolants of several quasipolynomial numerators sharing the
    denominator d.

    For each numerator n = sum_tau n_tau(s) exp(tau*s) (given as dict
    {key: n_tau} with the lattice keys of the exponents tau, or {tau: n_tau}
    if no lattice is given) the unique polynomial h with deg(h) < deg(d) and
    (n - h) / d entire is computed as

        h = (sum_tau n_tau * r_tau) mod d,   r_tau = exp(tau*s) mod d.

    The reductions r_tau (and their opaque atoms) depend on d and tau only and
    are therefore shared by all numerators.

    Args:
        numers: List of dicts {key: coefficient polynomial}.
        d: Common denominator (element of the coefficient ring).
        lattice: Shift lattice of the keys (None: keys are the exponents).

    Returns:
        List of interpolation polynomials. They are elements of the
        coefficient ring of d, extended by the generators required for the
        reductions r_tau (see :class:`ExpMod`), and share a common ring.
    """
    P = d.ring
    if d.degree() <= 0:
        return [P.zero for _ in numers]

    exp_mod = ExpMod(d, lattice)
    rs = {tau: exp_mod(tau) for numer in numers for tau in numer}

    # all interpolants are returned in one common, possibly extended, ring
    P1 = P
    for r in rs.values():
        P1 = P1.to_domain().unify(r.ring.to_domain()).ring
    d1 = convert_poly(exp_mod.d, P1)

    hs = []
    for numer in numers:
        h = P1.zero
        for tau, n_tau in numer.items():
            h += convert_poly(n_tau, P1) * convert_poly(rs[tau], P1)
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


class OpaqueAtom(AtomicExpr):
    """
    Base class of opaque transcendental constants, i.e. atoms without args
    that sympy treats like symbols (``is_number`` is False) and therefore
    never simplifies. Within the polynomial domains they become generators of
    the coefficient ring. Their numerical values are available via ``evalf``.
    """

    is_commutative = True
    is_number = False


class ExpValue(OpaqueAtom):
    """
    Opaque value exp(c) of a real constant c.

    Used as generator for the exact reductions exp(tau*s) mod (s - lam)**m
    at rational roots lam: with tau = sum_i n_i b_i (lattice coordinates),
    exp(tau*lam) = prod_i exp(lam*b_i)**n_i is a monomial in these atoms.
    Unlike sympy's exp, products of these atoms are never combined.
    """

    __slots__ = ("_arg", "_str", "_hc")

    def __new__(cls, arg):
        obj = AtomicExpr.__new__(cls)
        obj._arg = normalize_exponent(arg)
        obj._str = None
        obj._hc = (obj._arg,)
        return obj

    def _hashable_content(self):
        return self._hc

    def __getnewargs__(self):
        return (self._arg,)

    @property
    def exponent(self):
        return self._arg

    def _eval_is_extended_real(self):
        return True if self._arg.is_extended_real else None

    def _eval_is_positive(self):
        return True if self._arg.is_extended_real else None

    def _eval_evalf(self, prec):
        return sp.exp(self._arg)._eval_evalf(prec)

    def doit(self, **hints):
        return self

    def _sympystr(self, printer):
        if self._str is None:
            self._str = "ExpValue({})".format(printer._print(self._arg))
        return self._str

    def _latex(self, printer):
        return r"e^{{{}}}".format(printer._print(self._arg))

    def _print_numeric(self, printer):
        """ Code printers (lambdify, plot, ...) get the numerical value. """
        dps = 30 if printer.printmethod == "_mpmathcode" else 17
        return printer._print(self.evalf(dps))

    _pythoncode = _mpmathcode = _lambdacode = _tensorflowcode = _ccode = \
        _print_numeric


class ExpModCoefficient(OpaqueAtom):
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

    __slots__ = ("_tau", "_coeffs", "_k", "_var", "_str", "_key", "_hc")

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
        # sympy objects only (Tuple instead of tuple), as Basic.compare
        # compares the entries pairwise and plain tuples of sympy numbers
        # would yield BooleanAtoms instead of bools. Cached, as it is queried
        # for every comparison of atoms.
        obj._hc = (obj._tau, sp.Tuple(*obj._coeffs), sp.Integer(obj._k))
        return obj

    def _hashable_content(self):
        return self._hc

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
