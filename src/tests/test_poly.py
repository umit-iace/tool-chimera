import pytest
import sympy as sp
from sympy import MutableDenseMatrix

from chimera.poly import (
    row_hermite_form,
    is_in_row_hermite_form,
    echelon_form,
    is_in_echelon_form,
    column_reduced_form,
    is_col_reduced,
    random_poly_mat,
)
from chimera.utils import get_leading_column_degrees


def test_echelon_form():
    print()

    a, b, c, s = sp.symbols("a b c s")
    if 1:
        a_mat = random_poly_mat(3, 3, [1,2,3], -5, 5, s)
        sp.print_python(a_mat)
    else:
        a_mat = MutableDenseMatrix(
            [[-3 * s, -4 * s - 5, -4 * s ** 3 - s ** 2 - 5 * s + 4], [4 * s + 2, -s ** 2 - 3, 2 * s + 1]])

    # add some symbols
    # a_mat[0, 0] += a
    # a_mat[1, 1] += b
    # a_mat[2, 1] += c

    print("Initial matrix:")
    sp.pprint(a_mat)
    cdegs_a = get_leading_column_degrees(a_mat, s)

    e_mat, u_mat = echelon_form(a_mat, s, mode="pre")
    print("Left trafo:")
    sp.pprint(u_mat, wrap_line=False)
    print("Result:")
    sp.pprint(e_mat, wrap_line=False)

    # check properties
    assert is_in_echelon_form(e_mat)
    # assert is_in_row_hermite_form(e_mat, s)

    # check left trafo
    err = e_mat - u_mat @ a_mat
    err.simplify()
    assert err == sp.Matrix.zeros(*err.shape)
    assert s not in u_mat.det().free_symbols

    a_mat = a_mat.T
    e_mat, u_mat = echelon_form(a_mat, s, mode="post")
    print("Right trafo:")
    sp.pprint(u_mat, wrap_line=False)
    print("Result:")
    sp.pprint(e_mat, wrap_line=False)

    # check properties
    assert is_in_echelon_form(e_mat)

    # check right trafo
    err = e_mat - a_mat @ u_mat
    err.simplify()
    assert err == sp.Matrix.zeros(*err.shape)
    assert s not in u_mat.det().free_symbols


def test_is_in_echelon_form():
    m = sp.Matrix.eye(4)
    assert is_in_echelon_form(m)

    m[1, 2] = 1
    assert is_in_echelon_form(m)

    m[3, 1] = 1
    assert not is_in_echelon_form(m)


@pytest.mark.skip("Not done yet")
def test_row_hermite_form():
    s = sp.Symbol("s")
    a_mat = sp.Matrix(
        [
            # [2 * s**2 + 1 * s + 5, s + 2],
            # [1, s**3],
            [s**2, s + 2],
            [s**3, 2 * s + 2],
        ]
    )
    h_mat, u_mat = row_hermite_form(a_mat, s)
    sp.pprint(a_mat)
    sp.pprint(h_mat)
    sp.pprint(u_mat)

    # check properties
    assert is_in_row_hermite_form(h_mat, s)

    # check trafo
    err = h_mat - u_mat @ a_mat
    err.simplify()
    assert err == sp.Matrix.zeros(*err.shape)
    assert s not in u_mat.det().free_symbols


def test_is_in_row_hermite_form():
    x = sp.symbols("x")
    # A simple HNF example
    H = sp.Matrix(
        [
            [1, 0, 0],
            [0, x + 1, 0],
            [
                0,
                0,
                x**2 + x + 1,
            ],  # monic pivots, strictly increasing pivot columns 0,1,2
        ]
    )
    assert is_in_row_hermite_form(H, x) == True

    # Not HNF: pivot not monic
    B = sp.Matrix([[2, 0], [0, x]])
    assert is_in_row_hermite_form(B, x) == False

    # Not HNF: above-pivot entry has degree >= pivot degree
    C = sp.Matrix([[0, x**2], [0, x]])
    assert is_in_row_hermite_form(C, x) == False


def _column_reduced_form_cases():
    """ (matrix, is regular) pairs: two fixed ones and random 5x6 matrices. """
    s = sp.Symbol("s")
    cases = []
    mat = sp.Matrix(
        [
            [
                4 * s**2 + 2 * s - 2,
                s - 4,
                5 * s**3 - 2 * s**2 - 4 * s + 3,
                -3 * s**4 - 5 * s**3 - 2 * s**2 - 5 * s - 1,
                4,
                -5 * s**3 - 3 * s**2 + 4,
            ],
            [
                -4,
                5 * s**4 - 2 * s**3 + 5 * s**2 - 4 * s - 4,
                -3 * s - 3,
                4,
                -4 * s - 1,
                3 * s - 5,
            ],
            [
                -4 * s**4 + 5 * s**3 + 5 * s**2 - 2 * s - 3,
                -4 * s - 1,
                2,
                -(s**3) + 4 * s**2 - 4 * s - 2,
                5 * s**5 - 3 * s**3 + s**2 - s + 3,
                -5 * s**3 - 5 * s**2 + s + 4,
            ],
            [4, 3, 4, 5 * s**2 - 2 * s - 5, 5 * s + 3, 4],
            [
                -1,
                -3 * s**3 - s**2 - s - 5,
                -2 * s - 5,
                3 - 5 * s,
                -3 * s**4 + s**3 + 5 * s**2 + s + 5,
                -5 * s**3 + s**2 + 3 * s,
            ],
        ]
    )
    assert not is_col_reduced(mat, s)
    cases.append(pytest.param(mat, True, id="regular", marks=[pytest.mark.slow]))

    # singular matrix
    mat = sp.Matrix([
        [3, -3 * s - 4, -1],
        [-2, -1, -4],
        [3, -3 * s - 4, -1]])
    assert not is_col_reduced(mat, s)
    cases.append(pytest.param(mat, False, id="singular"))

    # small regular case as fast counterpart of the large one above
    mat = sp.Matrix([[s**2 + 1, s, 1], [s, 1, 2], [3, s**2, s]])
    assert not is_col_reduced(mat, s)
    cases.append(pytest.param(mat, True, id="regular-small"))

    # random cases, only generated when the test is run
    cases += [pytest.param(None, None, id=f"random-{k + 1}", marks=[pytest.mark.slow])
              for k in range(10)]
    return cases


@pytest.mark.parametrize("mat, regular", _column_reduced_form_cases())
def test_column_reduced_form(mat, regular):
    s = sp.Symbol("s")
    if mat is None:
        while True:
            mat = random_poly_mat(5, 6, 5, -5, 5, s)
            if not is_col_reduced(mat, s):
                break
        regular = mat.rank() == 5
    if regular:
        red, r = column_reduced_form(mat, s)
        assert is_col_reduced(red, s)
    else:
        with pytest.raises(ValueError):
            column_reduced_form(mat, s)

