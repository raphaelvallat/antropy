"""Test entropy functions."""

import unittest

import numpy as np
from numpy import apply_along_axis as aal
from numpy.testing import assert_allclose, assert_equal
from utils import ARANGE, NORMAL_TS, PURE_SINE, RANDOM_TS, RANDOM_TS_LONG, TEST_DTYPES

from antropy import (
    app_entropy,
    hjorth_params,
    lziv_complexity,
    num_zerocross,
    perm_entropy,
    sample_entropy,
    spectral_entropy,
    svd_entropy,
)
from antropy.entropy import _app_samp_entropy, _numba_sampen
from antropy.utils import _embed, _xlogx

SF_TS = 100
BANDT_PERM = [4, 7, 9, 10, 6, 11, 3]


def _perm_entropy_orig(x, order=3, delay=1, normalize=False):
    """Original argsort-based implementation with no fast path, used as reference.

    Uses kind='stable' so that ties are broken by position (earlier index ranks
    lower), matching the position-based comparisons in the fast path.
    For tie-free data stable and quicksort give identical results.
    """
    from math import factorial

    x = np.asarray(x)
    hashmult = np.power(order, np.arange(order))
    sorted_idx = _embed(x, order=order, delay=delay).argsort(kind="stable")
    hashval = (np.multiply(sorted_idx, hashmult)).sum(1)
    _, counts = np.unique(hashval, return_counts=True)
    p = counts / counts.sum()
    pe = -(p * np.log2(p)).sum()
    if normalize:
        pe /= np.log2(factorial(order))
    return pe


# Concatenate 2D data
data = np.vstack((RANDOM_TS, NORMAL_TS, PURE_SINE, ARANGE))


class TestEntropy(unittest.TestCase):
    def test_perm_entropy(self):
        self.assertEqual(
            np.round(perm_entropy(RANDOM_TS, order=3, delay=1, normalize=True), 1), 1.0
        )
        # Compare with Bandt and Pompe 2002
        self.assertEqual(np.round(perm_entropy(BANDT_PERM, order=2), 3), 0.918)
        self.assertEqual(np.round(perm_entropy(BANDT_PERM, order=3), 3), 1.522)

        # Average of multiple delays
        assert isinstance(perm_entropy(RANDOM_TS, order=3, delay=[1, 2, 3]), float)
        # Error
        with self.assertRaises(ValueError):
            perm_entropy(BANDT_PERM, order=4, delay=3)
        with self.assertRaises(ValueError):
            perm_entropy(BANDT_PERM, order=3, delay=0.5)
        with self.assertRaises(ValueError):
            perm_entropy(BANDT_PERM, order=1, delay=1)
        # delay=0 must raise ValueError (not AssertionError)
        with self.assertRaises(ValueError):
            perm_entropy(BANDT_PERM, order=2, delay=0)
        # 3D input must raise ValueError
        with self.assertRaises(ValueError):
            perm_entropy(np.ones((2, 3, 4)), order=3)
        # 2D input with order > 4 must raise ValueError
        with self.assertRaises(ValueError):
            perm_entropy(np.ones((2, 100)), order=5)
        # normalize=True for general path (order > 4)
        pe = perm_entropy(RANDOM_TS, order=5, normalize=True)
        assert 0.0 <= pe <= 1.0

    def test_perm_entropy_ties(self):
        """Fast path must agree with the original argsort implementation on signals with ties.

        Ties are broken by column index, matching stable argsort.
        This applies to integer arrays, float arrays with duplicate values,
        zero-padded signals, and quantized data stored as float.
        """
        # All values equal: entropy = 0 for both approaches
        x_const = np.array([2, 2, 2, 2, 2])
        self.assertEqual(perm_entropy(x_const, order=3), 0.0)
        np.testing.assert_equal(
            perm_entropy(x_const, order=3), _perm_entropy_orig(x_const, order=3)
        )

        # Ties at different window positions must remain distinct patterns.
        # x = [3, 2, 2, 1, 3]:
        #   window [3,2,2] → argsort [1,2,0]  (b<c<a, tie broken by position)
        #   window [2,2,1] → argsort [2,0,1]  (c<a<b, tie broken by position)
        x_ties = np.array([3, 2, 2, 1, 3])
        np.testing.assert_allclose(
            perm_entropy(x_ties, order=3),
            _perm_entropy_orig(x_ties, order=3),
            atol=1e-12,
        )

        # Same signal stored as float: tie handling is independent of dtype.
        x_ties_float = x_ties.astype(float)
        np.testing.assert_allclose(
            perm_entropy(x_ties_float, order=3),
            _perm_entropy_orig(x_ties_float, order=3),
            atol=1e-12,
        )

        # Zero-padded float signal
        x_zeros = np.array([0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0])
        np.testing.assert_allclose(
            perm_entropy(x_zeros, order=3),
            _perm_entropy_orig(x_zeros, order=3),
            atol=1e-12,
        )

        # Quantized signal as integer dtype (256 bins, 1500 samples)
        rng = np.random.default_rng(0)
        t = np.linspace(0, 10 * 2 * np.pi, 1500)
        sig = np.sin(t) + 0.3 * np.sin(2 * t) + 0.1 * rng.standard_normal(1500)
        x_q = np.round((sig - sig.min()) / (sig.max() - sig.min()) * 255).astype(int)
        for order in [3, 4]:
            np.testing.assert_allclose(
                perm_entropy(x_q, order=order, normalize=True),
                _perm_entropy_orig(x_q, order=order, normalize=True),
                atol=1e-12,
                err_msg=f"Mismatch on quantized int signal for order={order}",
            )

        # Same quantized signal stored as float
        x_q_float = x_q.astype(float)
        for order in [3, 4]:
            np.testing.assert_allclose(
                perm_entropy(x_q_float, order=order, normalize=True),
                _perm_entropy_orig(x_q_float, order=order, normalize=True),
                atol=1e-12,
                err_msg=f"Mismatch on quantized float signal for order={order}",
            )

    def test_perm_entropy_preserves_ordering(self):
        x = np.array([2, 0, 3, 1, 4, 1, 5, 2, 3, 0, 1, 4], dtype=np.int64)
        examples = [
            x,
            x + 2**60,
            x.astype(np.uint64) + 2**63,
            np.array([int(value) + 2**100 for value in x], dtype=object),
            x * 1e-18,
            1.0 + x * np.finfo(float).eps,
        ]
        for order in [3, 4]:
            for delay in [1, 2, 3]:
                for normalize in [False, True]:
                    # All examples preserve x's ordinal patterns. The original
                    # embedding helper casts integers to float64, so use x as
                    # the reference before adding large offsets.
                    reference = _perm_entropy_orig(x, order, delay, normalize)
                    for values in examples:
                        np.testing.assert_allclose(
                            perm_entropy(values, order, delay, normalize),
                            reference,
                            rtol=0,
                            atol=1e-14,
                        )
                    batch = np.vstack([x, x + 2**60])
                    np.testing.assert_allclose(
                        perm_entropy(batch, order, delay, normalize),
                        [reference, reference],
                        rtol=0,
                        atol=1e-14,
                    )

    def test_perm_entropy_nan_epoch_isolation(self):
        values = np.array([1, 0, 2, 3, 5, 4, 1, 2.0])
        missing = values.copy()
        missing[1] = np.nan
        for order in [3, 4]:
            for normalize in [False, True]:
                self.assertTrue(np.isnan(perm_entropy(missing, order, normalize=normalize)))
                self.assertTrue(
                    np.isnan(perm_entropy(missing.astype(object), order, normalize=normalize))
                )
                self.assertTrue(np.isnan(perm_entropy(np.vstack([missing, missing]), order)).all())
                expected = _perm_entropy_orig(values, order, normalize=normalize)
                for position in [0, 1, 2]:
                    batch = np.vstack([values, values, values])
                    batch[position] = missing
                    before = batch.copy()
                    actual = perm_entropy(batch, order, normalize=normalize)
                    self.assertTrue(np.isnan(actual[position]))
                    np.testing.assert_allclose(np.delete(actual, position), expected)
                    np.testing.assert_array_equal(batch, before)

                infinite = values.copy()
                infinite[:2] = [-np.inf, np.inf]
                np.testing.assert_allclose(
                    perm_entropy(infinite, order, normalize=normalize),
                    _perm_entropy_orig(infinite, order, normalize=normalize),
                )

    def test_perm_entropy_fast_path(self):
        """Fast paths (order=3/4) must match the original argsort implementation for 1D input."""
        rng = np.random.default_rng(0)
        x = rng.random(500)

        for order in [3, 4]:
            for delay in [1, 2, 3]:
                for normalize in [False, True]:
                    ref = _perm_entropy_orig(x, order=order, delay=delay, normalize=normalize)
                    got = perm_entropy(x, order=order, delay=delay, normalize=normalize)
                    np.testing.assert_allclose(
                        got,
                        ref,
                        atol=1e-12,
                        err_msg=f"Fast path mismatch: order={order}, delay={delay}, normalize={normalize}",
                    )

    def test_perm_entropy_2d(self):
        """perm_entropy on a 2D array (order=3/4) must match apply_along_axis of the original 1D implementation."""
        rng = np.random.default_rng(0)
        x = rng.random((20, 500))

        for order in [3, 4]:
            for delay in [1, 2, 3]:
                for normalize in [False, True]:
                    ref = aal(
                        _perm_entropy_orig,
                        axis=1,
                        arr=x,
                        order=order,
                        delay=delay,
                        normalize=normalize,
                    )
                    got = perm_entropy(x, order=order, delay=delay, normalize=normalize)
                    np.testing.assert_allclose(
                        got,
                        ref,
                        atol=1e-12,
                        err_msg=f"2D mismatch: order={order}, delay={delay}, normalize={normalize}",
                    )

    def test_perm_entropy_delay_shapes(self):
        batch = np.random.default_rng(0).random((3, 30))
        for values in [batch[0], batch]:
            np.testing.assert_allclose(
                perm_entropy(values, delay=np.array(2)), perm_entropy(values, delay=2)
            )
            for empty in [[], (), range(0), np.array([])]:
                with self.assertRaisesRegex(ValueError, "delay sequence must not be empty"):
                    perm_entropy(values, delay=empty)
            with self.assertRaisesRegex(ValueError, "scalar or a 1D sequence"):
                perm_entropy(values, delay=np.array([[1, 2]]))

    def test_perm_entropy_2d_multiple_delays(self):
        x = np.array(
            [
                [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8],
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            ]
        )
        for order in [3, 4]:
            for normalize in [False, True]:
                for delays in [[1, 2, 3], (1, 2, 3), np.array([1, 2, 3]), range(1, 4)]:
                    reference = [
                        np.mean(
                            [_perm_entropy_orig(row, order, delay, normalize) for delay in delays]
                        )
                        for row in x
                    ]
                    result = perm_entropy(x, order, delays, normalize)
                    self.assertEqual(result.shape, (2,))
                    np.testing.assert_allclose(result, reference)
                    single_epoch = perm_entropy(x[:1], order, delays, normalize)
                    self.assertEqual(single_epoch.shape, (1,))
                    np.testing.assert_allclose(single_epoch, reference[:1])
                    scalar = perm_entropy(x[0], order, delays, normalize)
                    self.assertEqual(np.ndim(scalar), 0)
                    np.testing.assert_allclose(scalar, reference[0])

    def test_spectral_entropy(self):
        spectral_entropy(RANDOM_TS, SF_TS, method="fft")
        spectral_entropy(RANDOM_TS, SF_TS, method="welch")
        spectral_entropy(RANDOM_TS, SF_TS, method="welch", nperseg=400)
        self.assertEqual(np.round(spectral_entropy(RANDOM_TS, SF_TS, normalize=True), 1), 0.9)
        self.assertEqual(np.round(spectral_entropy(PURE_SINE, 100), 2), 0.0)
        # 2D data
        params = dict(sf=SF_TS, normalize=True, method="welch", nperseg=100)
        assert_allclose(
            aal(spectral_entropy, axis=1, arr=data, **params),
            spectral_entropy(data, **params),
        )
        # Invalid method raises ValueError
        with self.assertRaises(ValueError):
            spectral_entropy(RANDOM_TS, SF_TS, method="invalid")

    def test_svd_entropy(self):
        svd_entropy(RANDOM_TS, order=3, delay=1, normalize=False)
        svd_entropy(RANDOM_TS, order=3, delay=1, normalize=True)
        svd_entropy(RANDOM_TS, order=2, delay=1, normalize=False)
        svd_entropy(RANDOM_TS, order=3, delay=2, normalize=False)

    def test_sample_entropy_tolerance_boundary(self):
        # Distances equal to the tolerance are matches in both the Numba and
        # KDTree paths.
        x = np.random.default_rng(0).integers(0, 10, 500).astype(float)
        phi = _app_samp_entropy(x, order=2, r=1.0, approximate=False)
        kdtree_se = -np.log(np.divide(phi[1], phi[0]))
        self.assertAlmostEqual(_numba_sampen(x, order=2, r=1.0), kdtree_se)
        # Hand-computed check: [0, 1, 0, 1, 0] with tolerance=1 matches every pair.
        tiny = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(sample_entropy(tiny, order=2, tolerance=1.0), 0.0)

    def test_sample_entropy(self):
        se = sample_entropy(RANDOM_TS, order=2)
        sample_entropy(RANDOM_TS_LONG, order=2)
        se_eu_3 = sample_entropy(RANDOM_TS, order=3, metric="euclidean")
        # Compare with MNE-features
        # Note that MNE-features uses the sample standard deviation
        # np.std(ddof=1) and not the population standard deviation to define r
        self.assertEqual(np.round(se, 3), 2.192)
        self.assertEqual(np.round(se_eu_3, 3), 2.724)
        sample_entropy(RANDOM_TS, order=3)
        sample_entropy(RANDOM_TS, order=2, metric="euclidean")
        with self.assertRaises(ValueError):
            sample_entropy(RANDOM_TS, order=2, metric="wrong")
        # Explicit tolerance
        se_tol = sample_entropy(RANDOM_TS, order=2, tolerance=0.1)
        assert isinstance(se_tol, float)
        se_tol_long = sample_entropy(RANDOM_TS_LONG, order=2, tolerance=0.1)
        assert isinstance(se_tol_long, float)
        # Invalid tolerance type raises TypeError (not AssertionError)
        with self.assertRaises(TypeError):
            sample_entropy(RANDOM_TS, order=2, tolerance="bad")
        # NumPy scalars are valid tolerances, e.g. 0.2 * np.std(float32 data)
        for tol in (np.float32(0.1), np.float64(0.1), np.int64(1)):
            np.testing.assert_allclose(
                sample_entropy(RANDOM_TS, order=2, tolerance=tol),
                sample_entropy(RANDOM_TS, order=2, tolerance=float(tol)),
            )
        # Signal with m-length matches but no (m+1)-length matches → inf
        x_inf = np.array([0.0, 10.0, 0.0, 20.0])
        assert sample_entropy(x_inf, order=1, tolerance=0.1) == np.inf
        # No m-length matches at all → NaN (undefined, not 0)
        x_no_match = np.array([1.0, 2.0, 3.0, 4.0])
        assert np.isnan(sample_entropy(x_no_match, order=1, tolerance=0.001))

    def test_app_entropy(self):
        ae = app_entropy(RANDOM_TS, order=2)
        ae_eu_3 = app_entropy(RANDOM_TS, order=3, metric="euclidean")
        # Compare with MNE-features
        # Note that MNE-features uses the sample standard deviation
        # np.std(ddof=1) and not the population standard deviation to define r
        self.assertEqual(np.round(ae, 3), 2.076)
        self.assertEqual(np.round(ae_eu_3, 3), 0.956)
        app_entropy(RANDOM_TS, order=3)
        with self.assertRaises(ValueError):
            app_entropy(RANDOM_TS, order=2, metric="wrong")
        # Explicit tolerance
        ae_tol = app_entropy(RANDOM_TS, order=2, tolerance=0.1)
        assert isinstance(ae_tol, float)
        # Invalid tolerance type raises TypeError (not AssertionError)
        with self.assertRaises(TypeError):
            app_entropy(RANDOM_TS, order=2, tolerance="bad")
        # NumPy scalars are valid tolerances
        np.testing.assert_allclose(
            app_entropy(RANDOM_TS, order=2, tolerance=np.float32(0.1)),
            app_entropy(RANDOM_TS, order=2, tolerance=float(np.float32(0.1))),
        )

    def test_lziv_complexity(self):
        """Compare to:
        https://www.mathworks.com/matlabcentral/fileexchange/38211-calc_lz_complexity
        """
        s = "010101010101"
        n = len(s)
        assert lziv_complexity(s) == 3
        assert lziv_complexity(s, True) == 3 / (n / np.log2(n))
        assert round(lziv_complexity(s, True), 5) == 0.89624
        assert lziv_complexity([True, False, True, False]) == 3
        assert lziv_complexity(np.array([1, 0, 1, 0, 1, 0])) == 3
        assert lziv_complexity(["1", "0", "1", "0"]) == 3
        assert lziv_complexity(["1010"]) == 3
        assert lziv_complexity("11111") == lziv_complexity("00") == 2
        assert lziv_complexity(np.ones(10000), normalize=True) < 0.01
        assert lziv_complexity([1, 2, 3, 4, 5]) == 5
        assert lziv_complexity([1, 2, 3, 4, 5], normalize=True) == 1.0

        # Invalid sequence type raises TypeError (not AssertionError)
        with self.assertRaises(TypeError):
            lziv_complexity(12345)
        # Invalid normalize type raises TypeError (not AssertionError)
        with self.assertRaises(TypeError):
            lziv_complexity("1010", normalize="yes")
        # Test with a random sequence
        random_seq = np.random.randint(0, 2, 1000)
        assert lziv_complexity(random_seq, normalize=True) > 0.8

        # With characters and words
        s = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        assert lziv_complexity(s) == 26
        assert lziv_complexity(s, normalize=True) == 1.0
        assert lziv_complexity(s + s) == 27
        assert lziv_complexity(s + s, normalize=True) < 1.0
        assert lziv_complexity("HELLO WORLD!")
        s = ["A"] * 10000
        assert lziv_complexity(s) == 2
        assert lziv_complexity(s, normalize=True) < 0.01

    def test_num_zerocross(self):
        assert num_zerocross([-1, 0, 1, 2, 3]) == 1
        assert num_zerocross([-1, 1, 2, -1]) == 2
        assert num_zerocross([0, 0, 2, -1, 0, 1, 0, 2]) == 2
        # 2D data
        assert_equal(aal(num_zerocross, axis=0, arr=data), num_zerocross(data, axis=0))
        assert_equal(
            aal(num_zerocross, axis=-1, arr=data, normalize=True),
            num_zerocross(data, axis=-1, normalize=True),
        )

    def test_hjorth_params(self):
        mob, com = hjorth_params(RANDOM_TS)
        mob_sine, com_sine = hjorth_params(PURE_SINE)
        assert mob_sine < mob
        assert com_sine < com
        # 2D data (avoid warning with flat line variance)
        assert_allclose(
            aal(hjorth_params, axis=-1, arr=data[:-1, :]).T,
            hjorth_params(data[:-1, :], axis=-1),
        )
        # sf argument: mobility should be scaled by sf; complexity unchanged
        sf = 100
        mob_hz, com_hz = hjorth_params(RANDOM_TS, sf=sf)
        np.testing.assert_allclose(mob_hz, mob * sf)
        np.testing.assert_allclose(com_hz, com)
        # sf=None is identical to not passing sf
        mob_none, com_none = hjorth_params(RANDOM_TS, sf=None)
        np.testing.assert_allclose(mob_none, mob)
        # Invalid sf type raises TypeError
        with self.assertRaises(TypeError):
            hjorth_params(RANDOM_TS, sf="100")
        # NumPy scalars are valid sampling frequencies
        mob_np, _ = hjorth_params(RANDOM_TS, sf=np.int64(100))
        np.testing.assert_allclose(mob_np, mob * 100)

    def test_notwritable_dtypes(self):
        entropy_funcs = [
            perm_entropy,
            lambda x: spectral_entropy(x, sf=100),  # sf is required arg
            svd_entropy,
            sample_entropy,
            app_entropy,
            lziv_complexity,
            num_zerocross,
            hjorth_params,
        ]
        # Make sure that the functions can handle non-writable arrays
        for func in entropy_funcs:
            for dtype in TEST_DTYPES:
                x = RANDOM_TS.astype(dtype)
                x.flags.writeable = False
                func(x)

    def test_xlogx_handles_zero(self):
        assert_equal(_xlogx(0), 0)

    def test_xlogx_handles_array(self):
        np.testing.assert_allclose(
            _xlogx(np.array([0, 0.25, 1, 2, 3, 4, -1])),
            np.array([0, -0.5, 0, 2, 4.754887502163468, 8, np.nan]),
        )

    def test_xlogx_handles_2d_array(self):
        np.testing.assert_allclose(
            _xlogx(np.array([[0, 0.25, 1, 2, 3, 4, -1], [-1, 0, 3, 4, -1, 0, 3]])),
            np.array(
                [
                    [0, -0.5, 0, 2, 4.754887502163468, 8, np.nan],
                    [np.nan, 0, 4.754887502163468, 8, np.nan, 0, 4.754887502163468],
                ]
            ),
        )

    def test_xlogx_accepts_other_base(self):
        np.testing.assert_allclose(
            _xlogx(np.array([0, 1, 3, 9, -1]), base=3), np.array([0, 0, 3, 18, np.nan])
        )
