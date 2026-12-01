"""
Comprehensive test suite for optimized ROF denoising with auto-tuning feedback.
Compatible with both `unittest` (standard library) and `pytest`.
"""

import os
import time
import unittest
import numpy as np

from rof_denoise import (
    AutoTuneHistory,
    _compute_divergence_inplace,
    _compute_gradient_inplace,
    estimate_noise_std,
    generate_test_image,
    psnr,
    rof_denoise,
    rof_denoise_autotune,
)


def _reference_chambolle(noisy: np.ndarray, weight: float, n_iter: int = 800, tau: float = 0.125) -> np.ndarray:
    """Unoptimized textbook Chambolle dual projection used as mathematical ground truth."""
    px = np.zeros_like(noisy)
    py = np.zeros_like(noisy)
    div_p = np.zeros_like(noisy)
    gx = np.zeros_like(noisy)
    gy = np.zeros_like(noisy)

    for _ in range(n_iter):
        _compute_divergence_inplace(px, py, div_p)
        u_dual = div_p - noisy / weight
        _compute_gradient_inplace(u_dual, gx, gy)
        norm = np.sqrt(gx**2 + gy**2)
        denom = 1.0 + tau * norm
        px = (px + tau * gx) / denom
        py = (py + tau * gy) / denom

    _compute_divergence_inplace(px, py, div_p)
    return noisy - weight * div_p


class TestOperators(unittest.TestCase):
    """Verify discrete calculus properties (adjointness of grad and -div)."""

    def test_grad_div_adjointness(self):
        """<grad(u), p> must equal <u, -div(p)> up to floating-point precision."""
        rng = np.random.default_rng(0)
        for shape in [(32, 32), (37, 53), (15, 29)]:
            u = rng.normal(size=shape)
            px = rng.normal(size=shape)
            py = rng.normal(size=shape)
            # Zero out boundary dual components not used by forward-diff gradient
            px[:, -1] = 0.0
            py[-1, :] = 0.0

            gx = np.empty_like(u)
            gy = np.empty_like(u)
            div_p = np.empty_like(u)

            _compute_gradient_inplace(u, gx, gy)
            _compute_divergence_inplace(px, py, div_p)

            lhs = float(np.sum(gx * px + gy * py))
            rhs = float(np.sum(u * (-div_p)))
            self.assertAlmostEqual(lhs, rhs, places=10)


class TestNoiseEstimation(unittest.TestCase):
    """Verify blind noise estimation across noise levels and image types."""

    def test_noise_estimation_accuracy_on_synthetic_image(self):
        rng = np.random.default_rng(123)
        clean = generate_test_image(256)
        for true_sigma in [0.02, 0.08, 0.15, 0.25]:
            noisy = clean + rng.normal(0.0, true_sigma, clean.shape)
            est = estimate_noise_std(noisy)
            rel_err = abs(est - true_sigma) / true_sigma
            self.assertLess(rel_err, 0.08, f"sigma={true_sigma}, est={est:.4f}")

    def test_noise_estimation_zero_on_constant_image(self):
        const = np.full((64, 64), 0.5)
        self.assertAlmostEqual(estimate_noise_std(const), 0.0, places=12)

    def test_noise_estimation_rgb(self):
        rng = np.random.default_rng(7)
        clean = generate_test_image(128, channels=3)
        true_sigma = 0.10
        noisy = clean + rng.normal(0.0, true_sigma, clean.shape)
        est = estimate_noise_std(noisy)
        self.assertLess(abs(est - true_sigma) / true_sigma, 0.08)

    def test_noise_estimation_invalid_shape(self):
        with self.assertRaises(ValueError):
            estimate_noise_std(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            estimate_noise_std(np.zeros((10,)))


class TestROFDenoise(unittest.TestCase):
    """Verify FISTA ROF solver correctness, conservation, and edge preservation."""

    def test_matches_reference_chambolle(self):
        """FISTA-accelerated solver must converge to the same fixed point as standard Chambolle."""
        rng = np.random.default_rng(42)
        clean = generate_test_image(96)
        noisy = clean + rng.normal(0.0, 0.12, clean.shape)

        ref = _reference_chambolle(noisy, weight=0.15, n_iter=2000)
        opt = rof_denoise(noisy, weight=0.15, n_iter=300, tol=0.0)

        rmse = float(np.sqrt(np.mean((ref - opt) ** 2)))
        self.assertLess(rmse, 1e-3, f"RMSE vs reference: {rmse}")

    def test_mean_preservation(self):
        """ROF with Neumann boundaries strictly preserves the mean image intensity."""
        rng = np.random.default_rng(99)
        noisy = generate_test_image(128) + rng.normal(0.0, 0.1, (128, 128))
        denoised = rof_denoise(noisy, weight=0.2, n_iter=80)
        self.assertAlmostEqual(float(np.mean(noisy)), float(np.mean(denoised)), places=10)

    def test_zero_weight_returns_copy(self):
        img = generate_test_image(64)
        out = rof_denoise(img, weight=0.0)
        np.testing.assert_array_equal(img, out)
        self.assertIsNot(img, out)

    def test_non_square_and_float32_support(self):
        rng = np.random.default_rng(5)
        img = rng.random((73, 119), dtype=np.float32)
        out = rof_denoise(img, weight=0.1, n_iter=40)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.float32)

    def test_rgb_denoising(self):
        rng = np.random.default_rng(11)
        clean = generate_test_image(128, channels=3)
        noisy = clean + rng.normal(0.0, 0.12, clean.shape)
        denoised = rof_denoise(noisy, weight=0.15, n_iter=80)
        self.assertEqual(denoised.shape, clean.shape)
        self.assertGreater(psnr(clean, denoised), psnr(clean, noisy) + 8.0)

    def test_edge_preservation_vs_noise_reduction(self):
        """Sharp step edge should remain steep while flat plateaus become smooth."""
        rng = np.random.default_rng(21)
        clean = np.zeros((100, 100), dtype=np.float64)
        clean[:, 50:] = 1.0
        noisy = clean + rng.normal(0.0, 0.12, clean.shape)

        denoised = rof_denoise(noisy, weight=0.20, n_iter=120)

        # Flat region std should drop drastically
        left_std = float(np.std(denoised[:, :40]))
        self.assertLess(left_std, 0.025)

        # Step jump across boundary (col 49 -> col 50) should remain large
        edge_jump = float(np.mean(denoised[:, 50] - denoised[:, 49]))
        self.assertGreater(edge_jump, 0.80)

    def test_invalid_parameters(self):
        img = np.zeros((16, 16))
        with self.assertRaises(ValueError):
            rof_denoise(img, weight=-0.1)
        with self.assertRaises(ValueError):
            rof_denoise(img, tau=0.2)
        with self.assertRaises(ValueError):
            rof_denoise(img, n_iter=-5)


class TestAutoTuneFeedback(unittest.TestCase):
    """Verify closed-loop Morozov discrepancy auto-tuning behavior."""

    def test_autotune_converges_across_noise_levels(self):
        rng = np.random.default_rng(42)
        clean = generate_test_image(256)

        for sigma in [0.05, 0.12, 0.20]:
            noisy = clean + rng.normal(0.0, sigma, clean.shape)
            denoised, hist = rof_denoise_autotune(noisy, init_weight=0.01)

            self.assertIsInstance(hist, AutoTuneHistory)
            self.assertTrue(hist.converged, f"Did not converge for sigma={sigma}")

            # Residual std should track target_std closely
            final_res = hist.residual_stds[-1]
            self.assertLess(abs(final_res - hist.target_std) / hist.target_std, 0.02)

            # Significant PSNR improvement
            noisy_psnr = psnr(clean, noisy)
            denoised_psnr = psnr(clean, denoised)
            self.assertGreater(denoised_psnr, noisy_psnr + 9.0)

    def test_autotune_weight_scales_monotonically_with_noise(self):
        """Higher noise levels must produce higher auto-tuned regularization weights."""
        rng = np.random.default_rng(77)
        clean = generate_test_image(128)
        weights = []
        for sigma in [0.04, 0.10, 0.20]:
            noisy = clean + rng.normal(0.0, sigma, clean.shape)
            _, hist = rof_denoise_autotune(noisy)
            weights.append(hist.weights[-1])
        self.assertLess(weights[0], weights[1])
        self.assertLess(weights[1], weights[2])

    def test_autotune_noiseless_image(self):
        clean = generate_test_image(128)
        denoised, hist = rof_denoise_autotune(clean)
        self.assertTrue(hist.converged)
        self.assertEqual(hist.weights[-1], 0.0)
        np.testing.assert_array_equal(clean, denoised)

    def test_autotune_rgb(self):
        rng = np.random.default_rng(33)
        clean = generate_test_image(128, channels=3)
        noisy = clean + rng.normal(0.0, 0.12, clean.shape)
        denoised, hist = rof_denoise_autotune(noisy)
        self.assertEqual(denoised.shape, clean.shape)
        self.assertTrue(hist.converged)
        self.assertGreater(psnr(clean, denoised), psnr(clean, noisy) + 8.0)

    def test_fista_faster_convergence_than_standard_chambolle(self):
        """FISTA should reach closer to the optimum in 50 iterations than standard Chambolle."""
        rng = np.random.default_rng(101)
        clean = generate_test_image(128)
        noisy = clean + rng.normal(0.0, 0.15, clean.shape)

        ground_truth = _reference_chambolle(noisy, weight=0.20, n_iter=1500)
        std_50 = _reference_chambolle(noisy, weight=0.20, n_iter=50)
        fista_50 = rof_denoise(noisy, weight=0.20, n_iter=50, tol=0.0)

        err_std = float(np.mean((std_50 - ground_truth) ** 2))
        err_fista = float(np.mean((fista_50 - ground_truth) ** 2))
        self.assertLess(err_fista, err_std * 0.25)

    def test_performance_smoke_256x256(self):
        """Auto-tuning a 256x256 image should complete quickly (< 2.5s on CPU)."""
        rng = np.random.default_rng(42)
        clean = generate_test_image(256)
        noisy = clean + rng.normal(0.0, 0.15, clean.shape)

        t0 = time.perf_counter()
        _, hist = rof_denoise_autotune(noisy)
        elapsed = time.perf_counter() - t0

        self.assertTrue(hist.converged)
        self.assertLess(elapsed, 2.5, f"Auto-tune took {elapsed:.3f}s")


class TestEightNoiseModelsAndParallel(unittest.TestCase):
    """Verify all 8 noise types, image loading, and parallel ROF execution."""

    def test_all_8_noise_models_distinct_and_bounded(self):
        from noise_models import NOISE_MODELS

        clean = generate_test_image(128)
        self.assertEqual(len(NOISE_MODELS), 8)

        outputs = []
        for idx, (name, fn) in enumerate(NOISE_MODELS):
            noisy = fn(clean, 0.12, 500 + idx)
            self.assertEqual(noisy.shape, clean.shape, name)
            self.assertGreaterEqual(float(noisy.min()), 0.0, name)
            self.assertLessEqual(float(noisy.max()), 1.0, name)
            # Must actually alter the image
            self.assertGreater(float(np.mean(np.abs(noisy - clean))), 0.01, name)
            outputs.append((name, noisy))

        # Verify all 8 noisy images are distinct from each other
        for i in range(len(outputs)):
            for j in range(i + 1, len(outputs)):
                diff = float(np.mean(np.abs(outputs[i][1] - outputs[j][1])))
                self.assertGreater(diff, 0.005, f"{outputs[i][0]} too similar to {outputs[j][0]}")

    def test_parallel_run_all_8_processes_and_threads(self):
        from parallel_runner import run_all_8_parallel

        clean = generate_test_image(128)
        res_proc, wall_proc = run_all_8_parallel(clean, strength=0.12, use_processes=True)
        res_thr, wall_thr = run_all_8_parallel(clean, strength=0.12, use_processes=False)

        self.assertEqual(len(res_proc), 8)
        self.assertEqual(len(res_thr), 8)
        self.assertGreater(wall_proc, 0.0)
        self.assertGreater(wall_thr, 0.0)

        for rp, rt in zip(res_proc, res_thr):
            self.assertEqual(rp.name, rt.name)
            # Deterministic seed -> identical outputs between process and thread pools
            np.testing.assert_allclose(rp.denoised, rt.denoised, atol=1e-4)
            # Denoising should improve PSNR on all 8 noise types
            self.assertGreater(rp.denoised_psnr, rp.noisy_psnr, f"No PSNR gain on {rp.name}")

    def test_load_image_roundtrip(self):
        import tempfile
        import os
        from PIL import Image
        from parallel_runner import load_image

        arr = (generate_test_image(96, channels=3) * 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = os.path.join(tmpdir, "sample.png")
            Image.fromarray(arr).save(fpath)
            loaded = load_image(fpath)
            self.assertEqual(loaded.shape, (96, 96, 3))
            self.assertEqual(loaded.dtype, np.float32)
            self.assertGreaterEqual(float(loaded.min()), 0.0)
            self.assertLessEqual(float(loaded.max()), 1.0)


    def test_graph_results_rendering(self):
        import matplotlib
        matplotlib.use("Agg")
        from parallel_runner import run_all_8_parallel
        from app_gui import render_graphs_figure, render_results_figure

        clean = generate_test_image(96)
        results, wall_ms = run_all_8_parallel(clean, strength=0.12, use_processes=False)
        for r in results:
            self.assertGreater(len(r.weight_history), 0)
            self.assertEqual(len(r.weight_history), len(r.residual_history))

        fig_img = render_results_figure(clean, results, wall_ms, compare_classic=False)
        fig_graph = render_graphs_figure(results, wall_ms)
        self.assertEqual(len(fig_img.axes), 16)
        self.assertEqual(len(fig_graph.axes), 4)


class TestImprovedMathematicalExtensions(unittest.TestCase):
    """Verify every mathematical extension over classical ROF."""

    def test_blind_regime_detection_across_all_8_noise_types(self):
        from noise_models import NOISE_MODELS
        from rof_improved import detect_noise_regime

        clean = generate_test_image(256, channels=3).astype(np.float32)
        expected = {
            "1. Gaussian (AWGN)": "bregman_calibrated_rof",
            "2. Salt & Pepper": "impulse_tv_l1",
            "3. Poisson (Shot)": "anscombe_poisson",
            "4. Speckle (Mult.)": "homomorphic_speckle",
            "5. Uniform": "bregman_calibrated_rof",
            "6. Laplace": "bregman_calibrated_rof",
            "7. Rayleigh": "bregman_calibrated_rof",
            "8. Periodic + Sensor": "spectral_notch_rof",
        }
        for idx, (name, fn) in enumerate(NOISE_MODELS):
            noisy = fn(clean, 0.12, 42 + idx)
            detected = detect_noise_regime(noisy)
            self.assertEqual(detected, expected[name], f"Misclassified {name} as {detected}")

    def test_improved_beats_classic_on_all_key_weaknesses(self):
        from parallel_runner import run_all_8_parallel

        clean = generate_test_image(256, channels=3).astype(np.float32)
        results, _ = run_all_8_parallel(clean, strength=0.12, use_processes=False, compare_classic=True)
        by_name = {r.name: r for r in results}

        # Huge wins on classical ROF weaknesses
        self.assertGreater(by_name["2. Salt & Pepper"].improved_psnr, by_name["2. Salt & Pepper"].classic_psnr + 15.0)
        self.assertGreater(by_name["8. Periodic + Sensor"].improved_psnr, by_name["8. Periodic + Sensor"].classic_psnr + 10.0)
        self.assertGreater(by_name["5. Uniform"].improved_psnr, by_name["5. Uniform"].classic_psnr + 4.0)
        self.assertGreater(by_name["4. Speckle (Mult.)"].improved_psnr, by_name["4. Speckle (Mult.)"].classic_psnr + 2.5)
        self.assertGreater(by_name["1. Gaussian (AWGN)"].improved_psnr, by_name["1. Gaussian (AWGN)"].classic_psnr)

        # Average improvement across all 8 noise types must be substantial (> +4 dB)
        avg_delta = float(np.mean([r.improved_psnr - r.classic_psnr for r in results]))
        self.assertGreater(avg_delta, 4.0, f"Average delta only {avg_delta:.2f} dB")

    def test_bregman_reduces_contrast_loss_on_bright_shape(self):
        from rof_improved import bregman_rof_denoise

        rng = np.random.default_rng(7)
        clean = generate_test_image(128)
        noisy = np.clip(clean + rng.normal(0.0, 0.12, clean.shape), 0.0, 1.0).astype(np.float32)

        classic, _ = rof_denoise_autotune(noisy, fast_float32=True)
        bregman, info = bregman_rof_denoise(noisy)

        self.assertTrue(info.converged)
        # Measure contrast retention on the bright circle (value 0.95)
        circle_mask = clean > 0.90
        cls_bias = abs(float(np.mean(classic[circle_mask]) - 0.95))
        breg_bias = abs(float(np.mean(bregman[circle_mask]) - 0.95))
        self.assertLess(breg_bias, cls_bias, "Bregman should reduce contrast bias vs classical ROF")

    def test_tv_l1_primal_dual_impulse_robustness(self):
        from noise_models import add_salt_and_pepper_noise
        from rof_improved import tv_l1_denoise

        clean = generate_test_image(128).astype(np.float32)
        noisy = add_salt_and_pepper_noise(clean, strength=0.15, seed=99)
        u_l1 = tv_l1_denoise(noisy, weight=0.6, n_iter=70)
        self.assertGreater(psnr(clean, u_l1), psnr(clean, noisy) + 12.0)

    def test_tgv2_reduces_staircasing_on_smooth_ramp(self):
        from rof_improved import tgv2_denoise

        rng = np.random.default_rng(12)
        # Smooth linear intensity ramp (piecewise-affine, NOT piecewise-constant)
        ramp = np.tile(np.linspace(0.1, 0.9, 128, dtype=np.float32), (128, 1))
        noisy = np.clip(ramp + rng.normal(0.0, 0.08, ramp.shape).astype(np.float32), 0.0, 1.0)

        u_rof = rof_denoise(noisy, weight=0.14, n_iter=120)
        u_tgv = tgv2_denoise(noisy, alpha1=0.14, alpha0=0.28, n_iter=140)

        self.assertGreater(psnr(ramp, u_tgv), psnr(ramp, u_rof), "TGV^2 should outperform ROF on smooth ramps")

    def test_spectral_notch_removes_sinusoid(self):
        from noise_models import add_periodic_noise
        from rof_improved import spectral_notch_prefilter

        clean = generate_test_image(128).astype(np.float32)
        noisy = add_periodic_noise(clean, strength=0.15, seed=55)
        notched, detected = spectral_notch_prefilter(noisy)
        self.assertTrue(detected)
        self.assertGreater(psnr(clean, notched), psnr(clean, noisy) + 4.0)

    def test_gui_renderers_both_modes(self):
        import matplotlib
        matplotlib.use("Agg")
        from parallel_runner import run_all_8_parallel
        from app_gui import render_graphs_figure, render_results_figure

        clean = generate_test_image(96)
        results, wall_ms = run_all_8_parallel(clean, strength=0.12, use_processes=False, compare_classic=True)
        fig_cmp = render_results_figure(clean, results, wall_ms, compare_classic=True)
        fig_fast = render_results_figure(clean, results, wall_ms, compare_classic=False)
        fig_g = render_graphs_figure(results, wall_ms, compare_classic=True)
        self.assertEqual(len(fig_cmp.axes), 24)
        self.assertEqual(len(fig_fast.axes), 16)
        self.assertEqual(len(fig_g.axes), 4)


class TestMultiLevelRobustnessAndV4Speed(unittest.TestCase):
    """Verify v4 quality, regime stability, and speed across 4 noise strengths (0.05..0.32)."""

    def test_multilevel_all_8_noise_types_across_four_strengths(self):
        from parallel_runner import run_multilevel_benchmark

        clean = generate_test_image(128, channels=3).astype(np.float32)
        strengths = (0.05, 0.12, 0.22, 0.32)
        summary = run_multilevel_benchmark(clean, strengths=strengths, compare_classic=True)

        for s in strengths:
            results, wall_ms = summary[s]
            self.assertEqual(len(results), 8)
            self.assertGreater(wall_ms, 0.0)
            avg_imp = float(np.mean([r.improved_psnr for r in results]))
            avg_cls = float(np.mean([r.classic_psnr for r in results]))
            avg_noisy = float(np.mean([r.noisy_psnr for r in results]))

            # v4 must substantially beat noisy AND classical ROF at every single noise level!
            self.assertGreater(avg_imp, avg_noisy + 9.0, f"Low gain at s={s}")
            self.assertGreater(avg_imp, avg_cls + 2.5, f"v6 should beat classic by >2.5 dB at s={s}")

            # Every single noise model must achieve positive PSNR gain even at extreme s=0.32
            for r in results:
                self.assertGreater(r.improved_psnr, r.noisy_psnr + 2.0, f"Weak gain on {r.name} at s={s}")

    def test_extreme_noise_never_misclassifies_continuous_as_impulse(self):
        """At extreme s=0.32, clipped Gaussian/Uniform/Rayleigh/Poisson must NOT trigger impulse_tv_l1."""
        from noise_models import NOISE_MODELS
        from rof_improved import detect_noise_regime

        clean = generate_test_image(128, channels=3).astype(np.float32)
        for idx in (0, 2, 3, 4, 5, 6):
            name, fn = NOISE_MODELS[idx]
            noisy = fn(clean, 0.32, 42 + idx)
            reg = detect_noise_regime(noisy)
            self.assertNotEqual(reg, "impulse_tv_l1", f"False impulse classification on {name} at s=0.32")

    def test_sparse_impulse_handles_dense_salt_and_pepper_clusters(self):
        """At extreme s=0.32 (~25% impulse pixels), sparse 3x3->5x5 switching median stays > 32 dB."""
        from noise_models import add_salt_and_pepper_noise
        from rof_improved import impulse_tv_l1_denoise

        clean = generate_test_image(256, channels=3).astype(np.float32)
        noisy = add_salt_and_pepper_noise(clean, strength=0.32, seed=43)

        t0 = time.perf_counter()
        restored, info = impulse_tv_l1_denoise(noisy)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(info.regime, "impulse_tv_l1")
        self.assertGreater(psnr(clean, restored), 33.0)
        self.assertLess(dt_ms, 200.0, f"Sparse impulse took {dt_ms:.1f} ms on 256x256 RGB")

    def test_klt_decorrelation_improves_correlated_rgb_photo(self):
        """On correlated RGB signals (like real photos), KLT-Bregman outperforms RGB-only Bregman."""
        from rof_improved import bregman_rof_denoise

        rng = np.random.default_rng(19)
        base = generate_test_image(128).astype(np.float32)
        # Correlated natural-like RGB channels with slight tint differences
        clean_corr = np.stack([base * 0.95, base * 0.85 + 0.05, base * 0.78 + 0.08], axis=-1)
        noisy = np.clip(clean_corr + rng.normal(0.0, 0.12, clean_corr.shape).astype(np.float32), 0.0, 1.0)

        u_rgb, _ = bregman_rof_denoise(noisy, use_klt=False, guided_chroma=False)
        u_klt, _ = bregman_rof_denoise(noisy, use_klt=True, guided_chroma=True)
        self.assertGreater(psnr(clean_corr, u_klt), psnr(clean_corr, u_rgb))

    def test_multilevel_benchmark_figure_renderer(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from parallel_runner import run_multilevel_benchmark
        from benchmark_levels import render_multilevel_figure

        clean = generate_test_image(96, channels=3).astype(np.float32)
        summary = run_multilevel_benchmark(clean, strengths=(0.05, 0.22), compare_classic=True)
        fig = render_multilevel_figure(summary, image_label="UnitTest")
        self.assertEqual(len(fig.axes), 8)
        plt.close(fig)


class TestCrashSafetyAndEdgeCases(unittest.TestCase):
    """Fuzz and edge-case tests guaranteeing the solver and runner never crash."""

    def test_nan_and_inf_inputs_do_not_crash(self):
        from rof_improved import adaptive_rof_denoise

        img = generate_test_image(64, channels=3).astype(np.float32)
        img[5, 5, 0] = np.nan
        img[10, 10, 1] = np.inf
        img[15, 15, 2] = -np.inf

        out, info = adaptive_rof_denoise(img)
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(np.all(np.isfinite(out)))

        out_classic, _ = rof_denoise_autotune(img)
        self.assertTrue(np.all(np.isfinite(out_classic)))

    def test_all_black_and_all_white_constant_images(self):
        from rof_improved import adaptive_rof_denoise, impulse_tv_l1_denoise

        for val in (0.0, 0.5, 1.0):
            for shape in [(64, 64), (64, 64, 3)]:
                const = np.full(shape, val, dtype=np.float32)
                out, _ = adaptive_rof_denoise(const)
                self.assertTrue(np.all(np.isfinite(out)))
                np.testing.assert_allclose(out, const, atol=1e-4)

                # Even forcing impulse solver on 100% saturated image must not crash or NaN
                out_imp, _ = impulse_tv_l1_denoise(const)
                self.assertTrue(np.all(np.isfinite(out_imp)))

    def test_tiny_and_odd_image_dimensions(self):
        from rof_improved import adaptive_rof_denoise

        rng = np.random.default_rng(123)
        for shape in [(1, 1), (2, 2), (3, 3), (5, 7), (15, 17), (31, 63, 3), (17, 19, 1)]:
            img = rng.random(shape).astype(np.float32)
            out, _ = adaptive_rof_denoise(img)
            self.assertEqual(out.shape, shape)
            self.assertTrue(np.all(np.isfinite(out)))

    def test_rgba_4_channel_input_preserved(self):
        from rof_improved import adaptive_rof_denoise

        rng = np.random.default_rng(7)
        rgba = rng.random((48, 48, 4)).astype(np.float32)
        rgba[..., 3] = 0.75
        out, _ = adaptive_rof_denoise(rgba)
        self.assertEqual(out.shape, rgba.shape)
        self.assertTrue(np.all(np.isfinite(out)))
        np.testing.assert_allclose(out[..., 3], 0.75, atol=1e-5)

    def test_zero_and_extreme_noise_strengths_in_parallel(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from parallel_runner import run_all_8_parallel
        from app_gui import render_graphs_figure, render_results_figure

        clean = generate_test_image(64, channels=3).astype(np.float32)
        for s in (0.0, 0.50):
            results, wall_ms = run_all_8_parallel(clean, strength=s, use_processes=False, compare_classic=True)
            self.assertEqual(len(results), 8)
            for r in results:
                self.assertTrue(np.all(np.isfinite(r.improved_denoised)))
                self.assertTrue(np.all(np.isfinite(r.classic_denoised)))
            # Rendering graphs even when PSNR is inf (s=0.0) must not crash
            f1 = render_results_figure(clean, results, wall_ms, compare_classic=True)
            f2 = render_graphs_figure(results, wall_ms, compare_classic=True)
            plt.close(f1)
            plt.close(f2)

    def test_load_image_16bit_and_rgba_png(self):
        import tempfile
        from PIL import Image
        from parallel_runner import load_image

        with tempfile.TemporaryDirectory() as tmpdir:
            # 16-bit grayscale PNG
            p16 = os.path.join(tmpdir, "gray16.png")
            arr16 = (generate_test_image(64) * 65535).astype(np.uint16)
            Image.fromarray(arr16, mode="I;16").save(p16)
            loaded16 = load_image(p16)
            self.assertEqual(loaded16.shape, (64, 64))
            self.assertEqual(loaded16.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(loaded16)))

            # RGBA PNG
            prgba = os.path.join(tmpdir, "rgba.png")
            arr_rgba = np.full((64, 64, 4), 180, dtype=np.uint8)
            Image.fromarray(arr_rgba, mode="RGBA").save(prgba)
            loaded_rgb = load_image(prgba)
            self.assertEqual(loaded_rgb.shape, (64, 64, 3))
            self.assertTrue(np.all(np.isfinite(loaded_rgb)))


class TestV6MultigridAndBitpacking(unittest.TestCase):
    """Verify v6 3-level multigrid batched FISTA and uint64 bitpacked SWAR indexing."""

    def test_bitpacked_nonzero_matches_numpy_nonzero_exact(self):
        from rof_improved import _bitpacked_nonzero_indices

        rng = np.random.default_rng(2026)
        for shape in [(7, 9), (16, 16), (63, 65), (128, 129), (3, 100)]:
            mask = rng.random(shape) < 0.12
            by, bx = _bitpacked_nonzero_indices(mask)
            ny, nx = np.nonzero(mask)
            np.testing.assert_array_equal(by, ny)
            np.testing.assert_array_equal(bx, nx)

        # Empty mask
        ey, ex = _bitpacked_nonzero_indices(np.zeros((33, 41), dtype=bool))
        self.assertEqual(ey.size, 0)
        self.assertEqual(ex.size, 0)

    def test_multigrid_instant_fast_and_accurate(self):
        from rof_denoise import rof_multigrid_instant

        rng = np.random.default_rng(42)
        clean = generate_test_image(256, channels=3).astype(np.float32)
        noisy = np.clip(clean + rng.normal(0.0, 0.12, clean.shape).astype(np.float32), 0.0, 1.0)

        t0 = time.perf_counter()
        den = np.clip(rof_multigrid_instant(noisy, weight=0.14), 0.0, 1.0)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        self.assertGreater(psnr(clean, den), psnr(clean, noisy) + 12.0)
        self.assertLess(dt_ms, 500.0, f"Multigrid 256x256 RGB took {dt_ms:.1f} ms")

    def test_rof_instant_module_exports(self):
        from rof_instant import guided_filter_dp, impulse_bitpacked_instant, rof_multigrid_instant

        img = generate_test_image(64, channels=3).astype(np.float32)
        self.assertEqual(rof_multigrid_instant(img, weight=0.1).shape, img.shape)
        self.assertEqual(impulse_bitpacked_instant(img).shape, img.shape)
        self.assertEqual(guided_filter_dp(img[..., 0], img[..., 1]).shape, (64, 64))


if __name__ == "__main__":
    unittest.main(verbosity=2)
