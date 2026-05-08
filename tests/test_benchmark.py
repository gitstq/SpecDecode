"""Tests for benchmark engine."""

import numpy as np
import pytest

from specdecode.benchmark import BenchmarkConfig, BenchmarkEngine, SyntheticModel


class TestSyntheticModel:
    """Tests for SyntheticModel."""

    def test_generate_probs_shape(self):
        model = SyntheticModel(vocab_size=100, seed=42)
        probs = model.generate_probs(0)
        assert probs.shape == (100,)

    def test_generate_probs_sums_to_one(self):
        model = SyntheticModel(vocab_size=100, seed=42)
        for pos in range(10):
            probs = model.generate_probs(pos)
            assert abs(probs.sum() - 1.0) < 1e-6

    def test_generate_probs_non_negative(self):
        model = SyntheticModel(vocab_size=100, seed=42)
        probs = model.generate_probs(0)
        assert (probs >= 0).all()

    def test_cache_works(self):
        model = SyntheticModel(vocab_size=100, seed=42)
        p1 = model.generate_probs(5)
        p2 = model.generate_probs(5)
        np.testing.assert_array_equal(p1, p2)

    def test_clear_cache(self):
        model = SyntheticModel(vocab_size=100, seed=42)
        model.generate_probs(0)
        model.clear_cache()
        assert len(model._cache) == 0

    def test_simulate_forward_pass_positive(self):
        model = SyntheticModel(vocab_size=100, seed=42)
        latency = model.simulate_forward_pass(10)
        assert latency > 0


class TestBenchmarkConfig:
    """Tests for BenchmarkConfig."""

    def test_defaults(self):
        config = BenchmarkConfig()
        assert config.vocab_size == 32000
        assert config.draft_length == 5
        assert config.seed == 42

    def test_to_dict(self):
        config = BenchmarkConfig()
        d = config.to_dict()
        assert "vocab_size" in d
        assert "draft_length" in d


class TestBenchmarkEngine:
    """Tests for BenchmarkEngine."""

    def test_run_single(self):
        config = BenchmarkConfig(
            vocab_size=1000,
            num_tokens_to_generate=50,
            draft_length=3,
            seed=42,
        )
        engine = BenchmarkEngine(config)
        result = engine.run_single()
        assert result.total_tokens_generated >= 50
        assert result.total_steps > 0
        assert 0 <= result.mean_acceptance_rate <= 1.0
        assert result.mean_latency_ms > 0

    def test_run_single_random_strategy(self):
        config = BenchmarkConfig(
            vocab_size=500,
            num_tokens_to_generate=30,
            draft_length=3,
            strategy_name="random",
            seed=42,
        )
        engine = BenchmarkEngine(config)
        result = engine.run_single()
        assert result.strategy_name == "random"

    def test_run_comparison(self):
        config = BenchmarkConfig(
            vocab_size=500,
            num_tokens_to_generate=30,
            draft_length=3,
            seed=42,
        )
        engine = BenchmarkEngine(config)
        results = engine.run_comparison(strategies=["random", "block"])
        assert len(results) == 2

    def test_result_to_dict(self):
        config = BenchmarkConfig(
            vocab_size=500,
            num_tokens_to_generate=30,
            draft_length=3,
            seed=42,
        )
        engine = BenchmarkEngine(config)
        result = engine.run_single()
        d = result.to_dict()
        assert "strategy_name" in d
        assert "mean_acceptance_rate" in d
        assert "step_metrics" in d

    def test_result_summary(self):
        config = BenchmarkConfig(
            vocab_size=500,
            num_tokens_to_generate=30,
            draft_length=3,
            seed=42,
        )
        engine = BenchmarkEngine(config)
        result = engine.run_single()
        summary = result.summary()
        assert "Strategy:" in summary
        assert "acceptance rate" in summary.lower()
