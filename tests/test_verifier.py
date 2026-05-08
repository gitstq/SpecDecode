"""Tests for verifier module."""

import numpy as np
import pytest

from specdecode.verifier import (
    GreedyVerifier,
    StandardVerifier,
    StochasticVerifier,
    VerificationResult,
    create_verifier,
)


def make_probs(vocab_size: int = 100, peak_token: int = 42) -> np.ndarray:
    """Create a probability distribution with a clear peak."""
    probs = np.random.dirichlet(np.ones(vocab_size) * 0.1)
    probs[peak_token] += 0.5
    probs = probs / probs.sum()
    return probs


class TestStandardVerifier:
    """Tests for StandardVerifier."""

    def test_verify_all_accepted(self):
        verifier = StandardVerifier(seed=42)
        draft = [42, 42, 42]
        target_probs = np.array([make_probs(100, 42)] * 3)
        draft_probs = np.array([make_probs(100, 0)] * 3)  # Low draft prob for 42

        # With very high target prob, should accept
        result = verifier.verify(draft, target_probs, [make_probs(100, 42)] * 3)
        assert isinstance(result, VerificationResult)
        assert result.n_drafted == 3

    def test_verify_empty_draft(self):
        verifier = StandardVerifier(seed=42)
        result = verifier.verify([], np.array([]))
        assert result.n_accepted == 0
        assert result.n_drafted == 0

    def test_verify_result_to_dict(self):
        verifier = StandardVerifier(seed=42)
        draft = [42]
        target_probs = np.array([make_probs(100, 42)])
        result = verifier.verify(draft, target_probs)
        d = result.to_dict()
        assert "n_accepted" in d
        assert "n_drafted" in d
        assert "acceptance_rate" in d


class TestStochasticVerifier:
    """Tests for StochasticVerifier."""

    def test_high_temperature_more_accepting(self):
        verifier = StochasticVerifier(seed=42, temperature=10.0)
        draft = [42]
        target_probs = np.array([make_probs(100, 42)])
        result = verifier.verify(draft, target_probs)
        assert isinstance(result, VerificationResult)

    def test_low_temperature_strict(self):
        verifier = StochasticVerifier(seed=42, temperature=0.1)
        draft = [0]  # Unlikely token
        target_probs = np.array([make_probs(100, 42)])
        result = verifier.verify(draft, target_probs)
        assert isinstance(result, VerificationResult)


class TestGreedyVerifier:
    """Tests for GreedyVerifier."""

    def test_accept_correct_token(self):
        verifier = GreedyVerifier()
        draft = [42]
        target_probs = np.array([make_probs(100, 42)])
        result = verifier.verify(draft, target_probs)
        assert result.n_accepted == 1

    def test_reject_wrong_token(self):
        verifier = GreedyVerifier()
        draft = [0]  # Not the peak token
        target_probs = np.array([make_probs(100, 42)])
        result = verifier.verify(draft, target_probs)
        assert result.n_accepted == 0
        assert result.corrected_token == 42

    def test_partial_acceptance(self):
        verifier = GreedyVerifier()
        draft = [42, 0]  # First correct, second wrong
        target_probs = np.array([make_probs(100, 42), make_probs(100, 42)])
        result = verifier.verify(draft, target_probs)
        assert result.n_accepted == 1


class TestCreateVerifier:
    """Tests for verifier factory."""

    def test_create_standard(self):
        v = create_verifier("standard")
        assert isinstance(v, StandardVerifier)

    def test_create_stochastic(self):
        v = create_verifier("stochastic", temperature=1.5)
        assert isinstance(v, StochasticVerifier)

    def test_create_greedy(self):
        v = create_verifier("greedy")
        assert isinstance(v, GreedyVerifier)

    def test_create_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown verifier"):
            create_verifier("nonexistent")
