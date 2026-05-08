"""Tests for draft strategies."""

import numpy as np
import pytest

from specdecode.strategies import (
    BlockDraftStrategy,
    DraftStrategy,
    NgramDraftStrategy,
    RandomDraftStrategy,
    TopKDraftStrategy,
    create_strategy,
)


class TestRandomDraftStrategy:
    """Tests for RandomDraftStrategy."""

    def test_generate_draft_returns_correct_length(self):
        strategy = RandomDraftStrategy(draft_length=5, seed=42)
        drafts = strategy.generate_draft([], vocab_size=1000)
        assert len(drafts) == 5

    def test_generate_draft_within_vocab(self):
        strategy = RandomDraftStrategy(draft_length=10, seed=42)
        drafts = strategy.generate_draft([], vocab_size=1000)
        assert all(0 <= t < 1000 for t in drafts)

    def test_reproducibility(self):
        s1 = RandomDraftStrategy(draft_length=5, seed=42)
        s2 = RandomDraftStrategy(draft_length=5, seed=42)
        d1 = s1.generate_draft([], vocab_size=100)
        d2 = s2.generate_draft([], vocab_size=100)
        assert d1 == d2

    def test_acceptance_rate_initial(self):
        strategy = RandomDraftStrategy(draft_length=5, seed=42)
        assert strategy.get_acceptance_rate() == 0.0

    def test_record_acceptance(self):
        strategy = RandomDraftStrategy(draft_length=5, seed=42)
        strategy.record_acceptance(3, 5)
        assert strategy.get_acceptance_rate() == 0.6

    def test_reset_stats(self):
        strategy = RandomDraftStrategy(draft_length=5, seed=42)
        strategy.record_acceptance(3, 5)
        strategy.reset_stats()
        assert strategy.get_acceptance_rate() == 0.0


class TestNgramDraftStrategy:
    """Tests for NgramDraftStrategy."""

    def test_generate_draft_without_training(self):
        strategy = NgramDraftStrategy(draft_length=5, seed=42)
        drafts = strategy.generate_draft([1, 2, 3], vocab_size=100)
        assert len(drafts) == 5

    def test_train_and_generate(self):
        strategy = NgramDraftStrategy(draft_length=3, seed=42, max_n=3)
        corpus = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
        strategy.train(corpus)
        drafts = strategy.generate_draft([1, 2, 3], vocab_size=10)
        assert len(drafts) == 3

    def test_empty_prefix(self):
        strategy = NgramDraftStrategy(draft_length=3, seed=42)
        drafts = strategy.generate_draft([], vocab_size=100)
        assert len(drafts) == 3


class TestTopKDraftStrategy:
    """Tests for TopKDraftStrategy."""

    def test_generate_with_probs(self):
        strategy = TopKDraftStrategy(draft_length=5, seed=42, top_k=10)
        probs = np.random.dirichlet(np.ones(100))
        drafts = strategy.generate_draft([], vocab_size=100, model_probs=probs)
        assert len(drafts) == 5

    def test_generate_without_probs_fallback(self):
        strategy = TopKDraftStrategy(draft_length=3, seed=42)
        drafts = strategy.generate_draft([], vocab_size=50)
        assert len(drafts) == 3
        assert all(0 <= t < 50 for t in drafts)

    def test_different_k_values(self):
        for k in [1, 5, 10, 50]:
            strategy = TopKDraftStrategy(draft_length=3, seed=42, top_k=k)
            probs = np.random.dirichlet(np.ones(100))
            drafts = strategy.generate_draft([], vocab_size=100, model_probs=probs)
            assert len(drafts) == 3


class TestBlockDraftStrategy:
    """Tests for BlockDraftStrategy."""

    def test_generate_draft_returns_correct_length(self):
        strategy = BlockDraftStrategy(draft_length=6, seed=42, block_size=3)
        drafts = strategy.generate_draft([], vocab_size=100)
        assert len(drafts) == 6

    def test_block_size_respected(self):
        strategy = BlockDraftStrategy(draft_length=9, seed=42, block_size=3)
        drafts = strategy.generate_draft([], vocab_size=100)
        assert len(drafts) == 9

    def test_with_model_probs(self):
        strategy = BlockDraftStrategy(draft_length=6, seed=42)
        probs = np.random.dirichlet(np.ones(50))
        drafts = strategy.generate_draft([], vocab_size=50, model_probs=probs)
        assert len(drafts) == 6


class TestCreateStrategy:
    """Tests for strategy factory."""

    def test_create_random(self):
        strategy = create_strategy("random", draft_length=3)
        assert isinstance(strategy, RandomDraftStrategy)

    def test_create_ngram(self):
        strategy = create_strategy("ngram", draft_length=3)
        assert isinstance(strategy, NgramDraftStrategy)

    def test_create_topk(self):
        strategy = create_strategy("topk", draft_length=3)
        assert isinstance(strategy, TopKDraftStrategy)

    def test_create_block(self):
        strategy = create_strategy("block", draft_length=3)
        assert isinstance(strategy, BlockDraftStrategy)

    def test_create_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            create_strategy("nonexistent", draft_length=3)
