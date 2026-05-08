"""
Draft strategy implementations for speculative decoding.

Provides multiple draft generation strategies including:
- RandomDraftStrategy: Baseline random token sampling
- NgramDraftStrategy: N-gram based draft token prediction
- TopKDraftStrategy: Top-K probability based draft generation
- BlockDraftStrategy: Block-level draft generation with diffusion
"""

import random
import math
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


class DraftStrategy(ABC):
    """Abstract base class for draft token generation strategies."""

    def __init__(self, draft_length: int = 5, seed: int = 42):
        """
        Initialize draft strategy.

        Args:
            draft_length: Number of draft tokens to generate per step.
            seed: Random seed for reproducibility.
        """
        self.draft_length = draft_length
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)
        self.total_drafted = 0
        self.total_accepted = 0

    @abstractmethod
    def generate_draft(
        self,
        prefix_tokens: List[int],
        vocab_size: int,
        model_probs: Optional[np.ndarray] = None,
        context: Optional[Dict] = None,
    ) -> List[int]:
        """
        Generate draft tokens given a prefix.

        Args:
            prefix_tokens: Previously accepted token IDs.
            vocab_size: Vocabulary size of the model.
            model_probs: Optional probability distribution from the model.
            context: Additional context information.

        Returns:
            List of draft token IDs.
        """
        ...

    def get_acceptance_rate(self) -> float:
        """Calculate the current acceptance rate."""
        if self.total_drafted == 0:
            return 0.0
        return self.total_accepted / self.total_drafted

    def reset_stats(self) -> None:
        """Reset acceptance statistics."""
        self.total_drafted = 0
        self.total_accepted = 0

    def record_acceptance(self, n_accepted: int, n_drafted: int) -> None:
        """Record acceptance statistics from a verification step."""
        self.total_accepted += n_accepted
        self.total_drafted += n_drafted


class RandomDraftStrategy(DraftStrategy):
    """
    Baseline random draft strategy.

    Generates draft tokens uniformly at random from the vocabulary.
    Serves as a lower-bound baseline for acceptance rate comparison.
    """

    def generate_draft(
        self,
        prefix_tokens: List[int],
        vocab_size: int,
        model_probs: Optional[np.ndarray] = None,
        context: Optional[Dict] = None,
    ) -> List[int]:
        """Generate random draft tokens."""
        return [self.rng.randint(0, vocab_size - 1) for _ in range(self.draft_length)]


class NgramDraftStrategy(DraftStrategy):
    """
    N-gram based draft token prediction strategy.

    Uses historical n-gram frequencies to predict likely next tokens.
    Adapts n-gram order based on available context length.
    """

    def __init__(self, draft_length: int = 5, seed: int = 42, max_n: int = 5):
        """
        Initialize n-gram draft strategy.

        Args:
            draft_length: Number of draft tokens per step.
            seed: Random seed.
            max_n: Maximum n-gram order to consider.
        """
        super().__init__(draft_length, seed)
        self.max_n = max_n
        self.ngram_counts: Dict[int, Counter] = defaultdict(Counter)
        self.context_counts: Dict[int, Counter] = defaultdict(Counter)
        self._trained = False

    def train(self, corpus_tokens: List[int]) -> None:
        """
        Train n-gram model on a token corpus.

        Args:
            corpus_tokens: List of token IDs from training corpus.
        """
        for n in range(1, self.max_n + 1):
            for i in range(len(corpus_tokens) - n):
                context = tuple(corpus_tokens[i:i + n])
                next_token = corpus_tokens[i + n]
                key = hash(context) % (10 ** 8)
                self.ngram_counts[key][next_token] += 1
                self.context_counts[key][next_token] += 1
        self._trained = True

    def generate_draft(
        self,
        prefix_tokens: List[int],
        vocab_size: int,
        model_probs: Optional[np.ndarray] = None,
        context: Optional[Dict] = None,
    ) -> List[int]:
        """Generate n-gram based draft tokens."""
        drafts = []
        current_prefix = list(prefix_tokens)

        for _ in range(self.draft_length):
            best_token = self._predict_next(current_prefix, vocab_size)
            drafts.append(best_token)
            current_prefix.append(best_token)

        return drafts

    def _predict_next(self, prefix: List[int], vocab_size: int) -> int:
        """Predict next token using highest-order matching n-gram."""
        if not self._trained:
            return self.rng.randint(0, vocab_size - 1)

        # Try from highest order to lowest
        for n in range(min(self.max_n, len(prefix)), 0, -1):
            context = tuple(prefix[-n:])
            key = hash(context) % (10 ** 8)
            if key in self.ngram_counts and self.ngram_counts[key]:
                # Sample from n-gram distribution
                tokens = list(self.ngram_counts[key].keys())
                counts = list(self.ngram_counts[key].values())
                total = sum(counts)
                probs = [c / total for c in counts]
                return self.rng.choices(tokens, weights=probs, k=1)[0]

        return self.rng.randint(0, vocab_size - 1)


class TopKDraftStrategy(DraftStrategy):
    """
    Top-K probability based draft strategy.

    Generates draft tokens by sampling from the top-K most probable tokens
    according to a draft model's probability distribution.
    """

    def __init__(
        self,
        draft_length: int = 5,
        seed: int = 42,
        top_k: int = 10,
        temperature: float = 1.0,
    ):
        """
        Initialize top-K draft strategy.

        Args:
            draft_length: Number of draft tokens per step.
            seed: Random seed.
            top_k: Number of top tokens to consider.
            temperature: Sampling temperature (higher = more random).
        """
        super().__init__(draft_length, seed)
        self.top_k = top_k
        self.temperature = temperature

    def generate_draft(
        self,
        prefix_tokens: List[int],
        vocab_size: int,
        model_probs: Optional[np.ndarray] = None,
        context: Optional[Dict] = None,
    ) -> List[int]:
        """Generate draft tokens from top-K probabilities."""
        if model_probs is None:
            # Fallback to random if no probabilities provided
            return [self.rng.randint(0, vocab_size - 1) for _ in range(self.draft_length)]

        drafts = []
        for _ in range(self.draft_length):
            token = self._sample_top_k(model_probs)
            drafts.append(token)

        return drafts

    def _sample_top_k(self, probs: np.ndarray) -> int:
        """Sample from top-K tokens with temperature scaling."""
        # Apply temperature
        scaled_probs = probs / self.temperature
        scaled_probs = scaled_probs - np.max(scaled_probs)  # Numerical stability
        exp_probs = np.exp(scaled_probs)
        exp_probs = exp_probs / np.sum(exp_probs)

        # Get top-K indices
        top_k_indices = np.argsort(exp_probs)[-self.top_k:]
        top_k_probs = exp_probs[top_k_indices]
        top_k_probs = top_k_probs / np.sum(top_k_probs)

        return int(self.np_rng.choice(top_k_indices, p=top_k_probs))


class BlockDraftStrategy(DraftStrategy):
    """
    Block-level draft generation strategy with diffusion-inspired approach.

    Generates draft tokens in blocks, applying a diffusion-like process
    where each block is refined based on contextual coherence scoring.
    This approach balances exploration (diverse tokens) with exploitation
    (high-probability tokens).
    """

    def __init__(
        self,
        draft_length: int = 5,
        seed: int = 42,
        block_size: int = 3,
        diffusion_steps: int = 2,
        exploration_rate: float = 0.3,
    ):
        """
        Initialize block draft strategy.

        Args:
            draft_length: Total number of draft tokens per step.
            seed: Random seed.
            block_size: Number of tokens per block.
            diffusion_steps: Number of refinement iterations.
            exploration_rate: Probability of exploring random tokens (0-1).
        """
        super().__init__(draft_length, seed)
        self.block_size = block_size
        self.diffusion_steps = diffusion_steps
        self.exploration_rate = exploration_rate

    def generate_draft(
        self,
        prefix_tokens: List[int],
        vocab_size: int,
        model_probs: Optional[np.ndarray] = None,
        context: Optional[Dict] = None,
    ) -> List[int]:
        """Generate block-level draft tokens with diffusion refinement."""
        n_blocks = math.ceil(self.draft_length / self.block_size)
        all_drafts = []

        for block_idx in range(n_blocks):
            block = self._generate_block(
                prefix_tokens + all_drafts,
                vocab_size,
                model_probs,
                block_idx,
            )
            # Apply diffusion refinement
            for _ in range(self.diffusion_steps):
                block = self._refine_block(
                    block,
                    prefix_tokens + all_drafts,
                    vocab_size,
                    model_probs,
                )
            all_drafts.extend(block)

        return all_drafts[:self.draft_length]

    def _generate_block(
        self,
        prefix: List[int],
        vocab_size: int,
        model_probs: Optional[np.ndarray],
        block_idx: int,
    ) -> List[int]:
        """Generate an initial block of draft tokens."""
        block = []
        for i in range(self.block_size):
            if self.rng.random() < self.exploration_rate:
                # Exploration: random token
                token = self.rng.randint(0, vocab_size - 1)
            elif model_probs is not None:
                # Exploitation: sample from model distribution
                token = int(self.np_rng.choice(len(model_probs), p=model_probs))
            else:
                token = self.rng.randint(0, vocab_size - 1)
            block.append(token)
        return block

    def _refine_block(
        self,
        block: List[int],
        prefix: List[int],
        vocab_size: int,
        model_probs: Optional[np.ndarray],
    ) -> List[int]:
        """Refine block tokens using diffusion-like process."""
        refined = []
        for i, token in enumerate(block):
            # With some probability, replace with a higher-probability token
            if model_probs is not None and self.rng.random() < 0.5:
                # Shift towards higher probability tokens
                top_indices = np.argsort(model_probs)[-5:]
                if token in top_indices:
                    refined.append(token)
                else:
                    # Replace with a random top token
                    refined.append(int(self.np_rng.choice(top_indices)))
            else:
                refined.append(token)
        return refined


def create_strategy(
    strategy_name: str,
    draft_length: int = 5,
    seed: int = 42,
    **kwargs,
) -> DraftStrategy:
    """
    Factory function to create a draft strategy by name.

    Args:
        strategy_name: Name of the strategy ('random', 'ngram', 'topk', 'block').
        draft_length: Number of draft tokens per step.
        seed: Random seed.
        **kwargs: Additional strategy-specific parameters.

    Returns:
        Instantiated DraftStrategy.

    Raises:
        ValueError: If strategy_name is not recognized.
    """
    strategies = {
        "random": RandomDraftStrategy,
        "ngram": NgramDraftStrategy,
        "topk": TopKDraftStrategy,
        "block": BlockDraftStrategy,
    }

    if strategy_name not in strategies:
        available = ", ".join(strategies.keys())
        raise ValueError(
            f"Unknown strategy '{strategy_name}'. Available: {available}"
        )

    return strategies[strategy_name](
        draft_length=draft_length,
        seed=seed,
        **kwargs,
    )
