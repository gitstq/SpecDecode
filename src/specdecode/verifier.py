"""
Verifier module for speculative decoding.

Implements token verification using rejection sampling,
acceptance rate tracking, and various verification policies.
"""

import math
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np


class VerificationResult:
    """Result of a single verification step."""

    def __init__(
        self,
        accepted_tokens: List[int],
        n_accepted: int,
        n_drafted: int,
        corrected_token: Optional[int],
        verification_time_ms: float,
        acceptance_probs: List[float],
    ):
        """
        Initialize verification result.

        Args:
            accepted_tokens: List of accepted draft token IDs.
            n_accepted: Number of accepted tokens.
            n_drafted: Total number of draft tokens verified.
            corrected_token: The corrected token at rejection point (if any).
            verification_time_ms: Time taken for verification in milliseconds.
            acceptance_probs: Probability of each token being accepted.
        """
        self.accepted_tokens = accepted_tokens
        self.n_accepted = n_accepted
        self.n_drafted = n_drafted
        self.corrected_token = corrected_token
        self.verification_time_ms = verification_time_ms
        self.acceptance_probs = acceptance_probs

    @property
    def acceptance_rate(self) -> float:
        """Acceptance rate for this verification step."""
        if self.n_drafted == 0:
            return 0.0
        return self.n_accepted / self.n_drafted

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "accepted_tokens": self.accepted_tokens,
            "n_accepted": self.n_accepted,
            "n_drafted": self.n_drafted,
            "corrected_token": self.corrected_token,
            "verification_time_ms": self.verification_time_ms,
            "acceptance_rate": self.acceptance_rate,
            "mean_acceptance_prob": float(np.mean(self.acceptance_probs)) if self.acceptance_probs else 0.0,
        }


class Verifier(ABC):
    """Abstract base class for draft token verification."""

    @abstractmethod
    def verify(
        self,
        draft_tokens: List[int],
        target_probs: np.ndarray,
        draft_probs: Optional[List[np.ndarray]] = None,
    ) -> VerificationResult:
        """
        Verify draft tokens against target model probabilities.

        Args:
            draft_tokens: Draft token IDs to verify.
            target_probs: Target model probability distributions.
            draft_probs: Draft model probability distributions (if available).
        """
        ...


class StandardVerifier(Verifier):
    """
    Standard speculative decoding verifier.

    Uses rejection sampling: accept draft token t if
    target_prob(t) >= random_uniform * draft_prob(t).
    On rejection, sample from adjusted distribution.
    """

    def __init__(self, seed: int = 42):
        """Initialize standard verifier."""
        self.rng = np.random.RandomState(seed)

    def verify(
        self,
        draft_tokens: List[int],
        target_probs: np.ndarray,
        draft_probs: Optional[List[np.ndarray]] = None,
    ) -> VerificationResult:
        """Verify draft tokens using standard rejection sampling."""
        import time
        start = time.perf_counter()

        accepted = []
        acceptance_probs = []
        corrected_token = None

        for i, token in enumerate(draft_tokens):
            if i >= len(target_probs):
                break

            p_target = target_probs[i][token] if token < len(target_probs[i]) else 1e-10

            if draft_probs and i < len(draft_probs) and token < len(draft_probs[i]):
                p_draft = draft_probs[i][token]
            else:
                p_draft = 1.0 / len(target_probs[i])  # Uniform fallback

            # Rejection sampling criterion
            acceptance_prob = min(1.0, p_target / max(p_draft, 1e-10))
            acceptance_probs.append(acceptance_prob)

            if self.rng.random() < acceptance_prob:
                accepted.append(token)
            else:
                # Rejection: sample from adjusted distribution
                adjusted = np.maximum(target_probs[i] - draft_probs[i] if draft_probs and i < len(draft_probs) else target_probs[i], 0)
                adj_sum = np.sum(adjusted)
                if adj_sum > 0:
                    adjusted = adjusted / adj_sum
                    corrected_token = int(self.rng.choice(len(adjusted), p=adjusted))
                else:
                    corrected_token = int(np.argmax(target_probs[i]))
                break

        elapsed = (time.perf_counter() - start) * 1000

        return VerificationResult(
            accepted_tokens=accepted,
            n_accepted=len(accepted),
            n_drafted=len(draft_tokens),
            corrected_token=corrected_token,
            verification_time_ms=elapsed,
            acceptance_probs=acceptance_probs,
        )


class StochasticVerifier(Verifier):
    """
    Stochastic verifier with temperature-controlled acceptance.

    Applies temperature scaling to acceptance probabilities,
    allowing trade-off between acceptance rate and output quality.
    """

    def __init__(self, seed: int = 42, temperature: float = 1.0):
        """
        Initialize stochastic verifier.

        Args:
            seed: Random seed.
            temperature: Temperature for acceptance scaling (>1 more lenient).
        """
        self.rng = np.random.RandomState(seed)
        self.temperature = temperature

    def verify(
        self,
        draft_tokens: List[int],
        target_probs: np.ndarray,
        draft_probs: Optional[List[np.ndarray]] = None,
    ) -> VerificationResult:
        """Verify with temperature-adjusted acceptance."""
        import time
        start = time.perf_counter()

        accepted = []
        acceptance_probs = []
        corrected_token = None

        for i, token in enumerate(draft_tokens):
            if i >= len(target_probs):
                break

            p_target = target_probs[i][token] if token < len(target_probs[i]) else 1e-10

            if draft_probs and i < len(draft_probs) and token < len(draft_probs[i]):
                p_draft = draft_probs[i][token]
            else:
                p_draft = 1.0 / len(target_probs[i])

            # Temperature-adjusted acceptance
            ratio = p_target / max(p_draft, 1e-10)
            acceptance_prob = min(1.0, ratio ** (1.0 / self.temperature))
            acceptance_probs.append(acceptance_prob)

            if self.rng.random() < acceptance_prob:
                accepted.append(token)
            else:
                adjusted = np.maximum(target_probs[i] - draft_probs[i] if draft_probs and i < len(draft_probs) else target_probs[i], 0)
                adj_sum = np.sum(adjusted)
                if adj_sum > 0:
                    adjusted = adjusted / adj_sum
                    corrected_token = int(self.rng.choice(len(adjusted), p=adjusted))
                else:
                    corrected_token = int(np.argmax(target_probs[i]))
                break

        elapsed = (time.perf_counter() - start) * 1000

        return VerificationResult(
            accepted_tokens=accepted,
            n_accepted=len(accepted),
            n_drafted=len(draft_tokens),
            corrected_token=corrected_token,
            verification_time_ms=elapsed,
            acceptance_probs=acceptance_probs,
        )


class GreedyVerifier(Verifier):
    """
    Greedy verifier that always accepts the most probable token.

    Compares draft tokens against target model's greedy prediction.
    Accepts draft if it matches the top-1 target token.
    """

    def __init__(self, seed: int = 42):
        """Initialize greedy verifier."""
        self.seed = seed

    def verify(
        self,
        draft_tokens: List[int],
        target_probs: np.ndarray,
        draft_probs: Optional[List[np.ndarray]] = None,
    ) -> VerificationResult:
        """Verify using greedy matching."""
        import time
        start = time.perf_counter()

        accepted = []
        acceptance_probs = []
        corrected_token = None

        for i, token in enumerate(draft_tokens):
            if i >= len(target_probs):
                break

            top_token = int(np.argmax(target_probs[i]))
            prob = target_probs[i][token]

            if token == top_token:
                accepted.append(token)
                acceptance_probs.append(1.0)
            else:
                acceptance_probs.append(prob)
                corrected_token = top_token
                break

        elapsed = (time.perf_counter() - start) * 1000

        return VerificationResult(
            accepted_tokens=accepted,
            n_accepted=len(accepted),
            n_drafted=len(draft_tokens),
            corrected_token=corrected_token,
            verification_time_ms=elapsed,
            acceptance_probs=acceptance_probs,
        )


def create_verifier(
    verifier_name: str,
    seed: int = 42,
    **kwargs,
) -> Verifier:
    """
    Factory function to create a verifier by name.

    Args:
        verifier_name: Name of the verifier ('standard', 'stochastic', 'greedy').
        seed: Random seed.
        **kwargs: Additional verifier-specific parameters.

    Returns:
        Instantiated Verifier.

    Raises:
        ValueError: If verifier_name is not recognized.
    """
    verifiers = {
        "standard": StandardVerifier,
        "stochastic": StochasticVerifier,
        "greedy": GreedyVerifier,
    }

    if verifier_name not in verifiers:
        available = ", ".join(verifiers.keys())
        raise ValueError(
            f"Unknown verifier '{verifier_name}'. Available: {available}"
        )

    return verifiers[verifier_name](seed=seed, **kwargs)
