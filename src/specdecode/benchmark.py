"""
Benchmark engine for speculative decoding evaluation.

Provides comprehensive benchmarking capabilities including:
- Multi-strategy comparison benchmarks
- Latency and throughput profiling
- Acceptance rate analysis
- Statistical significance testing
- Configurable workload generation
"""

import json
import time
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .strategies import DraftStrategy, create_strategy
from .verifier import Verifier, VerificationResult, create_verifier


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    # Model configuration
    vocab_size: int = 32000
    context_length: int = 2048
    num_layers: int = 32

    # Generation configuration
    num_tokens_to_generate: int = 256
    draft_length: int = 5

    # Benchmark configuration
    num_runs: int = 10
    warmup_runs: int = 2
    seed: int = 42

    # Strategy configuration
    strategy_name: str = "block"
    verifier_name: str = "standard"

    # Strategy-specific parameters
    strategy_params: Dict[str, Any] = field(default_factory=dict)
    verifier_params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class StepMetrics:
    """Metrics for a single speculative decoding step."""

    step_index: int
    n_drafted: int
    n_accepted: int
    acceptance_rate: float
    verification_time_ms: float
    draft_time_ms: float
    tokens_per_second: float
    mean_acceptance_prob: float

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class BenchmarkResult:
    """Results from a complete benchmark run."""

    config: Dict
    strategy_name: str
    verifier_name: str
    total_tokens_generated: int
    total_steps: int
    mean_acceptance_rate: float
    std_acceptance_rate: float
    mean_tokens_per_step: float
    mean_latency_ms: float
    std_latency_ms: float
    mean_throughput_tokens_per_sec: float
    total_time_ms: float
    step_metrics: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)

    def summary(self) -> str:
        """Generate a human-readable summary."""
        lines = [
            f"  Strategy: {self.strategy_name} | Verifier: {self.verifier_name}",
            f"  Total tokens generated: {self.total_tokens_generated}",
            f"  Total steps: {self.total_steps}",
            f"  Mean acceptance rate: {self.mean_acceptance_rate:.2%} (±{self.std_acceptance_rate:.2%})",
            f"  Mean tokens/step: {self.mean_tokens_per_step:.2f}",
            f"  Mean latency: {self.mean_latency_ms:.2f}ms (±{self.std_latency_ms:.2f}ms)",
            f"  Mean throughput: {self.mean_throughput_tokens_per_sec:.1f} tokens/sec",
            f"  Total time: {self.total_time_ms:.2f}ms",
        ]
        return "\n".join(lines)


class SyntheticModel:
    """
    Synthetic language model for benchmarking.

    Generates realistic probability distributions without requiring
    an actual LLM, enabling fast and reproducible benchmarks.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        context_length: int = 2048,
        num_layers: int = 32,
        seed: int = 42,
        concentration: float = 0.1,
    ):
        """
        Initialize synthetic model.

        Args:
            vocab_size: Vocabulary size.
            context_length: Maximum context length.
            num_layers: Number of transformer layers (affects latency simulation).
            seed: Random seed.
            concentration: Dirichlet concentration parameter.
                         Lower = more peaked distributions (easier speculation).
        """
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.rng = np.random.RandomState(seed)
        self.concentration = concentration
        self._cache: Dict[int, np.ndarray] = {}

    def generate_probs(self, position: int) -> np.ndarray:
        """
        Generate synthetic probability distribution for a position.

        Uses Dirichlet distribution to create realistic-looking
        probability distributions with varying entropy levels.

        Args:
            position: Token position in the sequence.

        Returns:
            Probability distribution over vocabulary.
        """
        if position in self._cache:
            return self._cache[position]

        # Vary concentration based on position for realism
        alpha = np.full(self.vocab_size, self.concentration)
        # Make first few tokens more predictable
        if position < 10:
            alpha[:100] *= 3.0
        # Add some periodicity
        alpha[position % 100] *= 5.0

        probs = self.rng.dirichlet(alpha)
        self._cache[position] = probs
        return probs

    def simulate_forward_pass(self, num_tokens: int) -> float:
        """
        Simulate the latency of a forward pass.

        Args:
            num_tokens: Number of tokens to process.

        Returns:
            Simulated latency in milliseconds.
        """
        # Base latency proportional to layers
        base_latency = self.num_layers * 0.05
        # Scale with token count (sub-linear due to batching)
        token_latency = base_latency * math.sqrt(num_tokens)
        # Add some noise
        noise = self.rng.normal(0, 0.1)
        return max(0.1, token_latency + noise)

    def clear_cache(self) -> None:
        """Clear the probability cache."""
        self._cache.clear()


class BenchmarkEngine:
    """
    Main benchmark engine for speculative decoding evaluation.

    Orchestrates benchmark runs, collects metrics, and generates reports.
    """

    def __init__(self, config: Optional[BenchmarkConfig] = None):
        """
        Initialize benchmark engine.

        Args:
            config: Benchmark configuration. Uses defaults if None.
        """
        self.config = config or BenchmarkConfig()
        self.model = SyntheticModel(
            vocab_size=self.config.vocab_size,
            context_length=self.config.context_length,
            num_layers=self.config.num_layers,
            seed=self.config.seed,
        )

    def run_single(self) -> BenchmarkResult:
        """
        Run a single benchmark with the configured strategy and verifier.

        Returns:
            BenchmarkResult with comprehensive metrics.
        """
        strategy = create_strategy(
            self.config.strategy_name,
            draft_length=self.config.draft_length,
            seed=self.config.seed,
            **self.config.strategy_params,
        )

        verifier = create_verifier(
            self.config.verifier_name,
            seed=self.config.seed,
            **self.config.verifier_params,
        )

        # Train n-gram strategy if applicable
        if hasattr(strategy, "train"):
            corpus = list(self.model.rng.randint(
                0, self.config.vocab_size,
                size=min(10000, self.config.vocab_size * 3),
            ))
            strategy.train(corpus)

        step_metrics = []
        total_tokens = 0
        total_steps = 0
        prefix_tokens = []
        acceptance_rates = []
        latencies = []
        throughputs = []

        start_time = time.perf_counter()

        while total_tokens < self.config.num_tokens_to_generate:
            # Generate draft tokens
            draft_start = time.perf_counter()
            draft_tokens = strategy.generate_draft(
                prefix_tokens,
                self.config.vocab_size,
            )
            draft_time = (time.perf_counter() - draft_start) * 1000

            # Get target model probabilities
            target_probs = np.array([
                self.model.generate_probs(total_tokens + i)
                for i in range(len(draft_tokens))
            ])

            # Verify draft tokens
            result = verifier.verify(draft_tokens, target_probs)

            # Update state
            n_new_tokens = result.n_accepted + (1 if result.corrected_token is not None else 0)
            prefix_tokens.extend(result.accepted_tokens)
            if result.corrected_token is not None:
                prefix_tokens.append(result.corrected_token)
            total_tokens += n_new_tokens
            total_steps += 1

            # Record strategy acceptance
            strategy.record_acceptance(result.n_accepted, result.n_drafted)

            # Calculate throughput
            step_time = draft_time + result.verification_time_ms
            tps = (n_new_tokens / step_time * 1000) if step_time > 0 else 0

            # Record metrics
            metric = StepMetrics(
                step_index=total_steps,
                n_drafted=result.n_drafted,
                n_accepted=result.n_accepted,
                acceptance_rate=result.acceptance_rate,
                verification_time_ms=result.verification_time_ms,
                draft_time_ms=draft_time,
                tokens_per_second=tps,
                mean_acceptance_prob=result.to_dict().get("mean_acceptance_prob", 0),
            )
            step_metrics.append(metric.to_dict())
            acceptance_rates.append(result.acceptance_rate)
            latencies.append(step_time)
            throughputs.append(tps)

        total_time = (time.perf_counter() - start_time) * 1000

        return BenchmarkResult(
            config=self.config.to_dict(),
            strategy_name=self.config.strategy_name,
            verifier_name=self.config.verifier_name,
            total_tokens_generated=total_tokens,
            total_steps=total_steps,
            mean_acceptance_rate=float(np.mean(acceptance_rates)),
            std_acceptance_rate=float(np.std(acceptance_rates)),
            mean_tokens_per_step=float(np.mean([m["n_accepted"] for m in step_metrics])),
            mean_latency_ms=float(np.mean(latencies)),
            std_latency_ms=float(np.std(latencies)),
            mean_throughput_tokens_per_sec=float(np.mean(throughputs)),
            total_time_ms=total_time,
            step_metrics=step_metrics,
        )

    def run_comparison(
        self,
        strategies: Optional[List[str]] = None,
        verifiers: Optional[List[str]] = None,
    ) -> List[BenchmarkResult]:
        """
        Run comparison benchmark across multiple strategies and verifiers.

        Args:
            strategies: List of strategy names to compare.
            verifiers: List of verifier names to compare.

        Returns:
            List of BenchmarkResult for each combination.
        """
        strategies = strategies or ["random", "ngram", "topk", "block"]
        verifiers = verifiers or ["standard"]

        results = []
        for strategy_name in strategies:
            for verifier_name in verifiers:
                self.config.strategy_name = strategy_name
                self.config.verifier_name = verifier_name
                result = self.run_single()
                results.append(result)

        return results

    def run_with_warmup(self) -> BenchmarkResult:
        """
        Run benchmark with warmup iterations.

        Returns:
            BenchmarkResult from the final (non-warmup) run.
        """
        # Warmup runs
        for _ in range(self.config.warmup_runs):
            self.model.clear_cache()
            self.run_single()

        # Clear cache and run final benchmark
        self.model.clear_cache()
        return self.run_single()
