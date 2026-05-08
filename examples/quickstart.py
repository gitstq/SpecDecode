"""
Quick start example for SpecDecode.

Demonstrates basic usage of the benchmark engine.
"""

from specdecode.benchmark import BenchmarkConfig, BenchmarkEngine
from specdecode.report import ReportGenerator


def main():
    """Run a quick benchmark demonstration."""
    print("=" * 60)
    print("  SpecDecode - Quick Start Example")
    print("=" * 60)

    # Configure benchmark
    config = BenchmarkConfig(
        vocab_size=16000,
        num_tokens_to_generate=128,
        draft_length=4,
        seed=42,
    )

    engine = BenchmarkEngine(config)

    # Run comparison across all strategies
    print("\n📊 Running strategy comparison...")
    results = engine.run_comparison(
        strategies=["random", "ngram", "topk", "block"],
        verifiers=["standard"],
    )

    # Display results
    print("\n" + ReportGenerator.format_comparison_table(results))

    # Save results
    ReportGenerator.save_json(results, "example_results.json")
    print("\n✅ Results saved to example_results.json")


if __name__ == "__main__":
    main()
