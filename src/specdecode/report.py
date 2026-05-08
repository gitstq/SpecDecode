"""
Report generator for benchmark results.

Generates formatted reports in console, JSON, and Markdown formats.
"""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from .benchmark import BenchmarkResult


class ReportGenerator:
    """Generates formatted benchmark reports."""

    @staticmethod
    def format_comparison_table(results: List[BenchmarkResult]) -> str:
        """
        Format multiple benchmark results as a comparison table.

        Args:
            results: List of benchmark results to compare.

        Returns:
            Formatted table string.
        """
        if not results:
            return "No results to display."

        header = (
            f"{'Strategy':<12} {'Verifier':<12} {'Accept%':<10} "
            f"{'Tok/Step':<10} {'Latency(ms)':<14} {'Throughput':<14}"
        )
        separator = "-" * len(header)

        lines = [separator, header, separator]
        for r in results:
            line = (
                f"{r.strategy_name:<12} {r.verifier_name:<12} "
                f"{r.mean_acceptance_rate:<10.2%} "
                f"{r.mean_tokens_per_step:<10.2f} "
                f"{r.mean_latency_ms:<14.2f} "
                f"{r.mean_throughput_tokens_per_sec:<14.1f}"
            )
            lines.append(line)

        lines.append(separator)

        # Find best strategy
        best = max(results, key=lambda r: r.mean_throughput_tokens_per_sec)
        lines.append(f"\n🏆 Best throughput: {best.strategy_name} "
                     f"({best.mean_throughput_tokens_per_sec:.1f} tokens/sec)")

        best_acc = max(results, key=lambda r: r.mean_acceptance_rate)
        lines.append(f"🎯 Best acceptance: {best_acc.strategy_name} "
                     f"({best_acc.mean_acceptance_rate:.2%})")

        return "\n".join(lines)

    @staticmethod
    def generate_markdown_report(
        results: List[BenchmarkResult],
        title: str = "SpecDecode Benchmark Report",
    ) -> str:
        """
        Generate a Markdown format benchmark report.

        Args:
            results: List of benchmark results.
            title: Report title.

        Returns:
            Markdown formatted report string.
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            f"# {title}",
            f"",
            f"**Generated:** {now}",
            f"",
            f"## Summary",
            f"",
            f"| Strategy | Verifier | Acceptance Rate | Tokens/Step | Latency (ms) | Throughput (tok/s) |",
            f"|----------|----------|---------------|-------------|--------------|-------------------|",
        ]

        for r in results:
            lines.append(
                f"| {r.strategy_name} | {r.verifier_name} | "
                f"{r.mean_acceptance_rate:.2%} | {r.mean_tokens_per_step:.2f} | "
                f"{r.mean_latency_ms:.2f} ± {r.std_latency_ms:.2f} | "
                f"{r.mean_throughput_tokens_per_sec:.1f} |"
            )

        lines.extend([
            "",
            "## Detailed Results",
            "",
        ])

        for i, r in enumerate(results):
            lines.extend([
                f"### {r.strategy_name} + {r.verifier_name}",
                "",
                f"- **Total tokens generated:** {r.total_tokens_generated}",
                f"- **Total steps:** {r.total_steps}",
                f"- **Mean acceptance rate:** {r.mean_acceptance_rate:.2%} (±{r.std_acceptance_rate:.2%})",
                f"- **Mean tokens per step:** {r.mean_tokens_per_step:.2f}",
                f"- **Mean latency:** {r.mean_latency_ms:.2f}ms (±{r.std_latency_ms:.2f}ms)",
                f"- **Mean throughput:** {r.mean_throughput_tokens_per_sec:.1f} tokens/sec",
                f"- **Total time:** {r.total_time_ms:.2f}ms",
                "",
            ])

        # Configuration
        if results:
            config = results[0].config
            lines.extend([
                "## Configuration",
                "",
                f"- **Vocabulary size:** {config.get('vocab_size', 'N/A')}",
                f"- **Context length:** {config.get('context_length', 'N/A')}",
                f"- **Num layers:** {config.get('num_layers', 'N/A')}",
                f"- **Tokens to generate:** {config.get('num_tokens_to_generate', 'N/A')}",
                f"- **Draft length:** {config.get('draft_length', 'N/A')}",
                f"- **Num runs:** {config.get('num_runs', 'N/A')}",
                f"- **Seed:** {config.get('seed', 'N/A')}",
                "",
            ])

        return "\n".join(lines)

    @staticmethod
    def save_json(results: List[BenchmarkResult], filepath: str) -> None:
        """
        Save benchmark results to a JSON file.

        Args:
            results: List of benchmark results.
            filepath: Output file path.
        """
        data = {
            "timestamp": datetime.now().isoformat(),
            "results": [r.to_dict() for r in results],
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @staticmethod
    def save_markdown(results: List[BenchmarkResult], filepath: str) -> None:
        """
        Save benchmark report as Markdown file.

        Args:
            results: List of benchmark results.
            filepath: Output file path.
        """
        report = ReportGenerator.generate_markdown_report(results)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report)
