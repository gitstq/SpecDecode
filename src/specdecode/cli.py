"""
Command-line interface for SpecDecode.

Provides a rich CLI experience for running benchmarks,
comparing strategies, and generating reports.
"""

import sys
from pathlib import Path
from typing import List, Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
from rich.text import Text

from . import __version__
from .benchmark import BenchmarkConfig, BenchmarkEngine
from .report import ReportGenerator
from .strategies import create_strategy
from .verifier import create_verifier

console = Console()


def _version_option(ctx, param, value):
    """Show version and exit."""
    if not value or ctx.resilient_parsing:
        return
    console.print(f"[bold cyan]SpecDecode[/bold cyan] v{__version__}")
    console.print("Lightweight LLM Speculative Decoding Benchmark & Optimization Engine")
    ctx.exit()


@click.group(invoke_without_command=True)
@click.option("--version", "-v", is_flag=True, callback=_version_option,
              expose_value=False, is_eager=True,
              help="Show version information.")
@click.pass_context
def main(ctx):
    """
    🚀 SpecDecode - Lightweight LLM Speculative Decoding Benchmark & Optimization Engine

    Benchmark, analyze, and optimize speculative decoding strategies for LLMs.
    """
    if ctx.invoked_subcommand is None:
        console.print(Panel(
            "[bold cyan]SpecDecode[/bold cyan] v" + __version__ + "\n\n"
            "Lightweight LLM Speculative Decoding Benchmark & Optimization Engine\n\n"
            "[bold]Commands:[/bold]\n"
            "  [cyan]benchmark[/cyan]    Run a benchmark with specified strategy\n"
            "  [cyan]compare[/cyan]      Compare multiple strategies\n"
            "  [cyan]list[/cyan]         List available strategies and verifiers\n"
            "  [cyan]demo[/cyan]         Run a quick demo benchmark\n\n"
            "[bold]Examples:[/bold]\n"
            "  specdecode benchmark --strategy block --verifier standard\n"
            "  specdecode compare --strategies random,ngram,block\n"
            "  specdecode demo",
            title="🚀 SpecDecode",
            border_style="cyan",
        ))


@main.command()
@click.option("--strategy", "-s", type=str, default="block",
              help="Draft strategy (random, ngram, topk, block).")
@click.option("--verifier", "-V", type=str, default="standard",
              help="Verifier (standard, stochastic, greedy).")
@click.option("--draft-length", "-d", type=int, default=5,
              help="Number of draft tokens per step.")
@click.option("--tokens", "-t", type=int, default=256,
              help="Number of tokens to generate.")
@click.option("--vocab-size", type=int, default=32000,
              help="Vocabulary size for synthetic model.")
@click.option("--seed", type=int, default=42,
              help="Random seed for reproducibility.")
@click.option("--runs", "-r", type=int, default=1,
              help="Number of benchmark runs.")
@click.option("--output", "-o", type=str, default=None,
              help="Output file path for results (JSON).")
@click.option("--warmup/--no-warmup", default=True,
              help="Run warmup iterations before benchmark.")
def benchmark(
    strategy: str,
    verifier: str,
    draft_length: int,
    tokens: int,
    vocab_size: int,
    seed: int,
    runs: int,
    output: Optional[str],
    warmup: bool,
):
    """
    🏃 Run a benchmark with the specified strategy and verifier.
    """
    console.print(f"\n[bold cyan]🚀 Running Benchmark[/bold cyan]")
    console.print(f"  Strategy: [green]{strategy}[/green] | Verifier: [green]{verifier}[/green]")
    console.print(f"  Draft length: {draft_length} | Tokens: {tokens} | Vocab: {vocab_size}")
    console.print()

    config = BenchmarkConfig(
        vocab_size=vocab_size,
        num_tokens_to_generate=tokens,
        draft_length=draft_length,
        seed=seed,
        strategy_name=strategy,
        verifier_name=verifier,
        warmup_runs=2 if warmup else 0,
    )

    engine = BenchmarkEngine(config)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Running benchmark...", total=runs)

        results = []
        for i in range(runs):
            if warmup and i == 0:
                result = engine.run_with_warmup()
            else:
                result = engine.run_single()
            results.append(result)
            progress.advance(task)

    # Display results
    for r in results:
        console.print(Panel(r.summary(), title=f"📊 Results: {r.strategy_name}", border_style="green"))

    # Save output
    if output:
        ReportGenerator.save_json(results, output)
        console.print(f"\n[green]✅ Results saved to {output}[/green]")


@main.command()
@click.option("--strategies", "-s", type=str, default="random,ngram,topk,block",
              help="Comma-separated list of strategies to compare.")
@click.option("--verifiers", "-V", type=str, default="standard",
              help="Comma-separated list of verifiers to compare.")
@click.option("--draft-length", "-d", type=int, default=5,
              help="Number of draft tokens per step.")
@click.option("--tokens", "-t", type=int, default=256,
              help="Number of tokens to generate.")
@click.option("--vocab-size", type=int, default=32000,
              help="Vocabulary size.")
@click.option("--seed", type=int, default=42,
              help="Random seed.")
@click.option("--output", "-o", type=str, default=None,
              help="Output file path for results.")
@click.option("--format", "output_format", type=click.Choice(["json", "markdown", "both"]),
              default="json", help="Output format.")
def compare(
    strategies: str,
    verifiers: str,
    draft_length: int,
    tokens: int,
    vocab_size: int,
    seed: int,
    output: Optional[str],
    output_format: str,
):
    """
    📊 Compare multiple strategies side by side.
    """
    strategy_list = [s.strip() for s in strategies.split(",")]
    verifier_list = [v.strip() for v in verifiers.split(",")]

    console.print(f"\n[bold cyan]📊 Strategy Comparison[/bold cyan]")
    console.print(f"  Strategies: [green]{', '.join(strategy_list)}[/green]")
    console.print(f"  Verifiers: [green]{', '.join(verifier_list)}[/green]")
    console.print()

    config = BenchmarkConfig(
        vocab_size=vocab_size,
        num_tokens_to_generate=tokens,
        draft_length=draft_length,
        seed=seed,
    )

    engine = BenchmarkEngine(config)

    total_combos = len(strategy_list) * len(verifier_list)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Comparing strategies...", total=total_combos)

        results = []
        for s in strategy_list:
            for v in verifier_list:
                config.strategy_name = s
                config.verifier_name = v
                engine.config = config
                result = engine.run_single()
                results.append(result)
                progress.advance(task)

    # Display comparison table
    table_str = ReportGenerator.format_comparison_table(results)
    console.print(table_str)

    # Save output
    if output:
        base = output
        if output_format in ("json", "both"):
            json_path = base if base.endswith(".json") else f"{base}.json"
            ReportGenerator.save_json(results, json_path)
            console.print(f"\n[green]✅ JSON results saved to {json_path}[/green]")
        if output_format in ("markdown", "both"):
            md_path = base if base.endswith(".md") else f"{base}.md"
            ReportGenerator.save_markdown(results, md_path)
            console.print(f"[green]✅ Markdown report saved to {md_path}[/green]")


@main.command(name="list")
def list_components():
    """
    📋 List available strategies and verifiers.
    """
    # Strategies
    table = Table(title="📋 Available Components", show_header=True, header_style="bold cyan")
    table.add_column("Type", style="bold")
    table.add_column("Name", style="green")
    table.add_column("Description")

    strategies = [
        ("Strategy", "random", "Baseline random token sampling"),
        ("Strategy", "ngram", "N-gram frequency based prediction"),
        ("Strategy", "topk", "Top-K probability sampling"),
        ("Strategy", "block", "Block-level draft with diffusion refinement"),
        ("Verifier", "standard", "Standard rejection sampling"),
        ("Verifier", "stochastic", "Temperature-controlled acceptance"),
        ("Verifier", "greedy", "Greedy top-1 matching"),
    ]

    for type_, name, desc in strategies:
        table.add_row(type_, name, desc)

    console.print(table)


@main.command()
@click.option("--tokens", "-t", type=int, default=128,
              help="Number of tokens for demo (smaller = faster).")
def demo(tokens: int):
    """
    🎮 Run a quick demo benchmark with all strategies.
    """
    console.print(Panel(
        "[bold]🎮 Demo Mode[/bold]\n\n"
        f"Running a quick comparison of all strategies with {tokens} tokens.\n"
        "This uses a synthetic model for fast demonstration.",
        border_style="yellow",
    ))
    console.print()

    config = BenchmarkConfig(
        vocab_size=16000,
        num_tokens_to_generate=tokens,
        draft_length=4,
        seed=42,
    )

    engine = BenchmarkEngine(config)
    strategies = ["random", "ngram", "topk", "block"]

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Running demo...", total=len(strategies))

        results = []
        for s in strategies:
            config.strategy_name = s
            engine.config = config
            result = engine.run_single()
            results.append(result)
            progress.advance(task)

    # Display results
    console.print()
    table_str = ReportGenerator.format_comparison_table(results)
    console.print(table_str)

    # Key insights
    console.print()
    console.print("[bold cyan]💡 Key Insights:[/bold cyan]")
    best = max(results, key=lambda r: r.mean_throughput_tokens_per_sec)
    worst = min(results, key=lambda r: r.mean_throughput_tokens_per_sec)
    console.print(f"  • [green]{best.strategy_name}[/green] achieves the highest throughput")
    console.print(f"  • [yellow]{worst.strategy_name}[/yellow] has the lowest throughput (expected as baseline)")
    console.print(f"  • Acceptance rates range from "
                 f"[green]{max(r.mean_acceptance_rate for r in results):.1%}[/green] to "
                 f"[red]{min(r.mean_acceptance_rate for r in results):.1%}[/red]")


if __name__ == "__main__":
    main()
