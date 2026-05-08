"""Tests for report generator."""

from specdecode.benchmark import BenchmarkConfig, BenchmarkEngine
from specdecode.report import ReportGenerator


class TestReportGenerator:
    """Tests for ReportGenerator."""

    def _make_result(self, strategy_name="block"):
        config = BenchmarkConfig(
            vocab_size=500,
            num_tokens_to_generate=30,
            draft_length=3,
            seed=42,
            strategy_name=strategy_name,
        )
        engine = BenchmarkEngine(config)
        return engine.run_single()

    def test_format_comparison_table(self):
        results = [self._make_result("random"), self._make_result("block")]
        table = ReportGenerator.format_comparison_table(results)
        assert "Strategy" in table
        assert "random" in table
        assert "block" in table

    def test_format_empty_results(self):
        table = ReportGenerator.format_comparison_table([])
        assert "No results" in table

    def test_generate_markdown_report(self):
        results = [self._make_result("random")]
        md = ReportGenerator.generate_markdown_report(results)
        assert "# SpecDecode Benchmark Report" in md
        assert "## Summary" in md
        assert "random" in md

    def test_save_json(self, tmp_path):
        import json
        results = [self._make_result("block")]
        filepath = str(tmp_path / "result.json")
        ReportGenerator.save_json(results, filepath)
        with open(filepath) as f:
            data = json.load(f)
        assert "results" in data
        assert len(data["results"]) == 1

    def test_save_markdown(self, tmp_path):
        results = [self._make_result("block")]
        filepath = str(tmp_path / "report.md")
        ReportGenerator.save_markdown(results, filepath)
        with open(filepath) as f:
            content = f.read()
        assert "# SpecDecode Benchmark Report" in content
