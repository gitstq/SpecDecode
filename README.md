<p align="center">
  <h1 align="center">🚀 SpecDecode</h1>
  <p align="center"><strong>Lightweight LLM Speculative Decoding Benchmark & Optimization Engine</strong></p>
  <p align="center">
    <a href="#-项目介绍--project-introduction--プロジェクト紹介">简体中文</a> •
    <a href="#-簡體中文--project-introduction--プロジェクト紹介-1">繁體中文</a> •
    <a href="#-english">English</a>
  </p>
</p>

---

## 🇨🇳 简体中文 | Project Introduction | プロジェクト紹介

### 🎉 项目介绍

**SpecDecode** 是一款轻量级的 LLM 推测解码（Speculative Decoding）基准测试与优化引擎。它提供了一套完整的 CLI 工具链，用于评估、分析和优化大语言模型的推测解码策略。

**解决的核心痛点：**
- 🔍 推测解码策略缺乏统一的基准测试框架
- 📊 不同策略之间的性能对比缺乏标准化方法
- ⚡ 开发者难以快速评估哪种推测解码策略最适合自己的场景
- 🛠️ 现有工具依赖重量级框架，安装配置复杂

**自研差异化亮点：**
- ✅ **零外部依赖**：仅需 `numpy`、`rich`、`click`，无需 PyTorch/Transformers
- ✅ **合成模型引擎**：内置合成语言模型，无需 GPU 即可快速基准测试
- ✅ **4种草稿策略**：Random、N-gram、Top-K、Block Diffusion
- ✅ **3种验证器**：Standard、Stochastic、Greedy
- ✅ **丰富的报告输出**：支持终端表格、JSON、Markdown 多种格式

### ✨ 核心特性

- 🧪 **多策略基准测试** — 支持 Random、N-gram、Top-K、Block Diffusion 四种草稿生成策略
- ✅ **多验证器支持** — Standard 拒绝采样、Stochastic 温度控制、Greedy 贪婪匹配
- 📊 **详细性能分析** — 接受率、延迟、吞吐量、每步生成令牌数等全方位指标
- 🔄 **策略对比模式** — 一键对比多种策略的性能差异
- 🎮 **快速演示模式** — `specdecode demo` 即刻体验
- 📋 **多格式报告** — 终端表格、JSON、Markdown 报告输出
- 🔧 **高度可配置** — 词表大小、草稿长度、种子值等参数灵活调整
- 🧩 **可扩展架构** — 策略和验证器均采用插件化设计，易于扩展

### 🚀 快速开始

**环境要求：**
- Python >= 3.9
- pip

**安装：**

```bash
# 从 PyPI 安装（推荐）
pip install specdecode

# 或从源码安装
git clone https://github.com/gitstq/SpecDecode.git
cd SpecDecode
pip install -e .
```

**快速体验：**

```bash
# 运行快速演示
specdecode demo

# 运行单策略基准测试
specdecode benchmark --strategy block --verifier standard

# 对比所有策略
specdecode compare --strategies random,ngram,topk,block

# 查看可用组件
specdecode list
```

### 📖 详细使用指南

**基准测试命令：**

```bash
# 完整参数示例
specdecode benchmark \
  --strategy block \
  --verifier standard \
  --draft-length 5 \
  --tokens 512 \
  --vocab-size 32000 \
  --seed 42 \
  --runs 3 \
  --output results.json
```

**策略对比命令：**

```bash
# 对比多种策略和验证器
specdecode compare \
  --strategies random,ngram,topk,block \
  --verifiers standard,stochastic,greedy \
  --tokens 256 \
  --output comparison \
  --format both
```

**Python API 使用：**

```python
from specdecode.benchmark import BenchmarkConfig, BenchmarkEngine
from specdecode.report import ReportGenerator

# 配置基准测试
config = BenchmarkConfig(
    vocab_size=32000,
    num_tokens_to_generate=256,
    draft_length=5,
    seed=42,
)

engine = BenchmarkEngine(config)

# 运行单策略测试
result = engine.run_single()
print(result.summary())

# 运行策略对比
results = engine.run_comparison(
    strategies=["random", "ngram", "topk", "block"],
    verifiers=["standard", "greedy"],
)

# 生成报告
print(ReportGenerator.format_comparison_table(results))
ReportGenerator.save_json(results, "benchmark_results.json")
```

### 💡 设计思路与迭代规划

**设计理念：**
- **轻量化优先**：不依赖重量级深度学习框架，降低使用门槛
- **可复现性**：通过种子值控制确保结果可复现
- **可扩展性**：策略和验证器采用抽象基类设计，方便社区贡献新策略
- **合成模型**：使用 Dirichlet 分布生成逼真的概率分布，模拟真实 LLM 行为

**技术选型原因：**
- `numpy`：高性能数值计算，生成概率分布
- `rich`：美观的终端 UI，提升用户体验
- `click`：成熟的 CLI 框架，支持复杂命令结构
- `pyyaml`：配置文件支持

**后续迭代计划：**
- [ ] 支持真实 LLM 后端集成（HuggingFace、vLLM）
- [ ] 添加可视化图表输出（matplotlib）
- [ ] 支持分布式基准测试
- [ ] 添加更多草稿策略（如 Medusa、Eagle）
- [ ] Web Dashboard 界面

### 📦 打包与部署指南

```bash
# 安装开发依赖
pip install -e ".[dev]"

# 运行测试
pytest tests/ -v

# 代码检查
ruff check src/

# 构建 wheel 包
pip install build
python -m build
```

### 🤝 贡献指南

欢迎社区贡献！请遵循以下规范：

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feature/my-feature`
3. 提交更改：`git commit -m 'feat: add my feature'`
4. 推送分支：`git push origin feature/my-feature`
5. 提交 Pull Request

**提交规范：** 遵循 Angular 提交规范（feat/fix/docs/refactor/test）

### 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。

---

## 🇹🇼 繁體中文 | Project Introduction | プロジェクト紹介

### 🎉 專案介紹

**SpecDecode** 是一款輕量級的 LLM 推測解碼（Speculative Decoding）基準測試與最佳化引擎。它提供了一套完整的 CLI 工具鏈，用於評估、分析和最佳化大型語言模型的推測解碼策略。

**解決的核心痛點：**
- 🔍 推測解碼策略缺乏統一的基準測試框架
- 📊 不同策略之間的效能對比缺乏標準化方法
- ⚡ 開發者難以快速評估哪種推測解碼策略最適合自己的場景
- 🛠️ 現有工具依賴重量級框架，安裝配置複雜

**自研差異化亮點：**
- ✅ **零外部依賴**：僅需 `numpy`、`rich`、`click`，無需 PyTorch/Transformers
- ✅ **合成模型引擎**：內建合成語言模型，無需 GPU 即可快速基準測試
- ✅ **4種草稿策略**：Random、N-gram、Top-K、Block Diffusion
- ✅ **3種驗證器**：Standard、Stochastic、Greedy
- ✅ **豐富的報告輸出**：支援終端表格、JSON、Markdown 多種格式

### ✨ 核心特性

- 🧪 **多策略基準測試** — 支援 Random、N-gram、Top-K、Block Diffusion 四種草稿生成策略
- ✅ **多驗證器支援** — Standard 拒絕取樣、Stochastic 溫度控制、Greedy 貪婪匹配
- 📊 **詳細效能分析** — 接受率、延遲、吞吐量、每步生成令牌數等全方位指標
- 🔄 **策略對比模式** — 一鍵對比多種策略的效能差異
- 🎮 **快速演示模式** — `specdecode demo` 即刻體驗
- 📋 **多格式報告** — 終端表格、JSON、Markdown 報告輸出
- 🔧 **高度可配置** — 詞表大小、草稿長度、種子值等參數靈活調整
- 🧩 **可擴展架構** — 策略和驗證器均採用插件化設計，易於擴展

### 🚀 快速開始

**環境要求：**
- Python >= 3.9
- pip

**安裝：**

```bash
# 從 PyPI 安裝（推薦）
pip install specdecode

# 或從原始碼安裝
git clone https://github.com/gitstq/SpecDecode.git
cd SpecDecode
pip install -e .
```

**快速體驗：**

```bash
# 執行快速演示
specdecode demo

# 執行單策略基準測試
specdecode benchmark --strategy block --verifier standard

# 對比所有策略
specdecode compare --strategies random,ngram,topk,block

# 查看可用元件
specdecode list
```

### 📖 詳細使用指南

**基準測試命令：**

```bash
# 完整參數示例
specdecode benchmark \
  --strategy block \
  --verifier standard \
  --draft-length 5 \
  --tokens 512 \
  --vocab-size 32000 \
  --seed 42 \
  --runs 3 \
  --output results.json
```

**Python API 使用：**

```python
from specdecode.benchmark import BenchmarkConfig, BenchmarkEngine
from specdecode.report import ReportGenerator

config = BenchmarkConfig(
    vocab_size=32000,
    num_tokens_to_generate=256,
    draft_length=5,
    seed=42,
)

engine = BenchmarkEngine(config)
result = engine.run_single()
print(result.summary())
```

### 💡 設計思路與迭代規劃

**設計理念：**
- **輕量化優先**：不依賴重量級深度學習框架，降低使用門檻
- **可再現性**：透過種子值控制確保結果可再現
- **可擴展性**：策略和驗證器採用抽象基類設計，方便社群貢獻新策略

**後續迭代計劃：**
- [ ] 支援真實 LLM 後端整合（HuggingFace、vLLM）
- [ ] 新增視覺化圖表輸出（matplotlib）
- [ ] 支援分散式基準測試
- [ ] Web Dashboard 介面

### 🤝 貢獻指南

歡迎社群貢獻！請遵循 Angular 提交規範（feat/fix/docs/refactor/test）。

### 📄 開源協議

本專案基於 [MIT License](LICENSE) 開源。

---

## 🇺🇸 English

### 🎉 Project Introduction

**SpecDecode** is a lightweight benchmark and optimization engine for LLM Speculative Decoding. It provides a complete CLI toolkit for evaluating, analyzing, and optimizing speculative decoding strategies for Large Language Models.

**Core Pain Points Solved:**
- 🔍 Lack of a unified benchmarking framework for speculative decoding strategies
- 📊 No standardized approach for cross-strategy performance comparison
- ⚡ Developers struggle to quickly identify the best strategy for their use case
- 🛠️ Existing tools depend on heavy frameworks with complex setup

**Differentiation Highlights:**
- ✅ **Zero heavy dependencies** — Only requires `numpy`, `rich`, `click` (no PyTorch/Transformers)
- ✅ **Synthetic model engine** — Built-in synthetic LLM for fast GPU-free benchmarking
- ✅ **4 draft strategies** — Random, N-gram, Top-K, Block Diffusion
- ✅ **3 verifiers** — Standard, Stochastic, Greedy
- ✅ **Rich report output** — Terminal tables, JSON, Markdown formats

### ✨ Core Features

- 🧪 **Multi-strategy benchmarking** — Random, N-gram, Top-K, Block Diffusion draft strategies
- ✅ **Multi-verifier support** — Standard rejection sampling, Stochastic temperature-controlled, Greedy matching
- 📊 **Detailed performance analytics** — Acceptance rate, latency, throughput, tokens-per-step metrics
- 🔄 **Strategy comparison mode** — One-command comparison across multiple strategies
- 🎮 **Quick demo mode** — `specdecode demo` for instant experience
- 📋 **Multi-format reports** — Terminal table, JSON, Markdown output
- 🔧 **Highly configurable** — Vocab size, draft length, seed, and more
- 🧩 **Extensible architecture** — Plugin-based strategy and verifier design

### 🚀 Quick Start

**Requirements:**
- Python >= 3.9
- pip

**Installation:**

```bash
# Install from PyPI (recommended)
pip install specdecode

# Or install from source
git clone https://github.com/gitstq/SpecDecode.git
cd SpecDecode
pip install -e .
```

**Quick Experience:**

```bash
# Run quick demo
specdecode demo

# Run single-strategy benchmark
specdecode benchmark --strategy block --verifier standard

# Compare all strategies
specdecode compare --strategies random,ngram,topk,block

# List available components
specdecode list
```

### 📖 Detailed Usage Guide

**Benchmark Command:**

```bash
# Full parameter example
specdecode benchmark \
  --strategy block \
  --verifier standard \
  --draft-length 5 \
  --tokens 512 \
  --vocab-size 32000 \
  --seed 42 \
  --runs 3 \
  --output results.json
```

**Python API:**

```python
from specdecode.benchmark import BenchmarkConfig, BenchmarkEngine
from specdecode.report import ReportGenerator

config = BenchmarkConfig(
    vocab_size=32000,
    num_tokens_to_generate=256,
    draft_length=5,
    seed=42,
)

engine = BenchmarkEngine(config)

# Run single strategy benchmark
result = engine.run_single()
print(result.summary())

# Run strategy comparison
results = engine.run_comparison(
    strategies=["random", "ngram", "topk", "block"],
    verifiers=["standard", "greedy"],
)

# Generate reports
print(ReportGenerator.format_comparison_table(results))
ReportGenerator.save_json(results, "benchmark_results.json")
```

### 💡 Design Philosophy & Roadmap

**Design Principles:**
- **Lightweight first** — No heavy DL framework dependencies
- **Reproducibility** — Seed-controlled for consistent results
- **Extensibility** — Abstract base classes for easy community contributions
- **Synthetic modeling** — Dirichlet distributions simulate realistic LLM behavior

**Roadmap:**
- [ ] Real LLM backend integration (HuggingFace, vLLM)
- [ ] Visualization charts (matplotlib)
- [ ] Distributed benchmarking support
- [ ] More draft strategies (Medusa, Eagle)
- [ ] Web Dashboard

### 📦 Build & Deployment

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Lint
ruff check src/

# Build wheel
pip install build
python -m build
```

### 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork this repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit changes: `git commit -m 'feat: add my feature'`
4. Push branch: `git push origin feature/my-feature`
5. Submit a Pull Request

**Commit Convention:** Follow Angular commit format (feat/fix/docs/refactor/test)

### 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  <sub>Built with ❤️ by the SpecDecode Team | Inspired by the latest advancements in LLM inference optimization</sub>
</p>
