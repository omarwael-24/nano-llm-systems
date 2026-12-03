# nano-llm-systems

`nano-llm-systems` is a from-scratch language modeling stack built to study the systems side of modern LLMs. It covers tokenization, Transformer architecture, Triton GPU kernels, distributed training, data filtering, and post-training in a single Python package (`llm-core`).

The byte-level BPE tokenizer (`src/llm_core/tokenizer/bpe.py`) and its unit tests (`tests/test_tokenizer.py`) are implemented. The remaining modules, configs, scripts, and notes are laid out and will be built out stage by stage.

## Repository Layout

```text
nano-llm-systems/
├── pyproject.toml              # Package metadata and dependencies (llm-core)
├── src/llm_core/               # Core library code
│   ├── tokenizer/              # Byte-level BPE tokenizer
│   │   └── bpe.py              # BPETokenizer (train, encode, decode, save/load)
│   ├── models/                 # Transformer architecture and model components
│   ├── kernels/                # Custom Triton GPU kernels
│   ├── distributed/            # Distributed training and parallelism utilities
│   ├── data/                   # Data loading and filtering pipelines
│   └── post_training/          # Post-training and alignment routines
├── configs/                    # Experiment YAML configs
│   ├── train_small.yaml        # Small single-run training config
│   └── distributed_fsdp.yaml   # Distributed FSDP training config
├── scripts/                    # Runnable entrypoints
│   ├── train.py                # Model training script
│   ├── benchmark_kernels.py    # Kernel performance benchmark runner
│   └── evaluate.py             # Model evaluation script
├── tests/                      # Unit tests (pytest)
│   ├── test_tokenizer.py       # Tokenizer tests
│   ├── test_attention.py       # Attention and model tests
│   └── test_triton_kernel.py   # Triton kernel correctness tests
├── benchmarks/                 # Saved benchmark outputs, profiles, and plots
└── notes/                      # Engineering notes per stage
    ├── 01_tokenization_and_basics.md
    ├── 02_gpu_architecture_triton.md
    └── 03_parallelism_and_scaling.md
```

- **`src/llm_core/`**: Installable package (`import llm_core`) containing all reusable components across the six subsystems.
- **`configs/`**: YAML files for small local training runs (`train_small.yaml`) and multi-GPU FSDP runs (`distributed_fsdp.yaml`).
- **`scripts/`**: Thin CLI scripts that wire configs and `llm_core` modules together for training, benchmarking, and evaluation.
- **`tests/`**: `pytest` suite checking tokenizer behavior, attention math, and GPU kernel outputs against PyTorch references.
- **`benchmarks/`**: Output directory for benchmark tables, timing logs, and profiling artifacts.
- **`notes/`**: Short technical notes documenting design choices, GPU memory/compute tradeoffs, and scaling math.

## Installation & Setup

Requires **Python 3.10+** (see `pyproject.toml`). Core dependencies are `torch>=2.2.0`, `einops>=0.7.0`, `numpy`, `pyyaml`, `tqdm`, and `pytest`.

Clone the repo, create a virtual environment, and install `llm-core` in editable mode:

```bash
git clone https://github.com/omarwael-24/nano-llm-systems.git
cd nano-llm-systems

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -e .
```

If you plan to run the Triton GPU kernels or CUDA training, make sure your installed PyTorch build matches your local CUDA driver.

## Usage

> **Note:** The scripts and YAML configs below are currently empty placeholders and will be wired up as each stage is implemented.

### Training

Run training via `scripts/train.py` (using `configs/train_small.yaml` for small runs or `configs/distributed_fsdp.yaml` for distributed FSDP runs once implemented):

```bash
python scripts/train.py
```

### Kernel Benchmarks

Run Triton vs. PyTorch kernel benchmarks via `scripts/benchmark_kernels.py`:

```bash
python scripts/benchmark_kernels.py
```

### Evaluation

Run model evaluation via `scripts/evaluate.py`:

```bash
python scripts/evaluate.py
```

### Tests

Run the full test suite with `pytest`:

```bash
pytest
```

Or run individual test files:

```bash
pytest tests/test_tokenizer.py
pytest tests/test_attention.py
pytest tests/test_triton_kernel.py
```

## Benchmarks

Benchmark numbers will be added here and saved under `benchmarks/` once the base model, Triton kernels, and distributed training stages are implemented.

| Component / Kernel | PyTorch Baseline | Custom Implementation | Speedup | Hardware |
| --- | --- | --- | --- | --- |
| _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

## Roadmap / Progress

- [ ] **Tokenization & Base Architecture**
  - [x] Byte-level BPE tokenizer (`src/llm_core/tokenizer/bpe.py`) and tests (`tests/test_tokenizer.py`)
  - [ ] Transformer layers (`src/llm_core/models/`), attention tests (`tests/test_attention.py`), base training loop (`scripts/train.py`, `configs/train_small.yaml`), and notes (`notes/01_tokenization_and_basics.md`)
- [ ] **Triton Kernels** — custom GPU kernels (`src/llm_core/kernels/`), numerical equivalence tests (`tests/test_triton_kernel.py`), benchmarks (`scripts/benchmark_kernels.py`), and notes (`notes/02_gpu_architecture_triton.md`).
- [ ] **Distributed Training & Scaling Laws** — distributed training and FSDP (`src/llm_core/distributed/`, `configs/distributed_fsdp.yaml`) and notes (`notes/03_parallelism_and_scaling.md`).
- [ ] **Data Filtering** — data loading, preprocessing, and filtering pipelines (`src/llm_core/data/`).
- [ ] **Post-Training** — post-training routines (`src/llm_core/post_training/`) and evaluation (`scripts/evaluate.py`).
