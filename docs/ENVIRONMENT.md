# Environment Setup

This project contains two kinds of workloads:

- **Pre-stage LE generation**: LLM-heavy scripts for item tokenization, reward modeling, state modeling, and action generation.
- **Formal RL training and inference**: sequential recommendation scripts using generated LE artifacts.

Use a CUDA-capable machine for the pre-stage scripts. Formal training can also use CUDA and is expected to run much faster on GPU.

## 1. Create the Python Environment

```bash
conda create -n lea-industry python=3.10
conda activate lea-industry
```

Install PyTorch first with the CUDA build that matches your machine:

```bash
# Example only. Choose the correct command from the PyTorch website.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Then install the project dependencies:

```bash
pip install -r requirements.txt
```

The code uses `nltk` utilities in `utilities/utils.py`. The script attempts to download required resources, but on restricted machines it is better to pre-install them:

```bash
python -m nltk.downloader stopwords punkt
```

## 2. Configure Runtime Environment Variables

Copy `.env.example` or export variables manually:

```bash
export LEA_CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=disabled
export PYTHONPATH="$PWD/utilities:$PWD"
```

Optional wandb logging:

```bash
export WANDB_MODE=online
export WANDB_ENTITY="your-wandb-entity"
export WANDB_API_KEY="your-wandb-api-key"
```

Set your credentials through environment variables when using online logging.

## 3. Local Model Files

The paper implementation uses Mistral/LLaMA-style causal language models with PEFT adapters. The public repository does not include these models.

Recommended local layout:

```text
artifacts/models/llm/mistral/
artifacts/models/llm/llama2/
artifacts/models/llm/gpt2/
```

The Industry configuration uses Mistral by default. Set the model and data
paths in the selected script. The [example configuration](../config/paths.example.yaml)
lists the directory names.

## 4. Data and feedback

Prepare [the Industry files](../data/README.md), then follow the
[feedback generation instructions](WORKFLOW.md). Use matching sequence files
and [generated arrays](DATA_AND_ARTIFACT_MANIFEST.md) for training.

## 5. Running scripts

Run the helper from the repository root.

```bash
bash scripts/run_python.sh code/formal_training/baselines/gru_baseline.py
```

The [runner](../scripts/README.md) sets the Python import paths and uses
`WANDB_MODE=disabled` unless you specify a different mode.
