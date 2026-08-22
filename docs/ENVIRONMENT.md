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
export WANDB_ENTITY=<your-wandb-entity>
export WANDB_API_KEY=<your-wandb-api-key>
```

No API key is stored in the repository. Scripts only call `wandb.login` when `WANDB_API_KEY` is set.

## 3. Local Model Files

The paper implementation uses Mistral/LLaMA-style causal language models with PEFT adapters. The public repository does not include these models.

Recommended local layout:

```text
artifacts/models/llm/mistral/
artifacts/models/llm/llama2/
artifacts/models/llm/gpt2/
```

These directories can be real folders or symlinks to a Hugging Face cache. In this server copy:

```text
artifacts/models/llm/mistral -> /home/jwang/LLM/mistral
artifacts/models/llm/llama2 -> /home/jwang/LLM/llama2
```

The default Industry configuration assumes Mistral:

```yaml
language_model: mistral
```

## 4. Data Location

Real data is excluded from git, but this server-side organized copy already contains the copied Industry data under:

```text
data/external/Industry/
```

Active files:

```text
item_data.csv
item_metadata.csv
item_metadata.pkl
Industry_train_data_sequence10_id_title.json
Industry_test_data_sequence10_id_title.json
Industry_val_data_sequence10_id_title.json
Industry_train_data_state10_sequence10_id_title.json
Industry_test_data_state10_sequence10_id_title.json
Industry_val_data_state10_sequence10_id_title.json
```

The copied source is `/home/jwang/LLM/rl-prompt/examples/movie-rec/Dataset/Industry`. The local `item_metadata.pkl` is derived from the real `item_metadata.csv` and adds `track_name = title` for legacy code compatibility. See `config/paths.example.yaml`, `config/server_paths.yaml`, and `docs/DATA_AND_ARTIFACT_MANIFEST.md` for the complete path contract.

## 5. Generated Artifact Location

Generated files should stay under `artifacts/` and should not be committed. This server copy already contains or links the current active artifacts:

```text
artifacts/models/Industry/generation/item_token/mistral/
artifacts/models/Industry/item_token/
artifacts/states/llm_states.npy
artifacts/states/llm_next_states.npy
artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv
artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl
artifacts/prompts/prompt_item_token_state_tokens.pkl
artifacts/rewards/
```

Large state/reward caches are symlinks to their original server paths. The repository `.gitignore` excludes generated artifacts, checkpoints, reward arrays, state arrays, positive-action CSV files, logs, and wandb outputs.

## 6. Running Scripts

Use the helper runner from the project root:

```bash
bash scripts/run_python.sh <python-script> [script arguments]
```

The runner:

- changes into the project root,
- sets `PYTHONPATH` to include `utilities/`,
- defaults `WANDB_MODE` to `disabled`,
- then runs the requested Python script.

Example:

```bash
bash scripts/run_python.sh code/formal_training/baselines/gru_baseline.py
```

Validate the complete organized layout before launching experiments:

```bash
bash scripts/run_python.sh scripts/validate_project.py
```
