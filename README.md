# LEA Industry

This repository is the cleaned research-code organization for:

**Reinforcement Learning-based Recommender Systems with Large Language Models for State Reward and Action Modeling**.

The project focuses on the **Industry** dataset setting from the paper. The original research code was spread across the current `Industry` project, earlier `rl-prompt` prototypes, and a more complete `LFM` ablation-study project. This version reorganizes the useful code into a public GitHub-style paper repository while keeping real data, generated reward/state/action files, checkpoints, and experiment logs out of version control.

## Documentation Index

Use this README as the project entry point. More detailed documentation is split by topic:

| Document | Content |
| --- | --- |
| `docs/ENVIRONMENT.md` | Python/CUDA setup, environment variables, local LLM model paths, data paths, and artifact paths. |
| `docs/WORKFLOW.md` | End-to-end paper workflow from pre-stage LE feedback generation to formal RL training and evaluation. |
| `docs/SCRIPT_REFERENCE.md` | Purpose of every organized script and how each script maps to the paper components. |
| `docs/TRAINING_AND_INFERENCE.md` | Training order, evaluation behavior, inference flow, and online/offline LLM usage. |
| `docs/DATA_AND_ARTIFACT_MANIFEST.md` | Real server data/artifact paths, copied files, symlinked files, checked dimensions, and legacy/missing artifacts. |
| `docs/RUNTIME_FILE_USAGE_AUDIT.md` | Code-grounded audit of actual runtime file usage, text-state cache naming, and legacy state-cache dependencies. |
| `docs/source_mapping/SOURCE_MAPPING.md` | Mapping from cleaned files to original `Industry`, `LFM`, and `rl-prompt` sources. |
| `scripts/README.md` | How to use the script runner. |

## Paper-to-Code Overview

The paper uses a Large Language Model as an offline user environment, abbreviated as **LE**. The LE provides three types of feedback to improve offline RL-based sequential recommendation:

1. **State Model**: generates LLM-based user state representations from historical item-token interactions.
2. **Reward Model**: estimates action-specific rewards instead of using one uniform reward for every positive interaction.
3. **Action Model**: generates likely positive actions used as augmented feedback in offline training.
4. **Formal RL Training**: trains SNQN or SA2C recommenders with SASRec or GRU backbones using the original interaction data plus LE feedback.

The public code is therefore organized into two execution stages:

- **Pre-stage: feedback definition and generation**
  - Item tokenization
  - Reward Model training and reward generation
  - State Model generation
  - Action augmentation generation

- **Formal stage: recommendation training**
  - Baselines
  - SNQN and SA2C training
  - SASRec and GRU backbones
  - LEA, LEAR, LEAS, LEASR, LES, LER, and related ablations

At inference time, the paper evaluates the efficient sequential recommender head rather than calling the LLM online.

## Repository Structure

```text
lea_industry_project/
  README.md
  requirements.txt
  .env.example
  config/
    industry_default.yaml
    paths.example.yaml
  code/
    pre_stage/
      item_tokenization/
      reward_model/
      state_model/
      action_model/
    formal_training/
      baselines/
      sasrec/
        snqn/
        sa2c/
        ablation_study/
      gru/
        snqn/
        sa2c/
        ablation_study/
  utilities/
  scripts/
  data/
  artifacts/
  results/
  report/
  paper/
  docs/source_mapping/
```

## Directory Roles

| Directory | Purpose |
| --- | --- |
| `code/pre_stage/` | Code for building LE feedback before formal RL training. |
| `code/pre_stage/item_tokenization/` | Optimizes item tokens from item textual metadata. |
| `code/pre_stage/reward_model/` | Trains the Reward Model and generates reward arrays. |
| `code/pre_stage/state_model/` | Generates LLM state representations used by RL models. |
| `code/pre_stage/action_model/` | Generates and processes positive action augmentation samples. |
| `code/formal_training/` | Main recommendation training scripts. |
| `code/formal_training/baselines/` | Non-LE baselines and original RL baselines. |
| `code/formal_training/sasrec/` | SASRec backbone experiments. |
| `code/formal_training/gru/` | GRU backbone experiments. |
| `utilities/` | Shared dataset loading, evaluation, SASRec modules, and compatibility modules. |
| `config/` | Public configuration examples for paths and default Industry settings. |
| `data/` | Local data contract. In this server copy, real Industry data is copied under `data/external/Industry/`; it remains gitignored. |
| `artifacts/` | Local LE artifacts and model outputs. In this server copy, active reward/action/model files are copied and large state/reward caches are symlinked; all are gitignored. |
| `results/` | Placeholder for experiment outputs. Generated result files are gitignored. |
| `report/` | Placeholder for reproduction notes and paper-facing summaries. |
| `paper/` | Paper PDF. |
| `docs/source_mapping/` | Detailed old-path to new-path code mapping. |

## Environment Setup

The original experiments were GPU-heavy and used Mistral/LLaMA-style LLMs with PEFT adapters. Use a CUDA-capable environment for the pre-stage scripts.

For the complete setup checklist, see `docs/ENVIRONMENT.md`.

```bash
conda create -n lea-industry python=3.10
conda activate lea-industry

# Install the PyTorch build that matches your CUDA version first.
# See https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Optional environment variables:

```bash
export LEA_CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=disabled
export PYTHONPATH="$PWD/utilities:$PWD"
```

If you want online wandb logging:

```bash
export WANDB_MODE=online
export WANDB_ENTITY=<your-wandb-entity>
export WANDB_API_KEY=<your-wandb-api-key>
```

The helper runner sets `PYTHONPATH` and defaults wandb to disabled:

```bash
bash scripts/run_python.sh code/formal_training/baselines/gru_baseline.py
```

## Data and Artifact Preparation

For this server-side organized project, real Industry data and the currently available LE artifacts have been preserved locally while staying ignored by git. The public path contract is in `config/paths.example.yaml`; the exact server paths and checked artifact dimensions are in `config/server_paths.yaml` and `docs/DATA_AND_ARTIFACT_MANIFEST.md`.

The copied data directory is:

```text
data/external/Industry/
```

Active data files:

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

`item_metadata.pkl` was generated from the copied real `item_metadata.csv` and includes a compatibility alias `track_name = title` for older LFM-derived code paths.

Preserved artifacts:

```text
artifacts/models/llm/mistral -> /home/jwang/LLM/mistral
artifacts/models/llm/llama2 -> /home/jwang/LLM/llama2
artifacts/models/Industry/generation/item_token/mistral/
artifacts/models/Industry/item_token/
artifacts/states/llm_states.npy
artifacts/states/llm_next_states.npy
artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv
artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl
artifacts/prompts/prompt_item_token_state_tokens.pkl
artifacts/rewards/
```

The base LLM model directories are symlinks to the server copies, not duplicated files. The Industry LE artifacts, generated state arrays, action samples, prompt cache, negative-sample cache, and real Industry data are present locally but remain ignored by git.

The active Industry artifacts were checked for consistency: `48555` train sequences, `48555` LLM states, `48555` positive rewards/actions, and `485550` negative rewards. Several LFM-derived legacy names were normalized to the available Industry files; see the manifest for the complete mapping.

Before running experiments, validate the local project state:

```bash
bash scripts/run_python.sh scripts/validate_project.py
```

No Industry `LLM_State_test_data.pkl` was found in `rl-prompt` or the other searched project roots. The cleaned scripts now treat that legacy test-state file as optional and fall back to `None`; the current evaluation helper does not consume the tensor. The main Industry LE variants use the checked `llm_states.npy` and `llm_next_states.npy` training artifacts.

## Stage 1: Pre-stage Feedback Definition

For the full step-by-step workflow with inputs and outputs, see `docs/WORKFLOW.md`.

### 1. Item Tokenization

Paper role: item tokenization compresses item textual content into the LLM embedding space so that user-item interactions can be represented efficiently in LE prompts.

Main script:

```bash
bash scripts/run_python.sh code/pre_stage/item_tokenization/build_item_tokens.py
```

Expected input:

- `data/external/Industry/item_data.csv`
- `data/external/Industry/item_metadata.csv` or `.pkl`
- local LLM files through `artifacts/models/llm/mistral` or `artifacts/models/llm/llama2` symlinks

Expected output:

- item token embeddings under `artifacts/models/Industry/token_inversion/mistral/`

### 2. Reward Model

Paper role: the Reward Model receives a user history prompt and an action prompt, then produces scalar reward feedback through an LLM score head.

Main scripts:

```bash
bash scripts/run_python.sh code/pre_stage/reward_model/sample_reward_training_pairs.py
bash scripts/run_python.sh code/pre_stage/reward_model/train_reward_state_model.py
bash scripts/run_python.sh code/pre_stage/reward_model/generate_reward_values.py
```

Expected output:

- score heads and adapters under `artifacts/models/Industry/generation/item_token/mistral/`
- generated reward arrays under `artifacts/models/Industry/item_token/`

### 3. State Model

Paper role: the State Model produces LLM-based user state vectors from item-token histories. These states are used alone or concatenated with the sequential model hidden state in the RL head.

Main scripts:

```bash
bash scripts/run_python.sh code/pre_stage/state_model/generate_llm_states.py
bash scripts/run_python.sh code/pre_stage/state_model/collect_llm_states.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_sa2c_llm_states.py
```

Expected output:

- `artifacts/states/llm_states.npy`
- `artifacts/states/llm_next_states.npy`

### 4. Action Model

Paper role: LE predicts likely positive actions from a sampled candidate list. These actions augment supervised learning and Q-learning in the formal training stage.

Main scripts:

```bash
bash scripts/run_python.sh code/pre_stage/action_model/generate_augmented_actions.py
bash scripts/run_python.sh code/pre_stage/action_model/generate_item_token_augmented_actions.py
```

To merge generated CSV shards:

```bash
bash scripts/run_python.sh code/pre_stage/action_model/process_augmented_actions.py \
  --left artifacts/actions/part_1.csv \
  --right artifacts/actions/part_2.csv \
  --output artifacts/actions/positive_actions.csv
```

## Stage 2: Formal RL Training

The formal stage trains sequential recommenders with or without LE feedback. The code covers two RL frameworks and two sequential backbones:

- RL frameworks: `SNQN`, `SA2C`
- Backbones: `SASRec`, `GRU`
- Metrics: HR and NDCG at multiple cutoffs, implemented in `utilities/evaluate.py`

For detailed training and inference behavior, see `docs/TRAINING_AND_INFERENCE.md`.

### Main Method Names

| Method | Meaning in this project |
| --- | --- |
| `SNQN` / `SA2C` | Original RL recommendation baselines. |
| `LEA` | Action augmentation only. |
| `LER` | Reward Model feedback only. |
| `LES` | State Model feedback, normally combined with the sequential hidden state. |
| `LES'` | State Model only, without the sequential hidden state. |
| `LEAR` | LE action augmentation plus LE reward feedback. |
| `LEAS` | LE action augmentation plus LE state feedback. |
| `LEASR` | LE action augmentation plus LE state and reward feedback. |
| `LEAS'R` | SA2C state-only variant plus reward feedback. |

### Example Runs

Baselines:

```bash
bash scripts/run_python.sh code/formal_training/baselines/gru_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sasrec_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sqn_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sa2c_baseline.py
```

SASRec + SA2C:

```bash
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/lear.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leas.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leas_prime_r.py
```

The original `code/formal_training/sasrec/sa2c/sa2c.py` script is retained for source mapping. Its legacy test-state read has been made optional, but the preferred direct SA2C baseline entry is `code/formal_training/baselines/sa2c_baseline.py`.

SASRec + SNQN:

```bash
bash scripts/run_python.sh code/formal_training/sasrec/snqn/snqn.py
bash scripts/run_python.sh code/formal_training/sasrec/snqn/lear.py
bash scripts/run_python.sh code/formal_training/sasrec/snqn/leas.py
bash scripts/run_python.sh code/formal_training/sasrec/snqn/leasr.py
```

GRU variants:

```bash
bash scripts/run_python.sh code/formal_training/gru/sa2c/leasr.py
bash scripts/run_python.sh code/formal_training/gru/snqn/leasr.py
```

Ablation code location:

```bash
code/formal_training/sasrec/ablation_study/
code/formal_training/gru/ablation_study/
```

The LFM-derived ablation-study scripts are preserved under `code/formal_training/*/ablation_study/`. Several historically expected `LLM_State_test_data.pkl`; the cleaned code now checks for that file and continues with `llm_states_test_tensor=None` when it is absent. See `docs/RUNTIME_FILE_USAGE_AUDIT.md` before running them.

## Reproducing Results

1. Run `bash scripts/run_python.sh scripts/validate_project.py`.
2. Confirm the copied Industry data under `data/external/Industry/`.
3. Confirm local LLM model availability through `artifacts/models/llm/mistral` or `artifacts/models/llm/llama2`, or update the selected script's model path.
4. Confirm preserved LE artifacts under `artifacts/models/Industry/`, `artifacts/states/`, `artifacts/actions/`, `artifacts/prompts/`, and `artifacts/datasets/`.
5. If regenerating from scratch, run item tokenization, Reward Model generation, State Model generation, and Action Model generation in the pre-stage order.
6. Run formal training scripts for the target backbone and RL framework.
7. Collect outputs under `results/` and summarize reproduction notes under `report/`.

The exact defaults are in `config/industry_default.yaml`. Some scripts still carry historical class-level `Args` definitions from the research code. For a strict reproduction, review the `Args` class in the specific script before running and align it with the config file.

## Code Quality Changes in This Organized Version

- Reorganized the project into pre-stage and formal-training stages.
- Renamed scripts to reflect their paper role.
- Kept real server data/artifacts locally for reproduction while leaving them gitignored for public release.
- Replaced most personal absolute runtime paths with project-relative paths under `data/external/` and `artifacts/`; the exact source paths are documented in `config/server_paths.yaml` and `docs/DATA_AND_ARTIFACT_MANIFEST.md`.
- Normalized LFM-derived legacy artifact names to the available Industry files where the code and dimensions showed they were the active inputs.
- Removed hard-coded wandb API keys; scripts now read `WANDB_API_KEY` if online logging is enabled.
- Replaced fixed GPU assignments with `LEA_CUDA_VISIBLE_DEVICES`.
- Removed historical self-printing debug blocks that broke after script renaming.
- Rewrote `process_augmented_actions.py` as a reusable CLI.
- Cleaned non-English comments from the organized public code.
- Added `scripts/validate_project.py` to validate active data/artifact dimensions, Python syntax, public English documentation, and legacy-cache warnings.

## Source Mapping

The full file-by-file source mapping is also available in `docs/source_mapping/SOURCE_MAPPING.md`.

| Organized file | Original source |
| --- | --- |
| `utilities/utils.py` | `Industry/utils.py` |
| `utilities/evaluate.py` | `Industry/evaluate.py` |
| `utilities/SASRecModules.py` / `utilities/sasrec_modules.py` | `Industry/SASRecModules.py` |
| `utilities/utility.py` | `Industry/utility.py` |
| `code/pre_stage/item_tokenization/build_item_tokens.py` | `Industry/text_inversion.py` |
| `code/pre_stage/reward_model/train_reward_state_model.py` | `Industry/RM_Generation_distil_token_mistral.py` |
| `code/pre_stage/reward_model/sample_reward_training_pairs.py` | `Industry/RM_Sample_distill_token.py` |
| `code/pre_stage/reward_model/sample_reward_training_pairs_cosine.py` | `Industry/RM_Sample_distill_token_cosine.py` |
| `code/pre_stage/reward_model/generate_reward_values.py` | `Industry/item_token/Reward_generation_distill_token.py` |
| `code/pre_stage/state_model/generate_llm_states.py` | `Industry/State_mistral.py` |
| `code/pre_stage/state_model/collect_llm_states.py` | `Industry/State_mistral_collected.py` |
| `code/pre_stage/state_model/tokenize_state_sequences.py` | `Industry/State_mistral_tokenization.py` |
| `code/pre_stage/state_model/generate_sa2c_llm_states.py` | `Industry/State_SA2C_mistral.py` |
| `code/pre_stage/action_model/generate_augmented_actions.py` | `Industry/Pos_Sample_generation_distill_token.py` |
| `code/pre_stage/action_model/generate_item_token_augmented_actions.py` | `Industry/item_token/Pos_Sample_generation_distill_token.py` |
| `code/pre_stage/action_model/process_augmented_actions.py` | `Industry/item_token/pos_sample_process.py`, rewritten as CLI |
| `code/formal_training/baselines/*` | `Industry/baselines/*`, plus `Industry/GRU.py` |
| `code/formal_training/sasrec/snqn/*` | `Industry/SAS/SNQN/*` |
| `code/formal_training/sasrec/sa2c/*` | `Industry/SAS/SA2C/*` |
| `code/formal_training/gru/snqn/*` | `Industry/GRU/SNQN/*` |
| `code/formal_training/gru/sa2c/*` | `Industry/GRU/SA2C/*` |
| `code/formal_training/sasrec/ablation_study/action/*` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-A/*` |
| `code/formal_training/sasrec/ablation_study/state/*` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-S/*` |
| `code/formal_training/sasrec/ablation_study/environment/*` | `<LLM_ROOT>/LFM/SAS/SA2C/AS-LE/*` |
| `code/formal_training/gru/ablation_study/state/*` | `<LLM_ROOT>/LFM/GRU/SA2C/AS-S/*` |

Related `rl-prompt` files were inspected as earlier prototypes for State/Reward/Action modeling. The organized repository uses the current `Industry` versions as primary scripts and uses `LFM` only to complete missing ablation-study code.
