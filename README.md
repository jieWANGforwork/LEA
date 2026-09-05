# LEA

Research code for **Reinforcement Learning-based Recommender Systems with Large Language Models for State Reward and Action Modeling**, published at SIGIR 2024.

[Paper (ACM Digital Library)](https://doi.org/10.1145/3626772.3657767) · [PDF](paper/SIGIR24.pdf) · [Workflow](docs/WORKFLOW.md) · [Script reference](docs/SCRIPT_REFERENCE.md)

LEA uses a large language model as an offline environment (**LE**) for reinforcement-learning-based sequential recommendation. The LE can provide three forms of feedback:

- **state feedback**, which enriches the user representation;
- **reward feedback**, which assigns action-specific rewards; and
- **action feedback**, which supplies likely positive actions for data augmentation.

The generated feedback is consumed by efficient GRU- or SASRec-based recommenders trained with SNQN or SA2C objectives. At recommendation time, the method ranks items with the sequential model and its supervised head; it does not require an online LLM call.

> **Scope.** This repository is organized around the paper's **Industry** setting, derived from the Amazon Reviews Industrial and Scientific category. The paper also reports experiments on LFM, but this repository does not provide a complete LFM reproduction pipeline.

## Release status

This is a research-code release rather than an installable Python package or a one-command benchmark. The following boundary is important for interpreting the examples below.

| Included in Git | Not included in Git |
| --- | --- |
| Training and pre-stage source code | Amazon review data and processed sequence files |
| Reference configuration files | Mistral/LLaMA model weights |
| Paper and technical documentation | Generated LE states, rewards, action samples, and adapters |
| Project runner and local validation script | Trained recommender checkpoints and experiment results |

Data and generated artifacts are excluded by `.gitignore`. Most experiment scripts use class-level `Args` values and additional constants in the source file. The YAML files in `config/` document the intended settings and path contract, but the scripts do **not** load them automatically. Inspect the selected script before starting a long run.

## Method overview

The code follows the two-stage design described in the paper:

```text
interaction sequences + item text
              |
              v
    offline LLM environment (LE)
       |          |          |
     states     rewards   positive actions
       \          |          /
        \         |         /
         v        v        v
       SNQN / SA2C training
       with GRU or SASRec
              |
              v
      top-k sequential ranking
       (no online LLM call)
```

The experiment names encode which LE signals are used:

| Name | LE feedback used |
| --- | --- |
| `LEA` | Action augmentation |
| `LER` | Reward feedback only (ablation) |
| `LES` | State feedback only (ablation) |
| `LES'` | LE state without the sequential hidden state (ablation) |
| `LEAR` | Action augmentation and reward feedback |
| `LEAS` | Action augmentation and state feedback |
| `LEASR` | Action augmentation, state feedback, and reward feedback |
| `LEAS'R` | Action augmentation and reward feedback with the state-only LE variant |

## Repository layout

```text
.
├── code/
│   ├── pre_stage/
│   │   ├── item_tokenization/
│   │   ├── reward_model/
│   │   ├── state_model/
│   │   └── action_model/
│   └── formal_training/
│       ├── baselines/
│       ├── gru/
│       └── sasrec/
├── utilities/              # data loading, models, and evaluation
├── config/                 # reference settings and path examples
├── scripts/                # project runner and validation
├── data/                   # local data mount point; contents are ignored
├── artifacts/              # local models and generated LE files; ignored
├── results/                # local experiment outputs; ignored
├── docs/                   # workflow and provenance documentation
└── paper/SIGIR24.pdf
```

## Requirements

- Python 3.10 is the documented environment target.
- A CUDA-capable NVIDIA GPU is expected by the current training and generation entry points. The paper reports running experiments on one NVIDIA H100 GPU.
- PyTorch must match the installed CUDA version.
- Local access to the selected Hugging Face model and acceptance of any applicable model license are required for the LLM pre-stage.
- Sufficient storage is required for model weights and generated artifacts. The legacy state cache documented in the repository is approximately 155 GB; it is not needed by the `.npy`-backed Industry variants, but some SNQN and ablation paths still reference it.

The dependency list is currently unpinned. For a durable reproduction, record the exact resolved environment used for the run.

## Installation

```bash
git clone https://github.com/jieWANGforwork/LEA.git
cd LEA

conda create -n lea-industry python=3.10
conda activate lea-industry
```

Install the PyTorch build appropriate for the machine first, following the [official PyTorch selector](https://pytorch.org/get-started/locally/), and then install the remaining declared dependencies:

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords punkt
```

The helper runner adds the repository and `utilities/` directory to `PYTHONPATH`, runs from the repository root, and disables Weights & Biases network logging by default:

```bash
bash scripts/run_python.sh <path-to-script.py> [arguments]
```

Select a GPU if needed:

```bash
export LEA_CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=disabled
```

To enable Weights & Biases logging, set `WANDB_MODE=online`, `WANDB_ENTITY`, and `WANDB_API_KEY` in the environment. No API key is stored in the repository.

## Data preparation

The dataset is not redistributed in this repository. Obtain the Amazon Reviews data from its [source page](https://nijianmo.github.io/amazon/index.html) and follow its terms of use. The paper uses the **Industrial and Scientific** category. The organized code expects the processed files below:

```text
data/external/Industry/
├── item_data.csv
├── item_metadata.csv
├── item_metadata.pkl
├── Industry_train_data_sequence10_id_title.json
├── Industry_val_data_sequence10_id_title.json
├── Industry_test_data_sequence10_id_title.json
├── Industry_train_data_state10_sequence10_id_title.json
├── Industry_val_data_state10_sequence10_id_title.json
└── Industry_test_data_state10_sequence10_id_title.json
```

`item_metadata.csv` is used by the main organized Industry scripts and must provide the product `title` field. Some legacy or ablation paths load `item_metadata.pkl` and expect a compatibility field named `track_name`; for Industry, the audited local pickle set `track_name` equal to `title`.

The repository does not currently expose a complete raw-data download and preprocessing command. See [the data directory contract](data/README.md) and [the data and artifact manifest](docs/DATA_AND_ARTIFACT_MANIFEST.md) for the provenance, expected filenames, and dimensions of the previously audited server-side copy. Absolute `/home/...` paths in the manifest are historical records and are not portable configuration.

## Model and artifact preparation

Place local Hugging Face-compatible model files or caches at the paths expected by the selected script, commonly:

```text
artifacts/models/llm/mistral/
artifacts/models/llm/llama2/
```

The `.npy`-backed Industry LE variants, including the SASRec + SA2C example below, expect the following generated inputs:

```text
artifacts/models/Industry/item_token/
├── reward_pos_item_token_mistral.npy
└── reward10_neg_item_token_mistral.npy

artifacts/states/
├── llm_states.npy
└── llm_next_states.npy

artifacts/actions/
└── pos_sample_distill_item_tokenIndustry_llama2_0.csv

artifacts/datasets/
└── RM_dist_item_token_llama_neg_samples20.pkl
```

Additional adapters, score heads, item-token embeddings, and prompt caches are needed when regenerating the LE outputs. The exact requirements vary by script; consult [the workflow](docs/WORKFLOW.md), [script reference](docs/SCRIPT_REFERENCE.md), and [runtime file audit](docs/RUNTIME_FILE_USAGE_AUDIT.md).

Some SNQN and legacy ablation/state scripts instead read `artifacts/states/LLM_State_train_data.pkl`. Do not provision that approximately 155 GB cache unless the selected script actually uses it.

## Validation

After provisioning the complete Industry data and artifact layout, run:

```bash
bash scripts/run_python.sh scripts/validate_project.py
```

This is a strict validation of the previously audited Industry setup: it checks repository structure, Python syntax, expected files, fixed dataset lengths, fixed artifact shapes, and local model links. It is **not** a fresh-clone smoke test and will intentionally fail while the ignored data or artifacts are absent, or when a different preprocessing split is used.

## Running experiments

### Baselines

The baseline entry points need the processed `item_data.csv` plus train and test sequence JSON files, but not the generated LE feedback arrays.

```bash
bash scripts/run_python.sh code/formal_training/baselines/gru_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sasrec_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sqn_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sa2c_baseline.py
```

### LE variants

Experiment scripts are grouped by backbone and RL framework:

```text
code/formal_training/<backbone>/<framework>/<method>.py

<backbone>  = gru | sasrec
<framework> = snqn | sa2c
<method>    = lear | leas | leasr | leas_prime_r
```

For example, the SASRec + SA2C LEASR entry point is:

```bash
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py
```

Before running it, inspect its `Args` class and nearby model/checkpoint constants. The command launches the defaults embedded in that file; changing `config/industry_default.yaml` alone will not change the run.

Ablations live under `code/formal_training/*/ablation_study/`. Several were recovered from older LFM-oriented research paths and retain legacy cache assumptions. Treat them as research references until their inputs have been checked against [the runtime file audit](docs/RUNTIME_FILE_USAGE_AUDIT.md).

### Regenerating LE feedback

The high-level generation order is:

1. build item-token embeddings;
2. construct reward-model training pairs;
3. train the reward model and generate reward arrays;
4. generate state and next-state arrays;
5. generate and optionally merge positive-action samples; and
6. train a formal recommendation model.

The corresponding main entry points are:

```bash
bash scripts/run_python.sh code/pre_stage/item_tokenization/build_item_tokens.py
bash scripts/run_python.sh code/pre_stage/reward_model/sample_reward_training_pairs.py
bash scripts/run_python.sh code/pre_stage/reward_model/train_reward_state_model.py
bash scripts/run_python.sh code/pre_stage/reward_model/generate_reward_values.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_llm_states.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_sa2c_llm_states.py
bash scripts/run_python.sh code/pre_stage/action_model/generate_augmented_actions.py
```

These scripts retain experiment-specific constants and intermediate-file assumptions from the original research workflow. Review the selected source and [end-to-end workflow](docs/WORKFLOW.md) before execution; the list above describes the dependency order, not a turnkey pipeline for a fresh clone.

Generated action shards can be merged with the repository's command-line utility:

```bash
bash scripts/run_python.sh code/pre_stage/action_model/process_augmented_actions.py \
  --left artifacts/actions/part_1.csv \
  --right artifacts/actions/part_2.csv \
  --output artifacts/actions/positive_actions.csv
```

## Evaluation and outputs

Training scripts evaluate ranking with Hit Ratio and NDCG at multiple cutoffs through `utilities/evaluate.py`. Evaluation is embedded in the training programs; there is no generic checkpoint-based inference CLI in this release. See [Training and Inference](docs/TRAINING_AND_INFERENCE.md) for the relevant `forward_eval` paths and method-specific signatures.

Console output and optional Weights & Biases runs are the primary experiment logs. The tracked `results/` directory is only a placeholder for local exports. This repository does not include pretrained recommender checkpoints or a machine-readable results bundle, so reproduced numbers should be compared directly with the [paper](https://doi.org/10.1145/3626772.3657767) and reported together with the exact code revision, environment, data split, and script settings.

## Documentation

| Document | Purpose |
| --- | --- |
| [Environment](docs/ENVIRONMENT.md) | CUDA, Python, model-cache, and environment-variable setup |
| [Workflow](docs/WORKFLOW.md) | Pre-stage generation, formal training, and evaluation order |
| [Script reference](docs/SCRIPT_REFERENCE.md) | Entry-point inventory and paper-component mapping |
| [Training and inference](docs/TRAINING_AND_INFERENCE.md) | Training behavior and method-specific inference notes |
| [Data and artifact manifest](docs/DATA_AND_ARTIFACT_MANIFEST.md) | Historical server provenance, checked filenames, and dimensions |
| [Runtime file audit](docs/RUNTIME_FILE_USAGE_AUDIT.md) | Active Industry inputs versus legacy cache references |
| [Source mapping](docs/source_mapping/SOURCE_MAPPING.md) | Mapping from the reorganized files to the original research sources |

## Citation

If this work is useful in your research, please cite:

```bibtex
@inproceedings{wang2024reinforcement,
  author    = {Jie Wang and Alexandros Karatzoglou and Ioannis Arapakis and Joemon M. Jose},
  title     = {Reinforcement Learning-based Recommender Systems with Large Language Models for State Reward and Action Modeling},
  booktitle = {Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  series    = {SIGIR '24},
  pages     = {375--385},
  year      = {2024},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3626772.3657767},
  url       = {https://doi.org/10.1145/3626772.3657767}
}
```

## License

No software license file is currently included in this repository. Consequently, the repository does not presently grant a license to use, modify, or redistribute the source code. The Creative Commons notice printed in the paper applies to the paper itself and should not be assumed to license the software. Contact the authors for permission, or add an explicit software license before distributing the code under defined terms.
