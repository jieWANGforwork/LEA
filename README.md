# LEA: Reinforcement Learning-based Recommender Systems with Large Language Models

**Paper:** [Reinforcement Learning-based Recommender Systems with Large Language Models for State Reward and Action Modeling](https://doi.org/10.1145/3626772.3657767), SIGIR 2024

[Paper PDF](paper/SIGIR24.pdf)

---

## Overview

LEA is a reinforcement-learning framework for sequential recommendation that uses a large language model to construct an offline environment. The language model provides semantic feedback for state, reward, and action modeling, while efficient sequential recommenders perform the final ranking.

The repository contains implementations for GRU- and SASRec-based recommenders trained with SNQN and SA2C objectives. The LLM-generated feedback is prepared before recommender training, so recommendation inference does not require an online LLM call.

## Method

LEA models three forms of feedback:

- **State modeling:** enriches user states with semantic representations generated from interaction histories.
- **Reward modeling:** estimates action-specific reward signals with an LLM-based reward model.
- **Action modeling:** generates likely positive actions for training-data augmentation.

The experiment variants combine these components as follows:

| Method | State | Reward | Action |
| --- | ---: | ---: | ---: |
| `LEA` |  |  | ✓ |
| `LEAR` |  | ✓ | ✓ |
| `LEAS` | ✓ |  | ✓ |
| `LEASR` | ✓ | ✓ | ✓ |
| `LEAS'R` | state-only variant | ✓ | ✓ |

## Environment Setup

### Prerequisites

- Python 3.10
- A CUDA-capable NVIDIA GPU
- Conda or another Python environment manager
- Local access to the Hugging Face language model used for the LE pre-stage

### Installation

```bash
git clone https://github.com/jieWANGforwork/LEA.git
cd LEA

conda create -n lea python=3.10
conda activate lea
```

Install the PyTorch build that matches the CUDA version on your system, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords punkt
```

## Data Preparation

The experiments use the **Industrial and Scientific** category of the [Amazon Reviews dataset](https://nijianmo.github.io/amazon/index.html). Prepare the item data and interaction sequences under:

```text
data/external/Industry/
├── item_data.csv
├── Industry_train_data_sequence10_id_title.json
├── Industry_val_data_sequence10_id_title.json
├── Industry_test_data_sequence10_id_title.json
├── Industry_train_data_state10_sequence10_id_title.json
├── Industry_val_data_state10_sequence10_id_title.json
└── Industry_test_data_state10_sequence10_id_title.json
```

The sequence files store user interaction histories and their next-item labels. See [`data/README.md`](data/README.md) for the expected file organization.

## Models and Generated Feedback

Place local Hugging Face-compatible model files under `artifacts/models/llm/`. The pre-stage scripts write item representations and reward-model files to `artifacts/models/Industry/`, state representations to `artifacts/states/`, and augmented actions to `artifacts/actions/`.

Example paths are provided in [`config/paths.example.yaml`](config/paths.example.yaml). Experiment hyperparameters are summarized in [`config/industry_default.yaml`](config/industry_default.yaml), while executable settings are defined by the `Args` class in each training script.

## Running Experiments

The project runner sets the repository import paths and starts a selected Python entry point:

```bash
bash scripts/run_python.sh <path-to-script.py>
```

Select a GPU with `LEA_CUDA_VISIBLE_DEVICES` when required:

```bash
export LEA_CUDA_VISIBLE_DEVICES=0
```

### Generate LE Feedback

Run the pre-stage components in dependency order:

```bash
bash scripts/run_python.sh code/pre_stage/item_tokenization/build_item_tokens.py
bash scripts/run_python.sh code/pre_stage/reward_model/sample_reward_training_pairs.py
bash scripts/run_python.sh code/pre_stage/reward_model/train_reward_state_model.py
bash scripts/run_python.sh code/pre_stage/reward_model/generate_reward_values.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_llm_states.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_sa2c_llm_states.py
bash scripts/run_python.sh code/pre_stage/action_model/generate_augmented_actions.py
```

### Train Baselines

```bash
bash scripts/run_python.sh code/formal_training/baselines/gru_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sasrec_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sqn_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sa2c_baseline.py
```

### Train LE Variants

The training scripts are organized as:

```text
code/formal_training/<backbone>/<framework>/<method>.py
```

For example, run the SASRec + SA2C variants with:

```bash
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/lear.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leas.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leas_prime_r.py
```

GRU and SNQN implementations follow the same directory convention. Set dataset paths, model paths, and experiment hyperparameters in the selected script before training.

## Repository Structure

```text
LEA/
├── code/
│   ├── pre_stage/             # LLM environment construction
│   └── formal_training/       # baselines, LE models, and ablations
├── utilities/                 # data, model, reward, and evaluation utilities
├── config/                    # experiment and path examples
├── scripts/                   # project runner
├── data/                      # dataset directory
├── artifacts/                 # models and generated LE feedback
├── results/                   # experiment outputs
├── docs/                      # detailed usage documentation
└── paper/SIGIR24.pdf          # paper
```

## Evaluation

Evaluation is performed during training through `utilities/evaluate.py`. The reported ranking metrics include Hit Ratio and NDCG at multiple cutoffs, including HR@5, HR@10, HR@20, NDCG@5, NDCG@10, and NDCG@20.

For the complete experimental workflow, see [`docs/WORKFLOW.md`](docs/WORKFLOW.md) and [`docs/TRAINING_AND_INFERENCE.md`](docs/TRAINING_AND_INFERENCE.md).

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{wang2024reinforcement,
  author    = {Jie Wang and Alexandros Karatzoglou and Ioannis Arapakis and Joemon M. Jose},
  title     = {Reinforcement Learning-based Recommender Systems with Large Language Models for State Reward and Action Modeling},
  booktitle = {Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages     = {375--385},
  year      = {2024},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3626772.3657767}
}
```
