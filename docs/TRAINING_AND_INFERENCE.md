# Training and Inference

This document explains how training and inference correspond to the paper design.

## Training Design

First generate feedback with the language model. Then use this feedback to train the sequential recommender.

### Pre-stage Training and Generation

Pre-stage scripts build the LE artifacts:

- item-token embeddings,
- Reward Model score heads and reward arrays,
- LLM state arrays,
- positive action samples.

The pre-stage uses the LLM offline. These outputs are stored under `artifacts/` and then reused by formal training scripts.

### Formal RL Training

Formal training scripts train recommendation policies with SASRec or GRU backbones under SNQN or SA2C objectives.

Inputs:

- interaction sequence JSON files under `data/external/Industry/`,
- item metadata under `data/external/Industry/`,
- base LLM model paths through `artifacts/models/llm/mistral` or `artifacts/models/llm/llama2`,
- generated reward arrays under `artifacts/models/Industry/item_token/`,
- generated state arrays under `artifacts/states/`,
- generated positive action samples under `artifacts/actions/`,
- text-state prompt cache under `artifacts/prompts/`,
- item-token negative sample cache under `artifacts/datasets/`.

Outputs:

- checkpoints and local model outputs under `artifacts/models/`,
- metrics and exported experiment summaries under `results/`.

## Recommended Training Order

To train LEASR with SASRec and SA2C, run the following commands.

```bash
bash scripts/run_python.sh code/pre_stage/item_tokenization/build_item_tokens.py
bash scripts/run_python.sh code/pre_stage/reward_model/sample_reward_training_pairs.py
bash scripts/run_python.sh code/pre_stage/reward_model/train_reward_state_model.py
bash scripts/run_python.sh code/pre_stage/reward_model/generate_reward_values.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_llm_states.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_sa2c_llm_states.py
bash scripts/run_python.sh code/pre_stage/action_model/generate_augmented_actions.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py
```

The [input table](DATA_AND_ARTIFACT_MANIFEST.md) lists the expected array shapes.

To train the baselines, run the following commands.

```bash
bash scripts/run_python.sh code/formal_training/baselines/gru_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sasrec_baseline.py
```

The state and action ablations are grouped by backbone.

```text
code/formal_training/sasrec/ablation_study/
code/formal_training/gru/ablation_study/
```

State-based ablations may read `artifacts/states/LLM_State_train_data.pkl`. The corresponding test cache is optional.

## Evaluation During Training

Most formal training scripts periodically call functions from:

```text
utilities/evaluate.py
```

The metrics follow standard top-k recommendation evaluation:

- Hit Ratio at `k`,
- NDCG at `k`.

The common evaluation pattern is:

1. load the test sequence data,
2. call the model's `forward_eval` method,
3. rank candidate items,
4. compute HR/NDCG at configured cutoffs.

## Inference

Inference in this project means ranking candidate next items for a user state. The LLM is not called online during recommendation inference.

The inference-time model is the trained sequential recommender:

- `SASRec` or `GRU` encoder,
- SNQN or SA2C heads,
- optional LE-derived state/reward/action information already distilled into training.

Typical inference flow:

1. Load the trained recommender checkpoint.
2. Build the user's recent item sequence with the same `state_size` used in training.
3. Call the model's `forward_eval(...)`.
4. Rank item scores and return top-k item ids.

Conceptual example:

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ...  # construct the same class and args used during training
model.load_state_dict(torch.load("artifacts/models/<checkpoint>.pth", map_location=device))
model.to(device)
model.eval()

with torch.no_grad():
    scores = model.forward_eval(states.to(device), len_states.to(device))
    topk = torch.topk(scores, k=10, dim=-1).indices
```

For LE state variants, pass the generated LLM state tensor required by the script's `forward_eval` signature:

```python
with torch.no_grad():
    scores = model.forward_eval(
        states.to(device),
        len_states.to(device),
        llm_states.to(device),
    )
```

The exact call signature differs by method variant. Check the selected script's `forward_eval` definition before writing a standalone inference driver.
