# Training and Inference

This document explains how training and inference correspond to the paper design.

## Training Design

The paper does not train a single monolithic model. It first builds LLM environment feedback and then trains efficient sequential RL recommenders.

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
- metrics and exported experiment summaries under `results/`,
- reproduction notes or paper-facing summaries under `report/`.

## Recommended Training Order

For a full LEASR-style reproduction:

```bash
bash scripts/run_python.sh scripts/validate_project.py
bash scripts/run_python.sh code/pre_stage/item_tokenization/build_item_tokens.py
bash scripts/run_python.sh code/pre_stage/reward_model/train_reward_state_model.py
bash scripts/run_python.sh code/pre_stage/reward_model/generate_reward_values.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_llm_states.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_sa2c_llm_states.py
bash scripts/run_python.sh code/pre_stage/action_model/generate_augmented_actions.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py
```

For the current server copy, these generated inputs are already available and were dimension-checked:

```text
data/external/Industry/Industry_train_data_sequence10_id_title.json   # 48555 rows
artifacts/states/llm_states.npy                                       # (48555, 4096)
artifacts/states/llm_next_states.npy                                  # (48555, 4096)
artifacts/models/Industry/item_token/reward_pos_item_token_mistral.npy # (48555, 1)
artifacts/models/Industry/item_token/reward10_neg_item_token_mistral.npy # (485550, 1)
artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv   # (48555, 3)
artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl          # (971100, 5)
artifacts/prompts/prompt_item_token_state_tokens.pkl                    # (48555, 20)
```

For a baseline-only run:

```bash
bash scripts/run_python.sh code/formal_training/baselines/gru_baseline.py
bash scripts/run_python.sh code/formal_training/baselines/sasrec_baseline.py
```

The LFM-derived ablation scripts are organized under:

```text
code/formal_training/sasrec/ablation_study/
code/formal_training/gru/ablation_study/
```

Several of those scripts historically expected the legacy `artifacts/states/LLM_State_test_data.pkl` file. That file was not found for Industry in `rl-prompt` or the other searched roots. The cleaned code now treats it as optional and continues with `llm_states_test_tensor=None`, matching the current evaluation helper, which does not consume that tensor. The direct artifact-backed LE variants are the main `lear.py`, `leas.py`, `leasr.py`, and `leas_prime_r.py` scripts that use `llm_states.npy` and `llm_next_states.npy`.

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

## Legacy State Cache Note

Some LFM-derived ablation scripts still use the older `LLM_State_train_data.pkl` style cache for training. The train cache is preserved as `artifacts/states/LLM_State_train_data.pkl`. No Industry `LLM_State_test_data.pkl` was found on this server or under `rl-prompt`; cleaned scripts handle the missing test cache with an optional fallback.

Run the validation script to check the current status:

```bash
bash scripts/run_python.sh scripts/validate_project.py
```

## Standalone Inference Driver Status

The original research code evaluates inference inside each training script. This cleaned repository preserves that behavior and documents the expected inference path, but it does not add a new generic checkpoint-loading CLI because checkpoint names, model classes, and LE-state signatures differ across variants.

If a public demo or benchmark runner is needed later, the recommended implementation is:

- define a small `scripts/infer.py`,
- accept `--model-family`, `--method`, `--checkpoint`, `--sequence-file`, and `--top-k`,
- construct the exact model class from the selected training script,
- load optional `artifacts/states/*.npy` for LE-state variants,
- call `forward_eval` and write rankings to `results/`.
