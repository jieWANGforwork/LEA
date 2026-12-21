# End-to-End Workflow

The project follows the paper's two-stage design.

Prepare the [Industry data](../data/README.md) before generating feedback. If you have the [required model inputs](DATA_AND_ARTIFACT_MANIFEST.md), go directly to training.

## Stage 1: Pre-stage LE Feedback Definition

The pre-stage builds the LLM environment feedback used by the formal RL models. It should be run before LE-based training variants such as `LEAR`, `LEAS`, and `LEASR`.

| Step | Paper role | Main script | Required inputs | Expected outputs |
| --- | --- | --- | --- | --- |
| 1 | Item tokenization | `code/pre_stage/item_tokenization/build_item_tokens.py` | item metadata, local LLM | item token embeddings under `artifacts/models/Industry/token_inversion/mistral/` |
| 2 | Reward training sample construction | `code/pre_stage/reward_model/sample_reward_training_pairs.py` | item tokens, sequence data | reward training batches/checkpoints |
| 3 | Reward Model training | `code/pre_stage/reward_model/train_reward_state_model.py` | item tokens, reward prompts, local LLM | adapters and score heads under `artifacts/models/Industry/generation/item_token/mistral/` |
| 4 | Reward generation | `code/pre_stage/reward_model/generate_reward_values.py` | trained Reward Model | reward arrays under `artifacts/models/Industry/item_token/` |
| 5 | State generation | `code/pre_stage/state_model/generate_llm_states.py` | item tokens, sequence data, local LLM | `artifacts/states/llm_states.npy` |
| 6 | Next-state generation | `code/pre_stage/state_model/generate_sa2c_llm_states.py` or `collect_llm_states.py` | sequence data, local LLM | `artifacts/states/llm_next_states.npy` |
| 7 | Action generation | `code/pre_stage/action_model/generate_augmented_actions.py` | item tokens, sequence data, local LLM | positive action samples under `artifacts/actions/` |
| 8 | Action post-processing | `code/pre_stage/action_model/process_augmented_actions.py` | generated action CSV shards | merged positive action CSV |

Recommended execution order:

```bash
bash scripts/run_python.sh code/pre_stage/item_tokenization/build_item_tokens.py
bash scripts/run_python.sh code/pre_stage/reward_model/sample_reward_training_pairs.py
bash scripts/run_python.sh code/pre_stage/reward_model/train_reward_state_model.py
bash scripts/run_python.sh code/pre_stage/reward_model/generate_reward_values.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_llm_states.py
bash scripts/run_python.sh code/pre_stage/state_model/generate_sa2c_llm_states.py
bash scripts/run_python.sh code/pre_stage/action_model/generate_augmented_actions.py
```

If action generation is split into multiple files:

```bash
bash scripts/run_python.sh code/pre_stage/action_model/process_augmented_actions.py \
  --left artifacts/actions/part_1.csv \
  --right artifacts/actions/part_2.csv \
  --output artifacts/actions/positive_actions.csv
```

## Stage 2: Formal Training

Formal training consumes the Industry interaction data and, for LE variants, the generated LE artifacts.

| Experiment family | Scripts | Uses state | Uses reward | Uses action augmentation |
| --- | --- | --- | --- | --- |
| Baselines | `code/formal_training/baselines/*.py` | No | No or original reward | No |
| `SNQN` | `code/formal_training/*/snqn/snqn.py` | No | Original reward | No |
| `SA2C` | `code/formal_training/baselines/sa2c_baseline.py` | No | Original reward | No |
| `LEAR` | `lear.py` | No | Yes | Yes |
| `LEAS` | `leas.py` | Yes | No | Yes |
| `LEASR` | `leasr.py` | Yes | Yes | Yes |
| `LEAS'R` | `leas_prime_r.py` | State-only variant | Yes | Yes |

The active runtime inputs for the main Industry LE variants are:

```text
data/external/Industry/Industry_train_data_sequence10_id_title.json
data/external/Industry/Industry_test_data_sequence10_id_title.json
artifacts/models/Industry/item_token/reward_pos_item_token_mistral.npy
artifacts/models/Industry/item_token/reward10_neg_item_token_mistral.npy
artifacts/states/llm_states.npy
artifacts/states/llm_next_states.npy
artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv
artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl
artifacts/prompts/prompt_item_token_state_tokens.pkl
```

Main SASRec + SA2C runs:

```bash
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/lear.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leas.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leas_prime_r.py
```

Use `code/formal_training/baselines/sa2c_baseline.py` for the SA2C baseline.

Main SASRec + SNQN runs:

```bash
bash scripts/run_python.sh code/formal_training/sasrec/snqn/snqn.py
bash scripts/run_python.sh code/formal_training/sasrec/snqn/lear.py
bash scripts/run_python.sh code/formal_training/sasrec/snqn/leas.py
bash scripts/run_python.sh code/formal_training/sasrec/snqn/leasr.py
```

Main GRU runs:

```bash
bash scripts/run_python.sh code/formal_training/gru/sa2c/leasr.py
bash scripts/run_python.sh code/formal_training/gru/snqn/leasr.py
```

## Stage 3: Evaluation and Inference

The formal training scripts call evaluation utilities during training. The evaluation functions compute hit ratio and NDCG at multiple cutoffs.

Key utility file:

```text
utilities/evaluate.py
```

Model inference uses the sequential recommender's `forward_eval` method. The LLM generates feedback offline.

Save exported metrics in `results/`. The selected training script defines
its settings in `Args`. See [default hyperparameters](../config/industry_default.yaml)
and [example paths](../config/paths.example.yaml).
