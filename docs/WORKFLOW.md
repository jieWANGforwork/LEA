# Offline LE preparation

All stages use the same `--dataset` name and directory roots as [LEASR](../README.md). Run them from the repository root with `./scripts/run_python.sh`. Each script accepts `--help` without loading a model. You can supply previously prepared [training inputs](../artifacts/README.md) and skip these stages.

## Item tokens

Prepare the [metadata](../data/README.md) and install the text resources used for item descriptions. Choose the language model that will consume the item tokens.

```bash
dataset=Books
python3 -m nltk.downloader stopwords punkt punkt_tab
./scripts/run_python.sh code/pre_stage/item_tokenization/build_item_tokens.py \
  --dataset "$dataset" --lm mistral
```

The [item token builder](../code/pre_stage/item_tokenization/build_item_tokens.py) supports `mistral` and `llama2`. It writes ordered shards under `models/token_inversion/<lm>/` in the dataset's artifact directory. The same catalog order must be used by the teacher, the tokenizer and the sequence files.

In the commands below, model paths are relative to `artifacts/<dataset>/models/`. For files named `items_float16_300_0.pth`, `items_float16_300_1.pth` and so on, specify the prefix up to `items_float16_300`. Choose a prefix for the matching base model. The scripts check the shard numbering and total item count.

## State

The [state exporter](../code/pre_stage/state_model/generate_llm_states.py) loads a Mistral adapter, encodes the current and next histories in training order and writes the two state matrices. Set `STATE_ADAPTER` to the relative directory of your trained adapter.

```bash
./scripts/run_python.sh code/pre_stage/state_model/generate_llm_states.py \
  --dataset "$dataset" --adapter "$STATE_ADAPTER" \
  --item-token-prefix token_inversion/mistral/items_float16_300
```

## Reward

For training scripts, pass `--dataset` and `--item-token-prefix`. Use `--domain` to set the category wording in item prompts. The default wording uses the dataset name.

| Component | Purpose |
| --- | --- |
| [Prompt pair preparation](../code/pre_stage/reward_model/prepare_reward_pairs.py) | Create twenty distinct negative candidates per training row, excluding the observed action. |
| [Pairwise reward training](../code/pre_stage/reward_model/train_reward_model.py) | Fit a Llama 2 adapter and score head from positive and sampled negative items. |
| [Reward training with cosine scores](../code/pre_stage/reward_model/train_reward_model_cosine.py) | Compute an additional similarity score with Mistral. The optimizer uses the pairwise reward loss. |
| [Joint state and reward training](../code/pre_stage/reward_model/train_reward_state_model.py) | Train a Mistral adapter with the state and reward objectives. |
| [Reward scoring](../code/pre_stage/reward_model/generate_reward_values.py) | Score prepared prompts with a Llama 2 `--adapter` and `--score-head`. |

The prompt pair builder uses `--dataset` and optional `--domain`. It needs at least 21 items and writes `datasets/Dataset_Reward_generation_distill_token.pkl`. Keep an existing pair table when scoring a fixed candidate set. Resampling changes the negative IDs.

Reward training uses up to the first 10,000 training rows. The scoring script takes `--source augmented` for the action CSV or `--source positive` and `--source negative` for prepared prompt groups in `datasets/Dataset_Reward_generation_distill_token.pkl`. The grouped table requires `pos_sample_prompt`, `neg_sample_prompt` and `action_sample` with twenty rows per example.

Scoring writes separate scores and action IDs under `rewards/`. These are intermediate outputs. The main loader expects the [aligned reward arrays and negative IDs](../artifacts/README.md) from the same reward model and candidate order. Supply that matching set separately. The scorer cannot infer it from filenames.

## Action

Both action scripts require a Llama 2 action adapter, a compatible 64-dimensional candidate model checkpoint (`--teacher`) and matching item tokens. Supply these weights separately. The [top-five selector](../code/pre_stage/action_model/generate_item_token_augmented_actions.py) draws from ranks 1–5. The [alternate selector](../code/pre_stage/action_model/generate_augmented_actions.py) draws from ranks 23–27. Choose the selector matching the adapter.

```bash
./scripts/run_python.sh code/pre_stage/action_model/generate_item_token_augmented_actions.py \
  --dataset "$dataset" --adapter "$ACTION_ADAPTER" --teacher "$TEACHER" \
  --item-token-prefix token_inversion/llama2/items_float16_300 --output full.csv
./scripts/run_python.sh code/pre_stage/action_model/process_augmented_actions.py \
  --dataset "$dataset" --parts full.csv
```

For large datasets, use `--start-row` and `--stop-row` to create consecutive, non-overlapping slices. The stop index is exclusive. Pass their filenames to the [action merger](../code/pre_stage/action_model/process_augmented_actions.py) in training order. It checks histories and item IDs before writing `actions/augmented_actions.csv`.
