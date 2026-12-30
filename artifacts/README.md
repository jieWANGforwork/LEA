# Offline inputs

For `--dataset D`, paths below are relative to `artifacts/D/`. Let `N` be the training row count and `H` the stored state width selected by `--state-dim`.

| Path | Shape or columns |
| --- | --- |
| `states/llm_states.npy` | `(N, H)`, float32 |
| `states/llm_next_states.npy` | `(N, H)`, float32 |
| `models/item_token/reward_pos_item_token_mistral.npy` | `(N, 1)` |
| `models/item_token/reward10_neg_item_token_mistral.npy` | `(10N, 1)` or `(N, 10)` |
| `actions/augmented_actions.csv` | `N` rows with integer `predict` IDs. Keep `state` for action and reward preparation. |
| `datasets/RM_dist_item_token_llama_neg_samples20.pkl` | `20N` rows with integer `action_sample` IDs |

Training uses the same positive reward for the observed and augmented actions. For each example, the first ten IDs of its twenty negative candidates must correspond to the ten negative rewards in the same order. The training loader samples one paired ID and reward. The loader divides rewards by ten and clips them to the interval [−2, 2].

The negative ID table retains its established filename for compatibility with the LEASR loader. The shared Mistral adapter and reward head score the items. The new tables include training row indices and the negative table also records each candidate's position. The input checker verifies these indices when present, as well as file shapes, item ranges and counts.

See [offline preparation](../docs/WORKFLOW.md) for the individual components and [the training command](../README.md#select-a-dataset) for running LEASR.
