# Preparing the language model environment

Use the same `--dataset` throughout. The commands below use Mistral-7B-v0.1 and the [catalog and training sequences](../data/README.md). They read only training interactions. Validation and test data are reserved for the recommender. If you already have all six [offline inputs](../artifacts/README.md), go straight to [LEASR](../README.md#select-a-dataset).

Start from the repository root with a fresh artifact directory. To keep an existing run, pass the same new `--artifact-root` to all commands. The LE scripts reject existing output files.

## 1. Fit item tokens

```bash
dataset=Books
python3 -m nltk.downloader stopwords punkt punkt_tab
./scripts/run_python.sh code/pre_stage/item_tokenization/build_item_tokens.py --dataset "$dataset"
```

The [item token builder](../code/pre_stage/item_tokenization/build_item_tokens.py) freezes Mistral and optimizes one vector per catalog item from its text. Each batch receives 300 updates at a learning rate of 0.005, following Section 4.5 of the [paper](../paper/SIGIR24.pdf). Item IDs determine the order of the shards in `artifacts/<dataset>/models/token_inversion/mistral/`.

## 2. Train State and Reward together

```bash
./scripts/run_python.sh code/pre_stage/reward_model/train_reward_state_model.py --dataset "$dataset"
```

A single [training loop](../utilities/reward_training.py) updates a shared LoRA adapter and a linear reward head. The state loss compares each history with its actual next item and the other items in the batch. The reward loss compares the scores of an observed and a sampled item for that same history. The implementation adds the two terms from Section 3.2 with equal weight.

The run samples 10% of training rows without replacement, rounded down with a minimum of one. It uses Adam at 0.00001 for 10 epochs. The default batch size is 10. Section 4.5 mentions both 10 and 20, so `--batch-size` is configurable. The default seed is 777. Set `--domain` if the wording of the prompts should differ from the dataset name.

The [shared checkpoint](../utilities/language_model.py) is written to `artifacts/<dataset>/models/le/`. It contains `adapter/`, `reward_head.pt` and `config.json`. All three exports load this checkpoint, reuse the item vectors and check the training files against the saved hashes.

## 3. Export states and rewards

```bash
./scripts/run_python.sh code/pre_stage/state_model/generate_llm_states.py --dataset "$dataset"
./scripts/run_python.sh code/pre_stage/reward_model/generate_reward_values.py --dataset "$dataset"
```

Both commands cover the entire training split in file order.

- [State export](../code/pre_stage/state_model/generate_llm_states.py) takes the final non-padding hidden vector for each current and next history.
- [Reward export](../code/pre_stage/reward_model/generate_reward_values.py) scores the observed item and samples 20 distinct negative IDs per row. It scores the first ten negatives in order and saves the IDs and unscaled scores together in the [LEASR input layout](../artifacts/README.md). The catalog must contain at least 21 items.

## 4. Prompt LE for an augmented action

Section 3.4 starts from the five highest-ranked items supplied by an early supervised recommender. Provide a [top-five file](../data/README.md#top-five-candidates) ordered by training row.

```bash
./scripts/run_python.sh code/pre_stage/action_model/generate_item_token_augmented_actions.py \
  --dataset "$dataset" --candidates top5.json
```

If you have an existing 64-dimensional SASRec ranker instead, replace `--candidates top5.json` with `--teacher ranker.pth`. The checkpoint path is relative to `artifacts/<dataset>/models/`. Only the sequence encoder and supervised head supply the five candidates. Use a ranker trained on training data with the same item IDs.

The [prompt](../utilities/le_data.py) includes the history and five items labeled A through E. LE picks the position with the largest next-token score and writes its item ID to `actions/augmented_actions.csv`. The action step requires no additional fine-tuning. The observed next item is never passed as a label to the prompt.

For a large split, use `--start-row`, `--stop-row` (exclusive) and `--output part.csv` for each slice. Supply the slice filenames in order to the [merger](../code/pre_stage/action_model/process_augmented_actions.py) with `--parts part1.csv part2.csv`. The merger checks the original row indices and histories.

## 5. Check the inputs

```bash
python3 scripts/validate_project.py --dataset "$dataset"
```

Then follow the [training command](../README.md#select-a-dataset). Run `python3 -m unittest discover -s tests -v` to check the losses and data alignment with synthetic scores, without downloading model weights.
