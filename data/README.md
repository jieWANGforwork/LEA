# Dataset layout

For `--dataset D`, put the following files in `data/external/D/`. Replace `D` with the exact dataset name, including in the JSON filenames.

| File | Contents |
| --- | --- |
| `item_data.csv` | One row per item. The row count defines the catalog size `M`. |
| `item_metadata.csv` | One row per item in ID order. The preparation scripts use `item_idx` and `title`. |
| `item_metadata.pkl` | Only needed for fitting item tokens. A metadata table with `item_idx`, `title`, `description`, `category` and `brand`. |
| `D_train_data_sequence10_id_title.json` | Ordered training examples |
| `D_val_data_sequence10_id_title.json` | Validation examples for checkpoint selection |
| `D_test_data_sequence10_id_title.json` | Held-out examples for the final test of the selected checkpoint |

Only load pickle files and model weights from trusted sources.

## Sequence rows

Each JSON file holds a list of examples. The item vocabulary must use the same zero-based IDs across splits, metadata, augmented actions and cached states. Pad histories on the right with `M`. Store the actual history lengths before padding. For a catalog of six items, a row can look like this.

```json
{
  "state": [2, 4, 6, 6, 6, 6, 6, 6, 6, 6],
  "len_state": 2,
  "action": 1,
  "next_state": [2, 4, 1, 6, 6, 6, 6, 6, 6, 6],
  "len_next_state": 3,
  "is_done": false,
  "state_name": [["Item 2", "Item 4"]],
  "action_name": ["Item 1"],
  "next_state_name": [["Item 2", "Item 4", "Item 1"]]
}
```

The row index binds each training example to its [offline feedback](../artifacts/README.md). If you reorder or filter the training split, apply the same change to all aligned inputs.
