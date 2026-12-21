# Industry data

Place the Industry files in `data/external/Industry/`. The data loaders read
the following files, depending on the selected model.

| File | Contents |
| --- | --- |
| `item_data.csv` | Item ID table |
| `item_metadata.csv` | Item attributes and titles |
| `item_metadata.pkl` | Metadata table with a `track_name` column copied from `title` |
| `Industry_<split>_data_sequence10_id_title.json` | Interaction histories and next-item labels |
| `Industry_<split>_data_state10_sequence10_id_title.json` | Sequences for state generation |

Replace `<split>` with `train`, `val` or `test`. Use the same item IDs across
the three splits. Store [model inputs and generated feedback](../artifacts/README.md)
in `artifacts/`.
