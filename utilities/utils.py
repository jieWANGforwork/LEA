"""Catalog text, sequential data readers and ranking metrics."""

import json
import random
import re
from functools import lru_cache, partial

import numpy as np
import pandas as pd
import torch
from datasets import Dataset


@lru_cache(maxsize=1)
def english_stop_words():
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


def load_json(filename):
    with open(filename, encoding="utf-8") as handle:
        return json.load(handle)


def text_filter(text):
    from nltk.tokenize import word_tokenize

    stop_words = english_stop_words()
    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)
    text = text.replace("[", "").replace("]", "")
    text = text.replace("'", "")
    text = text.replace("/", "")
    text = text.replace("`", "")
    text = text.replace("\\", "")

    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\S*@\S*\s?", "", text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    tokens = word_tokenize(text)
    text = [token for token in tokens if token not in stop_words]
    text = " ".join(text)
    text = text.replace("`", "")
    text = text.replace("''", "")
    text = text.replace(":", "")
    text = text.replace(",", "")
    text = text.replace("&", "")
    text = text.replace("(", "")
    text = text.replace(")", "")
    text = text.replace(";", "")
    text = text.replace(",", "")
    text = text.replace(".", "")
    text = text.replace("# #", "")

    return text


def generate_item_text(sample):
    title = sample["title"]
    description = sample["description"]
    category = sample["category"]
    brand = sample["brand"]

    title = text_filter(title)
    description = text_filter(description)
    category = text_filter(category)
    brand = text_filter(brand)

    description = description[:300]
    text = "PRODUCT is titled {} from the category of {}, the brand is {}, it is described as {}".format(
        title, category, brand, description
    )

    words = text.split()
    num_words = len(words)

    return text, num_words


def load_item_metadata(item_metadata):
    item_metadata = pd.DataFrame(item_metadata)
    item_metadata[["text", "num_words"]] = item_metadata.apply(generate_item_text, axis=1).apply(
        pd.Series
    )
    item_metadata_train = item_metadata[["item_idx", "text", "num_words"]]
    item_metadata_train = Dataset.from_pandas(item_metadata_train)
    return item_metadata_train


def generate_Dataset_sequence_model_ID(sample):
    state = np.array(sample["state"], dtype=np.int64)
    state_name = sample["state_name"][0]
    next_state = np.array(sample["next_state"], dtype=np.int64)
    next_state_name = sample["next_state_name"][0]
    action_name = sample["action_name"][0]

    return state, state_name, next_state, next_state_name, action_name


def Dataset_sequence_model_ID(path, mode):
    train_data = load_json(path)

    train_data = pd.DataFrame(train_data)

    train_data[
        ["state", "state_name", "next_state", "next_state_name", "action_name"]
    ] = train_data.apply(generate_Dataset_sequence_model_ID, axis=1).apply(pd.Series)

    train_data = Dataset.from_pandas(train_data)

    return train_data


def generate_instruction_negative_sample_reward_State(sample, item_data):
    state = np.array(sample["state"], dtype=np.int64)
    next_state = np.array(sample["next_state"], dtype=np.int64)
    reward = sample["reward"][0]
    reward_pos_sample = sample["reward_pos_sample"][0]
    len_state = sample["len_state"]
    state_tokens = ["ITEM_{}".format(state[i]) for i in range(len_state)]
    state_tokens = " ".join(state_tokens)
    len_next_state = sample["len_next_state"]
    next_state_tokens = ["ITEM_{}".format(next_state[i]) for i in range(len_next_state)]
    next_state_tokens = " ".join(next_state_tokens)

    index = random.randint(0, len(sample["reward_sample"]) - 1)

    reward_sample = sample["reward_sample"][index]
    action_sample = sample["action_sample"][index]

    return (
        state,
        next_state,
        reward,
        reward_pos_sample,
        reward_sample,
        action_sample,
        state_tokens,
        next_state_tokens,
    )


def load_data_negative_sample_reward_State(
    path, mode, item_data, reward, reward_sample, item_token, reward_pos_sample=None, *, paths
):
    train_data = load_json(path)

    train_data = pd.DataFrame(train_data)
    train_data["reward"] = reward
    train_data["reward_sample"] = reward_sample
    if reward_pos_sample is not None:
        action_pos_sample = pd.read_csv(paths.actions)["predict"]

        if len(action_pos_sample) != len(train_data):
            raise ValueError("Expected one augmented action per training row.")
        train_data["action_pos_sample"] = action_pos_sample
        train_data["reward_pos_sample"] = reward_pos_sample

    if item_token:
        action_sample = pd.read_pickle(paths.negatives)["action_sample"]

    else:
        action_sample = pd.read_csv(paths.artifacts / "datasets" / "data_samples_action.csv")[
            "action_sample"
        ]

    if len(action_sample) != 20 * len(train_data):
        raise ValueError("Expected 20 ordered negative candidates per training row.")
    action_sample_list = action_sample.tolist()

    action_sample_nested_list = [
        action_sample_list[i : i + 20] for i in range(0, len(action_sample_list), 20)
    ]
    action_sample_nested_list_first_10 = [lst[:10] for lst in action_sample_nested_list]

    train_data["action_sample"] = action_sample_nested_list_first_10

    partial_func = partial(generate_instruction_negative_sample_reward_State, item_data=item_data)
    train_data[
        [
            "state",
            "next_state",
            "reward",
            "reward_pos_sample",
            "reward_sample",
            "action_sample",
            "state_tokens",
            "next_state_tokens",
        ]
    ] = train_data.apply(partial_func, axis=1).apply(pd.Series)

    train_data = Dataset.from_pandas(train_data)

    return train_data


def extract_axis_1(data, indices):
    res = []
    for i in range(data.shape[0]):
        res.append(data[i, indices[i], :])
    res = torch.stack(res, dim=0).unsqueeze(1)
    return res


def calculate_hit_acce_torch(sorted_list, topk, true_items, hit_click, ndcg_click):
    """Accumulate HR and NDCG from ascending model scores."""
    true_items = true_items.unsqueeze(dim=1)
    rec_list20 = sorted_list[:, -max(topk) :]
    pos_bz = torch.where(rec_list20 == true_items, 1, 0)
    for i, k in enumerate(topk):
        pos_bz_n = pos_bz[:, -k:]
        hit_click[i] += torch.sum(pos_bz_n)
        rank = pos_bz_n.shape[1] - torch.nonzero(pos_bz_n)[:, 1]
        ndcg_click[i] += sum(1.0 / torch.log2(rank + 1))
