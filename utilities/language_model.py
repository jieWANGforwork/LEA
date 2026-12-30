"""Common item embeddings and adapters for the offline language model stages."""

import torch
from torch import nn
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from le_layers import ScoreLayer, ScoreLayer1
from preparation import register_item_tokens


MODELS = {"llama2": "meta-llama/Llama-2-7b-hf", "mistral": "mistralai/Mistral-7B-v0.1"}


def load_backbone(family, **options):
    name = MODELS[family]
    config = AutoConfig.from_pretrained(name)
    config.pad_token_id = config.eos_token_id
    config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, config=config, device_map={"": 0}, **options)
    return tokenizer, model


def attach_items(tokenizer, model, item_tokens):
    original = model.model.embed_tokens.weight.detach()
    if len(tokenizer) != original.shape[0] or item_tokens.shape[1] != original.shape[1]:
        raise ValueError("Check the base vocabulary, hidden width and item token prefix.")
    register_item_tokens(tokenizer, item_tokens.shape[0])
    weights = torch.cat([original, item_tokens.to(original)], dim=0)
    model.model.embed_tokens = nn.Embedding.from_pretrained(weights)


def attach_adapter(model, family, adapter):
    if adapter is not None:
        return PeftModel.from_pretrained(
            model, str(adapter), device_map={"": 0}, torch_dtype=torch.float32, is_trainable=True
        )
    options = {"target_modules": ["q_proj", "k_proj", "v_proj"]} if family == "mistral" else {}
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", **options
    )
    return get_peft_model(model, lora)


class ItemLanguageModel(nn.Module):
    def __init__(
        self,
        family,
        item_tokens,
        *,
        adapter=None,
        joint=False,
        checkpointing=True,
        padding_side=None,
    ):
        super().__init__()
        self.device = item_tokens.device
        self._tokenizer, generator = load_backbone(family)
        if padding_side is not None:
            self._tokenizer.padding_side = padding_side
        attach_items(self._tokenizer, generator, item_tokens)
        if joint:
            self.register_buffer(
                "token_embds",
                generator.model.embed_tokens.weight.detach().clone(),
                persistent=False,
            )
        if checkpointing:
            generator.gradient_checkpointing_enable()
            generator.enable_input_require_grads()
        width = generator.config.hidden_size
        self._generator = attach_adapter(generator, family, adapter)
        self.score_head = ScoreLayer(width)
        if joint:
            self.score_head1 = ScoreLayer1(width, width)

    def encode(self, texts, max_length, *, last_position=False, logits=False):
        inputs = self._tokenizer(
            texts,
            padding="longest",
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=True,
        ).to(self.device)
        inputs.pop("token_type_ids", None)
        if logits:
            values = self._generator(**inputs).logits
        else:
            values = self._generator(**inputs, output_hidden_states=True).hidden_states[-1]
        if last_position:
            return values[:, -1, :]
        lengths = inputs["attention_mask"].sum(dim=1)
        return values[range(len(texts)), lengths - 1, :]
