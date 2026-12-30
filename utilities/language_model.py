"""One shared LoRA adapter for state vectors, scalar rewards and direct prompting."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from le_data import input_signature
from preparation import load_item_tokens, register_item_tokens, relative_file, require_new

MODEL = "mistralai/Mistral-7B-v0.1"


def load_backbone(**options):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(MODEL)
    config.pad_token_id = config.eos_token_id
    config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    device = 0 if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, config=config, device_map={"": device}, **options
    )
    return tokenizer, model


def attach_items(tokenizer, model, item_tokens):
    original = model.get_input_embeddings().weight.detach()
    if len(tokenizer) != original.shape[0] or item_tokens.shape[1] != original.shape[1]:
        raise ValueError("Check the base vocabulary, hidden width and item token prefix.")
    register_item_tokens(tokenizer, item_tokens.shape[0])
    weights = torch.cat([original, item_tokens.to(original)], dim=0)
    model.set_input_embeddings(nn.Embedding.from_pretrained(weights))


def last_hidden(hidden, attention_mask):
    # Ignore padding even if a tokenizer pads on the left.
    positions = torch.arange(hidden.size(1), device=hidden.device)
    last = (attention_mask * positions).max(dim=1).values
    return hidden[torch.arange(len(hidden), device=hidden.device), last]


class LanguageEnvironment(nn.Module):
    def __init__(self, item_tokens, checkpoint=None):
        super().__init__()
        from peft import LoraConfig, PeftModel, get_peft_model

        self.tokenizer, base = load_backbone(torch_dtype=torch.float32)
        self.width = base.config.hidden_size
        self.register_buffer("items", item_tokens.detach().float(), persistent=False)
        attach_items(self.tokenizer, base, self.items)
        base.requires_grad_(False)
        self.reward_head = nn.Linear(self.width, 1, bias=False, device=self.items.device)
        if checkpoint is None:
            base.gradient_checkpointing_enable()
            base.enable_input_require_grads()
            config = LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj"],
            )
            self.generator = get_peft_model(base, config)
        else:
            self.generator = PeftModel.from_pretrained(
                base, str(checkpoint / "adapter"), is_trainable=False
            )
            head = torch.load(checkpoint / "reward_head.pt", map_location="cpu", weights_only=True)
            self.reward_head.load_state_dict(head)
            self.requires_grad_(False)
            self.eval()

    def encode(self, texts):
        inputs = self.tokenizer(
            texts, padding=True, add_special_tokens=True, return_tensors="pt"
        ).to(self.items.device)
        inputs.pop("token_type_ids", None)
        # LoRA resides in the attention projections of this shared transformer.
        # Skip vocabulary logits when only the hidden representation is needed.
        transformer = self.generator.get_base_model().model
        hidden = transformer(**inputs, use_cache=False, return_dict=True).last_hidden_state
        return last_hidden(hidden, inputs["attention_mask"])

    def reward(self, texts):
        return self.reward_head(self.encode(texts)).squeeze(-1)

    def choose(self, prompts, labels):
        logits = self.generator.get_output_embeddings()(self.encode(prompts))
        return logits[:, labels].argmax(dim=1).tolist()

    def save(self, target, settings):
        require_new(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            folder = Path(tmp)
            self.generator.save_pretrained(folder / "adapter")
            torch.save(self.reward_head.state_dict(), folder / "reward_head.pt")
            (folder / "config.json").write_text(
                json.dumps(settings, indent=2) + "\n", encoding="utf-8"
            )
            folder.rename(target)


def load_environment(paths, item_count):
    """Use exactly the catalog, training rows and token shards seen during joint training."""
    checkpoint = paths.models / "le"
    settings = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    prefix = paths.models / relative_file(settings["item_token_prefix"])
    if (
        settings["dataset"] != paths.dataset
        or settings["model"] != MODEL
        or settings["input_sha256"] != input_signature(paths, prefix)
    ):
        raise ValueError(
            "The selected dataset, training rows or item tokens differ from LE training."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = load_item_tokens(prefix, item_count, device)
    return LanguageEnvironment(items, checkpoint), settings
