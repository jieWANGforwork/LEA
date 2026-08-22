
import os
import torch

torch.autograd.set_detect_anomaly(True)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('LEA_CUDA_VISIBLE_DEVICES', '0'))
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time as time
import torch.nn.functional as F
import getpass
from utils import *
from evaluate import *
from SASRecModules import *
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Union, Any
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForMaskedLM, GPT2LMHeadModel, AutoConfig, \
    AutoModelForSequenceClassification, GPT2ForSequenceClassification,BitsAndBytesConfig
import pandas as pd
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from peft import prepare_model_for_int8_training, \
    LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
import json
import math

import wandb



def gelu(x):
    """Implementation of the gelu activation function.
        For information: OpenAI GPT's gelu is slightly different (and gives slightly different results):
        0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))
        Also see https://arxiv.org/abs/1606.08415
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": gelu, "relu": torch.nn.functional.relu, "swish": swish}

@dataclass
class PromptedClassificationRewardConfig:
    task_lm: str = 'gpt2'
    is_mask_lm: Optional[bool] = None
    compute_zscore: bool = True
    incorrect_coeff: float = 180.0
    correct_coeff: float = 200.0
    prompt_dim: int = 4096  # 768,1024,gpt21280, falcon7 4544, llama2 4096
    model_name = 'meta-llama/Llama-2-13b-hf'  # "artifacts/models/llm/falcon7b" #/falcon7b, artifacts/models/llm/llama2
    custom_cache_dir = 'artifacts/models/llm/llama2'  # "artifacts/models/llm/falcon7b" #artifacts/models/llm/llama2,   artifacts/models/llm/falcon7b


config = PromptedClassificationRewardConfig
config.task_lm = 'llama2'  # llama2, falcon7b, meta-llama/Llama-2-7b-hf, gpt2,mistral
model_reward = 'llama2'
config.model_name = 'meta-llama/Llama-2-7b-hf' if model_reward == 'llama2' \
    else 'meta-llama/Llama-2-7b-chat-hf' if model_reward == 'llama2-7b-chat' \
    else "artifacts/models/llm/falcon7b" if config.task_lm == 'falcon7b' \
    else 'gpt2' if model_reward == 'gpt2' \
    else 'gpt2-large' if model_reward == 'gpt2-large' \
    else 'gpt2-xl' if model_reward == 'gpt2-xl' \
    else 'falcon7b' if model_reward == 'falcon7b' \
    else 'mistralai/Mistral-7B-v0.1' if model_reward == 'mistral' \
    else None

config.custom_cache_dir = 'artifacts/models/llm/llama2' if model_reward == 'llama2' \
    else "artifacts/models/llm/falcon7b" if config.task_lm == 'falcon7b' \
    else 'artifacts/models/llm/gpt2' if config.task_lm == 'gpt2' \
    else 'artifacts/models/llm/mistral' if config.task_lm == 'mistral' \
    else None
print(config.model_name, config.custom_cache_dir)

def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    name_required = []
    for name, param in model.named_parameters():
        # print(name)
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            name_required.append(name)
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )
    # print(name_required)


def print_trainable_parameters_newtoken(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    trainable_params_list = []
    all_param = 0
    name_required = []
    for module_name, module in model.named_modules():
        # print(module_name)
        for param_name, param in module.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params_list.append(param_name)
                # print(param_name)
                trainable_params += param.numel()
                name_required.append(param_name)
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )
    print(name_required)


def load_adapter(model, lora_apply_dir=None, lora_config=None, ddp=None, args=None):
    if config.task_lm == 'llama2':
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            # target_modules=["query_key_value"],
            lora_dropout=0.05,
            bias="none",
            task_type=args.task_type,
            # modules_to_save=["score"],
        )
    if config.task_lm == 'mistral':
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=['q_proj', 'v_proj', ],
            lora_dropout=0.1,
            bias="none",
            task_type=args.task_type,
            # modules_to_save=["score"],
        )
    '''['q_proj', 64, 16
                 'k_proj',
                 'down_proj',
                 'v_proj',
                 'gate_proj',
                 'o_proj',
                 'up_proj'],'''
    print(lora_config)

    if lora_apply_dir is None:
        model = get_peft_model(model, lora_config)
        print(model)
        #print_trainable_parameters(model)
        # model.base_model.model.transformer.word_embeddings.weight[len(tokenizer) - 65024:].requires_grad = True
    else:
        if ddp:
            device_map = {'': 0}
        else:
            if torch.cuda.device_count() > 1:
                device_map = "auto"
            else:
                device_map = {'': 0}

        print('Device map for lora:', device_map)

        '''mode.score '''
        # score_path = lora_apply_dir + "/score_model.bin"
        # model.score.load_state_dict(torch.load(score_path))
        model = PeftModel.from_pretrained(
            model, lora_apply_dir, device_map=device_map,
            torch_dtype=torch.float32, is_trainable=True)

        # model.to(model.device)
        print(lora_apply_dir, 'loaded')
    # model.base_model.model.transformer.word_embeddings.weight[len(tokenizer)-65024:].requires_grad = True
    # model.base_model.model.transformer.word_embeddings.weight.requires_grad = True
    # model.base_model.model.lm_head.weight.requires_grad = True
    print_trainable_parameters(model)
    #print_trainable_parameters_newtoken(model)
    return model

class ScoreLayer(nn.Module):
    def __init__(
            self,
            model_config,
    ):
        super(ScoreLayer, self).__init__()
        self.dense = nn.Linear(model_config.hidden_size, model_config.hidden_size)
        ACT2FN = {"gelu": gelu, "relu": torch.nn.functional.relu, "swish": swish}
        self.transform_act_fn = ACT2FN['gelu']
        self.LayerNorm = nn.LayerNorm(model_config.hidden_size, eps=1e-12)
        self.decoder = nn.Linear(model_config.hidden_size, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(1))
        # Need a link between the two variables so that the bias is correctly resized with `resize_token_embeddings`
        self.decoder.bias = self.bias
    def forward(self, out_logits):
        out_logits = self.dense(out_logits)
        out_logits = self.transform_act_fn(out_logits)
        out_logits = self.LayerNorm(out_logits)
        out_logits_score = self.decoder(out_logits)
        return out_logits_score


class Prompted4Dist(nn.Module):

    def __init__(
            self,
            task_lm: str,
            is_mask_lm: Optional[bool],
            compute_zscore: bool,
            incorrect_coeff: float,  # lambda_1 in paper
            correct_coeff: float,  # lambda_2 in paper
            item_num,
            item_tokens,
    ):
        super(Prompted4Dist, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        # self.device = "cpu"
        self.task_lm = task_lm
        if is_mask_lm is None:
            # If False, then treat as left-to-right LM
            self.is_mask_lm = True if 'bert' in self.task_lm else False
        else:
            self.is_mask_lm = is_mask_lm
        print('Task LM:', self.task_lm)
        if self.is_mask_lm:
            assert self.task_lm in SUPPORTED_MASK_LMS
            self._tokenizer = AutoTokenizer.from_pretrained(self.task_lm)
            self._generator = (AutoModelForMaskedLM
                               .from_pretrained(self.task_lm)
                               .to(self.device))
        else:
            assert self.task_lm in SUPPORTED_LEFT_TO_RIGHT_LMS

            if self.task_lm == 'falcon7b':
                model_config = AutoConfig.from_pretrained(config.custom_cache_dir,
                                                          trust_remote_code=True, )
                model_config.pad_token_id = model_config.eos_token_id
                model_config.model_max_length = 128
                model_config.use_cache = False
                self._tokenizer = AutoTokenizer.from_pretrained(config.custom_cache_dir)
                self._tokenizer.pad_token = self._tokenizer.eos_token
                self._generator = AutoModelForCausalLM.from_pretrained(config.model_name,  # cache_dir=custom_cache_dir,
                                                                       config=model_config,
                                                                       load_in_8bit=True,
                                                                       device_map={"": 0},
                                                                       trust_remote_code=True,
                                                                       # max_memory = max_memory
                                                                       )
                self._generator.gradient_checkpointing_enable()
                self._generator.enable_input_require_grads()
                self._generator = prepare_model_for_int8_training(self._generator)

            elif self.task_lm == 'llama2':

                model_config = AutoConfig.from_pretrained(config.model_name,  # config.custom_cache_dir,
                                                          trust_remote_code=True, )
                model_config.pad_token_id = model_config.eos_token_id
                model_config.use_cache = False
                self._tokenizer = AutoTokenizer.from_pretrained(config.model_name,  # config.custom_cache_dir
                                                                )
                self._tokenizer.pad_token = self._tokenizer.eos_token
                print('start loading...')
                self._generator = AutoModelForCausalLM.from_pretrained(config.model_name,
                                                                       cache_dir=config.custom_cache_dir,
                                                                       config=model_config,
                                                                       #load_in_8bit=True,
                                                                       device_map={"": 0},
                                                                       trust_remote_code=True,
                                                                       # max_memory = max_memory
                                                                       )  # .to(self.device)
                print('loading succesfully...')
                self.update_word_embds(item_tokens)

                # self._generator.loaded_in_8bit = True
                self._generator.gradient_checkpointing_enable()
                self._generator.enable_input_require_grads()
                #self._generator = prepare_model_for_int8_training(self._generator)
                #self._generator = prepare_model_for_kbit_training(self._generator)
                print('loading adaptor...')
                self._generator = load_adapter(self._generator, lora_apply_dir=lora_apply_dir, args=args)

            elif self.task_lm == 'mistral':

                model_config = AutoConfig.from_pretrained(config.model_name,  # config.custom_cache_dir,
                                                          trust_remote_code=True, )
                model_config.pad_token_id = model_config.eos_token_id
                model_config.use_cache = False
                self._tokenizer = AutoTokenizer.from_pretrained(config.model_name,  # config.custom_cache_dir
                                                                )
                self._tokenizer.pad_token = self._tokenizer.eos_token
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=False,
                    bnb_4bit_compute_type=torch.float16
                )

                self._generator = AutoModelForCausalLM.from_pretrained(config.model_name,
                                                                       cache_dir=config.custom_cache_dir,
                                                                       config=model_config,
                                                                       #quantization_config=bnb_config,
                                                                       #load_in_4bit=True,
                                                                       #torch_dtype=torch.float16,
                                                                       device_map={"": 0},
                                                                       trust_remote_code=True,
                                                                       # max_memory = max_memory
                                                                       )  # .to(self.device)
                self.update_word_embds(item_tokens)
                #self._generator.loaded_in_8bit = True
                self._generator.gradient_checkpointing_enable()
                self._generator.enable_input_require_grads()
                '''0.3.0'''
                #self._generator = prepare_model_for_int8_training(self._generator)
                '''0.6.0'''
                #self._generator = prepare_model_for_kbit_training(self._generator)

                self._generator = load_adapter(self._generator, lora_apply_dir=lora_apply_dir, args=args)


        self.update_tokenizer(item_num)

        self.compute_zscore = compute_zscore
        self.incorrect_coeff = incorrect_coeff
        self.correct_coeff = correct_coeff
        self._counter = 0
        self.verbalizers = verbalizers_5
        self.verbalizer_ids = [self._tokenizer.convert_tokens_to_ids(v)
                               for v in self.verbalizers]
        print(self.verbalizer_ids)
        self.score_head = ScoreLayer(model_config)
        self.model_config = model_config

    def update_tokenizer(self, item_num):
            len_token = len(self._tokenizer)
            tokenizer_json = load_json('artifacts/models/llm/llama2/tokenizer.json')
            special_tokens_map_json = load_json('artifacts/models/llm/llama2//special_tokens_map.json')
            new_token_index = []
            new_tokens = []
            # print(tokenizer_json)
            for i in range(item_num):
                token = 'ITEM_{}'.format(str(i))
                tokenizer_json['model']['vocab'][token] = len_token + i
                #special_tokens_map_json['additional_special_tokens'].append(token)
                new_tokens.append(token)
                new_token_index.append(len_token + i)
            self._tokenizer.add_tokens(new_tokens)

            print(len(tokenizer_json['model']["vocab"]))

            save_json(tokenizer_json, 'artifacts/models/llm/llama2/tokenizer.json')
            #save_json(special_tokens_map_json, 'artifacts/models/llm/llama2/special_tokens_map.json')

            #self._tokenizer = AutoTokenizer.from_pretrained(config.custom_cache_dir)
            print(len(self._tokenizer))

            sentence = "i like ITEM_18 ITEM_95"
            print(self._tokenizer(sentence))

    def update_word_embds(self, item_tokens):

        original_embeds = self._generator.model.embed_tokens.weight.data
        #token_embds = llm_model.model.embed_tokens.weight.clone()


        new_embeds = torch.cat([original_embeds, item_tokens], dim=0)


        self._generator.model.embed_tokens = nn.Embedding(new_embeds.size(0), new_embeds.size(1))
        self._generator.model.embed_tokens.weight.data.copy_(new_embeds)


    def load_default_template(self) -> str:
        if self.is_mask_lm:
            mask_token = self._tokenizer.mask_token
            template = f"{{sentence_1}} {{prompt}} {mask_token} ."
        else:
            # Template for left-to-right LMs like GPT-2
            template = "{sentence_1} {prompt}"
        return template

    def forward(
            self,
            pos_sample_prompt_pre: List[str],
            pos_sample_prompt_post: List[str],
            top_k_name: List[str],
            truth_score_prompt: List[str],
            neg_score_prompt: List[str],
            to_tensor: bool,
            mode: str,
            # user: List[int],
    ) -> Tuple[Union[List[float], torch.Tensor], Dict[str, Any]]:
        '''

        :param source_texts: states
        :param class_labels: actions
        :param output_states: state_hidden
        :param to_tensor:
        :param mode:
        :param user:
        :return:
        '''

        assert mode in ["train", "infer"]
        # print(source_texts)
        if mode == "train":
            self._counter += 1

        batch_size = len(pos_sample_prompt_pre)
        rewards: List[torch.Tensor] = []
        input_rewards: Dict[str, List[float]] = defaultdict(list)
        quantities_to_log: Dict[str, List[torch.Tensor]] = defaultdict(list)
        # pos sample
        pos_sample_prompt = [pos1 + pos2 + pos3 for pos1, pos2, pos3  in zip(pos_sample_prompt_pre, top_k_name, pos_sample_prompt_post)]
        #print(pos_sample_prompt)
        pos_sample_logits = self._get_pos_sample_logits(pos_sample_prompt)


        class_probs = torch.softmax(pos_sample_logits[:, self.verbalizer_ids], -1)


        return class_probs

    # Adapted from
    # https://huggingface.co/docs/transformers/v4.21.1/en/task_summary#masked-language-modeling
    def _get_mask_token_index(self, input_ids: torch.Tensor) -> np.ndarray:
        mask_token_index = torch.where(
            input_ids == self._tokenizer.mask_token_id)[1]
        return mask_token_index

    def ensure_exactly_one_mask_token(
            self,
            model_inputs: Dict[str, torch.Tensor]
    ) -> None:
        for input_ids in model_inputs["input_ids"]:
            masked_index = self._get_mask_token_index(input_ids)
            numel = np.prod(masked_index.shape)
            assert numel == 1



    def _get_pos_sample_logits(
            self,
            texts: List[str],
    ) -> torch.Tensor:
        # for MLM, add mask token
        batch_size = len(texts)
        #print(texts)
        encoded_inputs = self._tokenizer(texts, padding='longest', max_length=250,
                                         truncation=True, return_tensors="pt",
                                         add_special_tokens=True).to(self.device)
        labels = encoded_inputs['input_ids'].clone()
        #print(labels)
        labels[encoded_inputs['attention_mask'] == 0] = -100
        encoded_inputs.pop("token_type_ids", None)
        if self.is_mask_lm:
            # self.ensure_exactly_one_mask_token(encoded_inputs) TODO
            token_logits = self._generator(**encoded_inputs.to(self.device)).logits
            mask_token_indices = \
                self._get_mask_token_index(encoded_inputs['input_ids'])
            out_logits = token_logits[range(batch_size), mask_token_indices, :]
        else:
            token_logits = self._generator(**encoded_inputs).logits
            # print(token_logits.shape)
            input_lengths = encoded_inputs['attention_mask'].sum(dim=1)
            #print(input_lengths)
            out_logits = token_logits[range(batch_size), input_lengths - 1, :]
            # print(out_logits.shape)


        return out_logits

    def _convert_tokens_to_string(self, tokens: List[List[str]]) -> List[str]:
        return [self._tokenizer.convert_tokens_to_string(s)
                for s in tokens]

    def _format_prompts(
            self,
            source_strs: List[str],
            prompt_strs: List[str],
    ) -> List[str]:
        return [self.template.format(sentence_1=s_1, prompt=p)
                for s_1, p in zip(source_strs, prompt_strs)]


class SASRec(nn.Module):
    def __init__(self, hidden_size, item_num, state_size, dropout, device, num_heads=1):
        super(SASRec, self).__init__()
        self.state_size = state_size
        self.hidden_size = hidden_size
        self.item_num = int(item_num)
        self.dropout = nn.Dropout(dropout)
        self.device = device
        self.item_embeddings = nn.Embedding(
            num_embeddings=item_num + 1,
            embedding_dim=hidden_size,
        )
        nn.init.normal_(self.item_embeddings.weight, 0, 0.01)
        self.positional_embeddings = nn.Embedding(
            num_embeddings=state_size,
            embedding_dim=hidden_size
        )
        # emb_dropout is added
        self.emb_dropout = nn.Dropout(dropout)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.ln_3 = nn.LayerNorm(hidden_size)
        self.mh_attn = MultiHeadAttention(hidden_size, hidden_size, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size, hidden_size, dropout)
        self.s_fc = nn.Linear(hidden_size, item_num)

    def forward(self, states, len_states):
        inputs_emb = self.item_embeddings(states) * self.item_embeddings.embedding_dim ** 0.5
        inputs_emb += self.positional_embeddings(torch.arange(self.state_size).to(self.device))
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(states, self.item_num).float().unsqueeze(-1).to(self.device)
        seq *= mask
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        state_hidden = extract_axis_1(ff_out, len_states - 1)
        supervised_output = self.s_fc(state_hidden).squeeze()
        return supervised_output

    def forward_eval(self, states, len_states):
        inputs_emb = self.item_embeddings(states) * self.item_embeddings.embedding_dim ** 0.5
        inputs_emb += self.positional_embeddings(torch.arange(self.state_size).to(self.device))
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(states, self.item_num).float().unsqueeze(-1).to(self.device)
        seq *= mask
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        state_hidden = extract_axis_1(ff_out, len_states - 1)
        supervised_output = self.s_fc(state_hidden).squeeze()
        return supervised_output


class RMDistill(nn.Module):
    def __init__(self, args, item_num, state_size, item_name, device, item_tokens):
        super(RMDistill, self).__init__()
        self.item_name = item_name  # .to(device)
        self.sasRec = SASRec(
            hidden_size=args.hidden_factor,
            item_num=item_num,
            state_size=state_size,
            dropout=args.dropout_rate,
            device=device
        )
        self.llm_model = Prompted4Dist(config.task_lm, config.is_mask_lm,
                                      config.compute_zscore,
                                      config.incorrect_coeff,
                                      config.correct_coeff,
                                       item_num,
                                       item_tokens
                                      )
        self.sas_result = []
        #self.llm_fc1 = nn.Linear(len(_tokenizer), args.hidden_factor)
        #self.ln_llm = nn.LayerNorm(args.hidden_factor)
        #self.relu = nn.ReLU()
        #self.llm_fc = nn.Linear(args.hidden_factor, item_num)
        self.sample_state = []
        self.sample_pre = []


    def forward(self, state, len_state,
                next_state, len_next_state,
                pos_sample_prompt_pre, pos_sample_prompt_post,
                truth_score_prompt, neg_score_prompt
                , action, action_name, is_done):
        # acc_reward = torch.where(is_buy > 0, reward_buy, reward_click).to(device)
        supervised_out = self.sasRec(
            state,
            len_state,
        )
        #top_k = torch.argsort(supervised_out, dim=-1)[:, -k:]
        top_k = torch.argsort(supervised_out, dim=-1)[:, -(k+22):-22]

        top_k_list = top_k.tolist()
        # print(top_k.shape, top_k)
        self.sas_result.append(top_k_list)
        # top_k_name = self.item_name[top_k]
        top_k_name = [', '.join(batch) + ']. '
                      for batch in
                      [[self.llm_model.verbalizers[j + 1] + ' ITEM_{}'.format(i) for j, i in enumerate(top_k_batch)]
                       for top_k_batch in top_k_list]
                      ]
        '''top_k_name = [ ', '.join( batch) + ']. '
            for batch in [[self.llm_model.verbalizers[k+1] + ' ITEM_{}'.format(i) for k, i in enumerate(top_k_batch)] for top_k_batch in top_k_list]
        ]'''
        #print(top_k_name)
        class_probs = self.llm_model(pos_sample_prompt_pre, pos_sample_prompt_post, top_k_name,
                                             truth_score_prompt, neg_score_prompt,
                                             True, args.mode)
        # top_k = top_k * class_probs
        # supervised_out[top_k] = supervised_out[top_k] + class_probs[:,1:]

        # print(action, action.shape)
        actions_expanded = action.unsqueeze(-1)

        # print(top_k)
        action_in_top_k = (top_k == actions_expanded)
        #print(action_in_top_k, action_in_top_k.shape)
        #bz, 5 * 5,1 - > bz, 1
        #print(action_in_top_k * torch.arange(1, top_k.shape[1] + 1).to(action.device))
        class_labels = (action_in_top_k * torch.arange(1, top_k.shape[1] + 1).to(action.device)).max(dim=-1)[0]
        #print(class_labels)
        # class_labels = torch.where(action_in_top_k.any(dim=-1, keepdim=True), positions, torch.zeros_like(positions))

        max_prob_indices = torch.argmax(class_probs[:, 1:],
                                        dim=1)  # Get the indices of the maximum values along the n dimension
        print(max_prob_indices)
        selected_predictions = top_k[torch.arange(
            top_k.shape[0]), max_prob_indices]  # Use these indices to select the corresponding values in top_k
        self.sample_state.extend(state.tolist())
        self.sample_pre.extend(selected_predictions.tolist())
        #output = self.llm_fc(self.relu(self.ln_llm(self.llm_fc1(logits))))

        return class_probs

def load_item_embd(bs, path, task_lm, device):
    item_tokens = []
    #bs = 158
    if task_lm=='mistral':
        for index in range(bs):
            if bs == 316:
                batch_item_tokens = torch.load(path + 'items_normal_200_{}.pth'.format(index))

            else:
                batch_item_tokens = torch.load(path + 'items_float16_300_{}.pth'.format(index))
            item_tokens.append(batch_item_tokens)
    else:
        for index in range(bs):
                batch_item_tokens = torch.load(path + 'items_fp16_150_{}.pth'.format(index))
                item_tokens.append(batch_item_tokens)

    item_token = torch.cat(item_tokens, dim=0).to(device)  # Concatenate along the second dimension
    print(item_token.shape,item_token.dtype)
    #item_token = item_token.to(dtype=torch.float16)
    #print(item_token.shape, item_token,item_token.dtype)
    return item_token

class Args:
    dataset = 'Industry'  # rc15, lfm,lfm1w，album1，album，track
    eval_iter = 5000 if dataset == 'rc15' else 20000 if dataset == 'lfm1w' else 100
    item_num = 352602
    epochs = 1
    resume = False
    resume_path = 'artifacts/external_home/{}/DT4Rec/{}_artifacts/models/sasrec_sqn0.00.00.0_910000iter.pth'.format(
        getpass.getuser(), dataset)
    resume_iter = 910000
    resume_epoch = 30
    batch_size = 20
    hidden_factor = 64
    dropout_rate = 0.1
    models_path = 'artifacts/models/'
    results_to_file = False
    discount = 0.5
    sqn_weights = torch.Tensor([0, 0, 0])

    mode = 'train'
    model_type = 'causal_mask'  # help="causal_mask,sequence_calssification"
    task_type = 'CAUSAL_LM'  # help="['SEQ_CLS','TOKEN_CLS','CAUSAL_LM', 'SEQ_2_SEQ_LM']"
    input_type = 'name'  # help="['id','name']"


if __name__ == '__main__':


    args = Args()

    verbalizers = ['others', "First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth",
                   "Tenth",
                   "Eleventh", "Twelfth", "Thirteenth", "Fourteenth", "Fifteenth", "Sixteenth", "Seventeenth",
                   "Eighteenth", "Nineteenth", "Twentieth"]
    verbalizers_10 = ['others', "First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth",
                      "Tenth"]
    # verbalizers_10 = ['0', "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
    #verbalizers_5 = ['None', "First", "Second", "third", "▁fourth", "▁fifth"]
    verbalizers_5 = ['None', "a", "b", "c", "d", "e"]

    #verbalizers_10 = ['None', "one", "two", "three", "four", "five",'six', "_seven", "_eigh t", "_nine", "_ten",]
    verbalizers_10 = ['None', "First", "Second", "third", "▁fourth", "▁fifth", '_sixth', "_seven", "_eigh t", "_nine", "_ten",]

    verbalizers_20 = ['None', "First", "Second", "third", "▁fourth", "▁fifth",'_sixth', "_seven", "_eigh t", "_nine", "_ten", "_eleven",
                      '_twelve', "First", "Second", "third", "▁fourth", "▁fifth", 'None', "First", "Second", "third", "▁fourth", "▁fifth",]
    verbalizers_50 = ['None', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
                      'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', ]
        ##Please use lowercase letters from a-y to represent the 1st to 26th, and uppercase letters from A-X to represent the 27th to 50th.
    cardinal = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
                "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen",
                "Sixteen", "Seventeen", "Eighteen", "Nineteen", "Twenty", "Twenty-one",
                "Twenty-two", "Twenty-three", "Twenty-four", "Twenty-five", "Twenty-six",
                "Twenty-seven", "Twenty-eight", "Twenty-nine", "Thirty", "Thirty-one",
                "Thirty-two", "Thirty-three", "Thirty-four", "Thirty-five", "Thirty-six",
                "Thirty-seven", "Thirty-eight", "Thirty-nine", "Forty", "Forty-one",
                "Forty-two", "Forty-three", "Forty-four", "Forty-five", "Forty-six",
                "Forty-seven", "Forty-eight", "Forty-nine", "Fifty"]

    ordinal = ["Zeroth", "First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth",
               "Ninth", "Tenth", "Eleventh", "Twelfth", "Thirteenth", "Fourteenth", "Fifteenth",
               "Sixteenth", "Seventeenth", "Eighteenth", "Nineteenth", "Twentieth", "Twenty-first",
               "Twenty-second", "Twenty-third", "Twenty-fourth", "Twenty-fifth", "Twenty-sixth",
               "Twenty-seventh", "Twenty-eighth", "Twenty-ninth", "Thirtieth", "Thirty-first",
               "Thirty-second", "Thirty-third", "Thirty-fourth", "Thirty-fifth", "Thirty-sixth",
               "Thirty-seventh", "Thirty-eighth", "Thirty-ninth", "Fortieth", "Forty-first",
               "Forty-second", "Forty-third", "Forty-fourth", "Forty-fifth", "Forty-sixth",
               "Forty-seventh", "Forty-eighth", "Forty-ninth", "Fiftieth"]


    k = 5
    scores_5 = torch.FloatTensor([0, 1, 2, 3, 4, 5])

    SUPPORTED_LEFT_TO_RIGHT_LMS = ['distilgpt2', 'gpt2', 'gpt2-medium',
                                   'gpt2-large', 'gpt2-xl', 'falcon7b', 'llama2', 'gpt2-pretrain',
                                   'gpt2-large', 'gpt2-xl', 'llama2', 'llama2-13b',
                                   'mistral']
    SUPPORTED_MASK_LMS = ['distilroberta-base', 'roberta-base', 'roberta-large']
    delta = 1
    times = 1

    if os.environ.get('WANDB_API_KEY'): wandb.login(key=os.environ['WANDB_API_KEY'])
    wandb.init(project="RM_dist_item_token",
               entity=os.environ.get("WANDB_ENTITY", "jojie"),
               name='RM_Sample_distill_item_token{}_{}'.format(config.task_lm, args.dataset)
               )
    # Network parameters

    # device = set_device()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('Using {} For Training'.format(torch.cuda.get_device_name(0)))
    checkpoint_step = 5000
    # llama2 5000
    # mistral
    lora_apply_dir = 'artifacts/models/{}/item_token/{}/checkpoints{}'.format(args.dataset, config.task_lm, checkpoint_step)

    item_data = pd.read_csv('data/external/{}/item_data.csv'.format(args.dataset))
    item_data_name = pd.read_pickle('data/external/{}/item_metadata.pkl'.format(args.dataset))
    item_data_name['track_name'] = item_data_name['track_name'].fillna('none_name')
    print(item_data_name)
    item_name_dict = item_data_name['track_name'].tolist()

    user_num = 0
    item_num = len(item_data)
    state_size = 10
    print('dataset is:{},'.format(args.dataset,))

    train_data = Dataset_RM_Sample_distill_token(
        'data/external/{}/{}_{}_data_sequence{}_id_title.json'.format(
            args.dataset, args.dataset, args.mode, state_size, ),
        args.mode, item_data_name, sample_num='item_token', k=k)
    # 316, 158_float16; llama 158
    item_tokens = load_item_embd(158,
                                 'artifacts/models/{}/token_inversion/{}/'.format(
                                     args.dataset, config.task_lm, ), config.task_lm, device)

    RMDistill_model = RMDistill(args, item_num, state_size, item_name_dict, device,  item_tokens)
    print(RMDistill_model)

    RMDistill_model.eval()
    RMDistill_model.cuda()

    # Start training loop
    epoch_times = []
    total_step = 0
    load_path_target_QN = args.models_path + 'SASRec/sasrec4000iter.pth'

    print('pretrained path:{}'.format(load_path_target_QN))
    ckpt_target = torch.load(load_path_target_QN)
    for layer_name in ckpt_target.keys():
        print(layer_name)
    RMDistill_model.sasRec.load_state_dict(ckpt_target, strict=False)

    total_step = checkpoint_step
    if args.resume:
        start = args.resume_epoch
        ckpt = torch.load(args.resume_path)
        state_dict_ = {}
        for key, value in ckpt.items():
            state_dict_[key[7:]] = value
        # sqn.load_state_dict(state_dict_)
        sqn.load_state_dict(ckpt)
        total_step = args.resume_iter
    else:
        start = 0
    reward_max = []
    for epoch in range(start, args.epochs):

        start_time = time.time()
        avg_loss = 0.
        counter = 0

        train_loader = DataLoader(train_data, batch_size=args.batch_size,
                                  shuffle=False)  # Use your preferred batch size

        for idx, batch in enumerate(train_loader):

            print(idx)
            if idx<-1:
                pass
            else:
                state = batch['state']
                len_state = batch['len_state']
                next_state = batch['next_state']
                len_next_state = batch['len_next_state']
                truth_score_prompt = batch['truth_score_prompt']
                neg_score_prompt = batch['neg_score_prompt']
                pos_sample_prompt_pre = batch['pos_sample_prompt_pre']
                pos_sample_prompt_post = batch['pos_sample_prompt_post']
                action = batch['action']
                action_name = batch['action_name']
                is_done = batch['is_done']
                state = torch.stack(state, dim=-1).long()
                next_state = torch.stack(next_state, dim=-1).long()
                # print(action_name)

                counter += 1

                _ = RMDistill_model(
                    state.to(device).long(),
                    len_state.to(device).long(),
                    next_state.to(device),
                    len_next_state.to(device),
                    pos_sample_prompt_pre,
                    pos_sample_prompt_post,
                    truth_score_prompt,
                    neg_score_prompt,
                    action.to(device),
                    action_name,
                    is_done.to(device),
                )

        current_time = time.time()
        print('Epoch {}/{} Done'.format(epoch, args.epochs))
        print('Total Time Elapsed: {} seconds'.format(str(current_time - start_time)))

        df = pd.DataFrame({
            'state': RMDistill_model.sample_state,
            'predict': RMDistill_model.sample_pre
        })
        df.to_csv('artifacts/models/{}/item_token/{}/pos_sample_top{}_{}_{}_{}.csv'.format(args.dataset, config.task_lm, k, args.dataset,
                                                                           config.task_lm, checkpoint_step))

