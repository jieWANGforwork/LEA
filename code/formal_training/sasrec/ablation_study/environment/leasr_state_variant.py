import os

import torch

os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('LEA_CUDA_VISIBLE_DEVICES', '0'))
import sys
torch.set_printoptions(precision=10)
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
from dataset import *
from utils import *
from torch.utils.data import TensorDataset, DataLoader
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Union, Any
from collections import defaultdict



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
            target_modules=['q_proj','k_proj', 'v_proj', ],
            lora_dropout=0.05,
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

class ScoreLayer1(nn.Module):
    def __init__(
            self,
            model_config,
            item_num
    ):
        super(ScoreLayer1, self).__init__()
        self.decoder = nn.Linear(model_config.hidden_size, model_config.hidden_size, bias=False)

    def forward(self, out_logits):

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
            item_tokens=None,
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
                pass
                model_config = AutoConfig.from_pretrained(config.model_name,  # config.custom_cache_dir,
                                                          trust_remote_code=True, )
                model_config.pad_token_id = model_config.eos_token_id
                model_config.use_cache = False
                '''self._tokenizer = AutoTokenizer.from_pretrained(config.model_name,  # config.custom_cache_dir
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
                #self._generator = prepare_model_for_int8_training(self._generator)
                #self._generator = prepare_model_for_kbit_training(self._generator)

                self._generator = load_adapter(self._generator, lora_apply_dir=lora_apply_dir, args=args)'''


        #self.update_tokenizer(item_num)

        self.compute_zscore = compute_zscore
        self.incorrect_coeff = incorrect_coeff
        self.correct_coeff = correct_coeff
        self._counter = 0
        self.score_head = ScoreLayer(model_config)
        self.score_head1 = ScoreLayer1(model_config, item_num)
        self.model_config = model_config
        #self.item_tokens = item_tokens.transpose(1,0)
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
            state,
            batch_sample=None,
            to_tensor=None,
            mode='train',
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

        state = self._get_state(state)


        return state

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
    #@torch.no_grad()
    def _get_state(self, state):
        state = self.score_head1(state)

        return state
    @torch.no_grad()
    def _get_pos_sample_logits(
            self,
            texts: List[str],
            batch_sample,
    ) -> torch.Tensor:
        # for MLM, add mask token
        batch_size = len(texts)
        # print(texts)
        encoded_inputs = self._tokenizer(texts, padding='longest', max_length=250,
                                         truncation=True, return_tensors="pt",
                                         add_special_tokens=True).to(self.device)
        # print(encoded_inputs)
        labels = encoded_inputs['input_ids'].clone()
        # print(labels)
        labels[encoded_inputs['attention_mask'] == 0] = -100
        encoded_inputs.pop("token_type_ids", None)

        if self.is_mask_lm:
            # self.ensure_exactly_one_mask_token(encoded_inputs) TODO
            token_logits = self._generator(**encoded_inputs.to(self.device)).logits
            mask_token_indices = \
                self._get_mask_token_index(encoded_inputs['input_ids'])
            out_logits = token_logits[range(batch_size), mask_token_indices, :]
        else:
            # token_logits = self._generator(**encoded_inputs).logits
            hidden_states = self._generator(**encoded_inputs, output_hidden_states=True).hidden_states
            token_logits = hidden_states[-1]
            # print(token_logits.shape)
            input_lengths = encoded_inputs['attention_mask'].sum(dim=1)
            # print(input_lengths)
            if config.task_lm == 'mistral':
                out_logits = token_logits[:, - 1, :]
            else:
                out_logits = token_logits[range(batch_size), input_lengths - 1, :]
            #out_logits = self.score_head1(out_logits)
            #out_logits = torch.mm(out_logits, self.item_tokens)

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

class ValueHeadsModuleFn(nn.Module):
    def __init__(self,  llm_hidden_size):
        super().__init__()
        self.action_heads_op = torch.nn.Sequential(
            torch.nn.Linear(llm_hidden_size, 1024),
            torch.nn.Sigmoid(),
            torch.nn.Linear(1024, 1024),
            torch.nn.Sigmoid(),
            torch.nn.Linear(1024, 1)
        )

    def forward(self, state, **kwargs):

        actions_score = self.action_heads_op(state)
        return actions_score

class ActionHeadsModuleFn(nn.Module):
    def __init__(self,  llm_hidden_size, action_space_size):
        super().__init__()
        self._action_space_size = action_space_size
        self.action_heads_op = torch.nn.Sequential(
            torch.nn.Linear(llm_hidden_size, 1024),
            torch.nn.Sigmoid(),
            torch.nn.Linear(1024, 1024),
            torch.nn.Sigmoid(),
            torch.nn.Linear(1024, self._action_space_size)
        )

    def forward(self, state, **kwargs):

        actions_score = self.action_heads_op(state)
        return actions_score

class SASRecSQN(nn.Module):
    def __init__(self, hidden_size, item_num, state_size, dropout, discount, device, num_heads=1):
        super(SASRecSQN, self).__init__()

        self.state_size = state_size
        self.hidden_size = hidden_size
        self.item_num = int(item_num)
        self.dropout = nn.Dropout(dropout)
        self.discount = discount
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
        nn.init.normal_(self.positional_embeddings.weight, 0, 0.01)

        # Supervised Head Layers
        self.emb_dropout = nn.Dropout(dropout)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.ln_3 = nn.LayerNorm(hidden_size)
        self.mh_attn = MultiHeadAttention(hidden_size, hidden_size, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size, hidden_size, dropout)

        # Supervised Head Layers
        #self.s_fc = nn.Linear(hidden_size+4096, item_num)
        self.s_fc = nn.Linear(hidden_size, item_num)
        #self.s_fc = ActionHeadsModuleFn(hidden_size, item_num)

        # Double Q Learning Head Layers
        self.dqn_fc1 = nn.Linear(self.hidden_size+4096, self.item_num)
        #self.dqn_fc1 = nn.Linear(4096, self.item_num)
        #self.dqn_fc1 = nn.Linear(hidden_size, self.item_num)

        #self.dqn_fc1 = self.s_fc
        #self.dqn_fc1 = ActionHeadsModuleFn(hidden_size, item_num)

    def forward(self, states, len_states, actions, q_rewards, acc_target_Qs, acc_target_Qs_s, is_done, llm_states):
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
        state_hidden = extract_axis_1(ff_out, len_states - 1).squeeze()
        #state_hidden1 = torch.cat([state_hidden, llm_states], dim=1)
        supervised_output = self.s_fc(state_hidden)

        # Double Q Learning Head
        state_hidden = torch.cat([state_hidden, llm_states], dim=1)
        acc_q_learning_outputs = self.dqn_fc1(state_hidden)
        acc_q_values = acc_q_learning_outputs.squeeze()[
            torch.arange(acc_q_learning_outputs.shape[0]), actions]
        for index in range(acc_target_Qs.shape[0]):
            if is_done[index]:
                acc_target_Qs[index] = torch.zeros([1, self.item_num])
        acc_max_actions = torch.argmax(acc_target_Qs_s, dim=-1)
        next_state_acc_q_values = acc_target_Qs.squeeze()[
            torch.arange(acc_target_Qs.shape[0]), acc_max_actions.squeeze()]

        acc_targets = q_rewards + (self.discount * next_state_acc_q_values)
        acc_q_loss = torch.square(acc_targets.detach() - acc_q_values) * 0.5  # loss
        acc_q_loss = acc_q_loss.mean()
        # Calculate cross entropy loss
        q_indexed = acc_q_learning_outputs.gather(1, actions.unsqueeze(1)).detach()
        # celoss = torch.mul(q_indexed.squeeze(), F.cross_entropy(supervised_output, actions, reduction='none'))
        # supervised_output = supervised_output * acc_q_learning_outputs_detached

        return supervised_output, acc_q_loss, q_indexed

    def forward_neg_sample(self, states, len_states, actions, q_rewards, acc_target_Qs, acc_target_Qs_s, is_done):
        # Double Q Learning Head
        acc_q_learning_outputs = self.dqn_fc1(states)
        '''acc_q_values = acc_q_learning_outputs.squeeze()[
            torch.arange(acc_q_learning_outputs.shape[0]), actions]'''
        acc_q_values = acc_q_learning_outputs.squeeze().gather(1, actions)
        for index in range(acc_target_Qs.shape[0]):
            if is_done[index]:
                acc_target_Qs[index] = torch.zeros([1, self.item_num])
        acc_max_actions = torch.argmax(acc_target_Qs_s, dim=-1)
        # print(acc_max_actions.shape, acc_target_Qs.squeeze().shape, acc_target_Qs.shape[0],)

        next_state_acc_q_values = acc_target_Qs.squeeze()[
            torch.arange(acc_target_Qs.shape[0]), acc_max_actions.squeeze()].unsqueeze(1)
        # print(q_rewards.shape, next_state_acc_q_values.shape)
        acc_targets = q_rewards + (self.discount * next_state_acc_q_values)
        acc_q_loss = torch.square(acc_targets.detach() - acc_q_values) * 0.5
        acc_q_loss = acc_q_loss.mean()
        q_indexed = acc_q_learning_outputs.gather(1, actions).detach()
        return acc_q_loss, q_indexed

    def forward_action_sample(self, states, len_states, actions, q_rewards, acc_target_Qs, acc_target_Qs_s, is_done):
        # Double Q Learning Head
        acc_q_learning_outputs = self.dqn_fc1(states)
        acc_q_values = acc_q_learning_outputs.squeeze()[
            torch.arange(acc_q_learning_outputs.shape[0]), actions]
        for index in range(acc_target_Qs.shape[0]):
            if is_done[index]:
                acc_target_Qs[index] = torch.zeros([1, self.item_num])
        acc_max_actions = torch.argmax(acc_target_Qs_s, dim=-1)
        next_state_acc_q_values = acc_target_Qs.squeeze()[
            torch.arange(acc_target_Qs.shape[0]), acc_max_actions.squeeze()]

        acc_targets = q_rewards + (self.discount * next_state_acc_q_values)
        acc_q_loss = torch.square(acc_targets.detach() - acc_q_values) * 0.5  # loss
        acc_q_loss = acc_q_loss.mean()

        return acc_q_loss

    def forward_state_sample(self, states, len_states, actions, q_rewards, acc_target_Qs, acc_target_Qs_s, is_done):
        supervised_output = self.s_fc(states)

        return supervised_output

    def forward_next_states(self, next_states, len_next_states, llm_next_states):
        next_states_emb = self.item_embeddings(next_states) * self.item_embeddings.embedding_dim ** 0.5
        next_states_emb += self.positional_embeddings(torch.arange(self.state_size).to(self.device))
        seq = self.emb_dropout(next_states_emb)
        mask = torch.ne(next_states, self.item_num).float().unsqueeze(-1).to(self.device)
        seq *= mask
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        next_state_hidden = extract_axis_1(ff_out, len_next_states - 1).squeeze()
        next_state_hidden = torch.cat([next_state_hidden, llm_next_states], dim=1)
        acc_q_values_next = self.dqn_fc1(next_state_hidden)

        return acc_q_values_next

    def forward_eval(self, states, len_states, llm_states):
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
        state_hidden = extract_axis_1(ff_out, len_states - 1).squeeze()
        supervised_output = self.s_fc(state_hidden)
        #supervised_output = torch.softmax(supervised_output, dim=1)
        #state_hidden = torch.cat([state_hidden, llm_states], dim=1)
        #acc_q_learning_outputs = self.dqn_fc1(state_hidden)
        #acc_q_learning_outputs = torch.softmax(acc_q_learning_outputs, dim=1)
        return supervised_output #+ acc_q_learning_outputs
        #return acc_q_learning_outputs


def load_item_embd(bs, path, task_lm, device):
    item_tokens = []
    #bs = 158
    if task_lm=='mistral':
        for index in range(bs):
            if bs == 316:
                batch_item_tokens = torch.load(path + 'items_normal_200_{}.pth'.format(index))

            else:
                batch_item_tokens = torch.load(path + 'items_fp16_500_{}.pth'.format(index))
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
    dataset = 'Industry'
    task_lm = 'mistral'
    eval_iter = 500
    item_num = None
    epochs = 30
    resume = False
    resume_path = None
    resume_iter = 910000
    resume_epoch = 30
    batch_size = 100
    hidden_factor = 4096
    r_pos = 1
    r_neg = 0
    neg = 1
    lr = 0.0001 # 0.001, 0.0005, 0.0001, 0.00005, 0.00001
    dropout_rate = 0.1
    data_path = None
    models_path = 'artifacts/models/'

    results_to_file = False
    discount = 0.5
    clip = 0
    clip_max = 20
    delta = 0.1
    wah = 1
    waq = 1
    main_weights = torch.Tensor([0, 0, 0])
    target_weights = torch.Tensor([1, 0, 0])
    mode = 'train'
    model_type = 'causal_mask'  # help="causal_mask,sequence_calssification"
    task_type = 'CAUSAL_LM'  # help="['SEQ_CLS','TOKEN_CLS','CAUSAL_LM', 'SEQ_2_SEQ_LM']"
    input_type = 'name'  # help="['id','name']"

if __name__ == '__main__':






    args = Args()
    if os.environ.get('WANDB_API_KEY'): wandb.login(key=os.environ['WANDB_API_KEY'])
    wandb.init(project="SA2C",
               entity=os.environ.get("WANDB_ENTITY", "jojie"),
               name='LESIR_LE_scaling_SAS_{}_{}'.format(args.task_lm, args.dataset)
               )
    # Network parameters
    SUPPORTED_LEFT_TO_RIGHT_LMS = ['distilgpt2', 'gpt2', 'gpt2-medium',
                                   'gpt2-large', 'gpt2-xl', 'falcon7b', 'llama2', 'gpt2-pretrain',
                                   'gpt2-large', 'gpt2-xl', 'llama2', 'llama2-13b',
                                   'mistral']
    config = PromptedClassificationRewardConfig
    config.task_lm = 'mistral'  # llama2, falcon7b,mistral
    model_reward = 'mistral'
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
    checkpoint_step = 9000
    # llama2 5000
    # mistral 1000-2500
    lora_apply_dir = 'artifacts/models/{}/generation/item_token/{}/checkpoints{}'.format(args.dataset, config.task_lm,
                                                                               checkpoint_step)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('Using {} For Training'.format(torch.cuda.get_device_name(0)))

    item_data = pd.read_csv(
        'data/external/{}/item_data.csv'.format(args.dataset))
    item_data_name = pd.read_pickle(
        'data/external/{}/item_metadata.pkl'.format(args.dataset))
    # print(item_data_name)
    item_name_dict = item_data_name['track_name'].tolist()
    item_num = len(item_data)
    state_size = 10
    print('dataset is:{}, item nums is: {}, learning rate is:{}, eval_iter is:{} '.format(args.dataset, item_num,
                                                                                          args.lr, args.eval_iter))
    item_token = True
    pos_sample = True
    if item_token:
        min_val = -2
        max_val = 2
        print(min_val, max_val)
    else:
        min_val = -2
        max_val = 2
    if item_token:
        reward_truth = np.load('artifacts/models/{}/item_token/reward_pos_item_token_{}.npy'.format(args.dataset, args.task_lm))
        reward_truth = reward_truth#-5
        reward_truth = reward_truth/10
    else:
        reward_truth = np.load('artifacts/rewards/RM_sample20-9.npy', allow_pickle=True)
        reward_truth = reward_truth - 2
    reward_truth = torch.tensor(reward_truth)
    reward_truth = torch.clamp(reward_truth, min_val, max_val)
    reward_truth = reward_truth.tolist()

    if pos_sample:
        #reward_pos_sample = np.load('artifacts/models/{}/item_token/reward_pos_item_token_{}.npy'.format(args.dataset, args.task_lm))
        reward_pos_sample = np.load('artifacts/models/{}/item_token/reward_pos_item_token_{}.npy'.format(args.dataset, args.task_lm))

        reward_pos_sample = reward_pos_sample#- 5
        reward_pos_sample = reward_pos_sample/10
        reward_pos_sample = torch.tensor(reward_pos_sample)
        reward_pos_sample = torch.clamp(reward_pos_sample, min_val, max_val)
        reward_pos_sample = reward_pos_sample.tolist()

    if item_token:
        reward_neg = np.load('artifacts/models/{}/item_token/reward10_neg_item_token_{}.npy'.format(args.dataset, args.task_lm))
        reward_neg = reward_neg.reshape(-1, 10)
        print(reward_neg.shape)
        reward_neg = reward_neg #- 5
        reward_neg = reward_neg/10
    else:
        reward_neg = np.load('artifacts/rewards/RM-9.npy', allow_pickle=True)
        reward_neg = reward_neg - 2
    reward_neg = torch.tensor(reward_neg)
    reward_neg = torch.clamp(reward_neg, min_val, max_val)
    reward_neg = reward_neg.tolist()



    '''item_tokens = load_item_embd(190,
                                 'artifacts/models/{}/token_inversion/{}/'.format(
                                     args.dataset, args.task_lm, ), args.task_lm, device)'''
    for scale in ['100k']:
        print(scale)
        args.wah = args.delta
        llm_model = Prompted4Dist(config.task_lm, config.is_mask_lm,
                                       config.compute_zscore,
                                       config.incorrect_coeff,
                                       config.correct_coeff,
                                       item_num,
                                       #item_tokens
                                       ).to(device)
        '''for param in llm_model.parameters():
            param.requires_grad = False'''
        print_trainable_parameters(llm_model)
        sasRecSQN1 = SASRecSQN(
            hidden_size=args.hidden_factor,
            item_num=item_num,
            state_size=state_size,
            dropout=args.dropout_rate,
            discount=args.discount,
            device=device
        )

        sasRecSQN2 = SASRecSQN(
            hidden_size=args.hidden_factor,
            item_num=item_num,
            state_size=state_size,
            dropout=args.dropout_rate,
            discount=args.discount,
            device=device
        )
        print(sasRecSQN2, sasRecSQN1)
        criterion = nn.CrossEntropyLoss()
        params1 = list(sasRecSQN1.parameters())
        optimizer1 = torch.optim.Adam(params1, lr=args.lr)

        params2 = list(sasRecSQN2.parameters())
        optimizer2 = torch.optim.Adam(params2, lr=args.lr)

        sasRecSQN1.to(device)
        sasRecSQN2.to(device)

        llm_state_test_path = 'artifacts/states/LLM_State_test_data.pkl'
        if os.path.exists(llm_state_test_path):
            llm_state_test_data = pd.read_pickle(llm_state_test_path)
            llm_states_test = llm_state_test_data['llm_state']
            llm_states_test_tensor = torch.stack([torch.from_numpy(x) for x in llm_states_test])
        else:
            llm_states_test_tensor = None
        test_data = Dataset_sequence_model_ID_State(
            'data/external/{}/{}_{}_data_sequence{}_id_title.json'.format(
                args.dataset, args.dataset, 'test', state_size),
            'test')

        test_loader = DataLoader(test_data, batch_size=500, shuffle=False)


        # Start training loop
        epoch_times = []
        total_step = 0
        best_val_acc = 6.1418
        reward_max = []
        state_list = []
        next_state_list = []
        '''llm_state_data = pd.read_pickle('LLM_state_generation_scaling_{}.pkl'.format(scale))
        llm_states = llm_state_data['llm_state']
        llm_next_states = llm_state_data['llm_next_state']
        print(llm_states)
        print(llm_next_states)
        # Assuming llm_states and llm_next_states are pandas Series with elements as PyTorch tensors
        llm_states_tensor = torch.stack([torch.from_numpy(x) for x in llm_states])#.to(torch.double)
        llm_next_states_tensor = torch.stack([torch.from_numpy(x) for x in llm_next_states])#.to(torch.double)
        print(llm_states_tensor)
        print(llm_next_states_tensor)'''
        if scale == '5k':
            llm_states_tensor =  torch.load('LLM_state_generation_scaling_states_tensor_{}.pt'.format(scale))
            llm_next_states_tensor = torch.load('LLM_state_generation_scaling_next_states_tensor_{}.pt'.format(scale))

        else:

            llm_state_data = pd.read_pickle('LLM_state_generation_scaling_{}.pkl'.format(scale))
            llm_states = llm_state_data['state'].tolist()
            llm_next_states = llm_state_data['next_state'].tolist()
            #print(llm_states)
            #print(llm_next_states)
            # Assuming llm_states and llm_next_states are pandas Series with elements as PyTorch tensors
            llm_states_tensor = torch.stack(llm_states)  # .to(torch.double)
            llm_next_states_tensor = torch.stack(llm_next_states)  # .to(torch.double)
            print(llm_states_tensor.shape, llm_next_states_tensor.shape)
            # Save tensors to disk
            torch.save(llm_states_tensor, 'LLM_state_generation_scaling_states_tensor_{}.pt'.format(scale))
            torch.save(llm_next_states_tensor, 'LLM_state_generation_scaling_next_states_tensor_{}.pt'.format(scale))



        train_data = load_data_negative_sample_reward_State(
            'data/external/{}/{}_{}_data_sequence{}_id_title.json'.format(
                args.dataset, args.dataset, 'train', state_size),
            'train', item_data_name, reward_truth, reward_neg,
            item_token, reward_pos_sample)

        train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False, num_workers=1)
        for epoch in range(0, args.epochs):
            if epoch>5 and epoch%50==0:
                train_data = load_data_negative_sample_reward_State(
                    'data/external/{}/{}_{}_data_sequence{}_id_title.json'.format(
                        args.dataset, args.dataset, 'train', state_size),
                    'train', item_data_name, reward_truth, reward_neg,
                    item_token, reward_pos_sample)

                train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False, num_workers=2)
            sasRecSQN1.train()
            sasRecSQN2.train()
            start_time = time.time()
            avg_loss = 0.
            counter = 0
            for batch_idx, batch in enumerate(train_loader):
                # time.sleep(100)

                state = batch['state']
                len_state = batch['len_state']
                next_state = batch['next_state']
                # next_state = batch['next_state_sample']

                len_next_state = batch['len_next_state']
                action = batch['action']
                action_sample = batch['action_sample']
                action_pos_sample = batch['action_pos_sample']
                is_done = batch['is_done']
                # print(state)
                state = torch.stack(state, dim=-1).long()
                next_state = torch.stack(next_state, dim=-1).long()
                #state_tokens = batch['state_tokens']
                #next_state_tokens = batch['next_state_tokens']
                #llm_state = batch['llm_state']
                #llm_next_state = batch['llm_next_state']
                bz = len(len_state)
                llm_state = llm_states_tensor[batch_idx*args.batch_size:(batch_idx*args.batch_size+bz)].to(device)
                llm_next_state = llm_next_states_tensor[batch_idx*args.batch_size:(batch_idx*args.batch_size+bz)].to(device)
                #print(llm_state)
                #action_sample = torch.stack(action_sample, dim=-1).long()
                #print(action_sample)
                # state_name_sample = batch['state_name_sample']
                '''if epoch>0:
                    negative = []
                    for index in range(state.shape[0]):
                        negative_list = []
                        for i in range(args.neg):
                            neg = np.random.randint(item_num)
                            while neg == action[index]:
                                neg = np.random.randint(item_num)
                            negative_list.append(neg)
                        negative.append(negative_list)
                    action_sample = torch.LongTensor(negative).squeeze()'''


                counter += 1
                pointer = np.random.randint(0, 2)
                if pointer == 0:
                    main_QN = sasRecSQN1
                    target_QN = sasRecSQN2
                    optimizer = optimizer1
                    model_name = 'SASRec SQN 1'
                else:
                    main_QN = sasRecSQN2
                    target_QN = sasRecSQN1
                    optimizer = optimizer2
                    model_name = 'SASRec SQN 2'

                main_QN.zero_grad()
                target_QN.zero_grad()

                reward_q = batch['reward']
                reward_q_sample = batch['reward_sample']
                #reward_q_sample = torch.stack(reward_q_sample, dim=-1).float()
                reward_q_pos_sample = batch['reward_pos_sample']

                #len_next_state = len_next_state.squeeze() - 1
                action_pos_sample = action_pos_sample.squeeze()

                '''reward_pos = torch.ones_like(action).to(device)
                reward_pos.fill_(args.r_pos)
                reward_neg = torch.ones_like(action).to(device)
                reward_neg.fill_(args.r_neg)'''

                # Create a tensor of indices for batch dimension
                '''batch_indices = torch.arange(next_state.shape[0])
                # Create the next_state_pos_sample tensor by cloning next_state
                next_state_pos_sample = next_state.clone()
                # Replace the values at len_next_state indices with action_pos_sample values
                next_state_pos_sample[batch_indices, len_next_state-1] = action_pos_sample
                #print(next_state_pos_sample)
    
                next_state_neg_sample = next_state.clone()
                # Replace the values at len_next_state indices with action_pos_sample values
                next_state_neg_sample[batch_indices, len_next_state-1] = action_sample'''
                # print(next_state_pos_sample)

                '''
                produce state and next state
                '''
                llm_state = llm_model(llm_state)
                llm_next_state = llm_model(llm_next_state)

                acc_target_Qs1 = target_QN.forward_next_states(next_state.to(device),
                                                               len_next_state.to(device),
                                                               llm_next_state)
                acc_target_Qs_selector1 = main_QN.forward_next_states(next_state.to(device),
                                                                      len_next_state.to(device),
                                                                      llm_next_state)

                acc_target_Qs1_sample = target_QN.forward_next_states(state.to(device),
                                                                      len_state.to(device),
                                                                      llm_state)
                acc_target_Qs_selector1_sample = main_QN.forward_next_states(state.to(device),
                                                                             len_state.to(device),
                                                                             llm_state)

                '''acc_target_Qs1_sample = target_QN.forward_next_states(next_state_neg_sample.to(device),
                                                                      len_next_state.to(device))
                acc_target_Qs_selector1_sample = main_QN.forward_next_states(state.to(device), len_state.to(device))'''


                '''acc_target_Qs1_pos_sample = target_QN.forward_next_states(next_state_pos_sample.to(device),
                                                                      len_next_state.to(device))
                acc_target_Qs_selector1_pos_sample = main_QN.forward_next_states(next_state_pos_sample.to(device), len_next_state.to(device))'''

                acc_target_Qs1_pos_sample = target_QN.forward_next_states(state.to(device),
                                                                          len_state.to(device),
                                                                          llm_state)
                acc_target_Qs_selector1_pos_sample = main_QN.forward_next_states(state.to(device),
                                                                                 len_state.to(device),
                                                                                 llm_state)

                supervised_out, acc_q_loss, q_indexed_pos = main_QN(
                    state.to(device).long(),
                    len_state.to(device).long(),
                    action.to(device),
                    reward_q.to(device),
                    acc_target_Qs1.to(device),
                    acc_target_Qs_selector1.to(device),
                    is_done.to(device),
                    llm_state
                )

                supervised_out_pos_sample, acc_q_loss_pos_sample, q_indexed_pos_sample = main_QN(
                    state.to(device).long(),
                    len_state.to(device).long(),
                    action_pos_sample.to(device),
                    reward_q_pos_sample.to(device),
                    acc_target_Qs1_pos_sample.to(device),
                    acc_target_Qs_selector1_pos_sample.to(device),
                    is_done.to(device),
                    llm_state
                )

                _, acc_q_loss_neg_sample, q_indexed_neg = main_QN(
                    state.to(device).long(),
                    len_state.to(device).long(),
                    action_sample.to(device),
                    reward_q_sample.to(device),
                    acc_target_Qs1_sample.to(device),
                    acc_target_Qs_selector1_sample.to(device),
                    is_done.to(device),
                    llm_state
                )
                '''acc_q_loss_neg_sample, q_indexed_neg = main_QN.forward_neg_sample(
                    state.to(device).long(),
                    len_state.to(device).long(),
                    action_sample.to(device),
                    reward_q_sample.to(device),
                    acc_target_Qs1_sample.to(device),
                    acc_target_Qs_selector1_sample.to(device),
                    is_done.to(device)
                )'''

                # truth, pos as neg : q_loss
                _, acc_q_loss_sample_pos, _ = main_QN(
                    state.to(device).long(),
                    len_state.to(device).long(),
                    action_pos_sample.to(device),
                    reward_q_pos_sample.to(device),
                    acc_target_Qs1_sample.to(device),
                    acc_target_Qs_selector1_sample.to(device),
                    is_done.to(device),
                    llm_state
                )
                #tem = torch.cat([q_indexed_neg, q_indexed_pos], dim=1)
                #q_indexed_avg = torch.mean(tem, dim=1)
                #print(tem, q_indexed_avg)
                q_indexed_avg = (q_indexed_neg + q_indexed_pos) / 2
                advantage = q_indexed_pos - q_indexed_avg

                '''q_indexed_avg_pos = (q_indexed_pos_sample + q_indexed_pos) / 2
                advantage_pos = q_indexed_pos - q_indexed_avg_pos'''
                #q_indexed_avg_pos_sample = torch.mean(torch.cat([q_indexed_neg, q_indexed_pos_sample], dim=1), dim=1)
                q_indexed_avg_pos_sample = (q_indexed_neg + q_indexed_pos_sample) / 2
                advantage_pos_sample = q_indexed_pos_sample - q_indexed_avg_pos_sample

                if args.clip >= 0:
                    if item_token:
                        advantage = torch.clamp(advantage, args.clip, args.clip_max)
                        #advantage_pos = torch.clamp(advantage_pos, args.clip, args.clip_max)
                        advantage_pos_sample = torch.clamp(advantage_pos_sample, args.clip, args.clip_max)
                        #pass

                    else:
                        advantage = torch.clamp(advantage, args.clip, args.clip_max)
                        advantage_pos_sample = torch.clamp(advantage_pos_sample, args.clip, args.clip_max)

                # print(advantage)
                supervised_loss = torch.mul(advantage, F.cross_entropy(supervised_out, action.to(device).long(),
                                                                       reduction='none')).mean()

                '''supervised_loss_pos = torch.mul(advantage_pos, F.cross_entropy(supervised_out, action.to(device).long(),
                 reduction='none')).mean()'''
                #
                supervised_loss_pos_sample = torch.mul(advantage_pos_sample, F.cross_entropy(supervised_out_pos_sample, action_pos_sample.to(device).long(),
                                                                       reduction='none')).mean()
                #supervised_loss_pos_sample = criterion(supervised_out, action_pos_sample.to(device).long())
                sqn_loss = (supervised_loss + acc_q_loss + 0.1 * acc_q_loss_neg_sample
                            + args.wah*supervised_loss_pos_sample +  (args.waq*args.delta)*acc_q_loss_pos_sample
                            )

                optimizer.zero_grad()
                sqn_loss.backward()
                optimizer.step()

                total_step += 1

                if total_step % 20 == 0:
                    # print('Model is ', model_name)
                    print('Supervised loss is %.3f, accuracy acc_q_loss is %.4f, supervised_loss_pos_sample loss is: %.4f, accuracy acc_q_loss_pos_sample is %.4f, ' % (
                        supervised_loss.item(), acc_q_loss, acc_q_loss_neg_sample.item(), acc_q_loss_neg_sample, ))
                    print('Epoch {}......Step: {}....... Loss: {}'.format(epoch, total_step, sqn_loss.item()))
                    # sys.stdout.flush()

                if total_step % args.eval_iter == 0:

                    print('Evaluating Main Model')
                    evaluate4LLMStateSAS(test_loader,llm_states_test_tensor, llm_model, main_QN, args, 'val', state_size, item_num, device)
                    main_QN.train()
                    print('Evaluating Target Model')
                    evaluate4LLMStateSAS(test_loader, llm_states_test_tensor, llm_model, target_QN, args, 'val', state_size, item_num, device)
                    target_QN.train()
                    '''if total_step % 1000 == 0:
                        print('hah')
                        save_path_target_QN = args.models_path + 'sasrec_sa2c{}_{}iter.pth'.format(
                            args.target_weights[0],
                            total_step)
                        torch.save(target_QN.state_dict(), save_path_target_QN)
    
                        save_path_main_QN = args.models_path + 'sasrec_sa2c{}_{}iter.pth'.format(
                            args.main_weights[0],
                            total_step)
                        torch.save(main_QN.state_dict(), save_path_main_QN)'''

            # reward_max = torch.cat(reward_max, dim=0)
            # print(reward_max.shape)
            # reward_max = reward_max.cpu()
            # np.save('RM0-10.npy'.format(model_reward), reward_max.numpy())
            current_time = time.time()
            print('Epoch {}/{} Done'.format(epoch, args.epochs))
            print('Total Time Elapsed: {} seconds'.format(str(current_time - start_time)))
            epoch_times.append(current_time - start_time)
        del llm_states_tensor
        del llm_next_states_tensor
        del llm_states
        del llm_next_states
        del llm_state_test_data
        del llm_states_test_tensor
        del llm_states_test
    print('Total Training Time: {} seconds'.format(str(sum(epoch_times))))
    sys.stdout.close()
