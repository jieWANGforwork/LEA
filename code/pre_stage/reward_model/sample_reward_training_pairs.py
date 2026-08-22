
import os
import torch

torch.autograd.set_detect_anomaly(True)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('LEA_CUDA_VISIBLE_DEVICES', '0'))
import sys

#sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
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
    print(name_required)


def load_adapter(model, lora_apply_dir=None, lora_config=None, ddp=None, args=None):
    if config.task_lm == 'llama2': #16,32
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
            target_modules=['q_proj', 'k_proj','v_proj', ],
            lora_dropout=0.05,
            bias="none",
            task_type=args.task_type,
            # modules_to_save=["score"],
        )

    ''' lora_config = LoraConfig(
            r=64,
            lora_alpha=16,
            target_modules=['q_proj', 'v_proj', ],
            lora_dropout=0.1,
            bias="none",
            task_type=args.task_type,
            # modules_to_save=["score"],
        )'''
    '''['q_proj',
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

def cosine_similarity(output, item_tokens):
    '''output: bz, 4096
       item_tokens: bz, 4096
       bz, bz
    '''
    output = l2norm(output, dim=-1)
    item_tokens = l2norm(item_tokens, dim=-1)
    cos_sims = torch.mm(output, item_tokens.transpose(1, 0))  # Batch matrix multiplication
    #cos_sims = cos_sims.squeeze(1)  # Reshape to bz, bz
    return cos_sims

def l2norm(X, dim, eps=1e-12):
    """L2-normalize columns of X
    """
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps
    X = torch.div(X, norm)
    #print(X.shape)
    return X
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
                                                                       )
                print('loading succesfully...')
                print(self._generator)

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
                self._tokenizer.padding_side = 'right'

                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=False,
                    bnb_4bit_compute_type=torch.bfloat16
                )
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    #llm_int8_threshold=6.0,
                    #llm_int8_has_fp16_weight=False,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                ),
                self._generator = AutoModelForCausalLM.from_pretrained(config.model_name,
                                                                       cache_dir=config.custom_cache_dir,
                                                                       config=model_config,
                                                                       #quantization_config=bnb_config,
                                                                       #load_in_4bit=True,
                                                                       #torch_dtype=torch.bfloat16,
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
        self.model_config = model_config
        self.score_head = ScoreLayer(model_config)



    def update_tokenizer(self, item_num):
            len_token = len(self._tokenizer)
            #tokenizer_json = load_json('artifacts/models/llm/llama2/tokenizer.json')
            #special_tokens_map_json = load_json('artifacts/models/llm/llama2//special_tokens_map.json')
            new_token_index = []
            new_tokens = []
            # print(tokenizer_json)
            for i in range(item_num):
                token = 'ITEM_{}'.format(str(i))
                #tokenizer_json['model']['vocab'][token] = len_token + i
                #special_tokens_map_json['additional_special_tokens'].append(token)
                new_tokens.append(token)
                new_token_index.append(len_token + i)
            self._tokenizer.add_tokens(new_tokens)

            #print(len(tokenizer_json['model']["vocab"]))

            #save_json(tokenizer_json, 'artifacts/models/llm/llama2/tokenizer.json')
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
        for param in self._generator.model.embed_tokens.parameters():
            param.requires_grad = False
        self._generator.model.embed_tokens.weight.data.copy_(new_embeds)

    def forward(
            self,
            his_prompt,
            truth_score_prompt: List[str],
            neg_score_prompt: List[str],
            batch_sample,
            mode: str,
            total_step,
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

        ''' # pos sample

        pos_sample_logits, batch_sample_tokens_embeds = self._get_pos_sample_logits(his_prompt, batch_sample)
        # print(pos_sample_logits, batch_sample_tokens_embeds)
        pos_sample_batch_score = cosine_similarity(pos_sample_logits, batch_sample_tokens_embeds)

        '''
        # RM
        _, all_logits_score = self._get_logits(truth_score_prompt)
        _, all_logits_sample_score = self._get_logits(neg_score_prompt)
        score_diffs = all_logits_score - all_logits_sample_score
        # print(source_texts, source_texts_sample, all_logits_score, all_logits_sample_score)
        # print(score_diffs.shape, score_diffs, all_logits_score, all_logits_sample_score)
        # loss = -torch.log(torch.sigmoid(score_diffs) + 1e-10).mean()




        return score_diffs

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

    def _get_logits(
            self,
            texts: List[str]
    ) -> torch.Tensor:
        # for MLM, add mask token
        batch_size = len(texts)
        encoded_inputs = self._tokenizer(texts, padding='longest', max_length=150,
                                         truncation=True, return_tensors="pt",
                                         add_special_tokens=True).to(self.device)

        encoded_inputs.pop("token_type_ids", None)
        #print(encoded_inputs)
        if self.is_mask_lm:
            # self.ensure_exactly_one_mask_token(encoded_inputs) TODO
            token_logits = self._generator(**encoded_inputs.to(self.device)).logits
            mask_token_indices = \
                self._get_mask_token_index(encoded_inputs['input_ids'])
            out_logits = token_logits[range(batch_size), mask_token_indices, :]
        else:
            '''token_logits = self._generator(**encoded_inputs).logits
            print(token_logits.shape)'''
            hidden_states = self._generator(**encoded_inputs, output_hidden_states=True).hidden_states
            token_logits = hidden_states[-1]
            # print(token_logits.shape)
            input_lengths = encoded_inputs['attention_mask'].sum(dim=1)
            # print(input_lengths.shape)
            out_logits = token_logits[range(batch_size), input_lengths - 1, :]
            #out_logits = token_logits[:,  - 1, :]

            # print(out_logits.shape)

        out_logits_score = self.score_head(out_logits)

        return out_logits, out_logits_score

    def _get_pos_sample_logits(
            self,
            texts: List[str],
            batch_sample,
    ) -> torch.Tensor:
        # for MLM, add mask token
        batch_size = len(texts)
        #print(texts)
        encoded_inputs = self._tokenizer(texts, padding='longest', max_length=100,
                                         truncation=True, return_tensors="pt",
                                         add_special_tokens=True).to(self.device)
        #print(encoded_inputs)
        labels = encoded_inputs['input_ids'].clone()
        #print(labels)
        labels[encoded_inputs['attention_mask'] == 0] = -100
        encoded_inputs.pop("token_type_ids", None)

        encoded_inputs_batch_sample= self._tokenizer(batch_sample, padding='longest', max_length=150,
                                                  truncation=True, return_tensors="pt",
                                                  add_special_tokens=True).to(self.device)
        #print(encoded_inputs_batch_sample)
        batch_sample_tokens_embeds = self._generator.base_model.model.model.embed_tokens(
        #batch_sample_tokens_embeds = self._generator.model.embed_tokens(

            encoded_inputs_batch_sample['input_ids'][:, 1])
        #print(batch_sample_tokens_embeds)

        if self.is_mask_lm:
            # self.ensure_exactly_one_mask_token(encoded_inputs) TODO
            token_logits = self._generator(**encoded_inputs.to(self.device)).logits
            mask_token_indices = \
                self._get_mask_token_index(encoded_inputs['input_ids'])
            out_logits = token_logits[range(batch_size), mask_token_indices, :]
        else:
            #token_logits = self._generator(**encoded_inputs).logits
            hidden_states = self._generator(**encoded_inputs, output_hidden_states=True).hidden_states
            token_logits = hidden_states[-1]
            # print(token_logits.shape)
            input_lengths = encoded_inputs['attention_mask'].sum(dim=1)
            #print(input_lengths)
            out_logits = token_logits[range(batch_size), input_lengths - 1, :]
            #out_logits = token_logits[:, - 1, :]

            #out_logits, _ = self.score_head(out_logits)
            # print(out_logits.shape)
            #logits = token_logits[:, :-1, :].contiguous()
            #labels = labels[:, 1:].contiguous()


        return out_logits, batch_sample_tokens_embeds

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



class RMDistill(nn.Module):
    def __init__(self, args, item_num, state_size, device, item_tokens):
        super(RMDistill, self).__init__()

        self.llm_model = Prompted4Dist(config.task_lm, config.is_mask_lm,
                                      config.compute_zscore,
                                      config.incorrect_coeff,
                                      config.correct_coeff,
                                       item_num,
                                       item_tokens
                                      )

        self.sample_state = []
        self.sample_pre = []


    def forward(self, state, len_state, his_prompt,
                truth_score_prompt, neg_score_prompt
                , action, action_token, is_done, total_step):


            score_diffs = self.llm_model(his_prompt,
                                                 truth_score_prompt, neg_score_prompt, action_token,
                                                 args.mode, total_step)


            return score_diffs

def load_item_embd(bs, path, task_lm, device):
    item_tokens = []
    if task_lm=='mistral':
        if bs == 75:
            for index in range(bs):
                batch_item_tokens = torch.load(path + 'items_fp16_350_{}.pth'.format(index))
                item_tokens.append(batch_item_tokens)
        else:
            bs = 116
            for index in range(bs):
                batch_item_tokens = torch.load(path + 'items_normal_200_{}.pth'.format(index))
                item_tokens.append(batch_item_tokens)
    else:
        for index in range(bs):
            print(index)
            batch_item_tokens = torch.load(path + 'items_normal_200_{}.pth'.format(index))
            item_tokens.append(batch_item_tokens)
            #print(batch_item_tokens.shape)
            if index==0 and bs ==173:
                batch_item_tokens = torch.load(path + 'items_normal_20-30200_2.pth')
                item_tokens.append(batch_item_tokens)
                #print(batch_item_tokens.shape)
    item_tokens = torch.cat(item_tokens, dim=0).to(device)  # Concatenate along the second dimension
    print(item_tokens.shape,item_tokens.dtype)
    #item_token = item_token.to(dtype=torch.float16)
    #print(item_token.shape, item_token,item_token.dtype)
    return item_tokens

class Args:
    dataset = 'Industry'  # rc15, lfm,lfm1w，album1，album，track
    eval_iter = 100
    item_num = 0
    epochs = 10
    resume = False
    resume_path = None
    resume_iter = 0
    resume_epoch = 30
    batch_size = 10  # 512, 256, 128*4
    hidden_factor = 64
    lr = 0.00001 if dataset in ['LFM', 'Industry'] else 0.001 #0.00002, 0.00001, 0.000001
    dropout_rate = 0.1
    weight_decay = 0.001
    # div_emb_matrix = torch.load('artifacts/external_home/{}/DT4Rec/{}_artifacts/models/gru_embedding.pt'.format(getpass.getuser(), dataset))
    # div_emb_matrix.weight.requires_grad = False
    data_path = None  # 'artifacts/external_home/{}/DT4Rec/{}_data/'.format(getpass.getuser(), dataset)
    models_path = 'artifacts/models/'
    # models_path = 'artifacts/external_home/{}/DT4Rec/{}_artifacts/models/'.format(getpass.getuser(), dataset)
    # results_path = 'artifacts/temp_work/{}/DT4Rec/{}_results/'.format(getpass.getuser(), dataset)
    results_to_file = False
    discount = 0.5
    sqn_weights = torch.Tensor([0, 0, 0])

    mode = 'train'
    model_type = 'causal_mask'  # help="causal_mask,sequence_calssification"
    task_type = 'CAUSAL_LM'  # help="['SEQ_CLS','TOKEN_CLS','CAUSAL_LM', 'SEQ_2_SEQ_LM']"
    input_type = 'name'  # help="['id','name']"


if __name__ == '__main__':


    args = Args()

    verbalizers_10 = ['others', "First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth",
                      "Tenth"]
    # verbalizers_10 = ['0', "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
    verbalizers_5 = ['None', "First", "Second", "third", "▁fourth", "▁fifth"]
    k = 5

    SUPPORTED_LEFT_TO_RIGHT_LMS = ['distilgpt2', 'gpt2', 'gpt2-medium',
                                   'gpt2-large', 'gpt2-xl', 'falcon7b', 'llama2', 'gpt2-pretrain',
                                   'gpt2-large', 'gpt2-xl', 'llama2', 'llama2-13b',
                                   'mistral']
    SUPPORTED_MASK_LMS = ['distilroberta-base', 'roberta-base', 'roberta-large']
    delta = 1
    times = 1

    config = PromptedClassificationRewardConfig
    config.task_lm = 'llama2'  # llama2, falcon7b, meta-llama/Llama-2-7b-hf, gpt2,mistral
    model_reward = 'llama2'
    config.model_name = 'meta-llama/Llama-2-7b-hf' if model_reward == 'llama2' \
        else 'meta-llama/Llama-2-7b-chat-hf' if model_reward == 'llama2-7b-chat' \
        else 'mistralai/Mistral-7B-v0.1' if model_reward == 'mistral' \
        else None

    config.custom_cache_dir = 'artifacts/models/llm/llama2' if model_reward == 'llama2' \
        else 'artifacts/models/llm/mistral' if config.task_lm == 'mistral' \
        else None
    print(config.model_name, config.custom_cache_dir)
    lora_apply_dir = None

    if os.environ.get('WANDB_API_KEY'): wandb.login(key=os.environ['WANDB_API_KEY'])
    wandb.init(project="RM_dist_item_token",
               entity=os.environ.get("WANDB_ENTITY", "jojie"),
               name='RM_Sample_distill_token_cosine_{}_{}'.format(args.dataset, config.task_lm)
               )

    sample_num = 'item_token' #10k: item_token, item_token_100k

    # device = set_device()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('Using {} For Training'.format(torch.cuda.get_device_name(0)))

    item_data = pd.read_csv('data/external/{}/item_data.csv'.format(args.dataset))
    item_data_name = pd.read_csv('data/external/{}/item_metadata.csv'.format(args.dataset))
    print(item_data_name)
    item_name_dict = item_data_name['title'].tolist()

    user_num = 0
    item_num = len(item_data)
    state_size = 10
    print('dataset is:{}, learning rate is:{}, task lm is:{} '.format(args.dataset, args.lr, config.task_lm))

    #mistral fp16:75, normal:116
    #llama normal:173
    item_tokens = load_item_embd( 173, 'artifacts/models/{}/token_inversion/{}/normal/'.format(args.dataset, config.task_lm, ), config.task_lm, device)


    RMDistill_model = RMDistill(args, item_num, state_size, device,  item_tokens)

    print('RMDistill_model')
    print_trainable_parameters(RMDistill_model)
    print_trainable_parameters(RMDistill_model.llm_model)
    print_trainable_parameters(RMDistill_model.llm_model._generator)
    print_trainable_parameters(RMDistill_model.llm_model.score_head)

    criterion = nn.CrossEntropyLoss()
    params = list(RMDistill_model.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr)
    #optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    RMDistill_model.cuda()

    total_step = 0

    checkpoint_step = 0


    # Start training loop
    if checkpoint_step>0:
        total_step = checkpoint_step
        score_head = torch.load('artifacts/models/{}/{}/{}/score_head{}.pth'.format(args.dataset, sample_num, config.task_lm, checkpoint_step))
        RMDistill_model.llm_model.score_head.load_state_dict(score_head)

    reward_max = []
    start = 0
    train_data = Dataset_RM_Sample_distill_token_cosine(
        'data/external/{}/{}_{}_data_sequence{}_id_title.json'.format(
            args.dataset, args.dataset, args.mode, state_size),
        args.mode, item_data_name,  pos_sample=False, sample_num=sample_num, )
    print(train_data)
    train_loader = DataLoader(train_data, batch_size=args.batch_size,
                              shuffle=False)
    for epoch in range(start, args.epochs):

        start_time = time.time()


        for idx, batch in enumerate(train_loader):

            #print(idx)
            state = batch['state']
            len_state = batch['len_state']
            next_state = batch['next_state']
            len_next_state = batch['len_next_state']
            truth_score_prompt = batch['truth_score_prompt']
            neg_score_prompt = batch['neg_score_prompt']
            his_prompt = batch['his_prompt']
            action = batch['action']
            action_token = batch['truth_sample']
            is_done = batch['is_done']
            state = torch.stack(state, dim=-1).long()
            next_state = torch.stack(next_state, dim=-1).long()



            score_diffs = RMDistill_model(
                    state.to(device).long(),
                    len_state.to(device).long(),
                    his_prompt,
                    truth_score_prompt,
                    neg_score_prompt,
                    action.to(device),
                    action_token,
                    is_done.to(device),
                    total_step,
                )
            #class_labels = torch.arange(len(state)).to(device)
            #prompt_loss = criterion(pos_sample_batch_score, class_labels).mean()
            #prompt_loss = criterion1(CLM_logits, CLM_labels,).mean()

            rm_loss = -torch.log(torch.sigmoid(score_diffs) + 1e-10).mean()
            # print(prompt_loss)
            # loss = (supervised_loss + delta * prompt_loss).mean()
            #loss = prompt_loss + rm_loss
            loss = rm_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


            if total_step == 200:
                print('For 200 steps, {} seconds elapsed.'.format(time.time() - start_time))
                # sys.stdout.flush()

            if total_step <0 and total_step % 5 == 0:
                print('Epoch {}......Step: {}....... Loss: {}'.format(epoch, total_step, loss.item()))
            elif total_step >=0 and total_step % 5 == 0:
                    print(' RM Loss is %.7f' % (
                         rm_loss.item()))
                    print('Epoch {}......Step: {}....... Loss: {}'.format(epoch, total_step, loss.item()))
                    # sys.stdout.flush()
            total_step += 1
            if total_step % args.eval_iter == 0:
                print('Saving Adapter and Score head')
                save_directory = 'artifacts/models/{}/{}/{}/cosine/checkpoints{}'.format(args.dataset, sample_num, config.task_lm,
                                                                                   total_step)
                os.makedirs(save_directory, exist_ok=True)
                RMDistill_model.llm_model._generator.save_pretrained(save_directory=save_directory)
                torch.save(RMDistill_model.llm_model.score_head.state_dict(),
                           'artifacts/models/{}/{}/{}/cosine/score_head{}.pth'.format(args.dataset, sample_num, config.task_lm, total_step))


        current_time = time.time()
        print('Epoch {}/{} Done'.format(epoch, args.epochs))
        print('Total Time Elapsed: {} seconds'.format(str(current_time - start_time)))

