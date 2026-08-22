

import os
import torch
import pdb
torch.autograd.set_detect_anomaly(True)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('LEA_CUDA_VISIBLE_DEVICES', '0'))
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time as time
import torch.nn.functional as F
import getpass
from src.utils import *
#from utils_industry import *
from dataset import *
from src.evaluate_stock import *
from src.SASRecModules import *
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Union, Any
from collections import defaultdict
from rlprompt.rewards import BaseReward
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
from tqdm import tqdm
import wandb
from torch.optim.lr_scheduler import StepLR



SUPPORTED_LEFT_TO_RIGHT_LMS = ['distilgpt2', 'gpt2', 'gpt2-medium',
                               'gpt2-large', 'gpt2-xl', 'falcon7b', 'llama2', 'gpt2-pretrain',
                               'gpt2-large', 'gpt2-xl', 'llama2', 'llama2-13b',
                               'mistral']
SUPPORTED_MASK_LMS = ['distilroberta-base', 'roberta-base', 'roberta-large']
delta = 1
times = 1
#lora_apply_dir = 'artifacts/models/industry/adaptor/mistral/checkpoints4000'
lora_apply_dir = None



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
config.task_lm = 'mistral'  # llama2, falcon7b, meta-llama/Llama-2-7b-hf, gpt2, mistral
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


def LLM4Item(
            task_lm: str,
            is_mask_lm: Optional[bool],

    ):
        device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        task_lm = task_lm
        if is_mask_lm is None:
            # If False, then treat as left-to-right LM
            is_mask_lm = True if 'bert' in task_lm else False
        else:
            is_mask_lm = is_mask_lm
        print('Task LM:', task_lm)
        if is_mask_lm:
            assert task_lm in SUPPORTED_MASK_LMS
            _tokenizer = AutoTokenizer.from_pretrained(task_lm)
            _generator = (AutoModelForMaskedLM
                               .from_pretrained(self.task_lm)
                               .to(device))
        else:
            assert task_lm in SUPPORTED_LEFT_TO_RIGHT_LMS

            if task_lm == 'falcon7b':
                model_config = AutoConfig.from_pretrained(config.custom_cache_dir,
                                                          trust_remote_code=True, )
                model_config.pad_token_id = model_config.eos_token_id
                model_config.model_max_length = 128
                model_config.use_cache = False
                _tokenizer = AutoTokenizer.from_pretrained(config.custom_cache_dir)
                _tokenizer.pad_token = _tokenizer.eos_token
                _generator = AutoModelForCausalLM.from_pretrained(config.model_name,  # cache_dir=custom_cache_dir,
                                                                       config=model_config,
                                                                       load_in_8bit=True,
                                                                       device_map={"": 0},
                                                                       trust_remote_code=True,
                                                                       # max_memory = max_memory
                                                                       )
                _generator.gradient_checkpointing_enable()
                _generator.enable_input_require_grads()
                _generator = prepare_model_for_int8_training(_generator)

            elif task_lm == 'llama2':

                model_config = AutoConfig.from_pretrained(config.model_name,  # config.custom_cache_dir,
                                                          trust_remote_code=True, )
                model_config.pad_token_id = model_config.eos_token_id
                model_config.use_cache = False
                _tokenizer = AutoTokenizer.from_pretrained(config.model_name,  # config.custom_cache_dir
                                                                )
                _tokenizer.pad_token =_tokenizer.eos_token
                print('start loading...')
                _generator = AutoModelForCausalLM.from_pretrained(config.model_name,
                                                                       cache_dir=config.custom_cache_dir,
                                                                       config=model_config,
                                                                       #load_in_4bit=True,
                                                                        torch_dtype=torch.float16,
                                                                       device_map={"": 0},
                                                                       trust_remote_code=True,
                                                                       )  # .to(self.device)
                print('loading succesfully...')
                # self._generator.loaded_in_8bit = True
                #_generator.gradient_checkpointing_enable()
                #_generator.enable_input_require_grads()
                #self._generator = prepare_model_for_int8_training(self._generator)
                #self._generator = prepare_model_for_kbit_training(self._generator)
                #print('loading adaptor...')
                #self._generator = load_adapter(self._generator, lora_apply_dir=lora_apply_dir, args=args)

            elif task_lm == 'mistral':

                model_config = AutoConfig.from_pretrained(config.model_name,  # config.custom_cache_dir,
                                                          trust_remote_code=True, )
                model_config.pad_token_id = model_config.eos_token_id
                model_config.use_cache = False
                _tokenizer = AutoTokenizer.from_pretrained(config.model_name,  # config.custom_cache_dir
                                                                )
                _tokenizer.pad_token = _tokenizer.eos_token
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    llm_int8_threshold=6.0,
                    llm_int8_has_fp16_weight=False,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                ),
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_tyoe='nf4',
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_type=torch.float16
                )

                _generator = AutoModelForCausalLM.from_pretrained(config.model_name,
                                                                       cache_dir=config.custom_cache_dir,
                                                                       config=model_config,
                                                                       #quantization_config=bnb_config,
                                                                       #load_in_4bit=True,
                                                                       torch_dtype=torch.float16,
                                                                       device_map={"": 0},
                                                                       trust_remote_code=True,
                                                                       #use_flash_attention_2=True,
                                                                       # max_memory = max_memory
                                                                       )  # .to(self.device)

                #self._generator.loaded_in_8bit = True
                #_generator.gradient_checkpointing_enable()
                #_generator.enable_input_require_grads()
                '''0.3.0'''
                #self._generator = prepare_model_for_int8_training(self._generator)
                '''0.6.0'''
                #self._generator = prepare_model_for_kbit_training(self._generator)

                #_generator = load_adapter(self._generator, lora_apply_dir=lora_apply_dir, args=args)


        return model_config, _tokenizer, _generator


class Args:
    dataset = 'Industry'  # rc15, lfm,lfm1w,album1,album,track
    eval_iter = 5000 if dataset == 'rc15' else 20000 if dataset == 'lfm1w' else 100
    item_num = 352602
    epochs = 1
    resume = False
    resume_path = 'artifacts/external_home/{}/DT4Rec/{}_artifacts/models/sasrec_sqn0.00.00.0_910000iter.pth'.format(
        getpass.getuser(), dataset)
    resume_iter = 910000
    resume_epoch = 30
    batch_size = 120  # 512, 256, 128*4
    hidden_factor = 64
    r_click = 0.2
    r_buy = 1.0
    lr = 0.1 if config.task_lm=='mistral' else 0.05
    weight_decay = 0.001
    dropout_rate = 0.1
    loss_upper = 0.005
    clip_grad_value = 0.0001
    oti_steps = 300
    # div_emb_matrix = torch.load('artifacts/external_home/{}/DT4Rec/{}_artifacts/models/gru_embedding.pt'.format(getpass.getuser(), dataset))
    # div_emb_matrix.weight.requires_grad = False
    data_path = None  # 'artifacts/external_home/{}/DT4Rec/{}_data/'.format(getpass.getuser(), dataset)
    models_path = 'artifacts/models/{}/'.format(getpass.getuser(),dataset)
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

    if os.environ.get('WANDB_API_KEY'): wandb.login(key=os.environ['WANDB_API_KEY'])
    wandb.init(project="Item_token",
               entity=os.environ.get("WANDB_ENTITY", "jojie"),
               name='Item_inversion_normal{}{}'.format(config.task_lm, args.dataset)
               )
    # Network parameters



    # device = set_device()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('Using {} For Training'.format(torch.cuda.get_device_name(0)))

    item_data = pd.read_csv('data/external/{}/item_data.csv'.format(args.dataset))
    item_data_name = pd.read_pickle('data/external/{}/item_metadata.pkl'.format(args.dataset))
    print(item_data_name)


    item_data_name = item_data_name.sort_values('item_idx')
    print(item_data_name)
    item_name_dict = item_data_name['track_name'].tolist()

    user_num = 0
    item_num = len(item_data)
    state_size = 10
    print('dataset is:{}, learning rate is:{}, weight_decay is:{}, batch size is: {}, eval_iter is:{} '.format(args.dataset, args.lr,
                                                                                             args.weight_decay, args.eval_iter,
                                                                                                                args.batch_size))
    '''
      lr = 0.0005, 0.001, 0.002, is the best by order for track
    '''
    train_data = load_item_metadata(item_data_name)
    print(train_data)
    train_loader = DataLoader(train_data, batch_size=args.batch_size,shuffle=False)
    model_config, _tokenizer, llm_model = LLM4Item(config.task_lm, config.is_mask_lm,)
    llm_model.requires_grad_(False)
    '''item_embeddings = nn.Embedding(
        num_embeddings=item_num + 1,
        embedding_dim=model_config.hidden_size,
    )
    nn.init.normal_(item_embeddings.weight, 0, 0.01)'''
    token_embds = llm_model.model.embed_tokens.weight.clone()


    def load_item_embd(bs, path, device):
        item_tokens = []
        bs = 173
        for index in range(bs):
            batch_item_tokens = torch.load(path + 'items_normal_200_{}.pth'.format(index))
            #print(batch_item_tokens.shape)
            item_tokens.append(batch_item_tokens)
            if index == 0:
                batch_item_tokens = torch.load(path + 'items_normal_20-30200_2.pth')
                item_tokens.append(batch_item_tokens)
                #print(batch_item_tokens.shape)

        item_token = torch.cat(item_tokens, dim=0).to(device)  # Concatenate along the second dimension
        print(item_token.shape)
        return item_token


    '''item_tokens_given = load_item_embd(173, 'artifacts/models/{}/token_inversion/{}/normal/'.format(args.dataset, config.task_lm, ),
                                 device)'''

    #print_trainable_parameters(Inversion_model)
    #print_trainable_parameters(Inversion_model.llm_model)

    #criterion = nn.CrossEntropyLoss()
    criterion1 = nn.CrossEntropyLoss()
    #params = list(item_embeddings.parameters())
    #optimizer = torch.optim.Adam(params, lr=args.lr)

    #item_embeddings.cuda()

    # Start training loop
    epoch_times = []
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
    item_batch = 0
    scaler = torch.cuda.amp.GradScaler()
    for epoch in range(start, args.epochs):

        start_time = time.time()
        avg_loss = 0.
        counter = 0

        for batch_idx, batch in enumerate(tqdm(train_loader)):
                batch_start_time = time.time()
                if batch_idx <=-1:
                    pass
                else:
                    print(batch['num_words'], batch_idx)
                    item = batch['item_idx']
                    texts = batch['text']
                    total_step = 0
                    #print(item, texts)

                    bs = len(item)
                    item_token = torch.empty((bs, model_config.hidden_size), device=device)
                    #nn.init.normal_(item_token, mean=0.0, std=0.02)
                    #module.weight.data.normal_(mean=0.0, std=std)
                    nn.init.normal_(item_token, 0, 0.01)
                    ''' if batch_idx==1:
                        item_token = item_tokens_given[20:50]'''

                    #item_token = item_tokens_given[batch_idx*args.batch_size:(batch_idx+1)*args.batch_size]

                    item_token = nn.Parameter(item_token)
                    #optimizer = torch.optim.Adam([item_token], lr=args.lr)
                    optimizer = torch.optim.AdamW([item_token], lr=args.lr, weight_decay=args.weight_decay)

                    #scaler = torch.cuda.amp.GradScaler()

                    encoded_inputs = _tokenizer(texts, padding='longest', max_length=30,
                                                truncation=True, return_tensors="pt",
                                                add_special_tokens=True).to(device)
                    # print(encoded_inputs)
                    labels = encoded_inputs['input_ids'].clone()
                    labels[encoded_inputs['attention_mask'] == 0] = -100
                    labels = labels[:, 1:].contiguous()
                    labels = labels.view(-1)
                    encoded_inputs.pop("token_type_ids", None)
                    inputs_embeds = F.embedding(encoded_inputs['input_ids'], token_embds)
                    # print(inputs_embeds.shape, item_token.shape)
                    encoded_inputs.pop("input_ids", None)

                    for _ in range(args.oti_steps):
                        optimizer.zero_grad()
                        #item_token = item_embeddings(item.to(device).long())
                        '''encoded_inputs = _tokenizer(texts, padding='longest', max_length=240,
                                                         truncation=True, return_tensors="pt",
                                                         add_special_tokens=True).to(device)
                        # print(encoded_inputs)
                        labels = encoded_inputs['input_ids'].clone()
                        labels[encoded_inputs['attention_mask'] == 0] = -100
                        encoded_inputs.pop("token_type_ids", None)
                        if config.task_lm == 'falcon7b':
                            inputs_embeds = llm_model.transformer.word_embeddings(encoded_inputs['input_ids'])
                        elif config.task_lm == 'llama2':
                            #inputs_embeds = llm_model.model.embed_tokens(encoded_inputs['input_ids'])
                            # print(inputs_embeds.shape, item_token.shape)
                            inputs_embeds = F.embedding(encoded_inputs['input_ids'], token_embds)
                            # print(inputs_embeds.shape, item_token.shape)
                            inputs_embeds[:, 0, :] = item_token
                            encoded_inputs['inputs_embeds'] = inputs_embeds
                            encoded_inputs.pop("input_ids", None)
                        '''

                        '''encoded_inputs = _tokenizer(texts, padding='longest', max_length=100,
                                                    truncation=True, return_tensors="pt",
                                                    add_special_tokens=True).to(device)
                        #print(encoded_inputs)
                        labels = encoded_inputs['input_ids'].clone()
                        labels[encoded_inputs['attention_mask'] == 0] = -100
                        labels = labels[:, 1:].contiguous()
                        labels = labels.view(-1)
                        encoded_inputs.pop("token_type_ids", None)
                        #inputs_embeds = F.embedding(encoded_inputs['input_ids'], token_embds)
                        inputs_embeds = llm_model.model.embed_tokens(encoded_inputs['input_ids'])
                        # print(inputs_embeds.shape, item_token.shape)
                        encoded_inputs.pop("input_ids", None)'''

                        inputs_embeds_token = inputs_embeds.clone()
                        inputs_embeds_token[:, 0, :] = item_token
                        #inputs_embeds[:, 0, :] = item_token

                        encoded_inputs['inputs_embeds'] = inputs_embeds_token
                        #encoded_inputs['inputs_embeds'] = inputs_embeds
                        #with torch.cuda.amp.autocast():
                        token_logits = llm_model(**encoded_inputs).logits
                                # print(token_logits.shape)
                        input_lengths = encoded_inputs['attention_mask'].sum(dim=1)
                                # print(input_lengths.shape)
                        out_logits = token_logits[range(bs), input_lengths - 1, :]
                                # print(out_logits.shape)
                        logits = token_logits[:, :-1, :].contiguous()
                        logits = logits.view(-1, model_config.vocab_size)
                        loss = criterion1(logits, labels).mean()
                        # Backpropagate the loss

                        loss.backward()
                        optimizer.step()
                    #if loss.item() > args.loss_upper:
                        #loss.backward()
                        #optimizer.step()
                        '''scaler.scale(loss).backward()
                        #torch.nn.utils.clip_grad_norm_(item_token, max_norm=0.5)
                        #args.clip_grad_value = np.random.uniform(0.001, 0.02)
                        torch.nn.utils.clip_grad_value_(item_token, clip_value=args.clip_grad_value)
                        scaler.step(optimizer)
                        scaler.update()'''

                        if total_step == 200:
                            print('For 200 steps, {} seconds elapsed.'.format(time.time() - start_time))

                        if total_step % 5 == 0:
                            print('batch is: %s, Loss is %.7f' % (
                                batch_idx, loss.item()))
                            print('Epoch {}......Step: {}....... Loss: {}'.format(epoch, total_step, loss.item()))
                            #pdb.set_trace()
                            # sys.stdout.flush()
                        total_step += 1
                        if total_step == args.oti_steps-1 or loss.item()<=args.loss_upper:
                            print('Saving item embeddings')
                            save_directory = 'artifacts/models/{}/token_inversion/{}'.format(args.dataset, config.task_lm,
                                                                                               )
                            os.makedirs(save_directory, exist_ok=True)
                            torch.save(item_token,
                                       'artifacts/models/{}/token_inversion/{}/items_float16_{}_{}.pth'.format(args.dataset, config.task_lm, args.oti_steps, batch_idx))
                            torch.cuda.empty_cache()
                            break
                batch_end_time = time.time()
                print('Batch Time Elapsed: {} seconds'.format(str(batch_end_time - batch_start_time)))

        item_batch +=1
        current_time = time.time()
        print('Epoch {}/{} Done'.format(epoch, args.epochs))
        print('Total Time Elapsed: {} seconds'.format(str(current_time - start_time)))

