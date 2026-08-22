import os
import torch
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('LEA_CUDA_VISIBLE_DEVICES', '0'))
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time as time
import torch.nn.functional as F
import getpass
from utils import *
from evaluate import *
from SASRecModules import *
from dataset import *
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Union, Any
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForMaskedLM, GPT2LMHeadModel
import pandas as pd
import numpy as np
from torch import nn

import wandb


def init_wandb_logging(args):
    if os.environ.get("WANDB_API_KEY"):
        wandb.login(key=os.environ["WANDB_API_KEY"])
    wandb.init(
        project="SAS",
        entity=os.environ.get("WANDB_ENTITY", "jojie"),
        name=f"{args.dataset}_SASRec",
    )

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


class Args:
    dataset = 'Industry'
    eval_iter = 500
    item_num = 352602
    epochs = 70
    resume = False
    resume_path = 'artifacts/external_home/{}/DT4Rec/{}_artifacts/models/sasrec_sqn0.00.00.0_910000iter.pth'.format(
        getpass.getuser(), dataset)
    resume_iter = 910000
    resume_epoch = 30
    batch_size = 100
    hidden_factor = 64
    r_click = 0.2
    r_buy = 1.0
    lr = 0.002
    dropout_rate = 0.1
    data_path = None #'artifacts/external_home/{}/DT4Rec/{}_data/'.format(getpass.getuser(), dataset)
    models_path = 'artifacts/models/'
    results_to_file = False
    discount = 0.5
    sas_weights = torch.Tensor([0, 0, 0])
    input_type = None
    model_type = None
    mode = 'train'

if __name__ == '__main__':
    # Network parameters
    args = Args()
    init_wandb_logging(args)

    #device = set_device()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('Using {} For Training'.format(torch.cuda.get_device_name(0)))

    item_data = pd.read_csv('data/external/{}/item_data.csv'.format(args.dataset))
    user_num = 0
    item_num = len(item_data)
    state_size = 10
    print('dataset is:{}, learning rate is:{}, eval_iter is:{} '.format(args.dataset, args.lr, args.eval_iter))

    train_data = Dataset_sequence_model_ID(
        'data/external/{}/{}_{}_data_sequence{}_id_title.json'.format(
            args.dataset, args.dataset, args.mode, state_size),
        'train')
    test_data = Dataset_sequence_model_ID(
        'data/external/{}/{}_{}_data_sequence{}_id_title.json'.format(
            args.dataset,  args.dataset, 'test', state_size),
        'test')
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=500, shuffle=False)

    # Use your preferred batch size


    sasRec = SASRec(
        hidden_size=args.hidden_factor,
        item_num=item_num,
        state_size=state_size,
        dropout=args.dropout_rate,
        device=device
    )

    criterion = nn.CrossEntropyLoss()
    params1 = list(sasRec.parameters())
    optimizer = torch.optim.Adam(params1, lr=args.lr)

    sasRec.to(device)

    reward_click = args.r_click
    reward_buy = args.r_buy

    # Start training loop
    epoch_times = []
    total_step = 0
    best_val_acc = 6.1418
    start = 0
    if args.resume:
        start = args.resume_epoch
        total_step = 80000
        resume_path = args.models_path + 'sasrec{}{}{}_{}iter.pth'.format(
                    args.sas_weights[0],
                    args.sas_weights[1],
                    args.sas_weights[2],
                    total_step)
        ckpt = torch.load(resume_path)
        sasRec.load_state_dict(ckpt)
    for epoch in range(start, args.epochs):
        sasRec.train()
        start_time = time.time()
        avg_loss = 0.
        counter = 0
        for batch in train_loader:
            state = batch['state']
            len_state = batch['len_state']
            next_state = batch['next_state']
            len_next_state = batch['len_next_state']
            action = batch['action']
            is_done = batch['is_done']
            state = torch.stack(state, dim=-1).long()
            next_state = torch.stack(next_state, dim=-1).long()

            counter += 1
            sasRec.zero_grad()
            supervised_out = sasRec(state.to(device).long(), len_state.to(device).long())
            supervised_loss = criterion(supervised_out, action.to(device).long())
            optimizer.zero_grad()
            supervised_loss.backward()
            optimizer.step()

            total_step += 1
            if total_step == 500:
                print('For 200 steps, {} seconds elapsed.'.format(time.time() - start_time))
                sys.stdout.flush()

            if total_step % 200 == 0:
                print('Epoch {}......Step: {}....... Loss: {}'.format(epoch, total_step, supervised_loss.item()))
                sys.stdout.flush()

            if total_step >= 0 and total_step % args.eval_iter == 0:
                print('Evaluating Vanilla SASREC Model')
                evaluate4LLM(test_loader, sasRec, args, 'val', state_size, item_num, device)
                '''save_path = args.models_path + 'sasrec{}{}_{}iter.pth'.format(
                    args.sas_weights[0],
                    total_step,
                    args.eval_iter)
                torch.save(sasRec.state_dict(), save_path)
                sasRec.train()'''

        current_time = time.time()
        print('Epoch {}/{} Done'.format(epoch, args.epochs))
        print('Total Time Elapsed: {} seconds'.format(str(current_time - start_time)))
        epoch_times.append(current_time - start_time)
    print('Total Training Time: {} seconds'.format(str(sum(epoch_times))))
    sys.stdout.close()
