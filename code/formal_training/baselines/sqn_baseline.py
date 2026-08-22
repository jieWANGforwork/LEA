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
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Union, Any
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForMaskedLM, GPT2LMHeadModel
import pandas as pd
import numpy as np
from torch import nn

import wandb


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
        self.s_fc = nn.Linear(hidden_size, item_num)

        # Double Q Learning Head Layers
        self.dqn_fc1 = nn.Linear(self.hidden_size, self.item_num)

    def forward(self, states, len_states, actions, q_rewards, acc_target_Qs, acc_target_Qs_s, is_done):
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

        # Double Q Learning Head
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

        return supervised_output, acc_q_loss

    def forward_next_states(self, next_states, len_next_states):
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
        next_state_hidden = extract_axis_1(ff_out, len_next_states - 1)

        acc_q_values_next = self.dqn_fc1(next_state_hidden)

        return acc_q_values_next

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
        state_hidden = extract_axis_1(ff_out, len_states - 1).squeeze()
        supervised_output = self.s_fc(state_hidden)
        return supervised_output


class Args:
    dataset = 'Industry'
    eval_iter = 500
    item_num = 352602
    epochs = 200
    resume = False
    resume_path = 'artifacts/external_home/{}/DT4Rec/{}_artifacts/models/sasrec_sqn0.00.00.0_910000iter.pth'.format(
        getpass.getuser(), dataset)
    resume_iter = 910000
    resume_epoch = 30
    batch_size = 100  # 512, 256, 128*4
    hidden_factor = 64
    r_click = 0.2
    r_buy = 1.0
    lr = 0.002
    dropout_rate = 0.1
    # div_emb_matrix = torch.load('artifacts/external_home/{}/DT4Rec/{}_artifacts/models/gru_embedding.pt'.format(getpass.getuser(), dataset))
    # div_emb_matrix.weight.requires_grad = False
    data_path = None  # 'artifacts/external_home/{}/DT4Rec/{}_data/'.format(getpass.getuser(), dataset)
    models_path = 'artifacts/models'
    # models_path = 'artifacts/external_home/{}/DT4Rec/{}_artifacts/models/'.format(getpass.getuser(), dataset)
    # results_path = 'artifacts/temp_work/{}/DT4Rec/{}_results/'.format(getpass.getuser(), dataset)
    results_to_file = False
    discount = 0.5
    sqn_weights = torch.Tensor([0, 0, 0])
    main_weights = torch.Tensor([0, 0, 0])
    target_weights = torch.Tensor([1, 0, 0])

    input_type = None
    model_type = None
    mode = 'train'
    delta = 1


if __name__ == '__main__':
    # Network parameters
    args = Args()
    if os.environ.get('WANDB_API_KEY'): wandb.login(key=os.environ['WANDB_API_KEY'])
    wandb.init(project="SQN",
               entity=os.environ.get("WANDB_ENTITY", "jojie"),
               name='Industry'.format(args.lr, args.batch_size)
               )
    # device = set_device()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('Using {} For Training'.format(torch.cuda.get_device_name(0)))

    item_data = pd.read_csv(
        'data/external/{}/item_data.csv'.format(args.dataset))
    user_num = 0
    item_num = len(item_data)
    state_size = 10
    print('dataset is:{}, item nums is: {}, learning rate is:{}, eval_iter is:{} '.format(args.dataset, item_num,
                                                                                          args.lr, args.eval_iter))

    train_data = Dataset_sequence_model_ID(
        'data/external/{}/{}_{}_data_sequence{}_id_title.json'.format(
            args.dataset, args.dataset, 'train', state_size),
        'train')
    test_data = Dataset_sequence_model_ID(
        'data/external/{}/{}_{}_data_sequence{}_id_title.json'.format(
            args.dataset, args.dataset, 'test', state_size),
        'test')
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False, num_workers=8)
    test_loader = DataLoader(test_data, batch_size=500, shuffle=False)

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

    criterion = nn.CrossEntropyLoss()
    params1 = list(sasRecSQN1.parameters())
    optimizer1 = torch.optim.Adam(params1, lr=args.lr)

    params2 = list(sasRecSQN2.parameters())
    optimizer2 = torch.optim.Adam(params2, lr=args.lr)

    sasRecSQN1.to(device)
    sasRecSQN2.to(device)

    # Start training loop
    epoch_times = []
    total_step = 0
    best_val_acc = 6.1418
    for epoch in range(0, args.epochs):
        sasRecSQN1.train()
        sasRecSQN2.train()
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

            acc_target_Qs = target_QN.forward_next_states(next_state.to(device),
                                                          len_next_state.to(device))
            acc_target_Qs_selector = main_QN.forward_next_states(next_state.to(device), len_next_state.to(device))

            reward_q = torch.ones(action.shape).to(device)

            supervised_out, acc_q_loss = main_QN(
                state.to(device).long(),
                len_state.to(device).long(),
                action.to(device),
                reward_q.to(device),
                acc_target_Qs.to(device),
                acc_target_Qs_selector.to(device),
                is_done.to(device)
            )
            supervised_loss = criterion(supervised_out, action.to(device).long())
            sqn_loss = supervised_loss + args.delta * acc_q_loss
            optimizer.zero_grad()
            sqn_loss.backward()
            optimizer.step()

            total_step += 1
            if total_step == 200:
                print('For 200 steps, {} seconds elapsed.'.format(time.time() - start_time))
                # sys.stdout.flush()

            if total_step % 200 == 0:
                # print('Model is ', model_name)
                print('Supervised loss is %.3f, accuracy q-loss is %.3f' % (supervised_loss.item(), acc_q_loss))
                print('Epoch {}......Step: {}....... Loss: {}'.format(epoch, total_step, sqn_loss.item()))
                # sys.stdout.flush()

            if total_step % 1000 == 0:
                print('Evaluating Main Model')
                evaluate4LLM(test_loader, main_QN, args, 'val', state_size, item_num, device)
                main_QN.train()
                print('Evaluating Target Model')
                evaluate4LLM(test_loader, target_QN, args, 'val', state_size, item_num, device)
                target_QN.train()
                '''save_path_target_QN = args.models_path + 'sasrec_sqn{}_{}iter.pth'.format(
                    args.target_weights[0],
                    total_step)
                torch.save(target_QN.state_dict(), save_path_target_QN)

                save_path_main_QN = args.models_path + 'sasrec_sqn{}_{}iter.pth'.format(
                    args.main_weights[0],
                    total_step)
                torch.save(main_QN.state_dict(), save_path_main_QN)'''

        current_time = time.time()
        print('Epoch {}/{} Done'.format(epoch, args.epochs))
        print('Total Time Elapsed: {} seconds'.format(str(current_time - start_time)))
        epoch_times.append(current_time - start_time)
    print('Total Training Time: {} seconds'.format(str(sum(epoch_times))))
    sys.stdout.close()
