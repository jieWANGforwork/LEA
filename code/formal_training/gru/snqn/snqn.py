import os

import torch

os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('LEA_CUDA_VISIBLE_DEVICES', '0'))
import sys

import time as time
import torch.nn.functional as F
import getpass
from dataset import *
from evaluate import *
from SASRecModules import *
from utils import *
from torch.utils.data import TensorDataset, DataLoader
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Union, Any
from collections import defaultdict
import pandas as pd
import numpy as np
from torch import nn
import json
import math
import wandb


class SASRecSQN(nn.Module):
    def __init__(self, hidden_size, item_num, state_size, dropout, discount, device, num_heads=1):
        super(SASRecSQN, self).__init__()
        self.hidden_size = hidden_size
        self.item_num = item_num
        self.state_size = state_size
        self.item_embeddings = nn.Embedding(
            num_embeddings=item_num + 1,
            embedding_dim=self.hidden_size,
        )
        nn.init.normal_(self.item_embeddings.weight, 0, 0.01)
        self.gru = nn.GRU(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=gru_layers,
            batch_first=True
        )
        self.s_fc = nn.Linear(hidden_size, item_num)

        # Double Q Learning Head Layers
        self.dqn_fc1 = nn.Linear(self.hidden_size, self.item_num)

    def forward(self, states, len_states, actions, q_rewards, acc_target_Qs, acc_target_Qs_s, is_done):
        len_states = len_states.cpu()
        emb = self.item_embeddings(states)
        emb_packed = torch.nn.utils.rnn.pack_padded_sequence(emb, len_states, batch_first=True, enforce_sorted=False)
        emb_packed, hidden = self.gru(emb_packed)
        state_hidden = hidden.view(-1, hidden.shape[2])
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

    def forward_neg_sample(self, states, len_states, actions, q_rewards, acc_target_Qs, acc_target_Qs_s, is_done):
        len_states = len_states.cpu()
        emb = self.item_embeddings(states)
        emb_packed = torch.nn.utils.rnn.pack_padded_sequence(emb, len_states, batch_first=True, enforce_sorted=False)
        emb_packed, hidden = self.gru(emb_packed)
        state_hidden = hidden.view(-1, hidden.shape[2])

        # Double Q Learning Head
        acc_q_learning_outputs = self.dqn_fc1(state_hidden)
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
        return acc_q_loss

    def forward_state_sample(self, states, len_states, actions, q_rewards, acc_target_Qs, acc_target_Qs_s, is_done):
        len_states = len_states.cpu()
        emb = self.item_embeddings(states)
        emb_packed = torch.nn.utils.rnn.pack_padded_sequence(emb, len_states, batch_first=True, enforce_sorted=False)
        emb_packed, hidden = self.gru(emb_packed)
        state_hidden = hidden.view(-1, hidden.shape[2])
        supervised_output = self.s_fc(state_hidden)

        '''# Double Q Learning Head
        acc_q_learning_outputs = self.dqn_fc1(state_hidden)
        acc_q_values = acc_q_learning_outputs.squeeze()[
            torch.arange(acc_q_learning_outputs.shape[0]), actions]
        for index in range(acc_target_Qs.shape[0]):
            if is_done[index]:
                acc_target_Qs[index] = torch.zeros([1, self.item_num])
        acc_max_actions = torch.argmax(acc_target_Qs_s, dim=-1)
        next_state_acc_q_values = acc_target_Qs.squeeze()[
            torch.arange(acc_target_Qs.shape[0]), acc_max_actions]
        acc_targets = q_rewards + (self.discount * next_state_acc_q_values)
        acc_q_loss = torch.square(acc_targets.detach() - acc_q_values) * 0.5  # loss
        acc_q_loss = acc_q_loss.mean()'''

        return supervised_output

    def forward_next_states(self, next_states, len_next_states):
        len_next_states = len_next_states.cpu()
        emb = self.item_embeddings(next_states)
        emb_packed = torch.nn.utils.rnn.pack_padded_sequence(emb, len_next_states, batch_first=True, enforce_sorted=False)
        emb_packed, hidden = self.gru(emb_packed)
        state_hidden = hidden.view(-1, hidden.shape[2])

        acc_q_values_next = self.dqn_fc1(next_state_hidden)

        return acc_q_values_next

    def forward_eval(self, states, len_states):
        len_states = len_states.cpu()
        emb = self.item_embeddings(states)
        emb_packed = torch.nn.utils.rnn.pack_padded_sequence(emb, len_states, batch_first=True, enforce_sorted=False)
        emb_packed, hidden = self.gru(emb_packed)
        state_hidden = hidden.view(-1, hidden.shape[2])
        supervised_output = self.s_fc(state_hidden)
        #acc_q_learning_outputs = self.dqn_fc1(state_hidden)
        return supervised_output  # + acc_q_learning_outputs
        # return acc_q_learning_outputs


class Args:
    dataset = 'Industry'
    eval_iter = 500
    item_num = None
    epochs = 200
    resume = False
    resume_path = None
    resume_iter = 910000
    resume_epoch = 30
    batch_size = 100
    hidden_factor = 64
    r_pos = 1
    r_neg = 0
    neg = 1
    lr = 0.002 # 0.0002, 0.0005, 0.001, 0.002
    dropout_rate = 0.1
    data_path = None
    models_path = 'artifacts/models/'

    results_to_file = False
    discount = 0.5
    clip = 0
    main_weights = torch.Tensor([0, 0, 0])
    target_weights = torch.Tensor([1, 0, 0])


if __name__ == '__main__':
    if os.environ.get('WANDB_API_KEY'): wandb.login(key=os.environ['WANDB_API_KEY'])
    wandb.init(project="GRU",
               entity=os.environ.get("WANDB_ENTITY", "jojie"),
               name='SNQN_{}'.format(args.task_lm)
               )

    args = Args()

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
    print(sasRecSQN2, sasRecSQN1)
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
    reward_max = []
    for epoch in range(0, args.epochs):
        sasRecSQN1.train()
        sasRecSQN2.train()
        start_time = time.time()
        avg_loss = 0.
        counter = 0
        for batch in train_loader:
            # time.sleep(100)

            state = batch['state']
            # state_name = batch['state_name']
            len_state = batch['len_state']
            next_state = batch['next_state']
            # next_state = batch['next_state_sample']

            len_next_state = batch['len_next_state']
            action = batch['action']
            # action_sample = batch['action_sample']
            is_done = batch['is_done']
            # action_name = batch['action_name']
            # print(state)
            state = torch.stack(state, dim=-1).long()
            next_state = torch.stack(next_state, dim=-1).long()

            negative = []
            for index in range(state.shape[0]):
                negative_list = []
                for i in range(args.neg):
                    neg = np.random.randint(item_num)
                    while neg == action[index]:
                        neg = np.random.randint(item_num)
                    negative_list.append(neg)
                negative.append(negative_list)
            negative = torch.LongTensor(negative)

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

            reward_pos = torch.ones_like(action).to(device)
            reward_pos.fill_(args.r_pos)
            reward_neg = torch.ones_like(negative).to(device)
            reward_neg.fill_(args.r_neg)

            acc_target_Qs1 = target_QN.forward_next_states(next_state.to(device),
                                                           len_next_state.to(device))
            acc_target_Qs_selector1 = main_QN.forward_next_states(next_state.to(device), len_next_state.to(device))

            acc_target_Qs1_sample = target_QN.forward_next_states(state.to(device),
                                                                  len_state.to(device))
            acc_target_Qs_selector1_sample = main_QN.forward_next_states(state.to(device), len_state.to(device))

            supervised_out, acc_q_loss = main_QN(
                state.to(device).long(),
                len_state.to(device).long(),
                action.to(device),
                reward_pos.to(device),
                acc_target_Qs1.to(device),
                acc_target_Qs_selector1.to(device),
                is_done.to(device)
            )

            acc_q_loss_sample = main_QN.forward_neg_sample(
                state.to(device).long(),
                len_state.to(device).long(),
                negative.to(device),
                reward_neg.to(device),
                acc_target_Qs1_sample.to(device),
                acc_target_Qs_selector1_sample.to(device),
                is_done.to(device)
            )
            supervised_loss = criterion(supervised_out, action.to(device).long())

            # sqn_loss = supervised_loss +  acc_q_loss +  0.1*acc_q_loss_sample
            sqn_loss = supervised_loss + acc_q_loss + 0.1 * acc_q_loss_sample

            optimizer.zero_grad()
            sqn_loss.backward()
            optimizer.step()

            total_step += 1

            if total_step % 100 == 0:
                # print('Model is ', model_name)
                print('Supervised loss is %.3f, accuracy q-loss is %.4f, accuracy q-loss-sample is %.4f' % (
                    supervised_loss.item(), acc_q_loss, acc_q_loss_sample))
                print('Epoch {}......Step: {}....... Loss: {}'.format(epoch, total_step, sqn_loss.item()))
                # sys.stdout.flush()

            if total_step % args.eval_iter == 0:
                print('Evaluating Main Model')
                evaluate4LLM(test_loader, main_QN, args, 'val', state_size, item_num, device)
                main_QN.train()
                print('Evaluating Target Model')
                evaluate4LLM(test_loader, target_QN, args, 'val', state_size, item_num, device)
                target_QN.train()
                '''if total_step % 1000 == 0:
                    print('hah')
                    save_path_target_QN = args.models_path + 'sasrec_sqn{}_{}iter.pth'.format(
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

