import time
from utils import *
import pandas as pd
import sys
import getpass
from torch.utils.data import TensorDataset, DataLoader
import pdb

def calculate_hit_acce(sorted_list, topk, true_items, rewards, r_click,
                  total_reward, hit_click, ndcg_click, hit_purchase, ndcg_purchase):
    true_items = np.expand_dims(true_items, 1)
    rec_list20 = sorted_list[:, -20:]
    rec_list20 = rec_list20 - true_items
    pos_bz = np.where(rec_list20 == 0, 1, 0)
    for i in range(len(topk)):
        pos_bz_n = pos_bz[:, -topk[i]:]
        hit_click[i] += np.sum(pos_bz_n)
        rank = topk[i] - np.argwhere(pos_bz_n == 1)[:, 1]
        ndcg_click[i] += sum(1.0 / np.log2(rank + 1))

    def evaluate4LLM_torch(test_loader, model, args, val_or_test, state_size, item_num, device):
        topk = [1, 5, 10, 20]
        total_clicks = 0.0
        total_purchase = 0.0
        total_div_reward = 0.0
        total_reward = [0, 0, 0, 0]
        hit_clicks = [0, 0, 0, 0]
        ndcg_clicks = [0, 0, 0, 0]
        hit_purchase = [0, 0, 0, 0]
        ndcg_purchase = [0, 0, 0, 0]
        all_top_20 = []
        model.eval()
        # print(test_loader)
        for batch in test_loader:
            state = batch['state']
            len_state = batch['len_state']
            next_state = batch['next_state']
            len_next_state = batch['len_next_state']
            action = batch['action']
            is_done = batch['is_done']
            state = torch.stack(state, dim=-1).long()
            next_state = torch.stack(next_state, dim=-1).long()

            preds = model.forward_eval(state.to(device).long(), len_state.to(device).long())
            total_clicks += preds.shape[0]


            # pdb.set_trace()
            # preds_ = preds.detach().cpu()
            sorted_list = torch.argsort(preds, dim=-1)  # .cpu().numpy()
            # print('torch sort', time.time(), torch_sort.shape)
            # sorted_list = np.argsort(preds.detach().cpu().numpy())
            # dif = torch_sort - sorted_list
            # indices = torch.where(dif != 0)
            # print(indices)
            # print(dif[indices].shape)
            # actions = np.array(action)
            action = action.to(device).long()
            # Evaluate accuracy measurements (NDCGs & HRs)
            calculate_hit_acce_torch(sorted_list, topk, action, 1, 1, total_reward,
                                     hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)
            '''calculate_hit_acce(sorted_list, topk, actions, 1, 1, total_reward,
                               hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)'''

            top_20 = sorted_list[:, -20:].tolist()
            all_top_20 += top_20

        '''cov1, cov5, cov10, cov20, nov_cov1, nov_cov5, nov_cov10, nov_cov20 = eval_cov_nov_cov(
            all_top_20,
            item_num,
            args.data_path
        )
        sess_avg_num_rpts_5, sess_avg_num_rpts_10, sess_avg_num_rpts_20 = calculate_session_repetitions(
            sess_ids,
            all_top_20
        )'''

        all_top_20_numpy = np.concatenate(all_top_20, axis=0)

        val_acc = 0
        print('total_clicks: % d' % (total_clicks))
        for i in range(len(topk)):
            hr_click = hit_clicks[i] / total_clicks
            # hr_purchase = hit_purchase[i] / total_purchase
            ng_click = ndcg_clicks[i] / total_clicks
            # ng_purchase = ndcg_purchase[i] / total_purchase
            # val_acc = val_acc + hr_click + hr_purchase + ng_click + ng_purchase
            val_acc = val_acc + hr_click + ng_click

            print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
            print('clicks hr ndcg @ %d : %f, %f' % (topk[i], hr_click, ng_click))
            # print('purchase hr and ndcg @%d : %f, %f' % (topk[i], hr_purchase, ng_purchase))
        print('#########################################################################')
        '''print('coverage of top 1 predictions: %f' % cov1)
        print('coverage of top 5 predictions: %f' % cov5)
        print('coverage of top 10 predictions: %f' % cov10)
        print('coverage of top 20 predictions: %f' % cov20)
        print('#########################################################################')
        print('coverage on novel items of top 1 predictions: %f' % nov_cov1)
        print('coverage on novel items of top 5 predictions: %f' % nov_cov5)
        print('coverage on novel items of top 10 predictions: %f' % nov_cov10)
        print('coverage on novel items of top 20 predictions: %f' % nov_cov20)
        print('#########################################################################')
        print('average number of repetitions in top 5: %f' % sess_avg_num_rpts_5)
        print('average number of repetitions in top 10: %f' % sess_avg_num_rpts_10)
        print('average number of repetitions in top 20: %f' % sess_avg_num_rpts_20)
        print('#########################################################################')
        print('total time needed for the evaluation : ', time.time() - start_time)
        print('#########################################################################')'''
        return val_acc

def evaluate4LLMStateSAS(test_loader, llm_states_test_tensor,llm_model, model, args, val_or_test, state_size, item_num, device):
    topk = [1, 5, 10, 20]
    total_clicks = 0.0
    total_purchase = 0.0
    total_div_reward = 0.0
    total_reward = [0, 0, 0, 0]
    hit_clicks = [0, 0, 0, 0]
    ndcg_clicks = [0, 0, 0, 0]
    hit_purchase = [0, 0, 0, 0]
    ndcg_purchase = [0, 0, 0, 0]
    all_top_20 = []
    model.eval()
    for batch_idx, batch in enumerate(test_loader):
        state = batch['state']
        len_state = batch['len_state']
        next_state = batch['next_state']
        len_next_state = batch['len_next_state']
        action = batch['action']
        is_done = batch['is_done']
        #llm_state = batch['llm_state']

        state = torch.stack(state, dim=-1).long()
        #next_state = torch.stack(next_state, dim=-1).long()
        #state_tokens = batch['state_tokens']
        bz = len(len_state)
        #llm_state = llm_states_test_tensor[batch_idx*500:(batch_idx*500+bz)].to(device)
        #llm_state = llm_model(llm_state)
        preds = model.forward_eval(state.to(device).long(),
                                   len_state.to(device).long(), None
                                   )
        total_clicks += preds.shape[0]


        # pdb.set_trace()
        # preds_ = preds.detach().cpu()
        sorted_list = torch.argsort(preds, dim=-1)  # .cpu().numpy()
        # print('torch sort', time.time(), torch_sort.shape)
        # sorted_list = np.argsort(preds.detach().cpu().numpy())
        # dif = torch_sort - sorted_list
        # indices = torch.where(dif != 0)
        # print(indices)
        # print(dif[indices].shape)
        # actions = np.array(action)
        action = action.to(device).long()
        # Evaluate accuracy measurements (NDCGs & HRs)
        calculate_hit_acce_torch(sorted_list, topk, action, 1, 1, total_reward,
                                 hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)
        '''calculate_hit_acce(sorted_list, topk, actions, 1, 1, total_reward,
                           hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)'''

        top_20 = sorted_list[:, -20:].tolist()
        all_top_20 += top_20

    '''cov1, cov5, cov10, cov20, nov_cov1, nov_cov5, nov_cov10, nov_cov20 = eval_cov_nov_cov(
        all_top_20,
        item_num,
        args.data_path
    )
    sess_avg_num_rpts_5, sess_avg_num_rpts_10, sess_avg_num_rpts_20 = calculate_session_repetitions(
        sess_ids,
        all_top_20
    )'''

    all_top_20_numpy = np.concatenate(all_top_20, axis=0)
    val_acc = 0
    print('total_clicks: % d' % (total_clicks))
    for i in range(len(topk)):
        hr_click = hit_clicks[i] / total_clicks
        # hr_purchase = hit_purchase[i] / total_purchase
        ng_click = ndcg_clicks[i] / total_clicks
        # ng_purchase = ndcg_purchase[i] / total_purchase
        # val_acc = val_acc + hr_click + hr_purchase + ng_click + ng_purchase
        val_acc = val_acc + hr_click + ng_click

        print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
        print('clicks hr ndcg @ %d : %f, %f' % (topk[i], hr_click, ng_click))
        # print('purchase hr and ndcg @%d : %f, %f' % (topk[i], hr_purchase, ng_purchase))
    print('#########################################################################')
    '''print('coverage of top 1 predictions: %f' % cov1)
    print('coverage of top 5 predictions: %f' % cov5)
    print('coverage of top 10 predictions: %f' % cov10)
    print('coverage of top 20 predictions: %f' % cov20)
    print('#########################################################################')
    print('coverage on novel items of top 1 predictions: %f' % nov_cov1)
    print('coverage on novel items of top 5 predictions: %f' % nov_cov5)
    print('coverage on novel items of top 10 predictions: %f' % nov_cov10)
    print('coverage on novel items of top 20 predictions: %f' % nov_cov20)
    print('#########################################################################')
    print('average number of repetitions in top 5: %f' % sess_avg_num_rpts_5)
    print('average number of repetitions in top 10: %f' % sess_avg_num_rpts_10)
    print('average number of repetitions in top 20: %f' % sess_avg_num_rpts_20)
    print('#########################################################################')
    print('total time needed for the evaluation : ', time.time() - start_time)
    print('#########################################################################')'''
    return val_acc


def evaluate4LLM4Rec(test_loader, model, args, val_or_test, state_size, item_num, device):
        topk = [1, 5, 10, 20]
        total_clicks = 0.0
        total_purchase = 0.0
        total_div_reward = 0.0
        total_reward = [0, 0, 0, 0]
        hit_clicks = [0, 0, 0, 0]
        ndcg_clicks = [0, 0, 0, 0]
        hit_purchase = [0, 0, 0, 0]
        ndcg_purchase = [0, 0, 0, 0]
        all_top_20 = []
        model.eval()
        print(test_loader)
        for batch in test_loader:
            #print(batch)
            state = batch['state']
            state_name = batch['state_name']
            len_state = batch['len_state']
            next_state = batch['next_state']
            next_state_name = batch['next_state_name']
            len_next_state = batch['len_next_state']
            action = batch['action']
            action_name = batch['action_name']
            is_done = batch['is_done']
            state = torch.stack(state, dim=-1).long()
            next_state = torch.stack(next_state, dim=-1).long()

            llms, class_probs, class_labels, supervised_out = model(
                state.to(device).long(),
                state_name,
                len_state.to(device).long(),
                next_state.to(device),
                next_state_name,
                len_next_state.to(device),
                action.to(device),
                action_name,
                is_done.to(device),
            )

            preds = llms #+ supervised_out
            total_clicks += preds.shape[0]


            # pdb.set_trace()
            # preds_ = preds.detach().cpu()
            sorted_list = torch.argsort(preds, dim=-1)  # .cpu().numpy()
            # print('torch sort', time.time(), torch_sort.shape)
            # sorted_list = np.argsort(preds.detach().cpu().numpy())
            # dif = torch_sort - sorted_list
            # indices = torch.where(dif != 0)
            # print(indices)
            # print(dif[indices].shape)
            # actions = np.array(action)
            action = action.to(device).long()
            # Evaluate accuracy measurements (NDCGs & HRs)
            calculate_hit_acce_torch(sorted_list, topk, action, 1, 1, total_reward,
                                     hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)
            '''calculate_hit_acce(sorted_list, topk, actions, 1, 1, total_reward,
                               hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)'''

            top_20 = sorted_list[:, -20:].tolist()
            all_top_20 += top_20

        '''cov1, cov5, cov10, cov20, nov_cov1, nov_cov5, nov_cov10, nov_cov20 = eval_cov_nov_cov(
            all_top_20,
            item_num,
            args.data_path
        )
        sess_avg_num_rpts_5, sess_avg_num_rpts_10, sess_avg_num_rpts_20 = calculate_session_repetitions(
            sess_ids,
            all_top_20
        )'''

        all_top_20_numpy = np.concatenate(all_top_20, axis=0)

        val_acc = 0
        print('total_clicks: % d' % (total_clicks))
        for i in range(len(topk)):
            hr_click = hit_clicks[i] / total_clicks
            # hr_purchase = hit_purchase[i] / total_purchase
            ng_click = ndcg_clicks[i] / total_clicks
            # ng_purchase = ndcg_purchase[i] / total_purchase
            # val_acc = val_acc + hr_click + hr_purchase + ng_click + ng_purchase
            val_acc = val_acc + hr_click + ng_click

            print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
            print('clicks hr ndcg @ %d : %f, %f' % (topk[i], hr_click, ng_click))
            # print('purchase hr and ndcg @%d : %f, %f' % (topk[i], hr_purchase, ng_purchase))
        print('#########################################################################')
        '''print('coverage of top 1 predictions: %f' % cov1)
        print('coverage of top 5 predictions: %f' % cov5)
        print('coverage of top 10 predictions: %f' % cov10)
        print('coverage of top 20 predictions: %f' % cov20)
        print('#########################################################################')
        print('coverage on novel items of top 1 predictions: %f' % nov_cov1)
        print('coverage on novel items of top 5 predictions: %f' % nov_cov5)
        print('coverage on novel items of top 10 predictions: %f' % nov_cov10)
        print('coverage on novel items of top 20 predictions: %f' % nov_cov20)
        print('#########################################################################')
        print('average number of repetitions in top 5: %f' % sess_avg_num_rpts_5)
        print('average number of repetitions in top 10: %f' % sess_avg_num_rpts_10)
        print('average number of repetitions in top 20: %f' % sess_avg_num_rpts_20)
        print('#########################################################################')
        print('total time needed for the evaluation : ', time.time() - start_time)
        print('#########################################################################')'''
        return val_acc


def evaluate4LLM(test_loader, model, args, val_or_test, state_size, item_num, device):
        topk = [1, 5, 10, 20]
        total_clicks = 0.0
        total_purchase = 0.0
        total_div_reward = 0.0
        total_reward = [0, 0, 0, 0]
        hit_clicks = [0, 0, 0, 0]
        ndcg_clicks = [0, 0, 0, 0]
        hit_purchase = [0, 0, 0, 0]
        ndcg_purchase = [0, 0, 0, 0]
        all_top_20 = []
        model.eval()
        for batch in test_loader:
            state = batch['state']
            len_state = batch['len_state']
            next_state = batch['next_state']
            len_next_state = batch['len_next_state']
            action = batch['action']
            is_done = batch['is_done']
            state = torch.stack(state, dim=-1).long()
            next_state = torch.stack(next_state, dim=-1).long()

            preds = model.forward_eval(state.to(device).long(), len_state.to(device).long())
            total_clicks += preds.shape[0]


            # pdb.set_trace()
            # preds_ = preds.detach().cpu()
            sorted_list = torch.argsort(preds, dim=-1)#.cpu().numpy()
            # print('torch sort', time.time(), torch_sort.shape)
            #sorted_list = np.argsort(preds.detach().cpu().numpy())
            # dif = torch_sort - sorted_list
            # indices = torch.where(dif != 0)
            # print(indices)
            # print(dif[indices].shape)
            #actions = np.array(action)
            action = action.to(device).long()
            # Evaluate accuracy measurements (NDCGs & HRs)
            calculate_hit_acce_torch(sorted_list, topk, action, 1, 1, total_reward,
            hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)
            '''calculate_hit_acce(sorted_list, topk, actions, 1, 1, total_reward,
                               hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)'''

            top_20 = sorted_list[:, -20:].tolist()
            all_top_20 += top_20


        '''cov1, cov5, cov10, cov20, nov_cov1, nov_cov5, nov_cov10, nov_cov20 = eval_cov_nov_cov(
            all_top_20,
            item_num,
            args.data_path
        )
        sess_avg_num_rpts_5, sess_avg_num_rpts_10, sess_avg_num_rpts_20 = calculate_session_repetitions(
            sess_ids,
            all_top_20
        )'''

        all_top_20_numpy = np.concatenate(all_top_20, axis=0)

        val_acc = 0
        print('total_clicks: % d' % (total_clicks))
        for i in range(len(topk)):
            hr_click = hit_clicks[i] / total_clicks
            # hr_purchase = hit_purchase[i] / total_purchase
            ng_click = ndcg_clicks[i] / total_clicks
            # ng_purchase = ndcg_purchase[i] / total_purchase
            # val_acc = val_acc + hr_click + hr_purchase + ng_click + ng_purchase
            val_acc = val_acc + hr_click + ng_click

            print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
            print('clicks hr ndcg @ %d : %f, %f' % (topk[i], hr_click, ng_click))
            # print('purchase hr and ndcg @%d : %f, %f' % (topk[i], hr_purchase, ng_purchase))
        print('#########################################################################')
        '''print('coverage of top 1 predictions: %f' % cov1)
        print('coverage of top 5 predictions: %f' % cov5)
        print('coverage of top 10 predictions: %f' % cov10)
        print('coverage of top 20 predictions: %f' % cov20)
        print('#########################################################################')
        print('coverage on novel items of top 1 predictions: %f' % nov_cov1)
        print('coverage on novel items of top 5 predictions: %f' % nov_cov5)
        print('coverage on novel items of top 10 predictions: %f' % nov_cov10)
        print('coverage on novel items of top 20 predictions: %f' % nov_cov20)
        print('#########################################################################')
        print('average number of repetitions in top 5: %f' % sess_avg_num_rpts_5)
        print('average number of repetitions in top 10: %f' % sess_avg_num_rpts_10)
        print('average number of repetitions in top 20: %f' % sess_avg_num_rpts_20)
        print('#########################################################################')
        print('total time needed for the evaluation : ', time.time() - start_time)
        print('#########################################################################')'''
        return val_acc

def evaluate(model, args, val_or_test, state_size, item_num, device, div_rl_embedding):
    start_time = time.time()
    topk = [5, 10, 20]
    #reward_click = args.r_click
    #reward_buy = args.r_buy
    if val_or_test == "val":
        eval_sessions = pd.read_pickle(args.data_path + 'sampled_val.csv')
    else:
        eval_sessions = pd.read_pickle(args.data_path + 'sampled_test.df')  # .head(100000)
        print(eval_sessions)
    sess_ids = eval_sessions.userId
    eval_ids = eval_sessions.userId.unique()
    groups = eval_sessions.groupby('userId')
    batch = 1
    evaluated = 0
    total_clicks = 0.0
    total_purchase = 0.0
    total_div_reward = 0.0
    total_reward = [0, 0, 0]
    hit_clicks = [0, 0, 0]
    ndcg_clicks = [0, 0, 0]
    hit_purchase = [0, 0, 0]
    ndcg_purchase = [0, 0, 0]
    all_top_20 = []
    # model.to(device)
    model.eval()
    print('1', time.time())
    while evaluated < len(eval_ids):
        states, len_states, actions, rewards = [], [], [], []
        for i in range(batch):
            if evaluated == len(eval_ids):
                break
            id = eval_ids[evaluated]
            group = groups.get_group(id)
            history = []
            for index, row in group.iterrows():
                state = list(history)
                len_states.append(state_size if len(state) >= state_size else 1 if len(state) == 0 else len(state))
                state = pad_history(state, state_size, item_num)
                states.append(state)
                action = row['itemId']
                is_buy = 0
                reward = reward_buy if is_buy == 1 else reward_click
                if is_buy == 1:
                    total_purchase += 1.0
                else:
                    total_clicks += 1.0
                actions.append(action)
                rewards.append(reward)
                history.append(row['itemId'])
            evaluated += 1
        print(evaluated)
        print('2', time.time())
        states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in states]).long()
        len_states = torch.from_numpy(np.fromiter(len_states, dtype=np.long)).long()
        print('data', time.time())
        preds = model.forward_eval(states.to(device).long(), len_states.to(device).long())

        print('model', time.time())
        # pdb.set_trace()
        # preds_ = preds.detach().cpu()
        sorted_list = torch.argsort(preds, dim=-1).cpu().numpy()
        # print('torch sort', time.time(), torch_sort.shape)
        # sorted_list = np.argsort(preds.detach().cpu().numpy())
        print('sort', time.time())
        # dif = torch_sort - sorted_list
        # indices = torch.where(dif != 0)
        # print(indices)
        # print(dif[indices].shape)
        actions = np.array(actions)
        # Evaluate accuracy measurements (NDCGs & HRs)
        # calculate_hit(sorted_list, topk, actions, rewards, reward_click, total_reward,
        # hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)
        print('3', time.time())
        calculate_hit_acce(sorted_list, topk, actions, rewards, reward_click, total_reward,
                           hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)
        print('4', time.time())
        # Calculate diversity reward
        if args.dataset not in ['lfm1w']:
            top_preds = preds.argmax(dim=-1).to('cpu')
            div_reward = calculate_div_reward(states, len_states, top_preds, div_rl_embedding, device)
            total_div_reward += div_reward

        top_20 = sorted_list[:, -20:].tolist()
        all_top_20 += top_20
        # print(evaluated)
        print('5', time.time())
        del states
        del len_states
        del actions
        del rewards
        torch.cuda.empty_cache()
        print('6', time.time())

    cov1, cov5, cov10, cov20, nov_cov1, nov_cov5, nov_cov10, nov_cov20 = eval_cov_nov_cov(
        all_top_20,
        item_num,
        args.data_path
    )
    sess_avg_num_rpts_5, sess_avg_num_rpts_10, sess_avg_num_rpts_20 = calculate_session_repetitions(
        sess_ids,
        all_top_20
    )

    all_top_20_numpy = np.concatenate(all_top_20, axis=0)
    if args.dataset not in ['lfm1w']:
        total_nov_reward = calculate_total_nov_reward(all_top_20_numpy, args.data_path)

    val_acc = 0
    for i in range(len(topk)):
        hr_click = hit_clicks[i] / total_clicks
        # hr_purchase = hit_purchase[i] / total_purchase
        ng_click = ndcg_clicks[i] / total_clicks
        # ng_purchase = ndcg_purchase[i] / total_purchase
        # val_acc = val_acc + hr_click + hr_purchase + ng_click + ng_purchase
        val_acc = val_acc + hr_click + ng_click

        print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
        if args.dataset not in ['lfm10']:
            print('cumulative reward @ %d: %f' % (topk[i], total_reward[i]))
        print('clicks hr ndcg @ %d : %f, %f' % (topk[i], hr_click, ng_click))
        # print('purchase hr and ndcg @%d : %f, %f' % (topk[i], hr_purchase, ng_purchase))
    print('#########################################################################')
    if args.dataset not in ['lfm1w']:
        print('total diversity reward: %f' % total_div_reward)
        print('total novelty reward: %f' % total_nov_reward)
    print('#########################################################################')
    print('coverage of top 1 predictions: %f' % cov1)
    print('coverage of top 5 predictions: %f' % cov5)
    print('coverage of top 10 predictions: %f' % cov10)
    print('coverage of top 20 predictions: %f' % cov20)
    print('#########################################################################')
    print('coverage on novel items of top 1 predictions: %f' % nov_cov1)
    print('coverage on novel items of top 5 predictions: %f' % nov_cov5)
    print('coverage on novel items of top 10 predictions: %f' % nov_cov10)
    print('coverage on novel items of top 20 predictions: %f' % nov_cov20)
    print('#########################################################################')
    print('average number of repetitions in top 5: %f' % sess_avg_num_rpts_5)
    print('average number of repetitions in top 10: %f' % sess_avg_num_rpts_10)
    print('average number of repetitions in top 20: %f' % sess_avg_num_rpts_20)
    print('#########################################################################')
    print('total time needed for the evaluation : ', time.time() - start_time)
    print('#########################################################################')
    return val_acc


def evaluate_datacreate(args, val_or_test, state_size, item_num):
    start_time = time.time()
    topk = [5, 10, 20]
    reward_click = args.r_click
    reward_buy = args.r_buy
    if val_or_test == "val":
        eval_sessions = pd.read_pickle(args.data_path + 'sampled_val.csv')
    else:
        eval_sessions = pd.read_pickle(args.data_path + 'test_session_df_replay_buffer_nov.df')
        eval_sessions = eval_sessions[eval_sessions['is_eval']==True]
        print(eval_sessions)


    sess_ids = eval_sessions.userId
    eval_ids = eval_sessions.userId.unique()
    groups = eval_sessions.groupby('userId')
    batch = 50
    evaluated = 0
    total_clicks = 0.0
    total_purchase = 0.0
    # model.to(device)
    # model.eval()
    states, len_states, actions, rewards = [], [], [], []
    while evaluated < len(eval_ids):
        for i in range(batch):
            if evaluated == len(eval_ids):
                break
            id = eval_ids[evaluated]
            group = groups.get_group(id)
            history = []
            for index, row in group.iterrows():
                state = list(history)
                len_states.append(state_size if len(state) >= state_size else 1 if len(state) == 0 else len(state))
                state = pad_history(state, state_size, item_num)
                states.append(state)
                action = row['itemId']
                is_buy = 0
                reward = reward_buy if is_buy == 1 else reward_click
                if is_buy == 1:
                    total_purchase += 1.0
                else:
                    total_clicks += 1.0
                actions.append(action)
                rewards.append(reward)
                history.append(row['itemId'])
            evaluated += 1
    click_num = [total_clicks, total_purchase]
    np.save(args.data_path + 'test_states.npy', np.array(states))
    np.save(args.data_path + 'test_len_states.npy', np.array(len_states))
    np.save(args.data_path + 'test_actions.npy', np.array(actions))
    np.save(args.data_path + 'test_rewards.npy', np.array(rewards))
    np.save(args.data_path + 'test_total.npy', np.array(click_num))
    return 1


def evaluate_testload(model, args, val_or_test, state_size, item_num, device):
    start_time = time.time()
    topk = [5, 10, 20]
    reward_click = args.r_click
    reward_buy = args.r_buy
    if val_or_test == "val":
        eval_sessions = pd.read_pickle(args.data_path + 'sampled_val.csv')
    else:
        eval_sessions = pd.read_pickle(args.data_path + 'test_session_df_replay_buffer_nov.df')
        eval_sessions = eval_sessions[eval_sessions['is_eval'] == True]
        print(eval_sessions)

    #sess_ids = eval_sessions.userId
    eval_ids = eval_sessions.userId.unique()
    groups = eval_sessions.groupby('userId')
    batch = 50
    evaluated = 0
    total_clicks = 0.0
    total_purchase = 0.0
    total_div_reward = 0.0
    total_reward = [0, 0, 0]
    hit_clicks = [0, 0, 0]
    ndcg_clicks = [0, 0, 0]
    hit_purchase = [0, 0, 0]
    ndcg_purchase = [0, 0, 0]
    all_top_20 = []
    # model.to(device)
    # model.eval()
    '''
    states = np.load(args.data_path + 'test_states.npy', allow_pickle=True)
    len_states = np.load(args.data_path + 'test_len_states.npy', allow_pickle=True)
    actions = np.load(args.data_path + 'test_actions.npy', allow_pickle=True)
    rewards = np.load(args.data_path + 'test_rewards.npy', allow_pickle=True)
    total_num = np.load(args.data_path + 'test_total.npy', allow_pickle=True)
    # total_clicks = total_num[0]
    total_clicks = len(states)
    print(total_clicks)
    # total_clicks = 277937'''
    itemsIDs = eval_sessions["itemsID"].values
    states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in itemsIDs]).long()
    # print(itemsIDs)
    actionsIDs = eval_sessions['actionsID'].values
    actions = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in actionsIDs]).long()

    #states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in states]).long()
    #len_states = torch.from_numpy(np.fromiter(len_states, dtype=np.long)).long()
    #actions = torch.from_numpy(np.fromiter(actions, dtype=np.long)).long()

    test_data = TensorDataset(states, len_states, actions)
    test_loader = DataLoader(test_data, shuffle=False, num_workers = 8, batch_size=batch, drop_last=False)
    for bz, [state, action] in enumerate(test_loader):
        mask = torch.ne(state, args.item_num).float().unsqueeze(-1).to(device)
        len_state = mask.sum(dim=1).squeeze(1).long()

        preds = model.forward_eval(state.to(device).long(), len_state.to(device).long())

        # sorted_list = np.argsort(preds.tolist())
        # Evaluate accuracy measurements (NDCGs & HRs)

        # calculate_hit(sorted_list, topk, action, reward, reward_click, total_reward,
        # hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)
        # pdb.set_trace()
        # preds_ = preds.detach().cpu()
        sorted_list = torch.argsort(preds, dim=-1).cpu().numpy()
        targets = []
        len_state = len_state - 1
        for i in range(len(len_state)):
            targets.append(action[i, len_state[i]])
        action_target = torch.LongTensor(targets).to(action.device)
        action = np.array(action_target)
        calculate_hit_acce(sorted_list, topk, action, reward, reward_click, total_reward,
                           hit_clicks, ndcg_clicks, hit_purchase, ndcg_purchase)
        if bz % 100 == 0:
            print(hit_clicks)
        # Calculate diversity reward
        '''if args.dataset not in ['lfm1w']:
            top_preds = preds.argmax(dim=-1).to('cpu')
            div_reward = calculate_div_reward(states, len_states, top_preds, div_rl_embedding, device)
            total_div_reward += div_reward'''

        top_20 = sorted_list[:, -20:].tolist()
        all_top_20 += top_20
        # print(evaluated)
        del state
        del len_state
        del action
        del reward
        torch.cuda.empty_cache()

    ''' cov1, cov5, cov10, cov20, nov_cov1, nov_cov5, nov_cov10, nov_cov20 = eval_cov_nov_cov(
        all_top_20,
        item_num,
        args.data_path
    )
    sess_avg_num_rpts_5, sess_avg_num_rpts_10, sess_avg_num_rpts_20 = calculate_session_repetitions(
        sess_ids,
        all_top_20
    )

    all_top_20_numpy = np.concatenate(all_top_20, axis=0)'''

    print('total_clicks', total_clicks)
    val_acc = 0
    for i in range(len(topk)):
        hr_click = hit_clicks[i] / total_clicks
        # hr_purchase = hit_purchase[i] / total_purchase
        ng_click = ndcg_clicks[i] / total_clicks
        # ng_purchase = ndcg_purchase[i] / total_purchase
        # val_acc = val_acc + hr_click + hr_purchase + ng_click + ng_purchase
        val_acc = val_acc + hr_click + ng_click

        print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
        if args.dataset not in ['lfm1w']:
            print('cumulative reward @ %d: %f' % (topk[i], total_reward[i]))
        print('clicks hr ndcg @ %d : %f, %f' % (topk[i], hr_click, ng_click))
        # print('purchase hr and ndcg @%d : %f, %f' % (topk[i], hr_purchase, ng_purchase))
    print('#########################################################################')
    '''if args.dataset not in ['lfm1w']:
        print('total diversity reward: %f' % total_div_reward)
        print('total novelty reward: %f' % total_nov_reward)'''
    '''  print('#########################################################################')
    print('coverage of top 1 predictions: %f' % cov1)
    print('coverage of top 5 predictions: %f' % cov5)
    print('coverage of top 10 predictions: %f' % cov10)
    print('coverage of top 20 predictions: %f' % cov20)
    print('#########################################################################')
    print('coverage on novel items of top 1 predictions: %f' % nov_cov1)
    print('coverage on novel items of top 5 predictions: %f' % nov_cov5)
    print('coverage on novel items of top 10 predictions: %f' % nov_cov10)
    print('coverage on novel items of top 20 predictions: %f' % nov_cov20)
    print('#########################################################################')
    print('average number of repetitions in top 5: %f' % sess_avg_num_rpts_5)
    print('average number of repetitions in top 10: %f' % sess_avg_num_rpts_10)
    print('average number of repetitions in top 20: %f' % sess_avg_num_rpts_20)
    print('#########################################################################')'''
    print('total time needed for the evaluation : ', time.time() - start_time)
    print('#########################################################################')
    return val_acc


'''class Args:
    dataset = 'lfm1w'  # rc15, lfm, lfm2
    eval_iter = 5000 if dataset in ['rc15', 'lfm10', 'lfm1w'] else 2500 if dataset == 'lfm' else 10000
    item_num = 352602
    epochs = 20
    resume = 1
    batch_size = 256
    hidden_factor = 64
    r_click = 0.2
    r_buy = 1.0
    lr = 0.01 if dataset == 'rc15' else 0.005
    dropout_rate = 0.1
    div_emb_matrix = torch.load('artifacts/external_home/{}/DT4Rec/{}_artifacts/models/gru_embedding.pt'.format(getpass.getuser(), dataset))
    div_emb_matrix.weight.requires_grad = False
    data_path = 'artifacts/external_home/{}/DT4Rec/{}_data/'.format(getpass.getuser(), dataset)
    models_path = 'artifacts/temp_work/{}/DT4Rec/{}_artifacts/models/'.format(getpass.getuser(), dataset)
    results_path = 'artifacts/temp_work/{}/DT4Rec/{}_results/'.format(getpass.getuser(), dataset)
    results_to_file = False
    discount = 0.5
    sas_weights = torch.Tensor([1024, 1024, 1024])


if __name__ == '__main__':
    args = Args()
    test = evaluate_datacreate(args, 'test', 10, args.item_num)
    print(test)'''
