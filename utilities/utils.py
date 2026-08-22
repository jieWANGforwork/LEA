from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, \
    AutoModelForSequenceClassification, GPT2ForSequenceClassification
from datasets import load_dataset, Dataset
import sys
import pickle
import pandas as pd
import numpy as np
import json
import torch
import random
from functools import partial

import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))
nltk.download('punkt')

from nltk.tokenize import word_tokenize

def text_filter(text):
    if text is None:
        text = ''
    elif not isinstance(text, str):
        text = str(text)
    text = text.replace('[', '').replace(']', '')
    text = text.replace("'", "")
    text = text.replace("/", "")
    text = text.replace("`", "")
    text = text.replace("\\", "")

    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\S*@\S*\s?', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\s+', ' ', text)
    #print(text)
    tokens = word_tokenize(text)
    text = [token for token in tokens if token not in stop_words]
    text = ' '.join(text)
    text = text.replace("`", "")
    text = text.replace("''", "")
    text = text.replace(":", "")
    text = text.replace(",", "")
    text = text.replace("&", "")
    text = text.replace("(", "")
    text = text.replace(")", "")
    text = text.replace(";", "")
    #text = text.replace(",", "")
    text = text.replace(".", "")
    text = text.replace("# #", "")

    return text


def generate_RM_Sample_distill_token(sample, item_data, k=5):
    state = np.array(sample['state'], dtype=np.int64)
    len_state = sample['len_state']
    state_name = sample['state_name']
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name']
    action_name = sample['action_name']
    action = sample['action']

    state_tokens = ["ITEM_{}".format(state[i]) for i in range(len_state)]
    state_tokens = ", ".join(state_tokens)
    action_token = 'ITEM_{}'.format(action)
    # action = np.array(sample['action'], dtype=np.int64)
    number_instruct = 'Please use lowercase letters from a-y to represent the first to twenty-sixth, and uppercase letters from A-X to represent the twenty-seventh to fiftieth.'
    prompt ="This user has bought or reviewed these Industry products in chronological order: {}." \
            "Please give {} a score based on the user's purchase and review history, giving the likelihood that it will be the next product to be bought or reviewed,"  \
            "Your score is:".format(
        state_tokens, action_token)
    action_sample = sample['action']
    while action_sample == sample['action']:
        action_sample = random.choice(item_data['item_idx'].values)

    action_sample_token = 'ITEM_{}'.format(action_sample)
    sample_prompt = "This user has bought or reviewed these Industry products in chronological order: {}." \
               "Please give {} a score based on the user's purchase and review history, giving the likelihood that it will be the next product to be bought or reviewed," \
               "Your score is:".format(
        state_tokens, action_sample_token)
    if k==50:
        pos_sample_prompt_pre = "{} This user has already bought or reviewed these Industry products in chronological order: {}." \
                                'In the list of following {} products:[ '.format(number_instruct, state_tokens, k)
    else:
        pos_sample_prompt_pre= "This user has already bought or reviewed these Industry products in chronological order: {}." \
                        'In the list of following {} products:[ '.format( state_tokens, k)
    pos_sample_prompt_post = "Based on the user's purchase and review history, select the number of the product in the list the user most likely to buy or review next. Your answer is: "


    #print(sample_prompt, prompt)
    return (state, action_name, next_state, next_state_name,  prompt,  sample_prompt,
            pos_sample_prompt_pre, pos_sample_prompt_post, action_token, action_sample_token)


def Dataset_RM_Sample_distill_token(path, mode, item_data, pos_sample=False, sample_num='item_token', k=5):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = train_data
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))
    from functools import partial
    partial_func = partial(generate_RM_Sample_distill_token, item_data=item_data, k=k)
    train_data[['state', 'action_name',  'next_state', 'next_state_name', 'truth_score_prompt',  'neg_score_prompt',
                'pos_sample_prompt_pre', 'pos_sample_prompt_post', 'truth_sample', 'neg_sample'
                ]] = train_data.apply(
        partial_func, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data.to_pickle('prompt_RM_Sample_distill_token_{}.pkl')
    #train_data = pd.read_pickle('prompt_RM_Sample_distill_token.pkl')
    if not pos_sample:
        if sample_num=='item_token':
            train_data = train_data.head(10000)
        if sample_num=='item_token_100k':
            train_data = train_data
    train_data = Dataset.from_pandas(train_data)
    print(train_data[13])
    print(train_data[100]['state_name'])
    # print(train_data)
    # print(train_data[100])

    return train_data

def generate_RM_Sample_distill_token_cosine(sample, item_data, k=5):
    state = np.array(sample['state'], dtype=np.int64)
    len_state = sample['len_state']
    state_name = sample['state_name']
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name']
    action_name = sample['action_name']
    action = sample['action']

    state_tokens = ["ITEM_{}".format(state[i]) for i in range(len_state)]
    state_tokens = " ".join(state_tokens)
    action_token = 'ITEM_{}'.format(action)
    # action = np.array(sample['action'], dtype=np.int64)
    '''his_prompt = "This user has already bought and reviewed to following products of Industry and Scientific category in chronological order: {}. " \
                  "Based on the history, select the next product the user most likely to buy and review." \
                  "Your answer is:".format(state_tokens)'''
    his_prompt = state_tokens

    number_instruct = 'Please use lowercase letters from a-y to represent the first to twenty-sixth, and uppercase letters from A-X to represent the twenty-seventh to fiftieth.'

    truth_sample_prompt ="This user has already bought and reviewed to following products of Industry and Scientific category in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the user's history, " \
             "your score is:".format(
        state_tokens, action_token)
    neg_action_sample = sample['action']
    while neg_action_sample == sample['action']:
        neg_action_sample = random.choice(item_data['item_idx'].values)

    neg_action_sample_token = 'ITEM_{}'.format(neg_action_sample)
    neg_sample_prompt ="This user has already bought and reviewed to following products of Industry and Scientific category in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the user's history, " \
             "your score is:".format(
        state_tokens, neg_action_sample_token)

    #print(sample_prompt, prompt)
    return (state, action_name, next_state, next_state_name,
            truth_sample_prompt,  neg_sample_prompt, action_token, neg_action_sample_token, his_prompt)


def Dataset_RM_Sample_distill_token_cosine(path, mode, item_data, pos_sample=False, sample_num='item_token', k=5):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = train_data
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))
    from functools import partial
    partial_func = partial(generate_RM_Sample_distill_token_cosine, item_data=item_data, k=k)
    train_data[['state', 'action_name',  'next_state', 'next_state_name',
                'truth_score_prompt',  'neg_score_prompt', 'truth_sample', 'neg_sample', 'his_prompt'
                ]] = train_data.apply(
        partial_func, axis=1).apply(pd.Series)
    print(train_data.head(1))
    #train_data.to_pickle('prompt_RM_Sample_distill_token_cosine.pkl')
    #train_data = pd.read_pickle('prompt_RM_Sample_distill_token_cosine.pkl')
    if not pos_sample:
        if sample_num=='item_token':
            train_data = train_data.head(10000)
        if sample_num=='item_token_100k':
            train_data = train_data
    train_data = Dataset.from_pandas(train_data)
    print(train_data[13])
    # print(train_data)
    # print(train_data[100])

    return train_data

def generate_Dataset_RM_Sample_distill(sample, item_data):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name']
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name']
    action_name = sample['action_name']

    #state_name = text_filter(state_name)
    #action_name = text_filter(action_name)

    # action = np.array(sample['action'], dtype=np.int64)
    prompt = "This user has already bought or reviewed these Industry products in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the user's purchase and review history," \
             "your score is:".format(
        state_name, action_name)
    action_sample = sample['action']
    while action_sample == sample['action']:
        action_sample = random.choice(item_data['item_idx'].values)

        # Get the corresponding action_name_sample from item_data
    action_name_sample = item_data.loc[item_data['item_idx'] == action_sample, 'track_name'].values[0]

    #action_name_sample = text_filter(action_name_sample)

    # in chronological order
    sample_prompt = "This user has already bought or reviewed these Industry products in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the user's purchase and review history," \
             "your score is:".format(
        state_name, action_name_sample)

    pos_sample_prompt_pre= "This user has already bought or reviewed these Industry products in chronological order: {}." \
                        'In the list of following 5 products:['.format(state_name)
    pos_sample_prompt_post = "Based on the user's purchase and review history, select the number of the product in the list the user most likely to buy or review next. Your answer is:"
    #print(prompt, sample_prompt, state_name)

    return state, prompt, action_name, sample_prompt, next_state, next_state_name, pos_sample_prompt_pre, pos_sample_prompt_post


def Dataset_RM_Sample_distill(path, mode, item_data, pos_sample=False):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))
    partial_func = partial(generate_Dataset_RM_Sample_distill, item_data=item_data)
    train_data[['state', 'truth_score_prompt', 'action_name', 'neg_score_prompt', 'next_state', 'next_state_name',
                'pos_sample_prompt_pre', 'pos_sample_prompt_post',
                ]] = train_data.apply(
        partial_func, axis=1).apply(pd.Series)
    print(train_data.head(1))
    if not pos_sample:
        train_data = train_data.head(10000)
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    # print(train_data)
    # print(train_data[100])

    return train_data


def generate_Dataset_sequence_model_ID(sample):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0]
    action_name = sample['action_name'][0]

    return state, state_name, next_state, next_state_name, action_name

def Dataset_sequence_model_ID(path, mode):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))
    train_data[['state', 'state_name', 'next_state', 'next_state_name', 'action_name']] = train_data.apply(
        generate_Dataset_sequence_model_ID, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data[100])
    print(train_data[100]['state_name'])


    return train_data


def Dataset_Sample_sequence_model_ID(path, task_lm, task_type, train_type=None):
    train_data = load_json(path)
    train_data = pd.DataFrame(train_data)
    #data_sample_path = '{}/pos_sample_Industry_{}_5000.csv'.format(task_type,  task_lm)
    train_data_sample = pd.read_csv('artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv')
    #train_data_sample = pd.read_csv(data_sample_path)

    if train_type=='normal':
        # Rename the columns in train_data_sample to match those in train_data
        train_data_sample.rename(columns={'state': 'state', 'predict': 'action'}, inplace=True)
        # Select the columns 'state' and 'action' from train_data_sample
        train_data = train_data[['state', 'action']]
        train_data_sample = train_data_sample[['state', 'action']]
        # Concatenate train_data_sample and train_data
        train_data = pd.concat([train_data_sample, train_data], axis=1)

    else:
        #train_data['state_sample'] = train_data_sample['state']
        train_data['action_sample'] = train_data_sample['predict']
        # Fill 'action_sample' with 'action' where 'action_sample' is null
        '''train_data.loc[train_data['action_sample'].isnull(), 'action_sample'] = train_data.loc[
            train_data['action_sample'].isnull(), 'action']'''
        train_data = Dataset.from_pandas(train_data)

    print(train_data)
    return train_data


def generate_Pos_Sample_Dataset_Reward_generation_distill_token(sample, item_data, data):
    state = sample['state']
    #len_state = sample['len_state']
    len_state = np.count_nonzero(state != len(item_data))
    action = sample['predict']

    state_tokens = ["ITEM_{}".format(state[i]) for i in range(len_state)]
    state_tokens = " ".join(state_tokens)
    action_token = 'ITEM_{}'.format(action)
    # action = np.array(sample['action'], dtype=np.int64)
    prompt = "This user has already bought or reviewed these Industry products in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the user's purchase and review history," \
             "your score is:".format(
        state_tokens, action_token)


    data['state'].append(state)
    data['pos_sample_prompt'].append(prompt)
    data['action_sample'].append(action)

    return data

def generate_Dataset_Reward_generation_distill_token(sample, item_data, data):
    state = np.array(sample['state'], dtype=np.int64)
    len_state = sample['len_state']
    action = sample['action']

    state_tokens = ["ITEM_{}".format(state[i]) for i in range(len_state)]
    state_tokens = " ".join(state_tokens)
    action_token = 'ITEM_{}'.format(action)
    # action = np.array(sample['action'], dtype=np.int64)
    prompt = "This user has already bought or reviewed these Industry products in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the user's purchase and review history," \
             "your score is:".format(
        state_tokens, action_token)

    all_item_idxs = item_data['item_idx'].values
    all_item_idxs = all_item_idxs[all_item_idxs != action]  # remove the current action_sample

    action_neg_samples = np.random.choice(all_item_idxs, size=20,
                                      replace=False)
    group_id = random.random()
    #print(action_neg_samples)
    for action_sample in action_neg_samples:
        # Get the corresponding action_name_sample from item_data
        action_sample_token = 'ITEM_{}'.format(action_sample)
        prompt_sample = "This user has already bought or reviewed these Industry products in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the user's purchase and review history," \
             "your score is:".format(
            state_tokens, action_sample_token)

        data['state'].append(state)
        data['pos_sample_prompt'].append(prompt)
        data['neg_sample_prompt'].append(prompt_sample)
        data['action_sample'].append(action_sample)
        data['group_id'].append(group_id)

    return data


def Dataset_Reward_generation_distill_token(path, mode, item_data, negative, pos_sample=False):
    if pos_sample:
        data_sample_path = 'artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv'
        data_samples = pd.read_csv(data_sample_path)
        data = {'state': [], 'pos_sample_prompt': [], 'action_sample': [], }

        for i, sample in data_samples.iterrows():
            generate_Pos_Sample_Dataset_Reward_generation_distill_token(sample, item_data, data)

        data_samples = pd.DataFrame(data)
        print(data_samples.head(1))
        # print(data_samples)
        # data_samples.to_pickle('Dataset/RM_Sample_distill_token_neg_samples.pkl')

    else:
        '''    train_data = load_json(path)
        if mode == 'test':
            train_data = train_data
        train_data = train_data
        train_data = pd.DataFrame(train_data)
        print(train_data.head(1))
    
        data = {'state': [], 'pos_sample_prompt': [], 'neg_sample_prompt': [], 'action_sample': [], 'group_id': []}
    
        for i, sample in train_data.iterrows():
            generate_Dataset_Reward_generation_distill_token(sample, item_data, data)
    
        data_samples = pd.DataFrame(data)
        print(data_samples.head(1))
        #print(data_samples)
        data_samples.to_csv('Dataset_Reward_generation_distill_token.csv')
        data_samples.to_pickle('artifacts/rewards/Dataset_Reward_generation_distill_token.pkl')'''



        #data_samples = pd.read_pickle('Dataset/RM_Sample_distill_token_neg_samples.pkl')
        data_samples = pd.read_pickle('artifacts/rewards/Dataset_Reward_generation_distill_token.pkl')

        #print(data_samples)
        def group_key(idx):
            # Integer division by 100 gives the group for each index
            return idx // 20
        if negative:
            # Group the DataFrame by the group_key function and take the first 20 rows from each group
            #data_samples = data_samples.groupby(group_key).head(20)
            data_samples = data_samples
        else:
            data_samples = data_samples.groupby(group_key).head(1)

    # Reset the index of the new DataFrame
    data_samples = data_samples.reset_index(drop=True)
    #data_samples.to_pickle('RM_dist_item_token_llama_pos_samples.pkl')
    data_samples = Dataset.from_pandas(data_samples)
    #print(data_samples['pos_sample_prompt'])
    print(data_samples[100])
    # print(train_data)
    # print(train_data[100])

    return data_samples

def generate_Dataset_Reward_generation_distill(sample, item_data, data):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name']
    action_name = sample['action_name']
    state_name = text_filter(state_name)
    action_name = text_filter(action_name)

    # action = np.array(sample['action'], dtype=np.int64)
    pos_sample_prompt = "This user has already bought or reviewed these Industry products in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the user's purchase and review history," \
             "your score is:".format(
        state_name, action_name)

    action_sample = sample['action']
    all_item_idxs = item_data['item_idx'].values
    all_item_idxs = all_item_idxs[all_item_idxs != action_sample]  # remove the current action_sample

    action_samples = np.random.choice(all_item_idxs, size=100,
                                      replace=False)
    group_id = random.random()
    for neg_action_sample in action_samples:
        # Get the corresponding action_name_sample from item_data
        action_name_sample = item_data.loc[item_data['item_idx'] == neg_action_sample, 'track_name'].values[0]
        #print(action_name_sample, action_name_sample[:10])
        action_name_sample = text_filter(action_name_sample)

        neg_sample_prompt = "This user has already bought or reviewed these Industry products in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the user's purchase and review history," \
             "your score is:".format(
            state_name, action_name_sample)

        data['state'].append(state)
        data['pos_sample_prompt'].append(pos_sample_prompt)
        data['neg_sample_prompt'].append(neg_sample_prompt)
        data['action_name'].append(action_name_sample)
        data['neg_action_sample'].append(action_sample)
        data['group_id'].append(group_id)

    return data


def Dataset_Reward_generation_distill(path, mode, item_data, negative):
    '''train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = train_data
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))

    data = {'state': [], 'pos_sample_prompt': [], 'neg_sample_prompt': [], 'neg_action_sample': [],'action_name': [], 'group_id': []}

    for i, sample in train_data.iterrows():
        generate_Dataset_Reward_generation_distill(sample, item_data, data)

    data_samples = pd.DataFrame(data)
    print(data_samples.head(1))
    print(data_samples)
    data_samples.to_pickle('artifacts/rewards/Dataset_Reward_generation_distill.pkl')'''
    data_samples = pd.read_pickle('artifacts/rewards/Dataset_Reward_generation_distill.pkl')
    print(data_samples)
    def group_key(idx):
        # Integer division by 100 gives the group for each index
        return idx // 100
    if negative:
        # Group the DataFrame by the group_key function and take the first 20 rows from each group
        data_samples = data_samples.groupby(group_key).head(10)
    else:
        data_samples = data_samples.groupby(group_key).head(1)
    data_samples = data_samples.reset_index(drop=True)
    #print(data_samples)
    train_data = Dataset.from_pandas(data_samples)
    #print(train_data)
    print(train_data[100])
    # print(train_data)
    # print(train_data[100])

    return train_data

def load_json(filename):
    with open(filename, "r") as f:
        return json.load(f)


def save_json(file, path):
    file = json.loads(json.dumps(
        file))
    with open(path, "w") as f:
        json.dump(file, f)


def generate_text_sequence_classification(sample):
    # sample['template'].format()
    # print(sample)
    # example = sample['template'].format(sample['input'][0], sample['output'])
    # text = sample['instruction'] + '\n ' + example
    # print(text)
    '''text = "Given the watching history of current user to infer the next possible movies the user would like to watch that are different with the histories." + '\n' + "History of current user: {}".format(
        sample['input'][0]) + '\n' + "The next movie will be selected by the user is:"'''
    text = sample['input'][0]
    label = int(sample['output'])
    item_ids = sample['item_ids']
    # print(text)
    # print(label)
    return text, label, item_ids


def generate_sequence_id(sample):
    state = np.array(sample['state'], dtype=np.int64)
    next_state = np.array(sample['next_state'], dtype=np.int64)

    return state, next_state


def generate_text_inference_sequence(sample):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0]
    action_name = sample['action_name'][0]

    return state, state_name, next_state, next_state_name, action_name


def generate_text_instruction_sequence(sample):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0]
    action_name = sample['action_name'][0]

    state_name = "The user has watched movies of {} by time, the next movie he or she will watch is {}, so the motivation for selecting {} is ".format(
        state_name, action_name, action_name)
    # print(state_name)
    return state, state_name, next_state, next_state_name, action_name


def generate_text_instruction_sequence_track(sample):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0]
    action_name = sample['action_name'][0]

    state_name = "The user has considered products of {} by time, the next product he or she may buy or review is {}, so the motivation for selecting {} is ".format(
        state_name, action_name, action_name)
    # print(state_name)
    return state, state_name, next_state, next_state_name, action_name


def generate_text_instruction_sequence_reward(sample):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0]
    action_name = sample['action_name'][0]
    reward = sample['reward']
    state_name = "The user has watched movies of {} by time, the next movie he or she will watch is {}, so the motivation for selecting {} is ".format(
        state_name, action_name, action_name)
    # print(state_name)
    return state, state_name, next_state, next_state_name, action_name, reward


def generate_text_instruction_sequence_history_indusrty(sample):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0][:10]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0][:10]
    action_name = sample['action_name'][0][:10]
    state_name = 'This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}.'.format(
        state_name)
    # print(state_name)
    return state, state_name, next_state, next_state_name, action_name


def generate_text_instruction_sequence_history(sample):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0]
    action_name = sample['action_name'][0]
    state_name = 'This user has bought or reviewed these products in order: [{}]'.format(
        state_name)
    # print(state_name)
    return state, state_name, next_state, next_state_name, action_name


def load_data_negative_sample_reward_generation(path, tokenizer, mode, item_data, negative):
    '''train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = train_data  # [:100000]
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))

    data = {'state': [], 'pos_sample_prompt': [], 'neg_sample_prompt': [], 'neg_action_sample': [],'action_name': [], 'group_id': []}

    for i, sample in train_data.iterrows():
        generate_instruction_negative_sample_reward_generation(sample, item_data, data)

    data_samples = pd.DataFrame(data)
    print(data_samples.head(1))
    print(data_samples)
    data_samples.to_csv('RM_dist_reward_generate_data_samples.csv')'''
    data_samples = pd.read_csv('RM_dist_reward_generate_data_samples.csv')
    print(data_samples)
    def group_key(idx):
        # Integer division by 100 gives the group for each index
        return idx // 100
    if negative:
        # Group the DataFrame by the group_key function and take the first 20 rows from each group
        data_samples = data_samples.groupby(group_key).head(20)
    else:
        data_samples = data_samples.groupby(group_key).head(1)
    data_samples = data_samples.reset_index(drop=True)
    print(data_samples)
    train_data = Dataset.from_pandas(data_samples)
    print(train_data)
    print(train_data[100])
    # print(train_data)
    # print(train_data[100])

    return train_data

def load_data_item_token_reward_generate(path, mode, item_data, negative):
    '''train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = train_data  # [:100000]
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))

    data = {'state': [], 'prompt_pos_prompt': [], 'prompt_neg_prompt': [], 'action_sample': [], 'group_id': []}

    for i, sample in train_data.iterrows():
        generate_item_token_negative_sample(sample, item_data, data)

    data_samples = pd.DataFrame(data)
    print(data_samples.head(1))
    print(data_samples)
    data_samples.to_pickle('RM_dist_item_token_llama_neg_samples.pkl')'''
    data_samples = pd.read_pickle('RM_dist_item_token_llama_neg_samples.pkl')
    print(data_samples)
    def group_key(idx):
        # Integer division by 100 gives the group for each index
        return idx // 100
    if negative:
        # Group the DataFrame by the group_key function and take the first 20 rows from each group
        data_samples = data_samples.groupby(group_key).head(20)
    else:
        data_samples = data_samples.groupby(group_key).head(1)

    # Reset the index of the new DataFrame
    data_samples = data_samples.reset_index(drop=True)
    #data_samples.to_pickle('RM_dist_item_token_llama_pos_samples.pkl')
    data_samples = Dataset.from_pandas(data_samples)
    print(data_samples['prompt_pos_prompt'])
    print(data_samples[100])
    # print(train_data)
    # print(train_data[100])

    return data_samples


def generate_instruction_negative_sample_reward_generation(sample, item_data, data):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0][:10]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0][:10]
    action_name = sample['action_name'][0][:10]
    # action = np.array(sample['action'], dtype=np.int64)
    pos_sample_prompt = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
                 "Please score {} as the next bought or reviewed product based on the similarity between it and the user's history," \
                 "your score is:".format(
        state_name, action_name)

    action_sample = sample['action']
    all_item_idxs = item_data['item_idx'].values
    all_item_idxs = all_item_idxs[all_item_idxs != action_sample]  # remove the current action_sample

    action_samples = np.random.choice(all_item_idxs, size=100,
                                      replace=False)
    group_id = 0

    for neg_action_sample in action_samples:
        # Get the corresponding action_name_sample from item_data
        action_name_sample = item_data.loc[item_data['item_idx'] == neg_action_sample, 'title'].values[0]
        neg_sample_prompt = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
                            "Please score {} as the next bought or reviewed product based on the similarity between it and the user's history," \
                            "your score is:".format(
            state_name, action_name_sample)

        data['state'].append(state)
        data['pos_sample_prompt'].append(pos_sample_prompt)
        data['neg_sample_prompt'].append(neg_sample_prompt)
        data['action_name'].append(action_name_sample)
        data['neg_action_sample'].append(action_sample)
        data['group_id'].append(group_id)
    group_id =+1

    return data

def generate_item_token_negative_sample(sample, item_data, data):
    state = np.array(sample['state'], dtype=np.int64)
    len_state = sample['len_state']
    action = sample['action']

    state_tokens = ["ITEM_{}".format(state[i]) for i in range(len_state)]
    state_tokens = " ".join(state_tokens)
    action_token = 'ITEM_{}'.format(action)
    # action = np.array(sample['action'], dtype=np.int64)
    prompt = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the similarity between it and the user's history," \
             "your score is:".format(
        state_tokens, action_token)

    all_item_idxs = item_data['item_idx'].values
    all_item_idxs = all_item_idxs[all_item_idxs != action]  # remove the current action_sample

    action_neg_samples = np.random.choice(all_item_idxs, size=100,
                                      replace=False)
    group_id = 0
    print(action_neg_samples)
    for action_sample in action_neg_samples:
        # Get the corresponding action_name_sample from item_data
        action_sample_token = 'ITEM_{}'.format(action_sample)
        prompt_sample = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
                            "Please score {} as the next bought or reviewed product based on the similarity between it and the user's history," \
                            "your score is:".format(
            state_tokens, action_sample_token)

        data['state'].append(state)
        data['prompt_pos_prompt'].append(prompt)
        data['prompt_neg_prompt'].append(prompt_sample)
        data['action_sample'].append(action_sample)
        data['group_id'].append(group_id)

    return data

def load_data_positive_sample_reward_generation(path, tokenizer, mode, item_data):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = train_data  # [:100000]
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))

    data = {'state': [], 'pos_prompt': [], 'action': [],'action_name': [], 'group_id': []}

    for i, sample in train_data.iterrows():
        generate_instruction_positive_sample_reward_generation(sample, item_data, data)

    data_samples = pd.DataFrame(data)
    print(data_samples.head(1))
    print(data_samples)
    data_samples.to_pickle('RM_dist_positive_samples.pkl')
    # data_samples = pd.read_pickle('data_positive_samples.pkl')

    # Reset the index of the new DataFrame
    #data_samples = data_samples.reset_index(drop=True)

    train_data = Dataset.from_pandas(data_samples)
    print(train_data)
    print(train_data[100])
    # print(train_data)
    # print(train_data[100])

    return train_data


def generate_instruction_positive_sample_reward_generation(sample, item_data, data):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0][:10]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0][:10]
    action_name = sample['action_name'][0][:10]
    action = sample['action']
    # action = np.array(sample['action'], dtype=np.int64)
    prompt = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
                 "Please score {} as the next bought or reviewed product based on the similarity between it and the user's history," \
                 "your score is:".format(
        state_name, action_name)

    action_sample = sample['action']
    all_item_idxs = item_data['item_idx'].values
    all_item_idxs = all_item_idxs[all_item_idxs != action_sample]  # remove the current action_sample

    action_samples = np.random.choice(all_item_idxs, size=20,
                                      replace=False)
    group_id =+1
    data['state'].append(state)
    data['pos_prompt'].append(prompt)
    data['action'].append(action)
    data['action_name'].append(action_name)
    data['group_id'].append(group_id)

    return data


def input_item_ids(sample):
    # sample['template'].format()
    # print(sample)
    # example = sample['template'].format(sample['input'][0], '')
    # text = sample['instruction'] + '\n ' + example
    # print(text)
    text = "Given the watching history of current user to infer the next possible movies the user would like to watch that are different with the histories." + '\n' + "History of current user: {}".format(
        sample['input'][0]) + '\n' + "The next movie will be selected by the user is:  "
    label = int(sample['output'])

    return text, label


def generate_text_sequence_name_classification(sample, label):
    # sample['template'].format()
    # print(sample)
    # example = sample['template'].format(sample['input'][0], sample['output'])
    # text = sample['instruction'] + '\n ' + example
    # print(text)
    text = "Given the watching history of current user to infer the next possible movies the user would like to watch that are different with the histories." + '\n' + "History of current user: {}".format(
        sample['input'][0]) + '\n' + "The next movie will be selected by the user is:"
    # label = int(sample['output'][6:-1])
    # print(text)
    # print(label)
    return text, label


def generate_instruction_negative_sample(sample, item_data):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0][:10]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0][:10]
    action_name = sample['action_name'][0][:10]
    # action = np.array(sample['action'], dtype=np.int64)
    prompt = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the similarity between it and the user's history," \
             "your score is:".format(
        state_name, action_name)
    action_sample = sample['action']
    while action_sample == sample['action']:
        action_sample = random.choice(item_data['item_idx'].values)

        # Get the corresponding action_name_sample from item_data
    action_name_sample = item_data.loc[item_data['item_idx'] == action_sample, 'title'].values[0][:10]
    # in chronological order
    sample_prompt = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
                    "Please score {} as the next bought or reviewed product based on the similarity between it and the user's purchase and review history," \
                    "your score is:".format(
        state_name, action_name_sample)  # 2


    # print(state_name, state_name_sample)
    return state, prompt, action_name, sample_prompt, next_state, next_state_name

def generate_pairwise_with_postive_sample(sample, item_data):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0][:10]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0][:10]
    action_name = sample['action_name'][0][:10]
    # action = np.array(sample['action'], dtype=np.int64)
    prompt = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the similarity between it and the user's history," \
             "your score is:".format(
        state_name, action_name)
    action_sample = sample['action']
    while action_sample == sample['action']:
        action_sample = random.choice(item_data['item_idx'].values)

        # Get the corresponding action_name_sample from item_data
    action_name_sample = item_data.loc[item_data['item_idx'] == action_sample, 'title'].values[0][:10]
    # in chronological order
    sample_prompt = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
                    "Please score {} as the next bought or reviewed product based on the similarity between it and the user's purchase and review history," \
                    "your score is:".format(
        state_name, action_name_sample)

    pos_sample_prompt_pre= "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
                        'In the list of following 5 products:[ '.format(state_name)
    pos_sample_prompt_post = "Based on the similarity between them and the user's history, select the number of the product in the list the user most likely to buy and review. Your answer is: "


    # print(state_name, state_name_sample)
    return state, prompt, action_name, sample_prompt, next_state, next_state_name, pos_sample_prompt_pre, pos_sample_prompt_post


def generate_listwise_with_postive_sample(sample, item_data):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0][:10]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0][:10]
    action_name = sample['action_name'][0][:10]
    # action = np.array(sample['action'], dtype=np.int64)
    prompt = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
             "Please score {} as the next bought or reviewed product based on the similarity between it and the user's history," \
             "your score is:  ".format(
        state_name, action_name)
    action_sample = sample['action']
    while action_sample == sample['action']:
        action_sample = random.choice(item_data['item_idx'].values)

        # Get the corresponding action_name_sample from item_data
    action_name_sample = item_data.loc[item_data['item_idx'] == action_sample, 'title'].values[0][:10]
    # in chronological order
    sample_prompt = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
                    "Please score the list of following 10 products {} as the next bought or reviewed product based on the similarity between it and the user's purchase and review history," \
                    "your score in order: First Second third ▁fourth ▁fifth sixth seventh eighth ninth tenth".format(
        state_name, action_name_sample)


    # print(state_name, state_name_sample)
    return state, prompt, action_name, sample_prompt, next_state, next_state_name


def generate_instruction_negative_sample_reward(sample, item_data):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name']
    next_state = np.array(sample['next_state'], dtype=np.int64)
    reward = sample['reward'][0]
    reward_pos_sample = sample['reward_pos_sample'][0]


    index = random.randint(0, len(sample['reward_sample']) - 1)

    reward_sample = sample['reward_sample'][index]
    action_sample = sample['action_sample'][index]
    # reward_sample = random.choice(sample['reward_sample'])
    # action_sample = random.choice(sample['action_sample'])

    # print(reward, reward_sample)
    return state, next_state, reward, reward_pos_sample, reward_sample, action_sample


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
    all_param = 0
    name_required = []
    for module_name, module in model.named_modules():
        print(module_name)
        for param_name, param in module.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                print(param_name)
                trainable_params += param.numel()
                name_required.append(param_name)
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )
    # print(name_required)


def verify_datatypes(model):
    # Verifying the datatypes.
    dtypes = {}
    for _, p in model.named_parameters():
        dtype = p.dtype
        if dtype not in dtypes:
            dtypes[dtype] = 0
        dtypes[dtype] += p.numel()

    total = 0
    for k, v in dtypes.items():
        total += v
    for k, v in dtypes.items():
        print(k, v, v / total)


def load_data(path, tokenizer):
    train_data = load_json(path)
    # train_data = train_data[:1000]
    train_data = pd.DataFrame(train_data)
    train_data['text'] = train_data.apply(generate_text_sequence, axis=1)
    print(train_data.head(3))
    train_data = Dataset.from_pandas(train_data[['text']])
    # print(train_data)

    train_data = train_data.map(lambda samples: tokenizer(samples["text"], padding=True, truncation=True, ),
                                batched=True)
    print(train_data)
    return train_data
import re
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))
nltk.download('punkt')

from nltk.tokenize import word_tokenize

def text_filter(text):
    if text is None:
        text = ''
    elif not isinstance(text, str):
        text = str(text)
    text = text.replace('[', '').replace(']', '')
    text = text.replace("'", "")
    text = text.replace("/", "")
    text = text.replace("`", "")
    text = text.replace("\\", "")

    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\S*@\S*\s?', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\s+', ' ', text)
    #print(text)
    tokens = word_tokenize(text)
    text = [token for token in tokens if token not in stop_words]
    text = ' '.join(text)
    text = text.replace("`", "")
    text = text.replace("''", "")
    text = text.replace(":", "")
    text = text.replace(",", "")
    text = text.replace("&", "")
    text = text.replace("(", "")
    text = text.replace(")", "")
    text = text.replace(";", "")
    text = text.replace(",", "")
    text = text.replace(".", "")
    text = text.replace("# #", "")

    return text

def generate_item_text(sample):
    #item_idx = sample['item_idx']
    title = sample['title']#[:10]
    description = sample['description']#[2:100]
    #print(description[2:100])
    category = sample['category']#[27:50]
    #print(category[27:50])
    main_cat = sample['main_cat']
    brand = sample['brand']
    #description = text_filter(description)

    title = text_filter(title)
    description = text_filter(description)
    category = text_filter(category)
    main_cat = text_filter(main_cat)
    brand = text_filter(brand)

    title = title#[:20]
    description = description[:300]
    category = category#[:200]
    main_cat = main_cat[:200]
    brand = brand#[:20]
    #print(title, description, category, main_cat, brand)
    text = 'PRODUCT is titled {} from the category of {}, the brand is {}, it is described as {}'.format(title,
                                                                                                  category,
                                                                                                brand, description)
    #print(text)

    words = text.split()
    num_words = len(words)
    #print(num_words)

    #print(num_words)
    return text, num_words

def load_item_metadata(item_metadata):
    item_metadata = pd.DataFrame(item_metadata)
    item_metadata[['text', 'num_words']] = item_metadata.apply(generate_item_text, axis=1).apply(pd.Series)
    print(item_metadata.head(1))
    item_metadata_train = item_metadata[['item_idx', 'text','num_words']]
    item_metadata_train = Dataset.from_pandas(item_metadata_train)
    #print(item_metadata_train)
    return item_metadata_train

def load_data_sequence_id(path, tokenizer, mode):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    # train_data = train_data[:1000]
    train_data = pd.DataFrame(train_data)
    '''if mode == 'train':
        train_data[['state', 'state_name', 'len_state',
                    'next_state', 'next_state_name', 'len_next_state', \
            'action', 'action_name', 'is_done']] = \
            train_data.apply(generate_text_sequence_classification, axis=1).apply(
            pd.Series)
    else:
        train_data[['text', 'labels']] = train_data.apply(generate_text_inference_sequence, axis=1).apply(pd.Series)'''
    print(train_data.head(1))
    train_data[['state', 'next_state']] = train_data.apply(
        generate_sequence_id, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    '''train_data = train_data.map(lambda samples: tokenizer(samples["state_name"], padding=True, truncation=True), batched=True)
    train_data = train_data.map(lambda samples: tokenizer(samples["next_state_name"], padding=True, truncation=True), batched=True)
    train_data = train_data.map(lambda samples: tokenizer(samples["action_name"], padding=True, truncation=True), batched=True)'''
    '''{
        'state': '...',
        'state_name': {'input_ids': [101, ..., 102], 'attention_mask': [1, ..., 1]},
        'len_state': '...',
        'next_state': '...',
        'next_state_name': {'input_ids': [101, ..., 102], 'attention_mask': [1, ..., 1]},
        'len_next_state': '...',
        'action': '...',
        'action_name': {'input_ids': [101, ..., 102], 'attention_mask': [1, ..., 1]},
        'is_done': '...'
    }
    '''
    # print(train_data)
    # print(train_data[100])

    return train_data


def load_data_sequence_id_with_sample(path, tokenizer, mode, task_type):
    train_data = load_json(path)
    train_data = pd.DataFrame(train_data)
    #train_data_sample = pd.read_csv('sample_industry.csv')

    #train_data_sample = pd.read_csv('pos_sample_Industry.csv')
    if task_type=='RM_llama':
        train_data_sample = pd.read_csv('sample/pos_sample_correctIndustry_llama2.csv')
    elif task_type=='RM_mistral':
        train_data_sample = pd.read_csv('sample/pos_sample_correctIndustry.csv')
    elif task_type == 'RM_dist_llama':
        train_data_sample = pd.read_csv('sample/pos_sample_distillIndustry_llama2_8000.csv')
    elif task_type == 'RM_dist_mistral':
        train_data_sample = pd.read_csv('sample/pos_sample_distillIndustry_mistral_0.csv')
    elif task_type=='RM_item_token_llama':
        train_data_sample = pd.read_csv('artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv')
    elif task_type=='RM_item_token_mistral':
        train_data_sample = pd.read_csv('sample/pos_sample_distill_item_tokenIndustry_mistral_0.csv')
    train_data['state_sample'] = train_data_sample['state']
    train_data['action_sample'] = train_data_sample['predict']
    train_data = Dataset.from_pandas(train_data)

    print(train_data)
    return train_data


def load_data_negative_sample(path, tokenizer, mode, item_data):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))
    from functools import partial
    partial_func = partial(generate_instruction_negative_sample, item_data=item_data)
    train_data[['state', 'state_name', 'action_name', 'state_name_sample', 'next_state', 'next_state_name',
                ]] = train_data.apply(
        partial_func, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    # print(train_data)
    # print(train_data[100])

    return train_data

def load_data_pairwise_with_postive_sample(path, tokenizer, mode, item_data):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = train_data[:100000]
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))
    from functools import partial
    partial_func = partial(generate_pairwise_with_postive_sample, item_data=item_data)
    '''train_data[['state', 'state_name', 'state_name_sample', 'next_state', 'next_state_name', 'action_name']] = train_data.apply(
        generate_instruction_negative_sample, axis=1).apply(pd.Series)'''
    train_data[['state', 'truth_score_prompt', 'action_name', 'neg_score_prompt', 'next_state', 'next_state_name',
                'pos_sample_prompt_pre', 'pos_sample_prompt_post',
                ]] = train_data.apply(
        partial_func, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    # print(train_data)
    # print(train_data[100])

    return train_data


def load_data_listwise_with_postive_sample(path, tokenizer, mode, item_data):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = train_data[:100000]
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))
    from functools import partial
    partial_func = partial(generate_listwise_with_postive_sample, item_data=item_data)
    '''train_data[['state', 'state_name', 'state_name_sample', 'next_state', 'next_state_name', 'action_name']] = train_data.apply(
        generate_instruction_negative_sample, axis=1).apply(pd.Series)'''
    train_data[['state', 'truth_score_prompt', 'action_name', 'neg_score_prompt', 'next_state', 'next_state_name',
                'pos_sample_prompt_pre', 'pos_sample_prompt_post',
                ]] = train_data.apply(
        partial_func, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    # print(train_data)
    # print(train_data[100])

    return train_data
def load_data_pos_neg_sample_reward(path, tokenizer, mode, item_data, reward, reward_sample):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = train_data[:100000]
    train_data = pd.DataFrame(train_data)
    train_data["reward"] = reward
    train_data["reward_sample"] = reward_sample
    print(train_data.head(1))
    action_sample = pd.read_csv('data_samples_action.csv')['action_sample']

    action_sample_list = action_sample.tolist()

    action_sample_nested_list = [action_sample_list[i:i + 20] for i in range(0, len(action_sample_list), 20)]
    train_data["action_sample"] = action_sample_nested_list

    from functools import partial
    partial_func = partial(generate_instruction_negative_sample_reward, item_data=item_data)
    '''train_data[['state', 'state_name', 'state_name_sample', 'next_state', 'next_state_name', 'action_name']] = train_data.apply(
        generate_instruction_negative_sample, axis=1).apply(pd.Series)'''
    train_data[['state', 'state_name', 'action_name', 'next_state', 'next_state_name', 'reward', 'reward_sample',
                'neg_action_sample'
                ]] = train_data.apply(
        partial_func, axis=1).apply(pd.Series)
    train_data_sample = pd.read_csv('sample_industry.csv')
    train_data['pos_action_sample'] = train_data_sample['predict']
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    # print(train_data)
    # print(train_data[100])

    return train_data

def generate_instruction_negative_sample_reward_State(sample, item_data):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name']
    next_state = np.array(sample['next_state'], dtype=np.int64)
    reward = sample['reward'][0]
    reward_pos_sample = sample['reward_pos_sample'][0]
    len_state = sample['len_state']
    #llm_state = np.array(sample['llm_state'])
    #llm_next_state = np.array(sample['llm_next_state'])
    state_tokens = ["ITEM_{}".format(state[i]) for i in range(len_state)]
    state_tokens = " ".join(state_tokens)
    len_next_state = sample['len_next_state']
    next_state_tokens = ["ITEM_{}".format(next_state[i]) for i in range(len_next_state)]
    next_state_tokens = " ".join(next_state_tokens)


    index = random.randint(0, len(sample['reward_sample']) - 1)

    reward_sample = sample['reward_sample'][index]
    action_sample = sample['action_sample'][index]
    #reward_sample = sample['reward_sample'][:2]
    #action_sample = sample['action_sample'][:2]
    # reward_sample = random.choice(sample['reward_sample'])
    # action_sample = random.choice(sample['action_sample'])

    # print(reward, reward_sample)
    return (state, next_state, reward, reward_pos_sample, reward_sample, action_sample,
            state_tokens, next_state_tokens)

def load_data_negative_sample_reward_State(path, mode, item_data, reward, reward_sample, item_token, reward_pos_sample=None):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = pd.DataFrame(train_data)
    train_data["reward"] = reward
    train_data["reward_sample"] = reward_sample
    if reward_pos_sample is not None:
        action_pos_sample = pd.read_csv('artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv')['predict']
        #action_pos_sample = pd.read_csv('item_token/pos_sample_top50_Industry_mistral_1500.csv')['predict']

        train_data["action_pos_sample"] = action_pos_sample
        train_data["reward_pos_sample"] = reward_pos_sample
    print(train_data.head(1))
    if item_token:
        action_sample = pd.read_pickle('artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl')['action_sample']
        #llm_states = pd.read_pickle('LLM_state_generation.pkl')

    else:
        action_sample = pd.read_csv('data_samples_action.csv')['action_sample']

    action_sample_list = action_sample.tolist()

    action_sample_nested_list = [action_sample_list[i:i + 20] for i in range(0, len(action_sample_list), 20)]
    action_sample_nested_list_first_10 = [lst[:10] for lst in action_sample_nested_list]

    train_data["action_sample"] = action_sample_nested_list_first_10
    #train_data["llm_state"] = llm_states['state']
    #train_data["llm_next_state"] = llm_states['next_state']

    from functools import partial
    partial_func = partial(generate_instruction_negative_sample_reward_State, item_data=item_data)
    train_data[['state', 'next_state', 'reward', 'reward_pos_sample','reward_sample',
                'action_sample','state_tokens','next_state_tokens',
                ]] = train_data.apply(
        partial_func, axis=1).apply(pd.Series)
    print(train_data.head(1))
    #train_data.to_pickle('artifacts/states/LLM_State_train_data.pkl')
    #train_data = pd.read_pickle('artifacts/states/LLM_State_train_data.pkl').drop(['llm_state', 'llm_next_state'], axis=1)
    #print(train_data)
    train_data = Dataset.from_pandas(train_data)
    print(train_data[100])
    # print(train_data)
    # print(train_data[100])

    return train_data

def generate_instruction_negative_sample_reward(sample, item_data):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0][:10]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0][:10]
    action_name = sample['action_name'][0][:10]
    #action = np.array(sample['action'], dtype=np.int64)
    '''state_name = "This user has already bought or reviewed these Industry products in chronological order: {}." \
    "Please score {} based on the similarity between it and the user's purchase and review history," \
    "your score is:".format(
        state_name, action_name)'''
    state_name = "This user has already bought and reviewed to these products of Industry and Scientific category in chronological order: {}." \
                 "Please score {} as the next bought or reviewed product based on the similarity between it and the user's history," \
                 "your score is:".format(
        state_name, action_name)
    '''state_name ="This user has already bought or reviewed these Industry products : {}." \
                 "Please score {} as the next bought or reviewed product based on the user's purchase and review history," \
                 "your score is:".format(
        state_name, action_name)'''
    action_sample = sample['action']
    reward = sample['reward'][0]

    index = random.randint(0, len(sample['reward_sample']) - 1)

    reward_sample = sample['reward_sample'][index]
    action_sample = sample['action_sample'][index]
    #reward_sample = random.choice(sample['reward_sample'])
    #action_sample = random.choice(sample['action_sample'])

    #print(reward, reward_sample)
    return state, state_name, action_name, next_state, next_state_name, reward, reward_sample,action_sample


def load_data_pos_neg_sample_reward(path, tokenizer, mode, item_data,
                                        reward, reward_sample, task_type, item_token):
        train_data = load_json(path)
        if mode == 'test':
            train_data = train_data  # [:6000]
        train_data = train_data[:100000]
        train_data = pd.DataFrame(train_data)
        train_data["reward"] = reward
        train_data["reward_sample"] = reward_sample
        print(train_data.head(1))
        if item_token or task_type.startswith('RM_dist'):
            action_sample = \
                pd.read_pickle(
                    'artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl')['action_sample']
        else:
            action_sample = pd.read_csv('data_samples_action.csv')['action_sample']

        action_sample_list = action_sample.tolist()

        action_sample_nested_list = [action_sample_list[i:i + 20] for i in range(0, len(action_sample_list), 20)]
        if item_token:
            action_sample_nested_list_first_10 = [lst[:10] for lst in action_sample_nested_list]
            # Assign the new nested list to the 'action_sample' column
            train_data["action_sample"] = action_sample_nested_list_first_10
        else:
            train_data["action_sample"] = action_sample_nested_list

        from functools import partial
        partial_func = partial(generate_instruction_negative_sample_reward, item_data=item_data)
        train_data[['state', 'state_name', 'action_name', 'next_state', 'next_state_name', 'reward', 'reward_sample',
                    'neg_action_sample'
                    ]] = train_data.apply(
            partial_func, axis=1).apply(pd.Series)

        if task_type == 'RM_llama':
            train_data_sample = pd.read_csv('sample/pos_sample_correctIndustry_llama2.csv')
        elif task_type == 'RM_mistral':
            train_data_sample = pd.read_csv('sample/pos_sample_correctIndustry_mistral.csv')
        elif task_type == 'RM_dist_llama':
            train_data_sample = pd.read_csv('sample/pos_sample_distillIndustry_llama2_8000.csv')
        elif task_type == 'RM_dist_mistral':
            train_data_sample = pd.read_csv('sample/pos_sample_distillIndustry_mistral_0.csv')
        elif task_type == 'RM_item_token_llama':
            train_data_sample = pd.read_csv('artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv')
        elif task_type == 'RM_item_token_mistral':
            train_data_sample = pd.read_csv('sample/pos_sample_distill_item_tokenIndustry_mistral_0.csv')

        # train_data_sample = pd.read_csv('sample_industry.csv')
        train_data['pos_action_sample'] = train_data_sample['predict']
        print(train_data.head(1))
        train_data = Dataset.from_pandas(train_data)
        # print(train_data)
        print(train_data[100])

        return train_data

def load_data_negative_sample_reward(path, mode, item_data, reward, reward_sample, item_token, reward_pos_sample=None):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = pd.DataFrame(train_data)
    train_data["reward"] = reward
    train_data["reward_sample"] = reward_sample
    if reward_pos_sample is not None:
        action_pos_sample = pd.read_csv('artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv')['predict']
        train_data["action_pos_sample"] = action_pos_sample
        train_data["reward_pos_sample"] = reward_pos_sample
    print(train_data.head(1))
    if item_token:
        action_sample = pd.read_pickle('artifacts/rewards/Dataset_Reward_generation_distill_token.pkl')['action_sample']
    else:
        action_sample = pd.read_csv('data_samples_action.csv')['action_sample']

    action_sample_list = action_sample.tolist()

    action_sample_nested_list = [action_sample_list[i:i + 20] for i in range(0, len(action_sample_list), 20)]
    train_data["action_sample"] = action_sample_nested_list

    from functools import partial
    partial_func = partial(generate_instruction_negative_sample_reward, item_data=item_data)
    train_data[['state', 'next_state', 'reward', 'reward_pos_sample','reward_sample',
                'action_sample'
                ]] = train_data.apply(
        partial_func, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data[100])
    # print(train_data)
    # print(train_data[100])

    return train_data


def load_data_classification(path, tokenizer, mode):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    # train_data = train_data[:1000]
    train_data = pd.DataFrame(train_data)
    '''if mode == 'train':
        train_data[['state', 'state_name', 'len_state',
                    'next_state', 'next_state_name', 'len_next_state', \
            'action', 'action_name', 'is_done']] = \
            train_data.apply(generate_text_sequence_classification, axis=1).apply(
            pd.Series)
    else:
        train_data[['text', 'labels']] = train_data.apply(generate_text_inference_sequence, axis=1).apply(pd.Series)'''
    print(train_data.head(1))
    train_data[['state', 'state_name', 'next_state', 'next_state_name', 'action_name']] = train_data.apply(
        generate_text_inference_sequence, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    '''train_data = train_data.map(lambda samples: tokenizer(samples["state_name"], padding=True, truncation=True), batched=True)
    train_data = train_data.map(lambda samples: tokenizer(samples["next_state_name"], padding=True, truncation=True), batched=True)
    train_data = train_data.map(lambda samples: tokenizer(samples["action_name"], padding=True, truncation=True), batched=True)'''
    '''{
        'state': '...',
        'state_name': {'input_ids': [101, ..., 102], 'attention_mask': [1, ..., 1]},
        'len_state': '...',
        'next_state': '...',
        'next_state_name': {'input_ids': [101, ..., 102], 'attention_mask': [1, ..., 1]},
        'len_next_state': '...',
        'action': '...',
        'action_name': {'input_ids': [101, ..., 102], 'attention_mask': [1, ..., 1]},
        'is_done': '...'
    }
    '''
    # print(train_data)
    # print(train_data[100])

    return train_data


def generate_instruction_score(sample):
    state = np.array(sample['state'], dtype=np.int64)
    state_name = sample['state_name'][0]
    next_state = np.array(sample['next_state'], dtype=np.int64)
    next_state_name = sample['next_state_name'][0]
    action_name = sample['action_name'][0]

    state_name = "The user has bought or reviewed products of {} by time, the next product may be bought or reviewed is {}, so the motivation for selecting {} is ".format(
        state_name, action_name, action_name)

    state_name = "This user has already bought or reviewed these Industry products in chronological order: {}. The next product he or she may buy or review is {}. " \
                 "Please score {} based on the similarity between it and the user's purchase and review history," \
                 " with scores ranging from zero to five. Your score is:".format(
        state_name, action_name, action_name)
    # print(state_name)
    return state, state_name, next_state, next_state_name, action_name


def load_data_score(path, tokenizer, mode):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    train_data = train_data  # [700000:]
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))
    train_data[['state', 'state_name', 'next_state', 'next_state_name', 'action_name']] = train_data.apply(
        generate_instruction_score, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    # print(train_data)
    # print(train_data[100])

    return train_data


def load_data_classification_instruction(path, tokenizer, mode):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    # train_data = train_data[:1000]
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))
    train_data[['state', 'state_name', 'next_state', 'next_state_name', 'action_name']] = train_data.apply(
        generate_text_instruction_sequence, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])

    return train_data
    # print(train_data)
    # print(train_data[100])


def load_data_classification_instruction_track(path, tokenizer, mode):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    # train_data = train_data[:1000]
    train_data = pd.DataFrame(train_data)
    print(train_data.head(1))
    train_data[['state', 'state_name', 'next_state', 'next_state_name', 'action_name']] = train_data.apply(
        generate_text_instruction_sequence_track, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    return train_data


def load_data_instruction_generate_sample(path, tokenizer, mode, rewards=None):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:10000]  # [:6000]
    if mode == 'train':
        train_data = train_data[:100000]
    # train_data = train_data[:1000]
    train_data = pd.DataFrame(train_data)
    # train_data['reward'] = rewards
    print(train_data.head(1))
    train_data[['state', 'state_name', 'next_state', 'next_state_name', 'action_name']] = train_data.apply(
        generate_text_instruction_sequence_history_indusrty, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    # print(train_data)
    # print(train_data[100])

    return train_data


def load_data_classification_instruction_history(path, tokenizer, mode, rewards=None):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data[:10000]  # [:6000]
    if mode == 'train':
        train_data = train_data[:100000]
    # train_data = train_data[:1000]
    train_data = pd.DataFrame(train_data)
    # train_data['reward'] = rewards
    print(train_data.head(1))
    train_data[['state', 'state_name', 'next_state', 'next_state_name', 'action_name']] = train_data.apply(
        generate_text_instruction_sequence_history, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    # print(train_data)
    # print(train_data[100])

    return train_data


def load_data_classification_sample(path, tokenizer, mode):
    train_data = pd.read_pickle('train_data_sample100.pkl')[
        ['state', 'len_state', 'next_state', 'len_next_state', 'action', 'is_done']]
    print(train_data)

    train_data = Dataset.from_pandas(train_data)

    return train_data


def load_data_classification_instruction_rewards(path, tokenizer, mode, rewards=None):
    train_data = load_json(path)
    if mode == 'test':
        train_data = train_data  # [:6000]
    # train_data = train_data[:1000]
    train_data = pd.DataFrame(train_data)
    train_data['reward'] = rewards
    print(train_data.head(1))
    train_data[['state', 'state_name', 'next_state', 'next_state_name', 'action_name', 'reward']] = train_data.apply(
        generate_text_instruction_sequence_reward, axis=1).apply(pd.Series)
    print(train_data.head(1))
    train_data = Dataset.from_pandas(train_data)
    print(train_data)
    print(train_data[100]['state_name'])
    # print(train_data)
    # print(train_data[100])

    return train_data



import pandas as pd
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
# from scipy.sparse import dok_matrix
import sys
import pickle


def extract_axis_1(data, indices):
    res = []
    for i in range(data.shape[0]):
        res.append(data[i, indices[i], :])
    res = torch.stack(res, dim=0).unsqueeze(1)
    return res


def to_pickled_df(data_directory, **kwargs):
    for name, df in kwargs.items():
        df.to_pickle(os.path.join(data_directory, name + '.df'))


def pad_history(itemlist, length, pad_item):
    if len(itemlist) >= length:
        return itemlist[-length:]
    if len(itemlist) < length:
        temp = [pad_item] * (length - len(itemlist))
        itemlist.extend(temp)
        return itemlist


def set_device():
    is_cuda = torch.cuda.is_available()
    # If we have a GPU available, we'll set our device to GPU. We'll use this device variable later in our code.
    if is_cuda:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device


def prepare_dataloader(data_path, batch_size, item_num=12452, dataset=None):
    if dataset is None:
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer.df')
    elif dataset == 'val':
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer_val.df')
    elif dataset == 'test':
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer_test.df')
    else:
        raise Exception('dataset has to be either None, val or test')

    # actions
    def fun(row):
        if row['len_next_states'] in [1, 10]:
            ss = row['next_state']
        else:
            ss = row['next_state'][1:]
            ss.append(item_num)
        return ss

    # replay_buffer['next_state'] = replay_buffer.apply(lambda x: fun(x), axis=1)
    '''for i, row  in enumerate(replay_buffer['next_state']):
        row.append(26702)
        replay_buffer.loc['next_state', i] = row[1:]'''

    replay_buffer_dic = replay_buffer.to_dict()
    states = replay_buffer_dic['state'].values()
    states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in states]).long()
    len_states = replay_buffer_dic['len_state'].values()
    len_states = torch.from_numpy(np.fromiter(len_states, dtype=np.long)).long()
    actions = replay_buffer_dic['action'].values()
    actions = torch.from_numpy(np.fromiter(actions, dtype=np.long)).long()
    next_states = replay_buffer_dic['next_state'].values()

    next_states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in next_states]).long()
    len_next_states = replay_buffer_dic['len_next_states'].values()
    len_next_states = torch.from_numpy(np.fromiter(len_next_states, dtype=np.long)).long()
    is_buy = replay_buffer_dic['is_buy'].values()
    is_buy = torch.from_numpy(np.fromiter(is_buy, dtype=np.long)).long()
    is_done = replay_buffer_dic['is_done'].values()
    is_done = torch.from_numpy(np.fromiter(is_done, dtype=np.bool))
    train_data = TensorDataset(states, len_states, actions, next_states,
                               len_next_states, is_buy, is_done)
    train_loader = DataLoader(train_data, shuffle=True, num_workers=8, batch_size=batch_size, drop_last=True)
    return train_loader


def prepare_dataloader_rewards(data_path, batch_size, dataset=None):
    if dataset is None:
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer.df')
        rewards_nov = np.load(data_path + 'nov_rtgs_train.npy', allow_pickle=True)
        # for i, line in enumerate(rewards_nov):
        #   rewards_nov[i] = rewards_nov[i] - rewards_nov[i, 0]
        rewards_acc = np.load(data_path + 'acc_rtgs_train.npy', allow_pickle=True)
    elif dataset == 'val':
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer_val.df')
    elif dataset == 'test':
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer_test.df')
    else:
        raise Exception('dataset has to be either None, val or test')

    # actions
    def fun(row):
        if row['len_next_states'] in [1, 10]:
            ss = row['next_state']
        else:
            ss = row['next_state'][1:]
            ss.append(70852)
        return ss

    replay_buffer['next_state'] = replay_buffer.apply(lambda x: fun(x), axis=1)
    '''for i, row  in enumerate(replay_buffer['next_state']):
        row.append(26702)
        replay_buffer.loc['next_state', i] = row[1:]'''
    # state: states   1234
    # rewards nov buffer: 0110
    # next_state: actions 2345:0110
    # len_state: 4
    # rewards acc: 4321


    replay_buffer_dic = replay_buffer.to_dict()
    states = replay_buffer_dic['state'].values()
    states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in states]).long()
    len_states = replay_buffer_dic['len_state'].values()
    len_states = torch.from_numpy(np.fromiter(len_states, dtype=np.long)).long()
    actions = replay_buffer_dic['action'].values()
    actions = torch.from_numpy(np.fromiter(actions, dtype=np.long)).long()
    next_states = replay_buffer_dic['next_state'].values()

    next_states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in next_states]).long()
    len_next_states = replay_buffer_dic['len_next_states'].values()
    len_next_states = torch.from_numpy(np.fromiter(len_next_states, dtype=np.long)).long()
    is_buy = replay_buffer_dic['is_buy'].values()
    is_buy = torch.from_numpy(np.fromiter(is_buy, dtype=np.long)).long()
    is_done = replay_buffer_dic['is_done'].values()
    is_done = torch.from_numpy(np.fromiter(is_done, dtype=np.bool))

    acc_rtgs = torch.from_numpy(rewards_acc).float()
    acc_rtgs = acc_rtgs.unsqueeze(-1)
    nov_rtgs = torch.from_numpy(rewards_nov).float()
    nov_rtgs = nov_rtgs.unsqueeze(-1)
    # nov_rtgs = nov_rtgs/acc_rtgs

    train_data = TensorDataset(states, len_states, actions, next_states,
                               len_next_states, is_buy, is_done, acc_rtgs, nov_rtgs)
    train_loader = DataLoader(train_data, shuffle=True, batch_size=batch_size, drop_last=True)
    return train_loader


def prepare_dataloader_mulrewards(data_path, batch_size, dataset=None, item_num=None):
    if dataset is None:
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer.df')
        rewards_nov = np.load(data_path + 'nov_rtgs_train.npy', allow_pickle=True)
        # for i, line in enumerate(rewards_nov):
        #   rewards_nov[i] = rewards_nov[i] - rewards_nov[i, 0]
        rewards_acc = np.load(data_path + 'acc_rtgs_train.npy', allow_pickle=True)
        rewards_div = np.load(data_path + 'div_rtgs_train.npy', allow_pickle=True)

    elif dataset == 'val':
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer_val.df')
    elif dataset == 'test':
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer_test.df')
    else:
        raise Exception('dataset has to be either None, val or test')

    # actions
    def fun(row):
        if row['len_next_states'] == 1 or (row['len_next_states'] == 10 and row['len_state'] == 10):
            ss = row['next_state']
        else:
            ss = row['next_state'][1:]
            ss.append(item_num)
        return ss

    replay_buffer['next_state'] = replay_buffer.apply(lambda x: fun(x), axis=1)
    '''for i, row  in enumerate(replay_buffer['next_state']):
        row.append(26702)
        replay_buffer.loc['next_state', i] = row[1:]'''
    # state: states   1234
    # rewards nov buffer: 0110
    # next_state: actions 2345:0110
    # len_state: 4
    # rewards acc: 4321


    replay_buffer_dic = replay_buffer.to_dict()
    states = replay_buffer_dic['state'].values()
    states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in states]).long()
    len_states = replay_buffer_dic['len_state'].values()
    len_states = torch.from_numpy(np.fromiter(len_states, dtype=np.long)).long()
    actions = replay_buffer_dic['action'].values()
    actions = torch.from_numpy(np.fromiter(actions, dtype=np.long)).long()
    next_states = replay_buffer_dic['next_state'].values()

    next_states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in next_states]).long()
    len_next_states = replay_buffer_dic['len_next_states'].values()
    len_next_states = torch.from_numpy(np.fromiter(len_next_states, dtype=np.long)).long()
    is_buy = replay_buffer_dic['is_buy'].values()
    is_buy = torch.from_numpy(np.fromiter(is_buy, dtype=np.long)).long()
    is_done = replay_buffer_dic['is_done'].values()
    is_done = torch.from_numpy(np.fromiter(is_done, dtype=np.bool))

    acc_rtgs = torch.from_numpy(rewards_acc).float()
    acc_rtgs = acc_rtgs.unsqueeze(-1)
    nov_rtgs = torch.from_numpy(rewards_nov).float()
    nov_rtgs = nov_rtgs.unsqueeze(-1)

    div_rtgs = torch.from_numpy(rewards_div).float()
    div_rtgs = div_rtgs.unsqueeze(-1)
    # nov_rtgs = nov_rtgs/acc_rtgs

    train_data = TensorDataset(states, len_states, actions, next_states,
                               len_next_states, is_buy, is_done, acc_rtgs, nov_rtgs, div_rtgs)
    train_loader = DataLoader(train_data, shuffle=True, num_workers=16, batch_size=batch_size, drop_last=True)
    return train_loader


def prepare_dataloader_lfm_rewards(data_path, batch_size, dataset=None, item_num=None):
    if dataset is None:
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer.df')
        rewards_nov = np.load(data_path + 'nov_rtgs_train.npy', allow_pickle=True)
        # for i, line in enumerate(rewards_nov):
        #   rewards_nov[i] = rewards_nov[i] - rewards_nov[i, 0]
        rewards_acc = np.load(data_path + 'acc_rtgs_train.npy', allow_pickle=True)
        # rewards_div = np.load(data_path + 'div_rtgs_train.npy', allow_pickle=True)

    elif dataset == 'val':
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer_val.df')
    elif dataset == 'test':
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer_test.df')
    else:
        raise Exception('dataset has to be either None, val or test')

    # actions
    def fun(row):
        if row['len_next_states'] in [1, 10]:
            ss = row['next_state']
        else:
            ss = row['next_state'][1:]
            ss.append(item_num)
        return ss

    replay_buffer['next_state'] = replay_buffer.apply(lambda x: fun(x), axis=1)
    '''for i, row  in enumerate(replay_buffer['next_state']):
        row.append(26702)
        replay_buffer.loc['next_state', i] = row[1:]'''
    # state: states   1234
    # rewards nov buffer: 0110
    # next_state: actions 2345:0110
    # len_state: 4
    # rewards acc: 4321


    replay_buffer_dic = replay_buffer.to_dict()
    states = replay_buffer_dic['state'].values()
    states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in states]).long()
    len_states = replay_buffer_dic['len_state'].values()
    len_states = torch.from_numpy(np.fromiter(len_states, dtype=np.long)).long()
    actions = replay_buffer_dic['action'].values()
    actions = torch.from_numpy(np.fromiter(actions, dtype=np.long)).long()
    next_states = replay_buffer_dic['next_state'].values()

    next_states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in next_states]).long()
    len_next_states = replay_buffer_dic['len_next_states'].values()
    len_next_states = torch.from_numpy(np.fromiter(len_next_states, dtype=np.long)).long()
    is_buy = replay_buffer_dic['is_buy'].values()
    is_buy = torch.from_numpy(np.fromiter(is_buy, dtype=np.long)).long()
    is_done = replay_buffer_dic['is_done'].values()
    is_done = torch.from_numpy(np.fromiter(is_done, dtype=np.bool))

    acc_rtgs = torch.from_numpy(rewards_acc).float()
    acc_rtgs = acc_rtgs.unsqueeze(-1)
    nov_rtgs = torch.from_numpy(rewards_nov).float()
    nov_rtgs = nov_rtgs.unsqueeze(-1)

    # div_rtgs = torch.from_numpy(rewards_div).float()
    # div_rtgs = div_rtgs.unsqueeze(-1)
    # nov_rtgs = nov_rtgs/acc_rtgs

    train_data = TensorDataset(states, len_states, actions, next_states,
                               # len_next_states, is_buy, is_done, acc_rtgs, nov_rtgs, div_rtgs)
                               len_next_states, is_buy, is_done, acc_rtgs, nov_rtgs)

    train_loader = DataLoader(train_data, shuffle=True, batch_size=batch_size, drop_last=True)
    return train_loader


def prepare_dataloader_mul_rp_rewards(data_path, batch_size, dataset=None, item_num=None):
    if dataset is None:
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer.df')
        rewards_nov = np.load(data_path + 'RP_nov_rtgs_train.npy', allow_pickle=True)
        rewards_acc = np.load(data_path + 'RP_acc_rtgs_train.npy', allow_pickle=True)
        rewards_div = np.load(data_path + 'RP_div_rtgs_train.npy', allow_pickle=True)

    elif dataset == 'val':
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer_val.df')
    elif dataset == 'test':
        replay_buffer = pd.read_pickle(data_path + 'replay_buffer_test.df')
    else:
        raise Exception('dataset has to be either None, val or test')

    # actions
    def fun(row):
        if row['len_next_states'] in [1, 10]:
            ss = row['next_state']
        else:
            ss = row['next_state'][1:]
            ss.append(item_num)
        return ss

    # replay_buffer['next_state'] = replay_buffer.apply(lambda x: fun(x), axis=1)


    # state: states   1234
    # rewards nov buffer: 0110
    # next_state: actions 2345:0110
    # len_state: 4
    # rewards acc: 4321


    replay_buffer_dic = replay_buffer.to_dict()
    states = replay_buffer_dic['state'].values()
    states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in states]).long()
    len_states = replay_buffer_dic['len_state'].values()
    len_states = torch.from_numpy(np.fromiter(len_states, dtype=np.long)).long()
    actions = replay_buffer_dic['action'].values()
    actions = torch.from_numpy(np.fromiter(actions, dtype=np.long)).long()
    next_states = replay_buffer_dic['next_state'].values()

    next_states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in next_states]).long()
    len_next_states = replay_buffer_dic['len_next_states'].values()
    len_next_states = torch.from_numpy(np.fromiter(len_next_states, dtype=np.long)).long()
    is_buy = replay_buffer_dic['is_buy'].values()
    is_buy = torch.from_numpy(np.fromiter(is_buy, dtype=np.long)).long()
    is_done = replay_buffer_dic['is_done'].values()
    is_done = torch.from_numpy(np.fromiter(is_done, dtype=np.bool))

    acc_rtgs = torch.from_numpy(rewards_acc).float()
    acc_rtgs = acc_rtgs.unsqueeze(-1)
    nov_rtgs = torch.from_numpy(rewards_nov).float()
    nov_rtgs = nov_rtgs.unsqueeze(-1)

    div_rtgs = torch.from_numpy(rewards_div).float()
    div_rtgs = div_rtgs.unsqueeze(-1)
    # nov_rtgs = nov_rtgs/acc_rtgs

    train_data = TensorDataset(states, len_states, actions, next_states,
                               len_next_states, is_buy, is_done, acc_rtgs, nov_rtgs, div_rtgs)
    train_loader = DataLoader(train_data, shuffle=True, batch_size=batch_size, drop_last=True)
    return train_loader


def get_one_hot_item_sess(data_path):
    sorted_events = pd.read_csv(data_path + 'sorted_events.csv')
    item_sess_one_hot = dok_matrix(
        shape=(sorted_events.item_id.max() + 1, sorted_events.session_id.max() + 1),
        dtype=np.int32
    )
    for item_id, session_id in zip(sorted_events.item_id.values, sorted_events.session_id.values):
        item_sess_one_hot[item_id, session_id] = 1
    return item_sess_one_hot


def calculate_hit(sorted_list, topk, true_items, rewards, r_click,
                  total_reward, hit_click, ndcg_click, hit_purchase, ndcg_purchase):
    for i in range(len(topk)):
        rec_list = sorted_list[:, -topk[i]:]
        for j in range(len(true_items)):
            if true_items[j] in rec_list[j]:
                rank = topk[i] - np.argwhere(rec_list[j] == true_items[j])
                total_reward[i] += rewards[j]
                # if rewards[j] == r_click:
                hit_click[i] += 1.0
                ndcg_click[i] += 1.0 / np.log2(rank + 1)
                # else:
                #   hit_purchase[i] += 1.0
                #   ndcg_purchase[i] += 1.0 / np.log2(rank + 1)

    # return hit_click, ndcg_click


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


def calculate_hit_acce_torch(sorted_list, topk, true_items, rewards, r_click,
                             total_reward, hit_click, ndcg_click, hit_purchase, ndcg_purchase):
    # print(sorted_list.shape, true_items.shape)
    true_items = true_items.unsqueeze(dim=1)
    # print(true_items)
    rec_list20 = sorted_list[:, -20:]
    # print(rec_list20)
    rec_list20 = rec_list20 - true_items
    # print(rec_list20)

    pos_bz = torch.where(rec_list20 == 0, 1, 0)
    # print(pos_bz)
    for i in range(len(topk)):
        pos_bz_n = pos_bz[:, -topk[i]:]
        hit_click[i] += torch.sum(pos_bz_n)
        rank = topk[i] - torch.nonzero(pos_bz_n)[:, 1]
        ndcg_click[i] += sum(1.0 / torch.log2(rank + 1))


def get_last_clicks(state, len_state, k=3):
    if len_state < k:
        return state[:len_state]
    else:
        return state[len_state - k: len_state]


def calculate_session_repetitions(session_ids, top_20_preds):
    top_10_preds = [x[-10:] for x in top_20_preds]
    top_5_preds = [x[-5:] for x in top_20_preds]
    rpt_df = pd.DataFrame({
        'session_id': session_ids,
        'top_20_preds': top_20_preds,
        'top_10_preds': top_10_preds,
        'top_5_preds': top_5_preds
    })
    num_rpts_20 = 0
    num_rpts_10 = 0
    num_rpts_5 = 0
    rpt_groups = rpt_df.groupby('session_id')
    for _, group in rpt_groups:
        all_top_20 = np.concatenate(group.top_20_preds.values)
        all_top_10 = np.concatenate(group.top_10_preds.values)
        all_top_5 = np.concatenate(group.top_5_preds.values)
        num_rpts_20 += len(all_top_20) - len(np.unique(all_top_20))
        num_rpts_10 += len(all_top_10) - len(np.unique(all_top_10))
        num_rpts_5 += len(all_top_5) - len(np.unique(all_top_5))
    num_rpts_20 /= rpt_groups.ngroups
    num_rpts_10 /= rpt_groups.ngroups
    num_rpts_5 /= rpt_groups.ngroups
    return num_rpts_5, num_rpts_10, num_rpts_20


def eval_cov_nov_cov(all_top_20, item_num, data_path):
    all_top_1 = [x[-1] for x in all_top_20]
    all_top_5 = [x[-5:] for x in all_top_20]
    all_top_10 = [x[-10:] for x in all_top_20]
    # Evaluate coverage of all items
    all_top_1_concated = np.array(all_top_1)
    cov1 = len(np.unique(all_top_1_concated)) / item_num
    all_top_5_concated = np.concatenate(all_top_5)
    cov5 = len(np.unique(all_top_5_concated)) / item_num
    all_top_10_concated = np.concatenate(all_top_10)
    cov10 = len(np.unique(all_top_10_concated)) / item_num
    all_top_20_concated = np.concatenate(all_top_20)
    cov20 = len(np.unique(all_top_20_concated)) / item_num

    # Evaluate coverage of novel items
    if data_path == 'data/external/retail_rocket/':
        with open(data_path + 'less_popular_items.pkl', 'rb') as f:
            less_popular_items = pickle.load(f)
    else:
        less_popular_items = np.load(data_path + 'less_items.npy')
    less_pop_num = len(less_popular_items)
    novel_top_1_concated = np.intersect1d(all_top_1_concated, less_popular_items)
    nov_cov1 = len(novel_top_1_concated) / less_pop_num
    novel_top_5_concated = np.intersect1d(all_top_5_concated, less_popular_items)
    nov_cov5 = len(novel_top_5_concated) / less_pop_num
    novel_top_10_concated = np.intersect1d(all_top_10_concated, less_popular_items)
    nov_cov10 = len(novel_top_10_concated) / less_pop_num
    novel_top_20_concated = np.intersect1d(all_top_20_concated, less_popular_items)
    nov_cov20 = len(novel_top_20_concated) / less_pop_num
    return cov1, cov5, cov10, cov20, nov_cov1, nov_cov5, nov_cov10, nov_cov20


def calculate_div_reward(states, len_states, preds, div_rl_embedding, device):
    total_reward = 0
    cos_sim = nn.CosineSimilarity(dim=-1, eps=1e-6)
    for i in range(len(states)):
        last_click = states[i][len_states[i] - 1].to(device)
        last_click_emb = div_rl_embedding(last_click)
        top_pred = preds[i].to(device)
        top_pred_emb = div_rl_embedding(top_pred)
        current_reward = 1 - cos_sim(last_click_emb, top_pred_emb)
        total_reward += current_reward
    return total_reward


def calculate_total_nov_reward(top_20, data_path):
    if data_path == 'data/external/retail_rocket/':
        with open(data_path + 'less_popular_items.pkl', 'rb') as f:
            less_popular_items = pickle.load(f)
    else:
        less_popular_items = np.load(data_path + 'less_items.npy')
    is_less_popular_20 = np.in1d(top_20, less_popular_items).reshape(-1, 20)
    is_less_popular_1 = is_less_popular_20[:, -1]
    total_nov_reward = is_less_popular_1.sum()
    return total_nov_reward


def initialize_rel_disc_matrix(size, disc_factor=0.85):
    rel_disc_matrix = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            rel_disc_matrix[i, j] = disc_factor ** i * disc_factor ** (np.max([1, j - i]))
    return torch.tensor(rel_disc_matrix)


def get_novelty_reward_dict(data_path):
    nov_rewards_csv = pd.read_csv(data_path + 'binary_nov_reward.csv', header=None, index_col=0, squeeze=True)
    nov_rewards_dict = nov_rewards_csv.to_dict()
    print('percentage of positive reward: ', len(nov_rewards_csv[nov_rewards_csv == 1]) / len(nov_rewards_csv))
    return nov_rewards_dict


def set_stdout(results_path, file_name, write_to_file=True):
    if write_to_file:
        print('Outputs are saved to file {}'.format(results_path + file_name))
        sys.stdout = open(results_path + file_name, 'w')
    else:
        pass


def get_stats(data_path):
    data_statis = pd.read_pickle(
        data_path + 'data_statis.df')  # read data statistics, includeing state_size and item_num
    state_size = data_statis['state_size'][0]  # the length of history to define the state
    item_num = data_statis['item_num'][0]  # total number of items
    return state_size, item_num

