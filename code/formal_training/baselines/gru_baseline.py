import os
import torch
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('LEA_CUDA_VISIBLE_DEVICES', '0'))
import sys
import torch.nn as nn
import time
import getpass
from utils import *
from evaluate import *
import setproctitle
setproctitle.setproctitle('GRU')
import wandb


class GRU(nn.Module):
    def __init__(self, hidden_size, item_num, state_size, gru_layers=1):
        super(GRU, self).__init__()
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
        self.s_fc = nn.Linear(self.hidden_size, self.item_num)

    def forward(self, states, len_states):
        # Supervised Head
        emb = self.item_embeddings(states)
        emb_packed = torch.nn.utils.rnn.pack_padded_sequence(emb, len_states, batch_first=True, enforce_sorted=False)
        emb_packed, hidden = self.gru(emb_packed)
        hidden = hidden.view(-1, hidden.shape[2])
        supervised_output = self.s_fc(hidden)
        return supervised_output

    def forward_eval(self, states, len_states):
        # Supervised Head
        len_states = len_states.cpu()
        emb = self.item_embeddings(states)
        emb_packed = torch.nn.utils.rnn.pack_padded_sequence(emb, len_states, batch_first=True, enforce_sorted=False)
        emb_packed, hidden = self.gru(emb_packed)
        state_hidden = hidden.view(-1, hidden.shape[2])
        supervised_output = self.s_fc(state_hidden)

        return supervised_output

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
    item_num = 352602
    epochs = 30
    resume = False
    resume_path = 'artifacts/external_home/{}/DT4Rec/{}_artifacts/models/sasrec_sqn0.00.00.0_910000iter.pth'.format(
        getpass.getuser(), dataset)
    resume_iter = 910000
    resume_epoch = 30
    batch_size = 100
    hidden_factor = 64
    r_click = 0.2
    r_buy = 1.0
    lr = 0.002 #0.002, 0.001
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
    if os.environ.get('WANDB_API_KEY'): wandb.login(key=os.environ['WANDB_API_KEY'])
    wandb.init(project="GRU",
               entity=os.environ.get("WANDB_ENTITY", "jojie"),
               name='Industry_GRU'
               )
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
    gru = GRU(hidden_size=args.hidden_factor,
              item_num=item_num,
              state_size=state_size,
              )

    criterion = nn.CrossEntropyLoss()
    params = list(gru.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr)

    gru.to(device)

    reward_click = args.r_click
    reward_buy = args.r_buy

    # Start training loop
    epoch_times = []
    total_step = 0
    best_val_acc = 7.5
    start = 0
    for epoch in range(0, args.epochs):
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
                gru.zero_grad()
                supervised_out = gru(state.to(device).long(), len_state)
                supervised_loss = criterion(supervised_out, action.to(device).long())
                optimizer.zero_grad()
                supervised_loss.backward()
                optimizer.step()
                total_step += 1

                if total_step == 200:
                    print('For 200 steps, {} seconds elapsed.'.format(time.time() - start_time))
                    sys.stdout.flush()

                if total_step % 30 == 0:
                    #print('Model is Vanilla GRU')
                    print('Supervised loss is %.3f' % (supervised_loss.item()))
                    print('Epoch {}......Step: {}....... Loss: {}'.format(epoch, total_step, supervised_loss.item()))
                    sys.stdout.flush()

                # if total_step == 10000:
                #     torch.save(gru.item_embeddings, args.models_path + 'gru_embedding.pt')
                #     print('EMBEDDINGS SAVED')

                if total_step >= 0 and total_step % args.eval_iter == 0:
                    print('Evaluating Vanilla gru Model')
                    evaluate4LLM(test_loader, gru, args, 'val', state_size, item_num, device)
                    gru.train()

        current_time = time.time()
        print('Epoch {}/{} Done'.format(epoch, args.epochs))
        print('Total Time Elapsed: {} seconds'.format(str(current_time - start_time)))
        epoch_times.append(current_time - start_time)
    print('Total Training Time: {} seconds'.format(str(sum(epoch_times))))
    sys.stdout.close()
