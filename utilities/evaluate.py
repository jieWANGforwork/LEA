"""Top-k evaluation of the sequential ranking head."""

import torch

from utils import calculate_hit_acce_torch


@torch.no_grad()
def evaluate4LLMStateSAS(loader, model, device):
    topk = [1, 5, 10, 20]
    hit_clicks = [0] * len(topk)
    ndcg_clicks = [0] * len(topk)
    total_clicks = 0
    model.eval()
    for batch in loader:
        state = torch.stack(batch["state"], dim=-1).long()
        preds = model.forward_eval(state.to(device), batch["len_state"].to(device).long(), None)
        total_clicks += preds.shape[0]
        sorted_list = torch.argsort(preds, dim=-1)
        action = batch["action"].to(device).long()
        calculate_hit_acce_torch(sorted_list, topk, action, hit_clicks, ndcg_clicks)

    if not total_clicks:
        raise ValueError("The evaluation split is empty.")
    val_acc = 0
    metrics = {}
    print(f"Examples {total_clicks}")
    for i, k in enumerate(topk):
        hr_click = hit_clicks[i] / total_clicks
        ng_click = ndcg_clicks[i] / total_clicks
        val_acc = val_acc + hr_click + ng_click
        metrics[f"HR@{k}"] = float(hr_click)
        metrics[f"NDCG@{k}"] = float(ng_click)
        print(f"HR@{k} {hr_click:.6f}  NDCG@{k} {ng_click:.6f}")
    return float(val_acc), metrics, total_clicks
