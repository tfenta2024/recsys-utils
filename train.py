"""
train.py — end-to-end SASRec training on MovieLens-100K.

Run with:  python train.py

Downloads the dataset if needed, builds sequences via preprocess.py, trains
SASRec with mini-batching and early stopping, and prints final HR@10 / NDCG@10.
"""

import os
import urllib.request
import zipfile
from collections import defaultdict

import torch
import torch.nn as nn

from preprocess import load_interactions, five_core_filter
from model import SASRec


# ----------------------------------------------------------------------
# Data preparation
# ----------------------------------------------------------------------

def download_movielens(path="ml-100k"):
    """Download and unzip MovieLens-100K if it isn't already present."""
    if os.path.exists(os.path.join(path, "u.data")):
        return
    url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
    urllib.request.urlretrieve(url, "ml-100k.zip")
    with zipfile.ZipFile("ml-100k.zip") as z:
        z.extractall(".")


def build_sequences(interactions):
    """Group interactions into per-user, time-ordered item-id lists."""
    by_user = defaultdict(list)
    for r in interactions:
        by_user[r["user"]].append(r)
    sequences = {}
    for user, rows in by_user.items():
        rows.sort(key=lambda r: r["timestamp"])
        sequences[user] = [r["item"] for r in rows]
    return sequences


def build_item_map(sequences):
    """Map item ids to a contiguous range starting at 1 (0 = padding)."""
    item_to_idx = {}
    next_id = 1
    for seq in sequences.values():
        for item in seq:
            if item not in item_to_idx:
                item_to_idx[item] = next_id
                next_id += 1
    return item_to_idx


def remap_sequences(sequences, item_to_idx):
    return {u: [item_to_idx[i] for i in seq] for u, seq in sequences.items()}


def pad_sequence(seq, max_len):
    """Truncate to the most recent max_len items, then left-pad with 0s."""
    seq = seq[-max_len:]
    return [0] * (max_len - len(seq)) + seq


def make_training_tensors(remapped, max_len, device):
    """Build padded (input, target) tensors from training sequences."""
    inputs, targets = [], []
    for seq in remapped.values():
        train_seq = seq[:-2]                 # drop valid + test items (no leakage)
        if len(train_seq) < 2:
            continue
        inputs.append(pad_sequence(train_seq[:-1], max_len))   # input
        targets.append(pad_sequence(train_seq[1:], max_len))   # target (shifted left)
    x = torch.tensor(inputs, dtype=torch.long).to(device)
    y = torch.tensor(targets, dtype=torch.long).to(device)
    return x, y


# ----------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------

def get_batches(x, y, batch_size):
    """Yield shuffled mini-batches over the user dimension."""
    perm = torch.randperm(x.size(0))
    for i in range(0, x.size(0), batch_size):
        idx = perm[i:i + batch_size]
        yield x[idx], y[idx]


def evaluate_split(model, remapped, max_len, device, k=10, split="test"):
    """HR@k and NDCG@k. split='test' holds out the last item; 'valid' the 2nd-last."""
    model.eval()
    hits, ndcg, n = 0, 0.0, 0
    with torch.no_grad():
        for seq in remapped.values():
            if len(seq) < 3:
                continue
            if split == "test":
                true_item, history = seq[-1], seq[:-1]
            else:
                true_item, history = seq[-2], seq[:-2]
            x = torch.tensor([pad_sequence(history, max_len)],
                             dtype=torch.long).to(device)
            scores = model(x)[0, -1]
            rank = (scores > scores[true_item]).sum().item()
            if rank < k:
                hits += 1
                ndcg += 1.0 / torch.log2(torch.tensor(rank + 2.0)).item()
            n += 1
    return hits / n, ndcg / n


def train(model, x, y, remapped, max_len, device,
          lr=0.002, batch_size=128, max_epochs=1000, patience=50):
    """Mini-batched training with validation-based early stopping."""
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    num_items = model.num_items

    best_val, best_state, no_improve = 0.0, None, 0
    for epoch in range(max_epochs):
        model.train()
        for xb, yb in get_batches(x, y, batch_size):
            logits = model(xb)
            loss = loss_fn(logits.reshape(-1, num_items + 1), yb.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_hr, _ = evaluate_split(model, remapped, max_len, device, split="valid")
        if val_hr > best_val:
            best_val = val_hr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0:
            print(f"epoch {epoch:3d}  val HR@10 {val_hr:.4f}  best {best_val:.4f}")
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}. Best val HR@10: {best_val:.4f}")
            break

    model.load_state_dict(best_state)
    return model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    max_len = 200
    print("device:", device)

    download_movielens()
    interactions = load_interactions("ml-100k/u.data")
    interactions = five_core_filter(interactions, k=5)

    sequences = build_sequences(interactions)
    item_to_idx = build_item_map(sequences)
    remapped = remap_sequences(sequences, item_to_idx)
    num_items = len(item_to_idx)
    print(f"users: {len(remapped)}  items: {num_items}")

    x, y = make_training_tensors(remapped, max_len, device)

    torch.manual_seed(42)
    model = SASRec(num_items, max_len, dim=64, n_blocks=2, dropout=0.2).to(device)
    model = train(model, x, y, remapped, max_len, device)

    test_hr, test_ndcg = evaluate_split(model, remapped, max_len, device, split="test")
    print(f"\nFINAL  HR@10: {test_hr:.4f}   NDCG@10: {test_ndcg:.4f}")


if __name__ == "__main__":
    main()