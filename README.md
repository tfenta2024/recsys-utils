# recsys-utils

Sequential recommendation utilities and a from-scratch SASRec implementation.
Part of my learning toward cross-domain sequential recommendation with LLMs.

## Contents

- **`preprocess.py`** — data pipeline: load interactions, 5-core filter, leave-one-out split.
- **`model.py`** — SASRec and its building blocks (causal self-attention, Transformer blocks),
  built from primitives. Importable and dataset-agnostic.
- **`train.py`** — runnable end-to-end script: downloads MovieLens-100K, trains SASRec with
  mini-batching and early stopping, and reports HR@10 / NDCG@10.

## Setup

```bash
pip install -r requirements.txt
```

A GPU is recommended for training (the code uses CUDA automatically if available).

## Usage

Run the full pipeline — download, train, evaluate — with one command:

```bash
python train.py
```

This trains a 2-block SASRec (dim 64) on MovieLens-100K and prints the final
test HR@10 and NDCG@10. Training stops automatically via early stopping on a
held-out validation item.

## Model

SASRec (Kang & McAuley, 2018): item + positional embeddings, a stack of causal
self-attention Transformer blocks, and a weight-tied prediction head that scores
every item at every sequence position. Built and trained from scratch as a
learning exercise, with evaluation following the standard leave-one-out protocol.

## Notes

- Item id `0` is reserved for padding throughout.
- Evaluation uses full-ranking (all items), not sampled negatives.
- This is a teaching-grade implementation; numbers are a solid baseline rather
  than fully tuned to the published results.