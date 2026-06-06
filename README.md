# recsys-utils

Preprocessing utilities for sequential recommendation research.
Part of my learning toward cross-domain sequential recommendation with LLMs.

## What it does

Takes raw interaction data and produces model-ready sequences through this pipeline:

1. **Load** — parse tab-separated interactions into `(user, item, timestamp)` records.
2. **5-core filter** — iteratively remove users and items with fewer than 5 interactions, until convergence.
3. **Leave-one-out split** — per user (time-sorted): last item → test, second-to-last → validation, rest → train.
4. **Build sequences** — group each user's items into a time-ordered list.
5. **Remap ids** — renumber items into a contiguous range starting at 1 (0 reserved for padding).

## Dataset

Built and tested on [MovieLens-100K](https://grouplens.org/datasets/movielens/100k/).
Download and unzip so that `ml-100k/u.data` sits next to `preprocess.py`.

## Usage

```bash
python preprocess.py
```

Prints summary statistics for each pipeline stage.