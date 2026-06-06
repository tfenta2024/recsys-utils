"""
recsys-utils: preprocessing for sequential recommendation.

Pipeline: load -> 5-core filter -> leave-one-out split -> sequences -> remap ids.
Built on MovieLens-100K (u.data: user, item, rating, timestamp, tab-separated).
"""

from collections import Counter, defaultdict


def load_interactions(path):
    """Read a tab-separated u.data file into a list of interaction dicts."""
    interactions = []
    with open(path) as f:
        for line in f:
            user, item, rating, ts = line.strip().split("\t")
            interactions.append({
                "user": int(user),
                "item": int(item),
                "timestamp": int(ts),
            })
    return interactions


def five_core_filter(interactions, k=5):
    """Iteratively drop users and items with fewer than k interactions."""
    while True:
        before = len(interactions)
        user_counts = Counter(r["user"] for r in interactions)
        item_counts = Counter(r["item"] for r in interactions)
        interactions = [
            r for r in interactions
            if user_counts[r["user"]] >= k and item_counts[r["item"]] >= k
        ]
        if len(interactions) == before:
            break
    return interactions


def leave_one_out_split(interactions):
    """Per user (time-sorted): last -> test, 2nd-last -> valid, rest -> train."""
    by_user = defaultdict(list)
    for r in interactions:
        by_user[r["user"]].append(r)

    train, valid, test = [], [], []
    for user, rows in by_user.items():
        rows.sort(key=lambda r: r["timestamp"])
        if len(rows) < 3:
            train.extend(rows)
            continue
        test.append(rows[-1])
        valid.append(rows[-2])
        train.extend(rows[:-2])
    return train, valid, test


def build_sequences(interactions):
    """Turn flat interactions into {user: [item ids in time order]}."""
    by_user = defaultdict(list)
    for r in interactions:
        by_user[r["user"]].append(r)

    sequences = {}
    for user, rows in by_user.items():
        rows.sort(key=lambda r: r["timestamp"])
        sequences[user] = [r["item"] for r in rows]
    return sequences


def build_item_map(sequences):
    """Map each item id to a contiguous id starting at 1 (0 reserved for padding)."""
    item_to_idx = {}
    next_id = 1
    for seq in sequences.values():
        for item in seq:
            if item not in item_to_idx:
                item_to_idx[item] = next_id
                next_id += 1
    return item_to_idx


def remap_sequences(sequences, item_to_idx):
    """Rewrite each sequence using the contiguous item ids."""
    return {
        user: [item_to_idx[item] for item in seq]
        for user, seq in sequences.items()
    }


def main():
    """Run the full pipeline and print summary statistics."""
    interactions = load_interactions("ml-100k/u.data")
    print("loaded interactions:", len(interactions))

    filtered = five_core_filter(interactions, k=5)
    print("after 5-core filter:", len(filtered))

    sequences = build_sequences(filtered)
    item_to_idx = build_item_map(sequences)
    remapped = remap_sequences(sequences, item_to_idx)

    print("users:", len(remapped))
    print("items:", len(item_to_idx))


if __name__ == "__main__":
    main()