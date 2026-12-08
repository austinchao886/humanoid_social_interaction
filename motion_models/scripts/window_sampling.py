"""Stratify training windows by demonstrated behavior for fixed-quota batches."""

import numpy as np
import torch

from motion_models.scripts.masked_flow import LABELS


def sampling_stride(settings, collection, split):
    if split == "train" and collection in settings.get("dense_train_collections", ()):
        return 1
    return settings["sample_stride"]


def window_groups(conditions, times, collection, takeover_groups, augmentation):
    groups = np.asarray(list(LABELS), dtype=object)[conditions[:, 0, 0].astype(int)]
    owners = [name for name, members in takeover_groups.items() if collection in members]
    if len(owners) > 1 or (owners and augmentation):
        raise ValueError(f"Ambiguous sampling group for {collection}")
    if owners:
        groups[:] = owners[0]
    if augmentation:
        start, stop = augmentation["interval_s"]
        groups[np.flatnonzero((times >= start) & (times < stop))] = "slow_start"
        # The augmenter appends only variants of eligible startup anchors.
        groups[len(times):] = "slow_start"
    return groups


class WindowSampler:
    def __init__(self, labels, slots, batch_size, device):
        if set(labels) != set(slots):
            raise ValueError("Training windows and configured batch groups differ")
        if any(type(n) is not int or n <= 0 for n in slots.values()) or sum(slots.values()) != batch_size:
            raise ValueError("Group counts must be positive integers summing to batch size")
        self.pools = {name: torch.as_tensor(np.flatnonzero(labels == name), device=device) for name in slots}
        self.slots = dict(slots)

    def draw(self):
        draws = []
        for name, pool in self.pools.items():
            indices = torch.randint(len(pool), (self.slots[name],), device=pool.device)
            draws.append(pool[indices])
        return torch.cat(draws)

