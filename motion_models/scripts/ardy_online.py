"""Causal, simulated-clock replay. Only committed frames can become history."""
from time import perf_counter

import numpy as np

from motion_models.scripts.ardy_constraints import fixed_root_conditions


def windows(count, stride, token, horizon, observe):
    if type(stride) is not int or not 0 < stride <= horizon or stride % token:
        raise ValueError("Stride must be a positive token multiple within the horizon")
    for start in range(0, count, stride):
        x, y = observe(start)
        yield start, min(stride, count - start), float(np.degrees(np.arctan2(y, x)))


def generate_online(model, converter, prompt, steps, guidance, count, stride, observe):
    import torch

    horizon = model.gen_horizon_len
    features, lengths = model.text_encoder([prompt])
    features = features.to(model.device)
    padding = torch.arange(features.shape[1], device=model.device)[None] < int(lengths[0])
    torch.cuda.synchronize(model.device)
    history = None
    chunks = []
    updates = []
    for start, take, bearing in windows(count, stride, model.num_frames_per_token, horizon, observe):
        before = perf_counter()
        past = 0 if history is None else history.shape[1]
        # Upstream masks history internally. Hold the current bearing over the new window.
        observed, mask = fixed_root_conditions(model, np.full(past + horizon, bearing))
        samples = model.autoregressive_step(
            num_frames=past + horizon, num_denoising_steps=steps,
            motion_mask=mask, observed_motion=observed, cfg_weight=tuple(guidance),
            text_feat=features, text_pad_mask=padding, init_history_sequence=history,
            init_first_heading_angle=torch.tensor([np.deg2rad(bearing)], device=model.device,
                                                  dtype=torch.float32) if past == 0 else None,
        )
        committed = samples[:, past:past + take]
        history = committed if history is None else torch.cat([history, committed], dim=1)
        history = history[:, -horizon:].contiguous()
        decoded = model.motion_rep.inverse(committed, is_normalized=True)
        chunks.append(converter.dict_to_qpos(decoded, device=model.device)[0])
        torch.cuda.synchronize(model.device)
        updates.append(dict(frame=start, frames=take, heading_deg=bearing, history_frames=past,
                            compute_s=perf_counter() - before))
    return np.concatenate(chunks), updates
