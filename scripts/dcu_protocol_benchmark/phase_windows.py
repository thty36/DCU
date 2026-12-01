"""Infer training windows from authorised demonstration states and actions only."""
import numpy as np


def first_run(mask, length, start=0):
    count = 0
    for index in range(start, len(mask)):
        count = count + 1 if mask[index] else 0
        if count == length:
            return index - length + 1
    return None


def infer_windows(episodes, frames, states, actions):
    episodes, frames, states, actions = map(np.asarray, (episodes, frames, states, actions))
    if states.shape != (len(episodes), 8) or actions.shape != (len(episodes), 7):
        raise ValueError('Expected original demonstration state8 and action7')
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError('Non-finite demonstration state or action')
    transport = np.zeros(len(episodes), dtype=bool)
    grasp = transport.copy()
    records = []
    for episode in sorted(set(episodes.tolist())):
        indices = np.flatnonzero(episodes == episode)
        indices = indices[np.argsort(frames[indices])]
        if len(indices) < 12 or not np.all(np.diff(frames[indices]) == 1):
            raise ValueError(f'Missing or reordered demonstration frames for episode {episode}')
        command = actions[indices, 6]
        z = states[indices, 2]
        close = first_run(command > 0, 3)
        lift = release = None
        if close is not None:
            next_open = first_run(command < 0, 3, close+3)
            lifted = (z - min(z[max(0, close-5):close+4]) >= .025) & (command > 0)
            lift = first_run(lifted, 3, close)
            if lift is not None and (next_open is None or lift < next_open):
                release = first_run(command < 0, 3, lift+3)
            else:
                lift = None
            after_grasp = (lift if lift is not None else close) + 8
            grasp[indices[max(0, close-20):after_grasp+1]] = True
            if lift is not None and release is not None and release >= lift+5:
                transport[indices[lift:release+5]] = True
        records.append({'episode': int(episode), 'first_close': close, 'lift_proxy': lift,
                        'release_proxy': release, 'transport_frames': int(transport[indices].sum()),
                        'grasp_frames': int(grasp[indices].sum())})
    return transport, grasp, records


def partition_wrist_expert_windows(episodes, frames, landmarks):
    """Partition demonstrations by the existing close, lift and release proxies."""
    episodes, frames = map(np.asarray, (episodes, frames))
    if episodes.ndim != 1 or frames.shape != episodes.shape:
        raise ValueError('Expected one episode and frame identifier per demonstration row')
    by_episode = {record['episode']: record for record in landmarks}
    if len(by_episode) != len(landmarks) or set(by_episode) != set(episodes.tolist()):
        raise ValueError('Landmarks must identify each demonstration exactly once')

    names = ('early_approach', 'grasp', 'transport', 'post_release')
    masks = {name: np.zeros(len(episodes), dtype=bool) for name in names}
    records = []
    for episode, record in sorted(by_episode.items()):
        indices = np.flatnonzero(episodes == episode)
        indices = indices[np.argsort(frames[indices])]
        if not np.all(np.diff(frames[indices]) == 1):
            raise ValueError(f'Nonconsecutive demonstration frames in episode {episode}')
        size = len(indices)
        close, lift, release = (record[key] for key in ('first_close', 'lift_proxy', 'release_proxy'))
        if not (close is None or 0 <= close < size):
            raise ValueError(f'Invalid close landmark in episode {episode}')
        if not (lift is None or (close is not None and close <= lift < size)):
            raise ValueError(f'Invalid lift landmark in episode {episode}')
        if not (release is None or (lift is not None and lift < release < size)):
            raise ValueError(f'Invalid release landmark in episode {episode}')
        grasp_start = max(0, close - 20) if close is not None else size
        transport_start = lift if lift is not None else size
        post_release_start = release + 1 if release is not None else size
        boundaries = (0, grasp_start, transport_start, post_release_start, size)
        counts = {}
        for name, start, end in zip(names, boundaries[:-1], boundaries[1:], strict=True):
            masks[name][indices[start:end]] = True
            counts[name] = end - start
        records.append({**record, 'phase_counts': counts})
    return masks, records
