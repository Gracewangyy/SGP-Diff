"""Select six candidates as three disjoint TP-ordered pairs."""

from itertools import combinations, islice

import torch

from .reward import EPSILON, dilate, score


def window_dice(labels, truth):
    tp = (labels & truth).sum(dim=(2, 3, 4)).float()
    counts = labels.sum(dim=(2, 3, 4)) + truth.sum(dim=(2, 3, 4))
    return (2 * tp + EPSILON) / (counts.float() + EPSILON)


def ranked_pairs(tp, fp, near_fp, source_order):
    pairs = []
    for left, right in combinations(range(len(tp)), 2):
        left_wins = tp[left] >= tp[right] if source_order else tp[left] > tp[right]
        winner, loser = (left, right) if left_wins else (right, left)
        pairs.append((winner, loser, tp[winner] - tp[loser],
                      abs(fp[winner] - fp[loser]), abs(near_fp[winner] - near_fp[loser])))
    if source_order:
        pairs.sort(key=lambda pair: (-pair[2], pair[3], pair[4]))
    else:
        pairs.sort(key=lambda pair: (-pair[2], pair[3], pair[4], pair[0], pair[1]))
    return pairs


def disjoint_groups(pairs, pairs_per_group):
    def extend(start, occupied, group):
        if len(group) == pairs_per_group:
            yield group
            return
        for index in range(start, len(pairs) - (pairs_per_group - len(group)) + 1):
            winner, loser, *_ = pairs[index]
            mask = (1 << winner) | (1 << loser)
            if not occupied & mask:
                yield from extend(index + 1, occupied | mask, (*group, pairs[index]))

    yield from extend(0, 0, ())


def degenerate(labels):
    flat = labels.flatten(2)
    return (~flat.any(2) | flat.all(2)).any(1)


@torch.no_grad()
def select(probabilities, target, config):
    """Return source IDs, rewards, accepted windows, and the pairing trace."""
    source_order = config["pair_order"] == "source_index"
    label_threshold = config["threshold"]
    group_size = config["group_size"]
    groups_to_check = config["max_group_attempts"]
    minimum_span = config["min_reward_span"]
    reward_settings = config["reward"]

    labels = probabilities >= label_threshold
    truth = (target > 0.5)[:, None]
    near_truth = (dilate(truth[:, 0].float(), 2).bool() & ~truth[:, 0])[:, None]
    dice = window_dice(labels, truth)
    if source_order:
        pool_order = torch.arange(dice.shape[1], device=dice.device).expand_as(dice)
        winners = dice.topk(group_size // 2, dim=1, largest=True, sorted=True).indices
        eligible_worst = dice.scatter(1, winners, float("inf"))
        losers = eligible_worst.topk(group_size // 2, dim=1, largest=False, sorted=True).indices
        fallback = torch.cat((winners, losers), dim=1)
    else:
        pool_order = torch.argsort(dice, dim=1, stable=True)
        fallback = pool_order[:, :1].expand(-1, group_size)
    tp_count = (labels & truth).flatten(2).sum(2).gather(1, pool_order).tolist()
    fp_count = (labels & ~truth).flatten(2).sum(2).gather(1, pool_order).tolist()
    near_fp_count = (labels & near_truth).flatten(2).sum(2).gather(1, pool_order).tolist()
    source_ids = pool_order.tolist()

    chosen = fallback.clone()
    selected_rewards = torch.zeros_like(chosen, dtype=torch.float32)
    accepted_rows = torch.zeros(len(target), dtype=torch.bool, device=target.device)
    audit = []
    for row, (tp, fp, near_fp, ids) in enumerate(zip(tp_count, fp_count, near_fp_count, source_ids, strict=True)):
        record = dict(eligible_pairs=0, attempts=0, reward_order_rejected=0, reward_span_rejected=0,
                      largest_reward_span_checked=None, accepted=False)
        pairs = ranked_pairs(tp, fp, near_fp, source_order)
        record["eligible_pairs"] = len(pairs)
        cached_scores = {}
        for pair_group in islice(disjoint_groups(pairs, group_size // 2), groups_to_check):
            record["attempts"] += 1
            ordered = [ids[index] for pair in pair_group for index in pair[:2]]
            indices = tuple(sorted(ordered) if source_order else ordered)
            if indices not in cached_scores:
                group = probabilities[row:row + 1, list(indices)]
                rewards = score(group, target[row:row + 1], reward_settings, label_threshold)[0]
                checked = not source_order or (
                    bool(rewards.max() - rewards.min() >= config["std_floor"])
                    and not bool(degenerate(group >= label_threshold)[0])
                    and bool(truth[row].sum() >= 32)
                )
                cached_scores[indices] = (rewards, checked)
            rewards, checked = cached_scores[indices]
            if source_order:
                reward_by_id = dict(zip(indices, rewards.tolist(), strict=True))
                ordered_rewards = [reward_by_id[index] for index in ordered]
                ordered_correctly = all(ordered_rewards[i] > ordered_rewards[i + 1]
                                        for i in range(0, group_size, 2))
                span = max(ordered_rewards) - min(ordered_rewards)
            else:
                ordered_correctly = bool((rewards[::2] > rewards[1::2]).all())
                span = float(rewards.max() - rewards.min())
            old_span = record["largest_reward_span_checked"]
            record["largest_reward_span_checked"] = span if old_span is None else max(span, old_span)
            if not ordered_correctly:
                record["reward_order_rejected"] += 1
                continue
            if not checked or span < minimum_span:
                record["reward_span_rejected"] += 1
                continue
            chosen[row] = chosen.new_tensor(indices)
            selected_rewards[row] = rewards
            accepted_rows[row] = True
            record.update(accepted=True, reward_span=span,
                          pairs=[dict(winner=ids[winner], loser=ids[loser], tp_gain=gain,
                                      abs_fp_delta=fp_delta, abs_near_fp_delta=near_delta)
                                 for winner, loser, gain, fp_delta, near_delta in pair_group])
            break
        audit.append(record)

    rows = torch.arange(len(target), device=target.device)[:, None]
    selected_probabilities = probabilities[rows, chosen]
    if source_order:
        # The retinal trainers score all six windows again in batch order. The
        # Dice fallback remains in the scoring batch but carries no preference.
        selected_rewards = score(selected_probabilities, target, reward_settings, label_threshold)
        selected_labels = selected_probabilities >= label_threshold
        disagreement = (selected_labels.any(1) & ~selected_labels.all(1)).flatten(1).any(1)
        accepted_rows &= ((selected_rewards.max(1).values - selected_rewards.min(1).values >= minimum_span)
                          & ~degenerate(selected_labels)
                          & disagreement
                          & (truth.flatten(1).sum(1) >= 32))
    return dict(probabilities=selected_probabilities, indices=chosen, rewards=selected_rewards,
                valid=accepted_rows, pool_dice=dice, dice=dice.gather(1, chosen), audit=audit)
