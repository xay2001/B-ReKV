"""Explicit one-round transfer adapters, not native QUEST/SnapKV decoding.

QUEST scoring: mit-han-lab/Quest evaluation/quest_attention.py.
SnapKV scoring: FasterDecoding/SnapKV snapkv/monkeypatch/snapkv_utils.py.
Protocol/adaptation differences are frozen in experiment_protocol.txt.
"""
import math
import time
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


def group_queries(scores, kv_heads):
    b, h, w, n = scores.shape
    if h % kv_heads:
        raise ValueError('Query head count must be divisible by KV head count')
    return scores.reshape(b, kv_heads, h // kv_heads, w, n).mean(dim=(2, 3))


def quest_page_scores(query, key, page_size=16):
    """Per KV-head page bounds, averaging receiver query tokens and GQA groups."""
    b, h, length, d = key.shape
    if query.shape[1] % h or query.shape[-1] != d:
        raise ValueError('Incompatible query/key geometry')
    pad = (-length) % page_size
    kp = F.pad(key.float(), (0, 0, 0, pad), value=float('-inf'))
    kn = F.pad(key.float(), (0, 0, 0, pad), value=float('inf'))
    hi = kp.reshape(b, h, -1, page_size, d).amax(-2)
    lo = kn.reshape(b, h, -1, page_size, d).amin(-2)
    groups = query.shape[1] // h
    hi, lo = hi.repeat_interleave(groups, 1), lo.repeat_interleave(groups, 1)
    q = query.float()
    bounds = q.clamp_min(0) @ hi.transpose(-1, -2) + q.clamp_max(0) @ lo.transpose(-1, -2)
    return group_queries(bounds, h)


def snapkv_context_scores(query, all_keys, context_length, window=32):
    """Context attention of contextual question suffix, followed by avgpool5."""
    b, h, total, d = all_keys.shape
    qlen = query.shape[-2]
    w = min(window, qlen)
    if total != context_length + qlen or query.shape[1] % h:
        raise ValueError('Unexpected SnapKV contextual query/cache geometry')
    q = query[..., -w:, :]
    keys = all_keys.repeat_interleave(query.shape[1] // h, 1)
    logits = (q.float() @ keys.float().transpose(-1, -2)) / math.sqrt(d)
    qpos = torch.arange(total-w, total, device=q.device)
    kpos = torch.arange(total, device=q.device)
    logits.masked_fill_(kpos[None, :] > qpos[:, None], float('-inf'))
    attn = logits.softmax(-1).to(query.dtype).float()[..., :context_length]
    # Sum versus mean over the fixed observation window does not change ranking.
    scores = group_queries(attn, h)
    return F.avg_pool1d(scores, kernel_size=5, stride=1, padding=2)


@torch.no_grad()
def compute_transfer_scores(cv, input_ids, cache):
    if cv.merge_mode != 'evict' or cv.budget_mode != 'uniform':
        raise ValueError('Transfer adapters require evict/uniform configuration')
    length = cache.key_cache[0].shape[-2]
    if any(k.shape[-2] != length for k in cache.key_cache):
        raise ValueError('Source cache must be uncompressed')
    cv.last_protocol_timing = {}
    cv.transfer_scores = {}
    cv._sync_tensor_device(input_ids)
    start = time.perf_counter()
    if cv.score_mode == 'quest_transfer':
        positions = torch.arange(length, length + input_ids.shape[-1], device=input_ids.device)[None]
        cv.B(input_ids=input_ids, position_ids=positions, use_cache=False,
             return_dict=True, logits_to_keep=1)
        layers = cv._receiver_layers()
        timing_key = 't_b_query_prefill'
    else:
        # DynamicCache.update concatenates; shallow tensor copies preserve the
        # pristine source cache that will subsequently be compressed/transferred.
        contextual = DynamicCache()
        for i, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache)):
            contextual.update(key, value, i)
        cv.A(input_ids=input_ids, past_key_values=contextual, use_cache=True,
             return_dict=True, logits_to_keep=1)
        if any(k.shape[-2] != length for k in cache.key_cache):
            raise RuntimeError('Contextual observation mutated source cache')
        layers = cv._sender_layers()
        timing_key = 't_a_query_encode'
    cv._sync_tensor_device(input_ids)
    cv.last_protocol_timing[timing_key] = time.perf_counter() - start
    start = time.perf_counter()
    sketch_bytes = 0
    sketch_elements = 0
    for layer, key in enumerate(cache.key_cache):
        block = layers[cv.layer_map[layer] if cv.score_mode == 'quest_transfer' else layer]
        captured = block.self_attn.attn_inputs
        if captured is None or captured['query'].shape[-2] != input_ids.shape[-1]:
            raise RuntimeError('Missing current question attention trace')
        if cv.score_mode == 'quest_transfer':
            q = captured['query'][..., -8:, :].to(torch.bfloat16).contiguous()
            cv.transfer_scores[layer] = quest_page_scores(q, key)
            sketch_bytes += q.numel() * q.element_size()
            sketch_elements += q.numel()
        else:
            cv.transfer_scores[layer] = snapkv_context_scores(captured['query'], captured['key'], length)
    cv._sync_tensor_device(input_ids)
    cv.last_protocol_timing['t_sender_score'] = time.perf_counter() - start
    quest = cv.score_mode == 'quest_transfer'
    cv.last_query_sketch_cost = {
        'protocol_version': cv.protocol_version,
        'query_sketch_mode': 'bf16' if quest else 'full_question_token_ids',
        'query_sketch_bytes': sketch_bytes if quest else input_ids.numel()*4,
        'query_sketch_elements': sketch_elements if quest else input_ids.numel(),
        'query_sketch_metadata_bytes': 8+16*cv.A_num_layers if quest else 8,
        'query_sketch_layers': cv.A_num_layers if quest else 1,
        'query_sketch_tokens': min(8, input_ids.shape[-1]) if quest else input_ids.shape[-1],
        'selector_adapter': cv.score_mode,
        'selector_headwise': True,
    }
    cv.layer_budget = {}
    cv.token_importance = None


def transfer_indices(scores, length, k, mode, sink=4, recent=8):
    if not 0 < k <= length or k < min(length, sink+recent):
        raise ValueError('Invalid transfer budget')
    positions = torch.arange(length, device=scores.device)
    if mode == 'quest_transfer':
        # Retain pages in descending bound order. The final boundary page is
        # trimmed in original source order to exactly match the KV budget.
        order = scores.argsort(dim=-1, descending=True, stable=True)
        rank = order.argsort(dim=-1, stable=True)
        priority = rank[..., positions // 16] * 16 + positions % 16
        priority = priority.float()
    elif mode == 'snapkv_transfer':
        priority = -scores.float().clone()
    else:
        raise ValueError(mode)
    mandatory = (positions < sink) | (positions >= length-recent)
    priority[..., mandatory] = float('-inf')
    keep = priority.argsort(dim=-1, stable=True)[..., :k]
    return keep.sort(dim=-1).values


def select_transfer_kv(cv, key, value, layer, k):
    if not hasattr(cv, 'transfer_scores') or layer not in cv.transfer_scores:
        raise RuntimeError('Missing adapter scores')
    keep = transfer_indices(cv.transfer_scores[layer], key.shape[-2], k,
                            cv.score_mode, cv.merge_sink, cv.merge_recent)
    index = keep.unsqueeze(-1).expand(-1, -1, -1, key.shape[-1])
    return key.gather(2, index).contiguous(), value.gather(2, index).contiguous()
