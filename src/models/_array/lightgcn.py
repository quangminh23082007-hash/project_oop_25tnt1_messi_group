"""LightGCN with exact grouped BPR gradients and portable final embeddings.

Only positive TRAIN pairs form the symmetric normalized graph. Zero-labelled
TRAIN observations are exclusions for negative sampling, never graph edges.
Torch is an optional training dependency; exported P/Q score with NumPy only.

Full-graph propagation happens once per optimizer group, not once per microbatch.
The accumulated gradient equals the complete sampled group's BPR/ego-L2
objective at fixed weights. Adam updates once per group; this is a different
optimizer schedule from the paper's common per-minibatch implementation.
"""
from __future__ import annotations

import math
from numbers import Integral, Real
import time

import numpy as np

from .base import BaseRecommender
from ._utils import positive_int, validate_pairs


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


def _real(value, name, *, strictly_positive=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not math.isfinite(value) or value < 0
            or (strictly_positive and value == 0)):
        condition = '> 0' if strictly_positive else '>= 0'
        raise ValueError(f'{name} must be finite and {condition}')
    return float(value)


class _NegativeSampler:
    """Uniform rank-to-unseen mapping; no rejection loops or Python user sets.

    For blocked item b[k] in one user's sorted history, b[k]-k is monotone.
    Unseen rank r maps to r + count(b[k]-k <= r). Encoding the user into each
    adjusted key lets one global vectorized searchsorted serve a whole batch.
    """
    def __init__(self, observed, n_users, n_items):
        self.n_items = n_items
        self.counts = np.bincount(observed[:, 0], minlength=n_users)
        self.starts = np.concatenate(([0], np.cumsum(self.counts, dtype=np.int64)))
        adjusted = observed[:, 1].astype(np.int64, copy=True)
        adjusted -= np.arange(len(observed), dtype=np.int64)
        adjusted += self.starts[observed[:, 0]]
        adjusted += observed[:, 0] * n_items
        self.adjusted = adjusted

    def sample(self, users, rng):
        users = np.asarray(users, dtype=np.int64)
        available = self.n_items - self.counts[users]
        if (available <= 0).any():
            raise ValueError('Cannot sample an unseen item for a saturated user')
        ranks = rng.integers(0, available, dtype=np.int64)
        upper = np.searchsorted(self.adjusted, users * self.n_items + ranks, side='right')
        return ranks + upper - self.starts[users]


def _normalized_graph(pairs, n_users, n_items, device='cpu'):
    """Sparse D^-1/2 A D^-1/2, with symmetric positive TRAIN edges only."""
    import torch
    users, items = pairs[:, 0], n_users + pairs[:, 1]
    rows = np.concatenate((users, items)).astype(np.int64, copy=False)
    cols = np.concatenate((items, users)).astype(np.int64, copy=False)
    degrees = np.bincount(rows, minlength=n_users+n_items).astype(np.float32)
    # All stored edges have nonzero endpoint degree; isolated rows stay empty.
    values = (1 / np.sqrt(degrees[rows] * degrees[cols])).astype(np.float32)
    indices = torch.as_tensor(np.stack((rows, cols)), dtype=torch.long, device=device)
    values = torch.as_tensor(values, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, (n_users+n_items, n_users+n_items),
                                   device=device, check_invariants=True).coalesce()


def _propagate(ego, graph, layers):
    """Uniform mean of ego and layers 1..L; no self loops or nonlinearities."""
    import torch
    result = ego / (layers + 1)
    current = ego
    for _ in range(layers):
        current = torch.sparse.mm(graph, current)
        result = result + current / (layers + 1)
    return result


def _backward_group(ego, graph, layers, triples, *, n_users, reg, batch_size):
    """Backprop exactly one sampled group, in bounded-memory microbatches.

    The caller clears ego.grad and steps its optimizer. Return the group's mean
    BPR plus per-triple ego-L2 objective. Validation/test labels are not inputs.
    """
    import torch
    import torch.nn.functional as F
    count = len(triples)
    if not count:
        raise ValueError('An optimizer group must contain at least one triple')
    propagated = _propagate(ego, graph, layers)
    detached = propagated.detach()
    final_gradient = torch.zeros_like(propagated)
    role_counts = torch.zeros(ego.shape[0], dtype=ego.dtype, device=ego.device) if reg else None
    bpr_loss = torch.zeros((), dtype=ego.dtype, device=ego.device)
    for start in range(0, count, batch_size):
        batch = torch.as_tensor(triples[start:start+batch_size], dtype=torch.long, device=ego.device)
        u, p, n = batch[:, 0], n_users+batch[:, 1], n_users+batch[:, 2]
        # These are batch-sized leaves: autograd does not allocate a full
        # node-by-factor zero gradient for every ordinary microbatch.
        uv = detached.index_select(0, u).requires_grad_(True)
        pv = detached.index_select(0, p).requires_grad_(True)
        nv = detached.index_select(0, n).requires_grad_(True)
        delta = (uv * (pv-nv)).sum(dim=1)
        loss = F.softplus(-delta).sum() / count
        grads = torch.autograd.grad(loss, (uv, pv, nv))
        for indices, values in zip((u, p, n), grads):
            final_gradient.index_add_(0, indices, values)
        if role_counts is not None:
            ones = torch.ones(len(batch), dtype=ego.dtype, device=ego.device)
            for indices in (u, p, n):
                role_counts.index_add_(0, indices, ones)
        bpr_loss += loss.detach()
    if not torch.isfinite(bpr_loss) or not torch.isfinite(final_gradient).all():
        raise FloatingPointError('LightGCN gradients are not finite; lower learning_rate')
    propagated.backward(final_gradient)
    regularizer = torch.zeros((), dtype=ego.dtype, device=ego.device)
    if role_counts is not None:
        regularizer = (.5 * reg / count) * (ego.square().sum(dim=1) * role_counts).sum()
        regularizer.backward()
    objective = bpr_loss + regularizer.detach()
    if not torch.isfinite(objective) or ego.grad is None or not torch.isfinite(ego.grad).all():
        raise FloatingPointError('LightGCN objective/gradient is not finite; lower learning_rate')
    return float(objective.detach().cpu())


class LightGCNRecommender(BaseRecommender):
    """Train on one sparse graph, export its final propagated user/item vectors."""
    parameter_names = ('P', 'Q')
    source = 'lightgcn'

    def __init__(self, factors=64, layers=2, learning_rate=.01, reg=1e-4,
                 epochs=100, seed=42, patience=10, graph_updates_per_epoch=4):
        super().__init__()
        self.factors = positive_int(factors, 'factors')
        self.layers = _nonnegative_integer(layers, 'layers')
        self.learning_rate = _real(learning_rate, 'learning_rate', strictly_positive=True)
        self.reg = _real(reg, 'reg')
        self.epochs = positive_int(epochs, 'epochs')
        self.seed = _nonnegative_integer(seed, 'seed')
        self.patience = positive_int(patience, 'patience')
        self.graph_updates_per_epoch = positive_int(graph_updates_per_epoch, 'graph_updates_per_epoch')
        self.n_users = self.n_items = 0
        self.history = []
        self.best_epoch = 0
        self.feature_info = None
        self.training_info = {}

    def config(self):
        return {name: getattr(self, name) for name in (
            'factors', 'layers', 'learning_rate', 'reg', 'epochs', 'seed',
            'patience', 'graph_updates_per_epoch')}

    def score_all(self, user_idx):
        self._check_user(user_idx)
        mask = getattr(self, "personalized_users", None)
        if mask is not None and not mask[user_idx]:
            return self.cold_start_counts.copy()
        return self.Q @ self.P[int(user_idx)]

    def _set_final_vectors(self, ego, graph):
        import torch
        with torch.no_grad():
            final = _propagate(ego, graph, self.layers)
            self.P = final[:self.n_users].detach().cpu().numpy().copy()
            self.Q = final[self.n_users:].detach().cpu().numpy().copy()
        if not np.isfinite(self.P).all() or not np.isfinite(self.Q).all():
            raise FloatingPointError('LightGCN embeddings diverged; lower learning_rate')
        self._is_fitted = True

    def fit(self, interactions, n_users, n_items, *, observed=None,
            validation_score=None, verbose=False, device='cpu', batch_size=32768):
        self._is_fitted = False
        self.history = []
        self.best_epoch = 0
        self.training_info = {}
        for name in ('P', 'Q'):
            if hasattr(self, name):
                delattr(self, name)
        try:
            self.n_users = positive_int(n_users, 'n_users')
            self.n_items = positive_int(n_items, 'n_items')
            batch_size = positive_int(batch_size, 'batch_size')
            if not isinstance(verbose, bool):
                raise ValueError('verbose must be boolean')
            if validation_score is not None and not callable(validation_score):
                raise ValueError('validation_score must be callable or None')
            if self.n_users * self.n_items > np.iinfo(np.int64).max:
                raise ValueError('Mapping is too large for exact pair-code validation')
            pairs = validate_pairs(interactions, self.n_users, self.n_items)
            observed = pairs if observed is None else validate_pairs(observed, self.n_users, self.n_items)
            codes = observed[:, 0] * self.n_items + observed[:, 1]
            positive_codes = pairs[:, 0] * self.n_items + pairs[:, 1]
            positions = np.searchsorted(codes, positive_codes)
            if (positions >= len(codes)).any() or not np.array_equal(
                    codes[np.minimum(positions, len(codes)-1)], positive_codes):
                raise ValueError('observed TRAIN history must include every positive TRAIN pair')
            del codes, positive_codes, positions
            sampler = _NegativeSampler(observed, self.n_users, self.n_items)
            eligible = sampler.counts[pairs[:, 0]] < self.n_items
            usable = pairs[eligible]
            self.skipped_pairs = int((~eligible).sum())
            if not len(usable):
                raise ValueError('No valid BPR triples: all positive users have seen every catalog item')
            import torch
            selected = torch.device(device)
            if selected.type not in ('cpu', 'cuda'):
                raise ValueError('LightGCN device must be cpu or an indexed CUDA device')
            if selected.type == 'cuda':
                index = 0 if selected.index is None else selected.index
                if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                    raise RuntimeError('Requested CUDA GPU is unavailable; enable a Kaggle GPU or explicitly use cpu')
                selected = torch.device(f'cuda:{index}')
            graph = _normalized_graph(pairs, self.n_users, self.n_items, selected)
            generator = torch.Generator(device=selected).manual_seed(self.seed)
            initial = torch.empty((self.n_users+self.n_items, self.factors),
                                  dtype=torch.float32, device=selected)
            initial.normal_(mean=0, std=.1, generator=generator)
            ego = torch.nn.Parameter(initial)
            optimizer = torch.optim.Adam([ego], lr=self.learning_rate)
            rng = np.random.default_rng(self.seed)
            group_count = min(self.graph_updates_per_epoch, len(usable))
            self.training_info = {
                'backend': 'pytorch-lightgcn', 'optimizer': 'Adam',
                'actual_device': str(selected), 'dtype': 'float32',
                'torch_version': str(torch.__version__), 'seed': self.seed,
                'graph_policy': 'undirected positive TRAIN edges only; no validation/test/negative edges',
                'graph_normalization': 'D^-1/2 A D^-1/2; no self loops',
                'aggregation': 'uniform mean of ego and all propagated layers',
                'graph_positive_pairs': len(pairs), 'graph_directed_edges': 2*len(pairs),
                'observed_train_pairs': len(observed),
                'negative_policy': 'uniform unseen TRAIN-catalog item; every observed TRAIN pair excluded',
                'negative_sampler': 'exact uniform complement-rank mapping with sorted adjusted keys',
                'objective': 'mean BPR softplus plus per-triple ego L2/2',
                'optimizer_schedule': 'one exact accumulated gradient Adam step per full-graph group; not per microbatch',
                'configured_graph_updates_per_epoch': self.graph_updates_per_epoch,
                'actual_graph_updates_per_epoch': group_count, 'batch_size': batch_size,
                'eligible_training_pairs': len(usable), 'skipped_saturated_positive_pairs': self.skipped_pairs,
                'export_representation': 'final propagated P/Q; graph and Torch unnecessary for CPU scoring',
                'reproducibility': 'seeded sampling/initialization; sparse CUDA reductions may vary by hardware/software',
            }
            best_value, stale, best_ego = -math.inf, 0, None
            for epoch in range(1, self.epochs+1):
                started = time.perf_counter()
                order = rng.permutation(len(usable))
                total_loss = 0.0
                for indices in np.array_split(order, group_count):
                    positives = usable[indices]
                    negatives = sampler.sample(positives[:, 0], rng)
                    triples = np.column_stack((positives, negatives))
                    optimizer.zero_grad(set_to_none=True)
                    loss = _backward_group(ego, graph, self.layers, triples,
                                           n_users=self.n_users, reg=self.reg, batch_size=batch_size)
                    optimizer.step()
                    with torch.no_grad():
                        if not torch.isfinite(ego).all():
                            raise FloatingPointError('LightGCN embeddings diverged; lower learning_rate')
                    total_loss += loss * len(indices)
                training_seconds = time.perf_counter()-started
                validation_started = time.perf_counter()
                self._set_final_vectors(ego, graph)
                row = {'epoch': epoch, 'sampled_loss': total_loss/len(usable),
                       'training_seconds': training_seconds, 'graph_updates': group_count,
                       'training_examples': len(usable)}
                if validation_score is not None:
                    value = validation_score(self)
                    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                            or not math.isfinite(value)):
                        raise ValueError('validation_score must return a finite real scalar to maximize')
                    value = float(value)
                    row['validation_ndcg'] = value
                    if value > best_value+1e-12:
                        best_value, stale, self.best_epoch = value, 0, epoch
                        best_ego = ego.detach().to(device='cpu', copy=True)
                    else:
                        stale += 1
                else:
                    self.best_epoch = epoch
                row['validation_seconds'] = time.perf_counter()-validation_started
                self.history.append(row)
                if verbose:
                    print(row, flush=True)
                if validation_score is not None and stale >= self.patience:
                    break
            if best_ego is not None:
                with torch.no_grad():
                    ego.copy_(best_ego.to(selected))
            self._set_final_vectors(ego, graph)
            return self
        except BaseException:
            self._is_fitted = False
            raise


__all__ = ['LightGCNRecommender']
