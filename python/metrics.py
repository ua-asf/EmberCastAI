# scores predictions and defines the training loss. SegmentationMetrics counts the hits and misses
# over a validation pass and finds the cutoff with the best f1 which is then saved in the checkpoint as the guis
# cutoff. build_loss is what training minimises. training.py and evaluate.py use both.

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class SegmentationMetrics:
    """accumulates TP/FP/FN/TN plus a sample of pixels for the PR curve."""

    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.tp = self.fp = self.fn = self.tn = 0
        self.probs, self.targets, self.weights = [], [], []

    @torch.no_grad()
    def update(self, logits, target):
        probs = torch.sigmoid(logits.detach().float())
        target = (target.detach().float() > 0.5).float()
        pred = (probs > self.threshold).float()
        self.tp += int((pred * target).sum())
        self.fp += int((pred * (1 - target)).sum())
        self.fn += int(((1 - pred) * target).sum())
        self.tn += int(((1 - pred) * (1 - target)).sum())

        # keep all positives and a weighted sample of negatives. shuffle so ties don't favour positives.
        p, t = probs.reshape(-1).cpu().numpy(), target.reshape(-1).cpu().numpy()
        pos, neg = np.flatnonzero(t > 0.5), np.flatnonzero(t <= 0.5)
        n_neg = min(len(pos) * 20 + 1000, len(neg))  # most pixels are unburned; a sample is enough
        keep = np.concatenate([pos, np.random.default_rng(0).choice(neg, n_neg, replace=False)])
        # each sampled negative stands in for the ones left out
        w = np.concatenate([np.ones(len(pos)), np.full(n_neg, len(neg) / max(n_neg, 1))])
        perm = np.random.default_rng(0).permutation(len(keep))
        self.probs.append(p[keep][perm])
        self.targets.append(t[keep][perm])
        self.weights.append(w[perm])

    def compute(self) -> dict:
        tp, fp, fn, tn, eps = self.tp, self.fp, self.fn, self.tn, 1e-9
        precision, recall = tp / (tp + fp + eps), tp / (tp + fn + eps)
        out = {"iou": tp / (tp + fp + fn + eps), "f1": 2 * precision * recall / (precision + recall + eps),
               "precision": precision, "recall": recall,
               "positive_rate": (tp + fn) / max(tp + fp + fn + tn, 1)}
        if not self.probs:
            return out
        probs, t, w = (np.concatenate(a) for a in (self.probs, self.targets, self.weights))
        if t.sum() == 0:
            out.update(ap=float("nan"), best_threshold=0.5, f1_at_best_threshold=float("nan"))
            return out
        # average precision, go from the most to the least confident pixel
        order = np.argsort(-probs)
        tp_cum, fp_cum = np.cumsum(t[order] * w[order]), np.cumsum((1 - t[order]) * w[order])
        rec = tp_cum / tp_cum[-1]
        out["ap"] = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)))
        best = (0.5, -1.0)
        for thr in np.linspace(0.05, 0.95, 50):  # try 50 cutoffs and keep the best f1
            pred = probs > thr
            tp_, fp_, fn_ = (pred * t * w).sum(), (pred * (1 - t) * w).sum(), (~pred * t * w).sum()
            f1 = float(2 * tp_ / max(2 * tp_ + fp_ + fn_, 1e-9))
            if f1 > best[1]:
                best = (float(thr), f1)
        out["best_threshold"], out["f1_at_best_threshold"] = best
        return out


def format_metrics(m: dict, prefix: str = "") -> str:
    parts = [f"{k}={m[k]:.4f}" for k in ("f1", "iou", "precision", "recall") if k in m]
    if not np.isnan(m.get("ap", np.nan)):
        parts.append(f"AP={m['ap']:.4f}")
    if not np.isnan(m.get("new_f1", np.nan)):
        parts.append(f"newF1={m['new_f1']:.4f}")
    if "copy_f1" in m:
        parts.append(f"copyF1={m['copy_f1']:.4f}")
    if "f1_at_best_threshold" in m:
        parts.append(f"bestF1={m['f1_at_best_threshold']:.4f}@{m['best_threshold']:.2f}")
    return prefix + " ".join(parts)


def build_loss(cfg=None):
    """
    with 'was' (burned at the start) BCE counts newly burned pixels new_weight times, so copying
    the input outline stops being the easy answer.
    """
    new_weight = float((cfg or {}).get("new_weight", 1.0))

    def loss(logits, target, was=None):
        pos = target.sum()
        # burned pixels are rare, so we need each to count as much as the unburned ones it is outnumbered by
        pw = ((target.numel() - pos) / pos.clamp(min=1)).clamp(1.0, 100.0).detach()
        weight = None
        if was is not None and new_weight != 1.0:
            weight = 1.0 + (new_weight - 1.0) * ((target > 0.5) & ~was).float()
        bce = F.binary_cross_entropy_with_logits(logits, target, weight=weight, pos_weight=pw)
        p, t = torch.sigmoid(logits).flatten(1), target.flatten(1)
        # dice scores the overlap of predicted and real burned area per tile. only tiles
        # with some burned ground count. on a no-fire tile the dice is 1 / (sum of p + 1) so even a faint
        # 0.01 everywhere scores near 0 and would drown the fire tiles. bce teaches those tiles instead.
        has = t.sum(1) > 0
        if not has.any():
            return bce
        dice = (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)
        return 0.5 * bce + 0.5 * (1 - dice[has].mean())
    return loss
