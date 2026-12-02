# HiCo-GS official CLCA, copied without algorithm changes.
# Source: WZ-CS/HiCo-GS a9f30393e977e14a5d9ceda13cea0687ce862271
# gaussian_renderer/__init__.py::_apply_cross_level_context
# Copyright (C) 2023, Inria; GRAPHDECO research group.
# Non-commercial research/evaluation use; see LICENSE.md and HICO_INTEGRATION.txt.
import torch


def _apply_cross_level_context(pc, feat, level):
    """
    Cross-Level Context Enhancement.
    Aggregates per-level global context and fuses parent/self/child level
    information into each anchor's feature via a lightweight MLP with residual connection.

    Args:
        pc: GaussianModel instance (provides mlp_context and feat_dim)
        feat: (N, feat_dim) anchor features for visible anchors
        level: (N, 1) integer level for each visible anchor

    Returns:
        enhanced_feat: (N, feat_dim) context-enhanced anchor features
    """
    level_squeeze = level.squeeze(dim=1)  # (N,)
    unique_levels = torch.unique(level_squeeze)

    # If only one level exists, context is trivial: self-only
    if unique_levels.shape[0] <= 1:
        self_ctx = feat.mean(dim=0)  # (feat_dim,)
        context_input = self_ctx.unsqueeze(0).expand(feat.shape[0], -1).repeat(1, 3)  # (N, feat_dim*3)
        context_delta = pc.mlp_context(context_input)
        return feat + context_delta

    # Compute per-level global context vectors
    min_level = unique_levels.min().item()
    max_level = unique_levels.max().item()

    # Pre-compute all level contexts as a dict
    level_contexts = {}
    for lv in unique_levels:
        lv_val = lv.item()
        lv_mask = (level_squeeze == lv_val)
        level_contexts[lv_val] = feat[lv_mask].mean(dim=0)  # (feat_dim,)

    # Build context_input: [parent_ctx, self_ctx, child_ctx] for each anchor
    feat_dim = pc.feat_dim
    context_input = torch.zeros(feat.shape[0], feat_dim * 3, device=feat.device, dtype=feat.dtype)

    for lv_val, ctx in level_contexts.items():
        lv_mask = (level_squeeze == lv_val)

        # Self context (middle slot)
        context_input[lv_mask, feat_dim:feat_dim*2] = ctx.unsqueeze(0)

        # Parent context (coarser level, first slot)
        parent_lv = max(lv_val - 1, min_level)
        parent_ctx = level_contexts.get(parent_lv, ctx)
        context_input[lv_mask, :feat_dim] = parent_ctx.unsqueeze(0)

        # Child context (finer level, last slot)
        child_lv = min(lv_val + 1, max_level)
        child_ctx = level_contexts.get(child_lv, ctx)
        context_input[lv_mask, feat_dim*2:] = child_ctx.unsqueeze(0)

    # MLP + residual
    context_delta = pc.mlp_context(context_input)  # (N, feat_dim)
    enhanced_feat = feat + context_delta

    return enhanced_feat
