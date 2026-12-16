"""Exact log-radius chain rule for rasterization only; other losses unchanged."""

import torch
import torch.nn.functional as F


class RasterLogRadius(torch.autograd.Function):
    @staticmethod
    def forward(ctx, log_radius, exact_radius):
        return exact_radius

    @staticmethod
    def backward(ctx, gradient_log_radius):
        return gradient_log_radius, None


def install(model):
    import training_renderer as gaussian_renderer
    from rasterizer_log import diff_surfel_rasterization as raster

    assert "rasterizer_log" in raster._C.__file__, raster._C.__file__
    capture = {}
    model.get_cov_mlp.register_forward_hook(
        lambda module, args, value: capture.update(logits=value)
    )
    native = gaussian_renderer.generate_neural_gaussians

    def generate(camera, pc, visible_mask=None, is_training=False, ape_code=-1):
        capture.clear()
        values = native(camera, pc, visible_mask, is_training, ape_code)
        if not is_training:
            return values
        scaling = values[3]
        mask = values[6]
        indices = mask.nonzero(as_tuple=True)[0]
        visible = (
            visible_mask.nonzero(as_tuple=True)[0]
            if visible_mask is not None
            else torch.arange(len(pc.get_anchor), device=pc.get_anchor.device)
        )
        parent = torch.div(indices, pc.n_offsets, rounding_mode="floor")
        grid_log = pc._scaling.index_select(0, visible)[:, 3:].index_select(0, parent)
        logits = capture["logits"].reshape(-1, 6).index_select(0, indices)[:, :2]
        scaling._raster_log_radius = grid_log + F.logsigmoid(logits)
        return values

    gaussian_renderer.generate_neural_gaussians = generate
    forward = raster.GaussianRasterizer.forward

    def raster_forward(self, *args, **kwargs):
        scales = kwargs.get("scales")
        if torch.is_grad_enabled() and scales is not None and scales.requires_grad:
            assert hasattr(scales, "_raster_log_radius"), (
                "Missing log-radius derivative bridge"
            )
            assert kwargs.get("cov3D_precomp") is None, (
                "Precomputed covariance not supported by this isolated path"
            )
            kwargs["scales"] = RasterLogRadius.apply(
                scales._raster_log_radius, scales.detach()
            )
        return forward(self, *args, **kwargs)

    raster.GaussianRasterizer.forward = raster_forward
