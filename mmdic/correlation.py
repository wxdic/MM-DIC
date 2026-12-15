"""Correlation operators for the MMDIC matching and refinement stages."""

import torch
import torch.nn.functional as F

from .geometry import bilinear_sample


class CorrelationPyramid:
    """All-pairs correlation pyramid with local lookup (RAFT-style)."""

    def __init__(self, fmap1, fmap2, num_levels=4, radius=4):
        self.num_levels = num_levels
        self.radius = radius
        self.corr_pyramid = []

        corr = self._all_pairs_correlation(fmap1, fmap2)
        batch, h1, w1, dim, h2, w2 = corr.shape
        corr = corr.reshape(batch * h1 * w1, dim, h2, w2)

        self.corr_pyramid.append(corr)
        for _ in range(self.num_levels - 1):
            corr = F.avg_pool2d(corr, 2, stride=2)
            self.corr_pyramid.append(corr)

    @staticmethod
    def _all_pairs_correlation(fmap1, fmap2):
        batch, dim, ht, wd = fmap1.shape
        fmap1 = fmap1.reshape(batch, dim, ht * wd)
        fmap2 = fmap2.reshape(batch, dim, ht * wd)

        corr = torch.matmul(fmap1.transpose(1, 2), fmap2)
        corr = corr.view(batch, ht, wd, 1, ht, wd)
        return corr / (dim ** 0.5)

    def __call__(self, coords):
        r = self.radius
        coords = coords.permute(0, 2, 3, 1)
        batch, h1, w1, _ = coords.shape
        out_pyramid = []

        for i in range(self.num_levels):
            corr = self.corr_pyramid[i]
            dx = torch.linspace(-r, r, 2 * r + 1, device=coords.device)
            dy = torch.linspace(-r, r, 2 * r + 1, device=coords.device)
            delta = torch.stack(torch.meshgrid(dy, dx, indexing='ij'), dim=-1)

            centroid_lvl = coords.reshape(batch * h1 * w1, 1, 1, 2) / (2 ** i)
            delta_lvl = delta.view(1, 2 * r + 1, 2 * r + 1, 2)
            coords_lvl = centroid_lvl + delta_lvl

            corr = bilinear_sample(corr, coords_lvl)
            corr = corr.view(batch, h1, w1, -1)
            out_pyramid.append(corr)

        out = torch.cat(out_pyramid, dim=-1)
        return out.permute(0, 3, 1, 2).contiguous().float()


class LocalCorrelation:
    """On-the-fly local correlation for memory-efficient full-resolution use."""

    def __init__(self, fmap1, fmap2, num_levels=1, radius=1):
        self.fmap1 = fmap1
        self.fmap2 = fmap2
        self.num_levels = num_levels
        self.radius = radius
        self.batch, self.dim, self.ht, self.wd = fmap1.shape

    def __call__(self, coords):
        r = self.radius
        coords = coords.permute(0, 2, 3, 1)  # [B, H, W, 2]
        batch, h1, w1, _ = coords.shape
        out_pyramid = []

        for i in range(self.num_levels):
            dx = torch.linspace(-r, r, 2 * r + 1, device=coords.device)
            dy = torch.linspace(-r, r, 2 * r + 1, device=coords.device)
            delta = torch.stack(torch.meshgrid(dy, dx, indexing='ij'), dim=-1)
            delta_flat = delta.reshape(-1, 2)

            centroid_lvl = coords / (2 ** i)
            centroid_norm = centroid_lvl.clone()
            centroid_norm[..., 0] = 2.0 * centroid_lvl[..., 0] / (self.wd - 1) - 1.0
            centroid_norm[..., 1] = 2.0 * centroid_lvl[..., 1] / (self.ht - 1) - 1.0

            delta_norm = delta_flat.clone()
            delta_norm[:, 0] = delta_flat[:, 0] * 2.0 / (self.wd - 1)
            delta_norm[:, 1] = delta_flat[:, 1] * 2.0 / (self.ht - 1)

            coords_norm = centroid_norm.unsqueeze(3) + delta_norm[None, None, None]
            coords_norm = coords_norm.reshape(batch, h1, w1 * (2 * r + 1) ** 2, 2)

            sampled = F.grid_sample(self.fmap2, coords_norm,
                                    mode='bilinear', padding_mode='zeros', align_corners=True)
            sampled = sampled.view(batch, self.dim, h1, w1, (2 * r + 1) ** 2)

            corr = torch.sum(self.fmap1.unsqueeze(-1) * sampled, dim=1)
            corr = corr / (self.dim ** 0.5)
            out_pyramid.append(corr)

        out = torch.cat(out_pyramid, dim=-1)
        return out.permute(0, 3, 1, 2).contiguous().float()


class SubpixelCorrelation:
    """Subpixel sampling of the correlation volume.

    Samples a (2 * radius / step + 1)^2 neighborhood around each query point
    with bilinear interpolation.
    """

    def __init__(self, fmap1, fmap2, radius=1.0, step=0.25):
        self.fmap1 = fmap1
        self.fmap2 = fmap2
        self.radius = float(radius)
        self.step = float(step)
        self.batch, self.dim, self.ht, self.wd = fmap1.shape

        offsets = torch.linspace(-self.radius, self.radius,
                                 int((2 * self.radius) / self.step) + 1,
                                 device=fmap1.device)
        dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
        self.delta = torch.stack([dx, dy], dim=-1).view(-1, 2)

        self.delta_norm = self.delta.clone()
        self.delta_norm[:, 0] = self.delta[:, 0] * 2.0 / (self.wd - 1)
        self.delta_norm[:, 1] = self.delta[:, 1] * 2.0 / (self.ht - 1)

    def __call__(self, coords):
        coords = coords.permute(0, 2, 3, 1)
        b, h, w, _ = coords.shape

        coords_norm = coords.clone()
        coords_norm[..., 0] = 2.0 * coords[..., 0] / (self.wd - 1) - 1.0
        coords_norm[..., 1] = 2.0 * coords[..., 1] / (self.ht - 1) - 1.0

        delta_norm = self.delta_norm.view(1, 1, 1, -1, 2)
        coords_norm = coords_norm.unsqueeze(3) + delta_norm

        coords_norm_flat = coords_norm.reshape(b, h, w * self.delta_norm.shape[0], 2)
        sampled = F.grid_sample(self.fmap2, coords_norm_flat,
                                mode='bilinear', padding_mode='zeros', align_corners=True)
        sampled = sampled.view(b, self.dim, h, w, -1)

        corr = torch.sum(self.fmap1.unsqueeze(-1) * sampled, dim=1)
        corr = corr / (self.dim ** 0.5)
        return corr.permute(0, 3, 1, 2).contiguous()
