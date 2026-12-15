import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import coords_grid

from .encoder import ResNetEncoder
from .correlation import CorrelationPyramid, SubpixelCorrelation
from .geometry import flow_warp
from .matcher import global_correlation_softmax
from .attention import TransformerEncoder
from .refinement import RecurrentUpdateBlock
from .features import feature_add_position, normalize_img


class MMDIC(nn.Module):
    """Multi-scale dense matching network for digital image correlation.

    The network predicts a dense two-channel displacement field with the
    following pipeline:

    1. A shared ResNet encoder extracts features at 1/4 and 1/2 resolution,
       which are enhanced by a Swin-style transformer.
    2. The 1/4 resolution branch performs global matching.
    3. The 1/2 resolution branch refines the upsampled displacement with a
       recurrent correlation lookup and GRU update.
    4. A lightweight full-resolution branch performs subpixel-aware
       refinement.

    Args:
        num_scales: Number of encoder output scales (2 by default).
        upsample_factor: Upsampling factor used between the two scales.
        feature_channels: Channel dimension of the transformer features.
        attention_type: Attention variant used by the transformer encoder.
        num_transformer_layers: Number of transformer blocks.
        ffn_dim_expansion: Expansion ratio of the feed-forward network.
        num_head: Number of attention heads.
        corr_levels: Pyramid levels used at the 1/2 scale.
        corr_radius: Correlation radius used at the 1/2 scale.
        iters: Recurrent refinement iterations at the 1/2 scale.
        refine_iters: Recurrent refinement iterations at full resolution.
    """

    def __init__(self,
                 num_scales=2,
                 upsample_factor=2,
                 feature_channels=128,
                 attention_type='swin',
                 num_transformer_layers=12,
                 ffn_dim_expansion=4,
                 num_head=1,
                 corr_levels=2,
                 corr_radius=4,
                 iters=12,
                 refine_iters=6,
                 **kwargs):
        super().__init__()

        if feature_channels != 128:
            raise ValueError('MMDIC expects the transformer feature dimension to be 128')

        self.num_scales = num_scales
        self.feature_channels = feature_channels
        self.upsample_factor = upsample_factor
        self.iters = iters
        self.corr_levels = corr_levels
        self.corr_radius = corr_radius
        self.iters_1_1 = refine_iters

        # Shared feature extractor and transformer.
        self.backbone = ResNetEncoder(output_dim=feature_channels, num_output_scales=num_scales)
        self.transformer = TransformerEncoder(num_layers=num_transformer_layers,
                                              d_model=feature_channels,
                                              nhead=num_head,
                                              attention_type=attention_type,
                                              ffn_dim_expansion=ffn_dim_expansion)

        # Convex upsampler kept for compatibility with released checkpoints.
        self.upsampler = nn.Sequential(
            nn.Conv2d(2 + feature_channels, 256, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, upsample_factor ** 2 * 9, 1, 1, 0),
        )

        # Recurrent module at 1/2 resolution.
        self.context_proj = nn.Conv2d(128, 256, kernel_size=1, padding=0)
        self.update_block = RecurrentUpdateBlock(corr_levels=corr_levels,
                                                 corr_radius=corr_radius,
                                                 hidden_dim=128,
                                                 input_dim=128)

        # Lightweight feature extractor at full resolution.
        self.fnet_1_1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
        )
        self.context_proj_1_1 = nn.Conv2d(32, 128, kernel_size=1, padding=0)

        # Recurrent module at full resolution. The subpixel neighborhood is
        # represented as a single correlation level with 81 channels, which
        # corresponds to a 9x9 sampling grid.
        self.update_block_1_1 = RecurrentUpdateBlock(corr_levels=1,
                                                     corr_radius=4,
                                                     hidden_dim=64,
                                                     input_dim=64)

    def extract_feature(self, img0, img1):
        concat = torch.cat((img0, img1), dim=0)
        features = self.backbone(concat)
        features = features[::-1]  # low resolution -> high resolution

        feature0, feature1 = [], []
        for feature in features:
            f0, f1 = torch.chunk(feature, 2, 0)
            feature0.append(f0)
            feature1.append(f1)
        return feature0, feature1

    def upsample_flow(self, flow, feature, bilinear=False, upsample_factor=None):
        upsample_factor = upsample_factor or self.upsample_factor

        if bilinear:
            return F.interpolate(flow, scale_factor=upsample_factor,
                                 mode='bilinear', align_corners=True) * upsample_factor

        concat = torch.cat((flow, feature), dim=1)
        mask = self.upsampler(concat)
        b, flow_channel, h, w = flow.shape
        mask = mask.view(b, 1, 9, upsample_factor, upsample_factor, h, w)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(upsample_factor * flow, [3, 3], padding=1)
        up_flow = up_flow.view(b, flow_channel, 9, 1, 1, h, w)
        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(b, flow_channel, upsample_factor * h, upsample_factor * w)

    @staticmethod
    def _init_context(feature, hidden_dim=128):
        net = torch.tanh(feature[:, :hidden_dim])
        inp = F.relu(feature[:, hidden_dim:])
        return net, inp

    def _enhance(self, feature0, feature1, attn_splits):
        feature0, feature1 = feature_add_position(feature0, feature1, attn_splits,
                                                  self.feature_channels)
        return self.transformer(feature0, feature1, attn_num_splits=attn_splits)

    def forward(self, img0, img1, attn_splits_list=None, **kwargs):
        flow_preds = []

        img0, img1 = normalize_img(img0, img1)
        attn_splits_list = attn_splits_list or [1] * self.num_scales
        assert len(attn_splits_list) >= 2, \
            'MMDIC requires two attention split settings (1/4 and 1/2 scale)'

        # Stage 0: multi-scale feature extraction and transformer enhancement.
        feature0_list, feature1_list = self.extract_feature(img0, img1)
        assert len(feature0_list) >= 2 and len(feature1_list) >= 2, \
            'The backbone must provide at least two feature scales'
        f0_4, f1_4 = self._enhance(feature0_list[0], feature1_list[0], attn_splits_list[0])
        f0_2, f1_2 = self._enhance(feature0_list[1], feature1_list[1], attn_splits_list[1])

        # Stage 1: global matching at 1/4 resolution.
        flow_4, _ = global_correlation_softmax(f0_4, f1_4)

        # Stage 2: bilinear upsampling to 1/2 resolution. The gradient is
        # stopped here so that refinement does not alter the coarse match.
        flow_2 = self.upsample_flow(flow_4, f0_4, bilinear=True, upsample_factor=2).detach()

        # Stage 3: recurrent refinement at 1/2 resolution.
        corr_fn_2 = CorrelationPyramid(f0_2, f1_2, num_levels=self.corr_levels,
                                       radius=self.corr_radius)
        net_2, inp_2 = self._init_context(self.context_proj(f0_2))
        coords0_2 = coords_grid(f0_2.shape[0], f0_2.shape[2], f0_2.shape[3]).to(f0_2.device)

        for itr in range(self.iters):
            coords1_2 = coords0_2 + flow_2
            corr_2 = corr_fn_2(coords1_2)
            net_2, delta_flow_2 = self.update_block(net_2, inp_2, corr_2, flow_2,
                                                    first_step=(itr == 0))
            flow_2 = flow_2 + delta_flow_2

            flow_up = self.upsample_flow(flow_2, f0_2, bilinear=True,
                                         upsample_factor=self.upsample_factor)
            flow_preds.append(flow_up)

        # Stage 4: full-resolution subpixel refinement.
        flow_1_1 = F.interpolate(flow_2, scale_factor=self.upsample_factor,
                                 mode='bilinear', align_corners=True) * self.upsample_factor

        feat1_1_1 = self.fnet_1_1(img0)
        feat2_1_1 = self.fnet_1_1(img1)
        context_1_1 = self.context_proj_1_1(feat1_1_1)
        net_1_1, inp_1_1 = self._init_context(context_1_1, hidden_dim=64)

        corr_fn_1_1 = SubpixelCorrelation(feat1_1_1, feat2_1_1, radius=1.0, step=0.25)
        coords0_1_1 = coords_grid(feat1_1_1.shape[0], feat1_1_1.shape[2],
                                  feat1_1_1.shape[3]).to(feat1_1_1.device)

        for itr in range(self.iters_1_1):
            coords1_1_1 = coords0_1_1 + flow_1_1
            corr_1_1 = corr_fn_1_1(coords1_1_1)
            net_1_1, delta_flow_1_1 = self.update_block_1_1(
                net_1_1, inp_1_1, corr_1_1, flow_1_1, first_step=(itr == 0))
            flow_1_1 = flow_1_1 + delta_flow_1_1
            flow_preds.append(flow_1_1)

        return {'flow_preds': flow_preds}
