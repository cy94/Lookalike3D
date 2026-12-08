'''
Lookalike3D pair classifier: frozen DINOv2 features of K views of each object,
followed by VGGT-style alternating attention (frame / object / global) over
the 2K views, view aggregation and cosine similarity.
'''
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from lookalike3d.models.dino_base import DINOClassificationModel, FeatsToSimilarity
from lookalike3d.models.vggt_layers import Block as VGGTBlock
from lookalike3d.models.vggt_layers import RotaryPositionEmbedding2D, PositionGetter


class DINOVGGTFeatSim(DINOClassificationModel):
    '''
    VGGT style alternating self attention: frame, object, and/or global.
    aa_order controls the cycle pattern, num_blocks controls how many times to repeat it.
      frame  = patches within one view attend to each other
      object = all views of the same object attend to each other
      global = all views of both objects attend to each other
    '''
    VALID_ATTN_TYPES = {'frame', 'object', 'global'}

    def __init__(self,
                 dino_model_name,
                 num_blocks,
                 num_heads,
                 embed_dim,
                 aa_order=None,
                 rope_freq=100,
                 image_size=(224, 224),
                 pool_patchfeats=None,
                 dino_aggregate_layer_indices=None,
                 dino_layer_agg_op='avg',
                 num_input_images=1,
                 multi_img_aggregation='avg',
                 use_frame_embed=True,
        ):
        self.num_blocks = num_blocks
        self.aa_order = list(aa_order) if aa_order is not None else ['frame', 'object', 'global']
        invalid = set(self.aa_order) - self.VALID_ATTN_TYPES
        if invalid:
            raise ValueError(f"Invalid attention types in aa_order: {invalid}. Valid: {self.VALID_ATTN_TYPES}")
        # total transformer layers = num_blocks * steps per cycle
        self.num_layers = num_blocks * len(self.aa_order)
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.rope_freq = rope_freq
        self.pool_patchfeats = pool_patchfeats
        self.dino_aggregate_layer_indices = list(dino_aggregate_layer_indices) if dino_aggregate_layer_indices else []
        self.dino_layer_agg_op = dino_layer_agg_op
        if self.dino_layer_agg_op not in {'avg', 'min', 'max', 'concat'}:
            raise ValueError(f"Invalid dino_layer_agg_op: {self.dino_layer_agg_op}. Choose from: avg, min, max, concat")
        if self.dino_layer_agg_op == 'concat' and not self.dino_aggregate_layer_indices:
            raise ValueError("dino_aggregate_layer_indices must be provided when dino_layer_agg_op='concat'.")
        self.num_input_images = num_input_images
        self.multi_img_aggregation = multi_img_aggregation
        self.use_frame_embed = use_frame_embed

        super().__init__(dino_model_name=dino_model_name, input_dim=image_size)

    def init_params(self):
        # DINOv2-small feature dim
        feat_dim = 384

        # projection when concatenating multiple DINO layers
        self.dino_concat_projection = None
        if self.dino_layer_agg_op == 'concat':
            self.dino_concat_projection = nn.Linear(feat_dim * len(self.dino_aggregate_layer_indices), feat_dim, bias=True)

        # project to encoder dim
        self.encoder_embed = nn.Linear(feat_dim, self.embed_dim, bias=True)

        # 2D rotary position embedding if frequency > 0
        self.rope = RotaryPositionEmbedding2D(frequency=self.rope_freq) if self.rope_freq > 0 else None
        self.position_getter = PositionGetter() if self.rope is not None else None

        # one ModuleList per attention type, each type gets num_blocks * (count per cycle) layers
        def _make_blocks(count):
            return nn.ModuleList([
                VGGTBlock(
                    dim=self.embed_dim,
                    num_heads=self.num_heads,
                    mlp_ratio=4,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    init_values=0.01,
                    qk_norm=True,
                    rope=self.rope,
                )
                for _ in range(count)
            ])

        self.frame_blocks = _make_blocks(self.num_blocks * self.aa_order.count('frame'))
        self.object_blocks = _make_blocks(self.num_blocks * self.aa_order.count('object'))
        self.global_blocks = _make_blocks(self.num_blocks * self.aa_order.count('global'))

        # cosine similarity in [-1, 1] is rescaled to [0, 1]
        self.feats_to_similarity = FeatsToSimilarity(pool_patchfeats=self.pool_patchfeats,
                                                     orig_sim_range=[-1, 1])

        # per-object embedding: obj1 (index 0) vs obj2 (index 1)
        self.obj_embed = nn.Embedding(2, self.embed_dim)
        nn.init.normal_(self.obj_embed.weight, std=1e-6)

        # frame index embedding: shared across objects, distinguishes view 0/1/2/...
        if self.use_frame_embed:
            self.frame_embed = nn.Embedding(max(self.num_input_images, 1), self.embed_dim)
            nn.init.normal_(self.frame_embed.weight, std=1e-6)
        else:
            self.frame_embed = None

        # multi-view aggregation: concat K views per patch then project back
        if self.num_input_images > 1 and self.multi_img_aggregation == 'concat':
            self.view_aggregation_linear = nn.Linear(self.num_input_images * self.embed_dim, self.embed_dim)

    def _aggregate_views(self, feats1_views, feats2_views):
        '''
        Aggregate features across multiple views of each object.
        feats1_views, feats2_views: (B, K, P, C)
        Returns: feats1, feats2 each of shape (B, P, C)
        '''
        K = feats1_views.shape[1]
        if K == 1:
            return feats1_views.squeeze(1), feats2_views.squeeze(1)

        if self.multi_img_aggregation == 'avg':
            feats1 = feats1_views.mean(dim=1)
            feats2 = feats2_views.mean(dim=1)
        elif self.multi_img_aggregation == 'max':
            feats1 = feats1_views.max(dim=1).values
            feats2 = feats2_views.max(dim=1).values
        elif self.multi_img_aggregation == 'concat':
            B, K, P, C = feats1_views.shape
            # (B, K, P, C) -> (B, P, K*C) -> linear -> (B, P, C)
            feats1 = feats1_views.permute(0, 2, 1, 3).reshape(B, P, K * C)
            feats2 = feats2_views.permute(0, 2, 1, 3).reshape(B, P, K * C)
            feats1 = self.view_aggregation_linear(feats1)
            feats2 = self.view_aggregation_linear(feats2)
        else:
            raise ValueError(f"Unknown multi_img_aggregation: {self.multi_img_aggregation}")
        return feats1, feats2

    def _extract_feats(self, imgs, need_intermediate):
        '''
        Extract (optionally multi-layer aggregated) DINO patch features.
        imgs: (N, C, H, W) where N = B*K
        Returns: (N, P, 384)
        '''
        _, patch_feats, _, _, intermediate_patch_feats = self.get_dino_feats(
            imgs, return_intermediate_feats=need_intermediate,
        )
        if need_intermediate:
            return self._aggregate_dino_layers(intermediate_patch_feats)
        return patch_feats

    def _run_vggt_attention(self, tokens, B, S, P, C, K, obj_emb, frame_emb):
        '''
        Run alternating attention blocks according to self.aa_order.
        tokens: (B, S*P, C) where S = 2*K
        obj_emb, frame_emb: (1, S, 1, C), re-added before every layer
        '''
        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, self.grid_size[0], self.grid_size[1], device=self.device)

        frame_idx, object_idx, global_idx = 0, 0, 0

        for _ in range(self.num_blocks):
            for attn_type in self.aa_order:
                tokens = tokens.view(B, S, P, C)
                tokens = tokens + obj_emb + frame_emb
                tokens = tokens.view(B, S * P, C)

                if attn_type == "frame":
                    tokens, frame_idx = self._process_frame_attention(tokens, B, S, P, C, frame_idx, pos=pos)
                elif attn_type == "object":
                    tokens, object_idx = self._process_object_attention(tokens, B, S, P, C, K, object_idx, pos=pos)
                elif attn_type == "global":
                    tokens, global_idx = self._process_global_attention(tokens, B, S, P, C, global_idx, pos=pos)
        return tokens

    def forward(self, batch):
        '''
        batch['imgs1'], batch['imgs2']: (B, K, 3, H, W) float images in [0, 255]
        (or single-view batch['img1'], batch['img2']: (B, 3, H, W))
        Returns dict with 'similarity' (B,) in [0, 1] (also stored as 'logits')
        '''
        need_intermediate = len(self.dino_aggregate_layer_indices) > 0

        if 'imgs1' in batch:
            imgs1 = batch['imgs1']
            imgs2 = batch['imgs2']
        else:
            imgs1 = batch['img1'].unsqueeze(1)
            imgs2 = batch['img2'].unsqueeze(1)

        B, K = imgs1.shape[:2]

        # flatten all views for DINO: (B*K, C, H, W)
        imgs1_flat = imgs1.reshape(B * K, *imgs1.shape[2:])
        imgs2_flat = imgs2.reshape(B * K, *imgs2.shape[2:])

        feats1 = self._extract_feats(imgs1_flat, need_intermediate)
        feats2 = self._extract_feats(imgs2_flat, need_intermediate)

        P = feats1.shape[1]  # num patches per view

        feats1 = self.encoder_embed(feats1)
        feats2 = self.encoder_embed(feats2)
        C = feats1.shape[2]

        # (B, K, P, C) per object -> (B, 2K, P, C)
        feats1 = feats1.view(B, K, P, C)
        feats2 = feats2.view(B, K, P, C)
        tokens = torch.cat([feats1, feats2], dim=1)

        S = 2 * K  # number of "frames" = views from both objects

        # obj1 frames get index 0, obj2 frames get index 1: (1, 2K, 1, C)
        obj_ids = torch.cat([torch.zeros(K, dtype=torch.long), torch.ones(K, dtype=torch.long)]).to(tokens.device)
        obj_emb = self.obj_embed(obj_ids).unsqueeze(0).unsqueeze(2)

        # view indices [0..K-1] repeated for both objects: (1, 2K, 1, C)
        if self.use_frame_embed:
            frame_ids = torch.arange(K, device=tokens.device).repeat(2)
            frame_emb = self.frame_embed(frame_ids).unsqueeze(0).unsqueeze(2)
        else:
            frame_emb = torch.zeros(1, S, 1, C, device=tokens.device, dtype=tokens.dtype)

        tokens = tokens.view(B, S * P, C)
        tokens = self._run_vggt_attention(tokens, B, S, P, C, K, obj_emb, frame_emb)

        # split back into per-object views and aggregate across views -> (B, P, C) each
        all_feats = tokens.view(B, S, P, C)
        feats1, feats2 = self._aggregate_views(all_feats[:, :K], all_feats[:, K:])

        return self.feats_to_similarity(feats1, feats2)

    def _process_global_attention(self, tokens, B, S, P, C, global_idx, pos=None):
        """
        Global attention: all patches from all frames attend to each other. tokens: (B, S*P, C).
        """
        if tokens.shape != (B, S * P, C):
            tokens = tokens.view(B, S, P, C).view(B, S * P, C)
        if pos is not None and pos.shape != (B, S * P, 2):
            pos = pos.view(B, S, P, 2).view(B, S * P, 2)

        if self.training:
            tokens = checkpoint(self.global_blocks[global_idx], tokens, pos, use_reentrant=False)
        else:
            tokens = self.global_blocks[global_idx](tokens, pos=pos)
        return tokens, global_idx + 1

    def _process_object_attention(self, tokens, B, S, P, C, K, object_idx, pos=None):
        """
        Object attention: all K frames of the same object attend to each other.
        (B, S*P, C) -> (B*2, K*P, C) so each object is independent.
        """
        tokens = tokens.view(B, 2, K, P, C).reshape(B * 2, K * P, C)
        pos_obj = None
        if pos is not None:
            pos_obj = pos.view(B, S, P, 2).view(B, 2, K, P, 2).reshape(B * 2, K * P, 2)

        if self.training:
            tokens = checkpoint(self.object_blocks[object_idx], tokens, pos_obj, use_reentrant=False)
        else:
            tokens = self.object_blocks[object_idx](tokens, pos=pos_obj)

        tokens = tokens.view(B, 2, K, P, C).reshape(B, S * P, C)
        return tokens, object_idx + 1

    def _process_frame_attention(self, tokens, B, S, P, C, frame_idx, pos=None):
        """
        Frame attention: patches within each frame attend independently. tokens: (B*S, P, C).
        """
        if tokens.shape != (B * S, P, C):
            tokens = tokens.view(B, S, P, C).view(B * S, P, C)
        if pos is not None and pos.shape != (B * S, P, 2):
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)

        if self.training:
            tokens = checkpoint(self.frame_blocks[frame_idx], tokens, pos, use_reentrant=False)
        else:
            tokens = self.frame_blocks[frame_idx](tokens, pos=pos)
        return tokens, frame_idx + 1
