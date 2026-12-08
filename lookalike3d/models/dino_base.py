'''
Shared pieces of the pair classifiers: a frozen DINO backbone and the
feature -> similarity head.
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel


class DINOClassificationModel(nn.Module):
    '''
    Base class: frozen DINO (v2/v3) backbone from HuggingFace + feature extraction helpers.
    Subclasses build their trainable layers in init_params() and implement forward(batch).
    '''
    def __init__(self, dino_model_name, input_dim=(224, 224)):
        super().__init__()

        self.dino_model_name = dino_model_name

        # resizes to 256 (shortest edge), center crops to 224, rescales and normalizes
        self.processor = AutoImageProcessor.from_pretrained(dino_model_name, use_fast=True)

        input_dim = tuple(input_dim)
        if input_dim != (224, 224):
            self.processor.crop_size = {"height": input_dim[0], "width": input_dim[1]}
            self.processor.size = {"height": input_dim[0], "width": input_dim[1]}

        self.dino_model = AutoModel.from_pretrained(dino_model_name)
        for p in self.dino_model.parameters():
            p.requires_grad = False

        if 'dinov2' in self.dino_model_name:
            self.patch_size = 14
            if input_dim == (224, 224):
                self.grid_size = (16, 16)
            elif input_dim == (518, 518):
                self.grid_size = (37, 37)
            else:
                raise ValueError(f"Invalid input dimension: {input_dim}")
        elif 'dinov3' in self.dino_model_name:
            self.patch_size = 16
            if input_dim[0] % 16 != 0 or input_dim[1] % 16 != 0:
                raise ValueError(f"Input dimension must be multiple of 16: {input_dim}")
            self.grid_size = (input_dim[0] // self.patch_size, input_dim[1] // self.patch_size)
        else:
            raise ValueError(f"Invalid DINO model name: {self.dino_model_name}")
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.init_params()

    @property
    def device(self):
        return next(self.parameters()).device

    def init_params(self):
        raise NotImplementedError

    def _aggregate_dino_layers(self, intermediate_patch_feats):
        """
        Aggregate selected intermediate DINO layer patch features.
        Layer indices are relative to transformer blocks (0 = first block output).
        """
        if not self.dino_aggregate_layer_indices:
            return None
        if not intermediate_patch_feats:
            raise ValueError("Intermediate DINO features are required but not available.")

        num_layers = len(intermediate_patch_feats)
        resolved_indices = []
        for idx in self.dino_aggregate_layer_indices:
            idx = int(idx)
            if idx < 0:
                idx = num_layers + idx
            if idx < 0 or idx >= num_layers:
                raise ValueError(f"Invalid DINO layer index {idx} for {num_layers} available layers.")
            resolved_indices.append(idx)

        selected_feats = [intermediate_patch_feats[idx] for idx in resolved_indices]
        stacked_feats = torch.stack(selected_feats, dim=0)

        if self.dino_layer_agg_op == 'avg':
            aggregated_feats = stacked_feats.mean(dim=0)
        elif self.dino_layer_agg_op == 'min':
            aggregated_feats = stacked_feats.min(dim=0).values
        elif self.dino_layer_agg_op == 'max':
            aggregated_feats = stacked_feats.max(dim=0).values
        elif self.dino_layer_agg_op == 'concat':
            # concatenate along the feature dim and project back to the DINO feature dim
            aggregated_feats = torch.cat(selected_feats, dim=-1)
            aggregated_feats = self.dino_concat_projection(aggregated_feats)
        else:
            raise ValueError(f"Invalid dino_layer_agg_op: {self.dino_layer_agg_op}")

        return aggregated_feats

    def _split_cls_and_patch_feats(self, hidden_state):
        """
        Split token sequence into cls token and patch tokens for the configured DINO model.
        """
        if 'dinov2' in self.dino_model_name:
            cls_feat, patch_feats = hidden_state[:, 0, :], hidden_state[:, 1:, :]
        elif 'dinov3' in self.dino_model_name:
            # cls, register tokens, patch tokens (register tokens are not used)
            num_register_tokens = self.dino_model.config.num_register_tokens
            cls_feat, patch_feats = hidden_state[:, 0, :], hidden_state[:, 1 + num_register_tokens:, :]
        else:
            raise ValueError(f"Invalid DINO model name: {self.dino_model_name}")
        return cls_feat, patch_feats

    def get_dino_feats(self, x, return_intermediate_feats=False):
        '''
        x: (N, 3, H, W) float images in [0, 255]
        returns: cls_feat (N, D), patch_feats (N, P, D), pixel_values, (feat_h, feat_w),
                 intermediate patch feats (list over transformer blocks) or None
        '''
        inputs = self.processor(images=x, return_tensors="pt")
        inputs['pixel_values'] = inputs['pixel_values'].to(self.device)

        outputs = self.dino_model(**inputs, output_hidden_states=return_intermediate_feats)

        patch_size = self.dino_model.config.patch_size
        _, _, img_height, img_width = inputs.pixel_values.shape
        feat_h, feat_w = img_height // patch_size, img_width // patch_size

        cls_feat, patch_feats = self._split_cls_and_patch_feats(outputs.last_hidden_state)

        intermediate_patch_feats = None
        if return_intermediate_feats:
            # hidden_states[0] is the embedding output; [1:] are the transformer block outputs
            intermediate_patch_feats = [
                self._split_cls_and_patch_feats(layer_hidden_state)[1]
                for layer_hidden_state in outputs.hidden_states[1:]
            ]
        return cls_feat, patch_feats, inputs['pixel_values'], (feat_h, feat_w), intermediate_patch_feats


class FeatsToSimilarity(nn.Module):
    '''
    Normalize (optionally pooled / flattened) features of both objects and
    compute their cosine similarity, rescaled from orig_sim_range to [0, 1].
    '''
    def __init__(self, pool_patchfeats=None, orig_sim_range=(0, 1)):
        '''
        pool_patchfeats: None (flatten patches), 'avg' or 'max'
        orig_sim_range: range of the raw cosine similarity, [0, 1] if feats are positive, else [-1, 1]
        '''
        super().__init__()
        self.pool_patchfeats = pool_patchfeats
        self.orig_sim_range = list(orig_sim_range)

    def forward(self, feats1, feats2):
        outputs = {}
        if self.pool_patchfeats == 'avg':
            feats1 = feats1.mean(dim=1)
            feats2 = feats2.mean(dim=1)
        elif self.pool_patchfeats == 'max':
            feats1 = feats1.max(dim=1).values
            feats2 = feats2.max(dim=1).values
        else:
            # B,npatch,dim -> B,npatch*dim
            feats1 = feats1.view(feats1.size(0), -1)
            feats2 = feats2.view(feats2.size(0), -1)

        feats1 = F.normalize(feats1, p=2, dim=-1)
        feats2 = F.normalize(feats2, p=2, dim=-1)
        similarity = (feats1 * feats2).sum(dim=-1)

        if self.orig_sim_range != [0, 1]:
            similarity = (similarity - self.orig_sim_range[0]) / (self.orig_sim_range[1] - self.orig_sim_range[0])

        # predictions are made by thresholding the similarity
        outputs['logits'] = similarity
        outputs['similarity'] = similarity
        return outputs
