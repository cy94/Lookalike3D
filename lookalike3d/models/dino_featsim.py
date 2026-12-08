'''
DINOv2 baseline: frozen DINOv2 patch features of a single view per object,
optional transformer encoder / cross-attention decoder, an MLP projector and
cosine similarity of the flattened projected features.
'''
import torch.nn as nn
import torch.nn.functional as F

from lookalike3d.models.dino_base import DINOClassificationModel


class DINOFeatSimilarityClassifier(DINOClassificationModel):
    '''
    Classifies the similarity of two features after projecting to a lower dimensional space.
    '''
    def __init__(self, feat_dims, dino_model_name,
                 dropout=None,
                 num_encoder_layers=0, encoder_num_heads=8,
                 encoder_dim=None, encoder_dim_feedforward=None,
                 encoder_dropout=0.1,
                 use_cross_attention=False, num_decoder_layers=None,
                 decoder_num_heads=8, decoder_dim=None,
                 decoder_dim_feedforward=None, decoder_dropout=0.1,
                 image_size=(224, 224)):
        '''
        feat_dims: dims of the MLP projector (ReLU after each layer), applied per patch
        dropout: dropout prob after each projector layer (None = no dropout)
        num_encoder_layers etc.: optional nn.TransformerEncoder on the patch feats of each image
        num_decoder_layers etc.: optional shared nn.TransformerDecoder layers, cross-attending to
            the other image if use_cross_attention, else self-attention only
        '''
        self.feat_dims = feat_dims
        self.dropout = dropout

        self.num_encoder_layers = num_encoder_layers
        self.encoder_num_heads = encoder_num_heads
        self.encoder_dim = encoder_dim  # None: use the DINO feat dim
        self.encoder_dim_feedforward = encoder_dim_feedforward  # None: 4x d_model
        self.encoder_dropout = encoder_dropout

        self.use_cross_attention = use_cross_attention
        self.num_decoder_layers = num_decoder_layers
        self.decoder_num_heads = decoder_num_heads
        self.decoder_dim = decoder_dim
        self.decoder_dim_feedforward = decoder_dim_feedforward
        self.decoder_dropout = decoder_dropout

        super().__init__(dino_model_name=dino_model_name, input_dim=image_size)

    def init_params(self):
        # DINOv2-small feature dim
        feat_dim = 384

        encoder_dim = self.encoder_dim if self.encoder_dim is not None else feat_dim

        self.encoder_proj_in, self.encoder = None, None
        if self.num_encoder_layers > 0:
            if encoder_dim != feat_dim:
                self.encoder_proj_in = nn.Sequential(nn.Linear(feat_dim, encoder_dim), nn.ReLU())
            if self.encoder_dim_feedforward is None:
                self.encoder_dim_feedforward = encoder_dim * 4
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=encoder_dim,
                nhead=self.encoder_num_heads,
                dim_feedforward=self.encoder_dim_feedforward,
                dropout=self.encoder_dropout,
                activation='gelu',
                batch_first=True,
                norm_first=False,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_encoder_layers)

        self.decoder_proj_in = None
        self.decoder_layers = None
        if self.num_decoder_layers:
            decoder_input_dim = encoder_dim if self.num_encoder_layers > 0 else feat_dim
            if self.decoder_dim != decoder_input_dim:
                self.decoder_proj_in = nn.Sequential(nn.Linear(decoder_input_dim, self.decoder_dim), nn.ReLU())
            self.decoder_layers = nn.ModuleList([
                nn.TransformerDecoderLayer(
                    d_model=self.decoder_dim,
                    nhead=self.decoder_num_heads,
                    dim_feedforward=self.decoder_dim_feedforward,
                    dropout=self.decoder_dropout,
                    activation='gelu',
                    batch_first=True,
                    norm_first=False,
                )
                for _ in range(self.num_decoder_layers)
            ])

        if self.decoder_layers is not None:
            projector_input_dim = self.decoder_dim
        elif self.encoder is not None:
            projector_input_dim = self.encoder_dim
        else:
            projector_input_dim = feat_dim

        # per-patch MLP: only the channel dim changes
        modules = []
        for i in range(len(self.feat_dims)):
            modules.append(nn.Linear(projector_input_dim if i == 0 else self.feat_dims[i - 1], self.feat_dims[i]))
            modules.append(nn.ReLU())
            if self.dropout is not None:
                modules.append(nn.Dropout(self.dropout))
        self.projector = nn.Sequential(*modules)

    def forward(self, batch):
        outputs = {}
        # (B, P, 384) patch feats of each image
        _, feats1, _, _, _ = self.get_dino_feats(batch['img1'])
        _, feats2, _, _, _ = self.get_dino_feats(batch['img2'])

        if self.encoder is not None:
            if self.encoder_proj_in is not None:
                feats1 = self.encoder_proj_in(feats1)
                feats2 = self.encoder_proj_in(feats2)
            feats1 = self.encoder(feats1)
            feats2 = self.encoder(feats2)

        # shared decoder layers, each image attends to the other image's previous-layer feats
        if self.decoder_layers is not None:
            if self.decoder_proj_in is not None:
                feats1 = self.decoder_proj_in(feats1)
                feats2 = self.decoder_proj_in(feats2)
            for decoder in self.decoder_layers:
                feats1_prev, feats2_prev = feats1, feats2
                feats1 = decoder(tgt=feats1_prev, memory=feats2_prev if self.use_cross_attention else None)
                feats2 = decoder(tgt=feats2_prev, memory=feats1_prev if self.use_cross_attention else None)

        feats1 = self.projector(feats1)
        feats2 = self.projector(feats2)

        # flatten the spatial dim: N,P,D -> N,P*D
        feats1 = feats1.view(feats1.size(0), -1)
        feats2 = feats2.view(feats2.size(0), -1)
        feats1 = F.normalize(feats1, p=2, dim=-1)
        feats2 = F.normalize(feats2, p=2, dim=-1)

        # feats are non-negative after ReLU -> similarity is already in [0, 1]
        similarity = (feats1 * feats2).sum(dim=-1)
        outputs['logits'] = similarity
        outputs['similarity'] = similarity
        return outputs
