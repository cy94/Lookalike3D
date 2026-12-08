import torch
import torch.nn as nn

from lookalike3d.labels import TYPE_TO_LABEL


class Triplet_MulticlassLoss(nn.Module):
    '''
    Ternary triplet loss on pair similarities. For every anchor object that appears in an identical
    pair in the batch, using distance = 1 - similarity:
      identical-similar:  max(0, max d(identical) - min d(similar)   + margins[0])
      similar-different:  max(0, max d(similar)   - min d(different) + margins[1])
      identical-different max(0, max d(identical) - min d(different) + margins[2])
    The batches are built by TernaryAnchorSampler so that each anchor has its pairs in the same batch.
    '''
    def __init__(self, margins, weights):
        super().__init__()
        # identical-similar, similar-different, identical-different
        self.margins = margins
        self.weights = weights
        assert len(margins) == len(weights), "margins and weights must have the same length"

    def forward(self, outputs, batch):
        loss = torch.tensor([0.0], device=outputs['similarity'].device)

        identical_pair_ndxs = [ndx for (ndx, gt) in enumerate(batch['gt']) if gt == TYPE_TO_LABEL['identical']]
        different_pair_ndxs = [ndx for (ndx, gt) in enumerate(batch['gt']) if gt == TYPE_TO_LABEL['different']]
        similar_pair_ndxs = [ndx for (ndx, gt) in enumerate(batch['gt']) if gt == TYPE_TO_LABEL['similar']]

        anchor_models = set([tuple(batch['obj_key1'][ndx]) for ndx in identical_pair_ndxs]
                            + [tuple(batch['obj_key2'][ndx]) for ndx in identical_pair_ndxs])

        def has_anchor(ndx, anchor_model):
            return tuple(batch['obj_key1'][ndx]) == anchor_model or tuple(batch['obj_key2'][ndx]) == anchor_model

        num_accumulated = 0

        for anchor_model in anchor_models:
            # largest distance among the identical pairs containing this anchor
            identical_dists = [1 - outputs['similarity'][ndx] for ndx in identical_pair_ndxs if has_anchor(ndx, anchor_model)]
            largest_identical_dist = max(identical_dists)

            similar_dists = [1 - outputs['similarity'][ndx] for ndx in similar_pair_ndxs if has_anchor(ndx, anchor_model)]
            different_dists = [1 - outputs['similarity'][ndx] for ndx in different_pair_ndxs if has_anchor(ndx, anchor_model)]

            # need at least one similar or different pair for this anchor
            if len(similar_dists) == 0 and len(different_dists) == 0:
                continue

            # identical-similar
            if len(similar_dists) > 0:
                loss_term = largest_identical_dist - min(similar_dists) + self.margins[0]
                loss += max(0, loss_term) * self.weights[0]

            # similar-different
            if len(different_dists) > 0 and len(similar_dists) > 0:
                loss_term = max(similar_dists) - min(different_dists) + self.margins[1]
                loss += max(0, loss_term) * self.weights[1]

            # identical-different
            if len(different_dists) > 0:
                loss_term = largest_identical_dist - min(different_dists) + self.margins[2]
                loss += max(0, loss_term) * self.weights[2]

            num_accumulated += 1

        if num_accumulated > 0:
            return loss
        return None
