import torch
import torch.nn as nn

class TernaryThresholdRegLoss(nn.Module):
    '''
    Optional regularizer: push each pair's similarity into the range given by the ternary
    thresholds for its GT class (identical > t2, similar in [t1, t2), different < t1).
    '''
    def __init__(self, thresholds):
        super().__init__()
        self.thresholds = thresholds

    def forward(self, outputs, batch):
        '''
        eg: thresholds = [0.33, 0.66]
        then different pairs should have similarity < 0.33
        similar pairs should have similarity > 0.33 and < 0.66
        identical pairs should have similarity > 0.66
        '''
        loss = torch.tensor([0.0], device=outputs['similarity'].device)

        identical_pair_ndxs = torch.nonzero(batch['gt'] == 0)
        different_pair_ndxs = torch.nonzero(batch['gt'] == 1)
        similar_pair_ndxs = torch.nonzero(batch['gt'] == 2)

        if len(identical_pair_ndxs) > 0:
            identical_sims = torch.stack([outputs['similarity'][ndx] for ndx in identical_pair_ndxs])
            # should be farther from the second threshold and close to 1 
            loss_term = -(identical_sims - self.thresholds[1]) + (1 - identical_sims)
            loss += torch.mean(loss_term)

        if len(different_pair_ndxs) > 0:
            different_sims = torch.stack([outputs['similarity'][ndx] for ndx in different_pair_ndxs])
            # should be below the first threshold and close to 0
            loss_term = (different_sims - self.thresholds[0]) + (different_sims)
            loss += torch.mean(loss_term)

        if len(similar_pair_ndxs) > 0:
            similar_sims = torch.stack([outputs['similarity'][ndx] for ndx in similar_pair_ndxs])
            # should be between the first and second thresholds and close to 0.5
            loss_term = -(similar_sims - self.thresholds[0]) - (self.thresholds[1] - similar_sims)
            loss += torch.mean(loss_term)

        return loss
