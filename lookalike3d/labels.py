'''
Pair labels used everywhere (collate, losses, metrics, inference).
'''
import numpy as np
import torch

# 'similar' is last so that labels 0-1 can be used for binary classification
TYPE_TO_LABEL = {
    'identical': 0,
    'different': 1,
    'similar': 2,
}
LABEL_TO_TYPE = {v: k for k, v in TYPE_TO_LABEL.items()}


def similarity_to_ternary_pred(similarities, thresholds):
    '''
    similarities: (N,) tensor / array of similarities in [0, 1]
    thresholds: [t1, t2]
        sim <  t1       -> different
        t1 <= sim < t2  -> similar
        sim >= t2       -> identical
    returns: (N,) int64 numpy array of labels
    '''
    similarities = torch.as_tensor(similarities).detach().cpu()
    pred = torch.zeros_like(similarities)
    pred[similarities < thresholds[0]] = TYPE_TO_LABEL['different']
    pred[similarities >= thresholds[1]] = TYPE_TO_LABEL['identical']
    pred[(similarities >= thresholds[0]) & (similarities < thresholds[1])] = TYPE_TO_LABEL['similar']
    return pred.long().numpy().astype(np.int64)
