import random
from collections import defaultdict

from torch.utils.data.sampler import BatchSampler
from tqdm import tqdm


class TernaryAnchorSampler(BatchSampler):
    '''
    Batch sampler for the triplet loss. For each anchor object (appears in an identical pair and in
    at least one similar or different pair), all of its identical, similar and different pairs are
    put into the same batch. Anchors (in random order) are accumulated until the batch has at least
    batch_size pairs, so batches can be larger than batch_size.
    The batches are computed once at construction.
    '''
    def __init__(self, dataset, batch_size) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        meta = self.dataset.json_meta

        identical_ndxs = [i for i in range(len(meta)) if meta[i]['type'] == 'identical']
        similar_ndxs = [i for i in range(len(meta)) if meta[i]['type'] == 'similar']
        different_ndxs = [i for i in range(len(meta)) if meta[i]['type'] == 'different']

        anchor_models = set(tuple(meta[i]['obj_key1']) for i in identical_ndxs).union(
            set(tuple(meta[i]['obj_key2']) for i in identical_ndxs))

        # anchor -> {'identical': [dataset indices], 'similar': [...], 'different': [...]}
        model_ndxs = defaultdict(lambda: {'identical': [], 'similar': [], 'different': []})

        def has_anchor(i, anchor_model):
            return tuple(meta[i]['obj_key1']) == anchor_model or tuple(meta[i]['obj_key2']) == anchor_model

        print(f'Preparing batch indices for {len(anchor_models)} anchor objects...')
        for anchor_model in tqdm(anchor_models, desc='anchor_model'):
            model_identical_ndxs = [i for i in identical_ndxs if has_anchor(i, anchor_model)]
            model_similar_ndxs = [i for i in similar_ndxs if has_anchor(i, anchor_model)]
            model_different_ndxs = [i for i in different_ndxs if has_anchor(i, anchor_model)]

            if len(model_similar_ndxs) == 0 and len(model_different_ndxs) == 0:
                continue

            model_ndxs[anchor_model]['identical'].extend(model_identical_ndxs)
            model_ndxs[anchor_model]['similar'].extend(model_similar_ndxs)
            model_ndxs[anchor_model]['different'].extend(model_different_ndxs)

        self.batch_ndxs = []
        accumulate_more = False
        anchor_ndxs = list(model_ndxs.items())
        random.shuffle(anchor_ndxs)

        batch = None
        for _, ndxs in tqdm(anchor_ndxs, desc='anchor_ndx'):
            id_ndx = ndxs.get("identical", [])
            if not id_ndx:
                continue
            sim = ndxs.get("similar", [])
            diff = ndxs.get("different", [])
            if len(sim) == 0 and len(diff) == 0:
                continue

            # keep all similar and different pairs of this anchor
            others = sim + diff
            if accumulate_more:
                batch = batch + id_ndx + others
            else:
                batch = id_ndx + others

            if len(batch) < self.batch_size:
                accumulate_more = True
                continue
            accumulate_more = False
            self.batch_ndxs.append(batch)

        # NOTE: kept as in the original implementation: the last batch is appended again even if
        # it was already full, so it can appear twice per epoch
        if batch is not None:
            self.batch_ndxs.append(batch)
        print(f'Done, prepared {len(self.batch_ndxs)} batch indices')

    def __iter__(self):
        for batch in self.batch_ndxs:
            yield batch

    def __len__(self):
        return len(self.batch_ndxs)
