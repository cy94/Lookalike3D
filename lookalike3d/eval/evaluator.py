"""Confusion-matrix based precision / recall / F1 / IoU / accuracy for pair classification."""


import numpy as np

class Evaluator:
    def __init__(self, num_classes=2):
        # init counts
        self.num_classes = num_classes
        self.confmat = np.zeros((num_classes, num_classes), dtype=int)

    def update(self, pred, gt):
        # single prediction
        if type(pred) == int and type(gt) == int:
            self.confmat[gt, pred] += 1
        else:
            if len(pred.shape) == 2: # N,k logits, pick the top pred
                pred = pred.argmax(axis=1)
            # update with np arrays
            # eg for 3x3 confmat
            # gt=0, pred=0,1,2, idx=0,1,2
            # gt=1, pred=0,1,2, idx=3,4,5
            # gt=2, pred=0,1,2, idx=6,7,8
            # row index = gt, col index = pred
            idx = gt * self.num_classes + pred
            # count how many are in each confmat cell
            counts = np.bincount(idx, minlength=self.num_classes**2)
            # un-flatten the counts. left (first) axis is GT, top (second) axis is pred
            self.confmat += counts.reshape(self.num_classes, self.num_classes)

    @property
    def num_samples(self):
        return self.confmat.sum()

    @property
    def num_samples_per_class(self):
        return self.confmat.sum(axis=1)

    def get_confmat(self):
        return self.confmat

    @property
    def tp(self):
        return self.confmat.diagonal()

    @property
    def fp(self):
        # sum each column j = predicted as j, but GT i != j -> subtract diagonal
        # sum along the axis 0 (over all rows)
        return self.confmat.sum(axis=0) - self.tp

    @property
    def tn(self):
        # sum along the axis 0 (over all rows)
        return self.confmat.sum() - self.tp - self.fp - self.fn

    @property
    def fn(self):
        # sum = row -> gt is i, but predicted j != i
        # sum along the axis 1 (over all columns)
        return self.confmat.sum(axis=1) - self.tp

    @property
    def per_class_precision_score(self):
        # TP / (TP + FP)
        tp = self.tp
        fp = self.fp

        # dont throw warnings for division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            # correctly predicted this class / all predicted this class
            return tp / (tp + fp)

    @property
    def overall_precision_score(self):
        # exclude classes without GT, nanmean
        num_classes_with_gt = (self.confmat.sum(axis=1) > 0).sum()
        return np.nansum(self.per_class_precision_score) / num_classes_with_gt

    @property
    def per_class_recall_score(self):
        # TP / (TP + FN)
        tp = self.tp
        fn = self.fn

        # ignore errors
        with np.errstate(divide='ignore', invalid='ignore'):
            # correctly predicted this class / all GT this class
            return tp / (tp + fn)

    @property
    def overall_recall_score(self):
        num_classes_with_gt = (self.confmat.sum(axis=1) > 0).sum()
        return np.nansum(self.per_class_recall_score) / num_classes_with_gt
    
    @property
    def per_class_f1_score(self):
        prec = self.per_class_precision_score
        recall = self.per_class_recall_score

        return 2 * prec * recall / (prec + recall)

    @property
    def overall_f1_score(self):
        num_classes_with_gt = (self.confmat.sum(axis=1) > 0).sum()
        return np.nansum(self.per_class_f1_score) / num_classes_with_gt
    
    @property
    def per_class_accuracy_score(self):
        # same as recall
        return self.per_class_recall_score

    @property
    def per_class_iou_score(self):
        tp = self.tp
        fp = self.fp
        fn = self.fn

        # ignore errors
        with np.errstate(divide='ignore', invalid='ignore'):
            # correctly predicted this class / (all GT this class )
            return tp / (tp + fp + fn)

    @property
    def overall_iou_score(self):
        num_classes_with_gt = (self.confmat.sum(axis=1) > 0).sum()
        return np.nansum(self.per_class_iou_score) / num_classes_with_gt

    @property 
    def overall_accuracy_score(self):
        # correct divided by all, no need to check GT classes
        return np.trace(self.confmat) / (self.confmat.sum())