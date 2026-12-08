import os

import pytorch_lightning as pl


class SymlinkBestCheckpoint(pl.callbacks.ModelCheckpoint):
    '''
    ModelCheckpoint that additionally keeps best.ckpt as a symlink to the best checkpoint.
    '''
    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        super().on_save_checkpoint(trainer, pl_module, checkpoint)
        if self.best_model_path:
            symlink_path = os.path.join(self.dirpath, "best.ckpt")
            try:
                if os.path.islink(symlink_path) or os.path.exists(symlink_path):
                    os.remove(symlink_path)
                os.symlink(os.path.abspath(self.best_model_path), symlink_path)
            except OSError:
                pass  # filesystem doesn't support symlinks


class LastEpochCheckpoint(pl.Callback):
    '''
    Save <save_dir>/last-epoch.ckpt at the end of every training epoch (for resuming).
    '''
    def __init__(self, dirpath):
        super().__init__()
        self.dirpath = dirpath

    def on_train_epoch_end(self, trainer, pl_module):
        trainer.save_checkpoint(os.path.join(self.dirpath, 'last-epoch.ckpt'))
