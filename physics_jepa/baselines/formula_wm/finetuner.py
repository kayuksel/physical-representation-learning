"""Finetuner for the formula world model: same data, labels, noise, probe and training settings as the JEPA finetuner; only the encoder differs.

The encoder has no trainable weights. Its numbers have very different units, so before the probe sees them they are standardised with the
mean and standard deviation of the TRAINING embeddings (numbers that are constant on the training split are set to zero), and zero-padded to a
multiple of 8 because the attentive probe uses 8 heads. The embedding is one token per clip.
"""
import numpy as np
import torch

from ...finetuner import BaseFinetuner
from ...attentive_pooler import AttentiveClassifier
from ...utils.model_utils import RegressionHead, RegressionMLP
from .encoder import FormulaWMEncoder


class FormulaWMFinetuner(BaseFinetuner):
    def load_model(self):
        encoder = FormulaWMEncoder(self.cfg.dataset.name)
        encoder.eval()
        return encoder

    def _model_inference(self, ctx, encoder):
        with torch.no_grad():
            z = encoder(ctx)                                     # (B, K)
        return z[:, None, :] if self.cfg.ft.get("use_attentive_pooling", False) else z

    def get_embeddings(self):
        X, Y, Xv, Yv = super().get_embeddings()                 # raw numbers as computed (and cached) by the base class
        X, Xv = np.asarray(X, dtype=np.float64), np.asarray(Xv, dtype=np.float64)
        mu = X.reshape(len(X), -1).mean(0); sd = X.reshape(len(X), -1).std(0); keep = sd > 1e-9
        z = lambda A: np.where(keep, (A.reshape(len(A), -1) - mu) / np.where(keep, sd, 1.0), 0.0).clip(-50, 50)
        Z, Zv = z(X), z(Xv); K = Z.shape[1]; self.embed_dim = int(np.ceil(K / 8) * 8)
        pad = lambda A: np.pad(A, ((0, 0), (0, self.embed_dim - K))).astype(np.float32)
        Z, Zv = pad(Z), pad(Zv)
        if self.cfg.ft.get("use_attentive_pooling", False): Z, Zv = Z[:, None, :], Zv[:, None, :]
        print(f"formula world model: {K} numbers ({int(keep.sum())} vary on the training split), probe input {self.embed_dim}", flush=True)
        return Z, np.asarray(Y), Zv, np.asarray(Yv)

    def create_head(self, metadata):
        n_out = len(metadata.constant_scalar_names) if self.cfg.ft.task == "regression" else self.cfg.ft.num_classes
        if self.cfg.ft.get("use_attentive_pooling", False):
            return AttentiveClassifier(embed_dim=self.embed_dim, num_classes=n_out, num_heads=8, mlp_ratio=12.0, dropout_rate=self.cfg.ft.get("dropout_rate", 0.0))
        if self.cfg.ft.head_type == "mlp":
            return RegressionMLP(in_dim=self.embed_dim, out_dim=n_out, flatten_first=True)
        return RegressionHead(in_dim=self.embed_dim, out_dim=n_out, flatten_first=True)
