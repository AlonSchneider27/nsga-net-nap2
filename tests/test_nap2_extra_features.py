"""Predictors trained with --sharpness-features (F1-F4, L_E) need those scalars
computed live at each snapshot, z-scored with the stored train stats and
appended to the 256-dim AE embedding -- in that order, before any padding.
"""
import json

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from nap2.autoencoder import FeatureMapAutoEncoder
from nap2.bigru_predictor import BiGRUDualPredictor
from nap2.predictor import NAP2Predictor, resolve_extra_features

FEATS = ["F1", "F2", "F3", "F4", "L_E"]
NORM = {"mean": [1.0, 2.0, 3.0, 4.0, 5.0], "std": [2.0, 2.0, 2.0, 2.0, 2.0]}


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.fc = nn.Linear(4, 10)

    def forward(self, x):
        return self.fc(torch.relu(self.conv(x)).mean(dim=(2, 3)))


def _loader(n=8, bs=4):
    torch.manual_seed(0)
    return DataLoader(TensorDataset(torch.randn(n, 3, 8, 8), torch.randint(0, 10, (n,))),
                      batch_size=bs)


def _predictor(**kw):
    return NAP2Predictor(ae_weights=FeatureMapAutoEncoder().eval(),
                         ae_gradients=FeatureMapAutoEncoder().eval(),
                         lstm=BiGRUDualPredictor(), snapshot_interval=2, **kw)


def test_resolve_from_predictor_json():
    assert resolve_extra_features({}) == ([], None)
    assert resolve_extra_features({"sharpness_features": None}) == ([], None)
    names, norm = resolve_extra_features({"sharpness_features": FEATS, "sharpness_norm": NORM})
    assert names == FEATS and norm == NORM
    with pytest.raises(ValueError):
        resolve_extra_features({"sharpness_features": ["F9"], "sharpness_norm": NORM})
    with pytest.raises(ValueError):
        resolve_extra_features({"sharpness_features": FEATS})
    with pytest.raises(ValueError):
        resolve_extra_features({"sharpness_features": ["F1"], "sharpness_norm": NORM})


def test_plain_predictor_is_unchanged():
    p = _predictor()
    torch.manual_seed(0)
    assert len(p.collect_maps(_Net(), _loader(), steps=2)) == 2
    torch.manual_seed(0)
    assert p.get_embeddings(_Net(), _loader(), steps=2).shape == (2, 256)


def test_extra_features_are_appended_zscored_then_padded():
    p = _predictor(extra_features=FEATS, extra_norm=NORM)
    torch.manual_seed(0)
    w, g, extra = p.collect_maps(_Net(), _loader(), steps=2, return_extra=True)
    assert len(extra) == 2 and set(extra[0]) >= set(FEATS)
    assert extra[0]["F4"] == 0.0                                  # first snapshot: no previous F2
    assert extra[0]["F3"] == pytest.approx(0.1 * extra[0]["F2"] / 2)  # base lr, as in the collector
    assert extra[1]["F4"] == pytest.approx((extra[1]["F2"] - extra[0]["F2"]) / 2)
    assert extra[0]["L_E"] > 0 and extra[1]["L_E"] > 0           # sum of 2 CE losses per window

    torch.manual_seed(0)
    emb = p.get_embeddings(_Net(), _loader(), steps=2, max_steps=3)
    assert emb.shape == (3, 261)
    raw = torch.tensor([[e[n] for n in FEATS] for e in extra], dtype=torch.float64)
    expect = (raw - torch.tensor(NORM["mean"], dtype=torch.float64)) / 2.0
    assert torch.allclose(emb[:2, 256:], expect)
    assert torch.equal(emb[2], torch.zeros(261, dtype=emb.dtype))  # padding stays zero


def test_load_reads_the_json(tmp_path):
    for dt in ("weights", "gradients"):
        d = tmp_path / "ae" / dt
        d.mkdir(parents=True)
        ae = FeatureMapAutoEncoder()
        torch.save(ae.state_dict(), d / "best_ae_model.pt")
        (d / "model_hyper_params.json").write_text(json.dumps({
            "layers_shapes": [[[1, 100], 512], [[65, 1], 256], [[1, 1], 128]],
            "input_channels": 12, "normalize": "log"}))
    lstm_dir = tmp_path / "lstm" / "cp" / "model_state_cp"
    lstm_dir.mkdir(parents=True)
    pred = BiGRUDualPredictor(embedding_size=261)
    torch.save(pred.state_dict(), lstm_dir / "model.pt")
    (tmp_path / "lstm" / "model_hyper_params.json").write_text(json.dumps({
        "predictor_type": "bigru", "embedding_size": 261, "snapshot_interval": 75,
        "sharpness_features": FEATS, "sharpness_norm": NORM}))
    p = NAP2Predictor.load(str(tmp_path))
    assert p._extra_features == FEATS
    assert torch.equal(p._extra_std, torch.full((5,), 2.0, dtype=torch.float64))


def test_le_only_predictor_skips_the_hessian(monkeypatch):
    le_norm = {"mean": [5.0], "std": [2.0]}
    full = _predictor(extra_features=FEATS, extra_norm=NORM)
    torch.manual_seed(0)
    net = _Net()
    ref = full.get_embeddings(net, _loader(), steps=2)          # F1-F4 + L_E, with the Hessian pass
    w_ref, g_ref, extra_ref = (torch.manual_seed(0), full.collect_maps(_Net(), _loader(), steps=2, return_extra=True))[1]

    import nap2.predictor as mod

    def boom(*a, **k):
        raise AssertionError("Hessian features computed for an L_E-only predictor")
    monkeypatch.setattr(mod, "compute_sharpness_features", boom)
    p = _predictor(extra_features=["L_E"], extra_norm=le_norm)
    p._ae_weights, p._ae_gradients = full._ae_weights, full._ae_gradients   # same AEs -> same 256-dim part
    torch.manual_seed(0)
    emb = p.get_embeddings(_Net(), _loader(), steps=2)
    assert emb.shape == (2, 257)
    assert torch.allclose(emb[:, :256], ref[:, :256])            # skipping it does not change the training run
    le = torch.tensor([e["L_E"] for e in extra_ref], dtype=torch.float64)
    assert torch.allclose(emb[:, 256], (le - 5.0) / 2.0)
    with pytest.raises(AssertionError):                          # a predictor that needs F1-F4 still computes them
        _predictor(extra_features=["F1", "L_E"], extra_norm={"mean": [0.0, 0.0], "std": [1.0, 1.0]}).get_embeddings(
            _Net(), _loader(), steps=2)


def test_l_ca_is_per_architecture_and_needs_no_hessian(monkeypatch):
    """L_CA: the input losses standardised with their own mean/std, averaged per window, accumulated."""
    import numpy as np
    import nap2.predictor as mod

    def boom(*a, **k):
        raise AssertionError("Hessian features computed for an L_CA-only predictor")
    monkeypatch.setattr(mod, "compute_sharpness_features", boom)
    p = _predictor(extra_features=["L_CA"], extra_norm={"mean": [0.0], "std": [1.0]})
    losses = []
    orig = nn.CrossEntropyLoss.forward

    def rec(self, *a, **k):
        out = orig(self, *a, **k)
        losses.append(out.item())
        return out
    monkeypatch.setattr(nn.CrossEntropyLoss, "forward", rec)
    torch.manual_seed(0)
    emb = p.get_embeddings(_Net(), _loader(n=16), steps=3)          # 3 snapshots x 2 mini-batches
    assert emb.shape == (3, 257) and len(losses) == 6
    l = np.array(losses).reshape(3, 2)
    ref = np.cumsum(((l - l.mean()) / l.std()).mean(1))
    assert np.allclose(emb[:, -1].numpy(), ref, atol=1e-6)
    assert abs(float(emb[-1, -1])) < 1e-6                           # the standardised losses sum to zero
