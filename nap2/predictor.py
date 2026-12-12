"""NAP2Predictor: high-level orchestrator for the full NAP2 pipeline.

Ties together snapshot collection, statistics extraction, feature map creation,
autoencoder encoding, and LSTM prediction into a single interface.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from nap2.autoencoder import FeatureMapAutoEncoder
from nap2.bigru_predictor import BiGRUDualPredictor
from nap2.feature_maps import create_feature_map_sequence, log_normalize
from nap2.lstm_predictor import LSTMPredictor
from nap2.sharpness import compute_sharpness_features
from nap2.snapshot_collector import SnapshotCollector
from nap2.stats import extract_all_stats

DEFAULT_TRAINING_CONFIG = {
    "lr": 0.1,
    "momentum": 0.9,
    "nesterov": True,
    "weight_decay": 0.0005,
    "snapshot_interval": 100,
}

# Maps the AE JSON's ``mode`` field to a ``normalize`` value. The AEs shipped
# under controlled_aes/log_transform/ record {"mode": "log_transform"} and
# carry no ``normalize`` key at all.
_AE_MODE_TO_NORMALIZE = {
    "log_transform": "log",
    "log": "log",
    "raw": "none",
    "none": "none",
}


def resolve_normalize(ae_params: Optional[Dict] = None,
                      predictor_params: Optional[Dict] = None) -> tuple:
    """Determine the feature-map normalization the AEs were trained with.

    The transform applied at inference MUST match the one used to train the
    autoencoders: they were fitted on log-transformed maps, so feeding raw
    maps (whose stats span orders of magnitude) puts the AE far outside its
    training distribution and the predictions collapse to the BiGRU's prior.

    The needed value is recorded inconsistently across checkpoint sets, so
    check every known location rather than defaulting to "none" -- a wrong
    default silently disables the transform instead of failing loudly:

    1. AE JSON ``normalize``      (explicit; some checkpoint sets)
    2. AE JSON ``mode``           ("log_transform" -> "log"; michael's AEs)
    3. predictor JSON ``normalize`` ("log"; the BiGRU checkpoint)
    4. "none"                     (last resort)

    Returns:
        ``(normalize, source)`` -- the value plus a human-readable origin,
        so callers can log which file/key it came from.
    """
    if ae_params:
        if ae_params.get("normalize"):
            return str(ae_params["normalize"]), "ae_json:normalize"
        mode = ae_params.get("mode")
        if mode:
            mapped = _AE_MODE_TO_NORMALIZE.get(str(mode))
            if mapped:
                return mapped, f"ae_json:mode={mode}"
    if predictor_params and predictor_params.get("normalize"):
        return str(predictor_params["normalize"]), "predictor_json:normalize"
    return "none", "default(no normalize/mode found)"


# Order in which the two 128-dim AE embeddings are concatenated into the
# predictor's 256-dim input. It is a property of the predictor checkpoint:
#   "wg"  [weights, gradients] -- the NAPv2 repo's order (train_lstm.py,
#         predict.py, NAP2Predictor), i.e. every model trained with the repo
#         (e.g. NAPv2_assets/ae_lognorm_seed42/*). The default.
#   "gw"  [gradients, weights] -- michael's deployed checkpoints only
#         (cross-dataset-autoresearch/lookup_tables/*/model.pt, trained by
#         older code). Must be declared in their predictor JSON.
# The wrong order raises no error: predictions collapse to a near-constant
# value and KT falls to ~0.3, so the resolved value is logged at load time.
EMBEDDING_ORDERS = ("wg", "gw")


def resolve_snapshot_interval(predictor_params: Optional[Dict] = None) -> tuple:
    """Mini-batches between snapshots the predictor was trained on.

    Reads ``snapshot_interval`` from the predictor JSON; absent means the
    historical 100 (michael's checkpoints). Returns ``(interval, source)``.
    """
    if predictor_params and predictor_params.get("snapshot_interval") is not None:
        iv = int(predictor_params["snapshot_interval"])
        if iv < 1:
            raise ValueError(f"predictor JSON snapshot_interval={iv!r}; expected a positive int")
        return iv, "predictor_json:snapshot_interval"
    return int(DEFAULT_TRAINING_CONFIG["snapshot_interval"]), "default(100)"


def resolve_embedding_order(predictor_params: Optional[Dict] = None) -> tuple:
    """Return ``(order, source)`` for the AE-embedding concat order.

    Reads ``embedding_order`` from the predictor JSON; absent means "wg".
    Any other value raises rather than guessing.
    """
    if predictor_params and predictor_params.get("embedding_order") is not None:
        order = str(predictor_params["embedding_order"])
        if order not in EMBEDDING_ORDERS:
            raise ValueError(
                f"predictor JSON embedding_order={order!r}; expected one of {EMBEDDING_ORDERS}")
        return order, "predictor_json:embedding_order"
    return "wg", "default([weights, gradients], the NAPv2 repo order)"


# Per-snapshot scalars train_lstm.py can concatenate to the 256-dim AE
# embedding (--sharpness-features): F1-F4 from nap2.sharpness and L_E, the
# sum of the mini-batch losses in the snapshot window (SoTL-E at step scale).
# L_CA ("setup 4" of the L_E ablation, cum_arch in le_features.py) needs no
# stored statistics: the mini-batch losses of the input snapshots are
# standardised with their own mean / std, averaged per window and accumulated.
EXTRA_FEATURES = ("F1", "F2", "F3", "F4", "L_E", "L_CA")
LOSS_FEATURES = ("L_E", "L_CA")   # by-products of training: no Hessian pass


def resolve_extra_features(predictor_params: Optional[Dict] = None) -> tuple:
    """Return ``(feature_names, norm)`` for a predictor trained with extra features.

    train_lstm.py records ``sharpness_features`` (names, in input order) and
    ``sharpness_norm`` ({"mean": [...], "std": [...]}, the train-set z-score
    it applied before padding) in the predictor JSON. A predictor without them
    returns ``([], None)``. Names outside EXTRA_FEATURES or a norm whose
    length does not match the names raise rather than guessing.
    """
    if not predictor_params or not predictor_params.get("sharpness_features"):
        return [], None
    if predictor_params.get("sharpness_only"):
        raise ValueError("predictor JSON sharpness_only=true is not supported by the live path")
    names = [str(n) for n in predictor_params["sharpness_features"]]
    bad = [n for n in names if n not in EXTRA_FEATURES]
    if bad:
        raise ValueError(f"predictor JSON sharpness_features has unknown names {bad}; "
                         f"expected a subset of {EXTRA_FEATURES}")
    norm = predictor_params.get("sharpness_norm")
    if norm is None:
        raise ValueError("predictor JSON has sharpness_features but no sharpness_norm "
                         "(train_lstm.py writes both)")
    if len(norm["mean"]) != len(names) or len(norm["std"]) != len(names):
        raise ValueError(f"predictor JSON sharpness_norm has {len(norm['mean'])} entries "
                         f"for {len(names)} sharpness_features")
    return names, {"mean": [float(v) for v in norm["mean"]],
                   "std": [float(v) for v in norm["std"]],
                   # optional: L_E standardised with the search's own statistics
                   # (see NAP2Predictor.finalize_batch)
                   **{k: norm[k] for k in ("search_stats", "source_first") if k in norm}}


class NAP2Predictor:
    """High-level orchestrator that ties the full NAP2 pipeline together.

    1. Partially train a model, collecting weight/gradient snapshots
    2. Extract statistics from snapshots
    3. Create feature maps from statistics
    4. Encode feature maps with pre-trained autoencoders
    5. Predict accuracy with pre-trained LSTM

    Args:
        ae_weights: Pre-trained autoencoder for weight feature maps.
        ae_gradients: Pre-trained autoencoder for gradient feature maps.
        lstm: Pre-trained LSTM predictor.
        normalize: Feature-map normalization the AEs were trained with.
        embedding_order: "wg" (default) or "gw", see EMBEDDING_ORDERS.
        extra_features: names from EXTRA_FEATURES the predictor was trained
            with (appended per step after the 256 AE dims); empty = none.
        extra_norm: the train-set z-score for them, {"mean": [...], "std": [...]}.
    """

    def __init__(
        self,
        ae_weights: Optional[FeatureMapAutoEncoder] = None,
        ae_gradients: Optional[FeatureMapAutoEncoder] = None,
        lstm: Optional[nn.Module] = None,
        normalize: str = "none",
        embedding_order: str = "wg",
        snapshot_interval: int = DEFAULT_TRAINING_CONFIG["snapshot_interval"],
        extra_features: Optional[list] = None,
        extra_norm: Optional[Dict] = None,
    ) -> None:
        if embedding_order not in EMBEDDING_ORDERS:
            raise ValueError(
                f"embedding_order={embedding_order!r}; expected one of {EMBEDDING_ORDERS}")
        self._extra_features = list(extra_features or [])
        if self._extra_features:
            bad = [n for n in self._extra_features if n not in EXTRA_FEATURES]
            if bad:
                raise ValueError(f"extra_features has unknown names {bad}")
            if extra_norm is None or len(extra_norm["mean"]) != len(self._extra_features):
                raise ValueError("extra_features requires extra_norm with one mean/std per feature")
            self._extra_mean = torch.tensor(extra_norm["mean"], dtype=torch.float64)
            self._extra_std = torch.tensor(extra_norm["std"], dtype=torch.float64)
        # Search-statistics mode (sharpness_norm["search_stats"] = "init" | "run"):
        # no stored statistics of the target dataset. score() only queues the
        # arch; finalize_batch() standardises L_E with the mean / std of the
        # archs this search has trained ("init": the first batch = the initial
        # population, frozen; "run": every arch so far), maps it to the source
        # statistics of the same windows (sharpness_norm["source_first"]) and
        # then applies the norm the predictor was trained with.
        self._search_stats = (extra_norm or {}).get("search_stats")
        if self._search_stats:
            if self._search_stats not in ("init", "run") or self._extra_features != ["L_E"]:
                raise ValueError("search_stats must be 'init' or 'run' on a predictor with the single extra feature L_E")
            self._source_first = extra_norm["source_first"]      # {"steps": k, "mean": m, "std": s}
            self._train_norm = (float(extra_norm["mean"][0]), float(extra_norm["std"][0]))
            self._seen_le, self._pending = [], []
        self._ae_weights = ae_weights if ae_weights is not None else FeatureMapAutoEncoder()
        self._ae_gradients = ae_gradients if ae_gradients is not None else FeatureMapAutoEncoder()
        self._lstm = lstm if lstm is not None else LSTMPredictor()
        self._normalize = normalize
        self._embedding_order = embedding_order
        # Cadence the predictor was trained on; used as the partial-training
        # snapshot interval unless training_config overrides it explicitly.
        self.snapshot_interval = int(snapshot_interval)

        self._ae_weights.eval()
        self._ae_gradients.eval()
        self._lstm.eval()

    @classmethod
    def load(cls, model_dir: str) -> "NAP2Predictor":
        """Load from a directory with pre-trained models.

        Expected structure::

            model_dir/ae/weights/last_ae_model.pt
            model_dir/ae/weights/model_hyper_params.json
            model_dir/ae/gradients/last_ae_model.pt
            model_dir/ae/gradients/model_hyper_params.json
            model_dir/lstm/cp/model_state_cp/model.pt
            model_dir/lstm/model_hyper_params.json

        Auto-detects predictor type (lstm or bigru) and normalization mode
        from saved params.
        """
        import json

        base = Path(model_dir)

        # Support both naming conventions: best_ae_model.pt (new) and last_ae_model.pt (legacy)
        def _find_ae_model(ae_dir: Path) -> str:
            for name in ("best_ae_model.pt", "last_ae_model.pt"):
                p = ae_dir / name
                if p.exists():
                    return str(p)
            raise FileNotFoundError(
                f"No AE model found in {ae_dir}. "
                f"Expected best_ae_model.pt or last_ae_model.pt"
            )

        ae_weights = FeatureMapAutoEncoder.load(
            model_path=_find_ae_model(base / "ae" / "weights"),
            params_path=str(base / "ae" / "weights" / "model_hyper_params.json"),
        )
        ae_gradients = FeatureMapAutoEncoder.load(
            model_path=_find_ae_model(base / "ae" / "gradients"),
            params_path=str(base / "ae" / "gradients" / "model_hyper_params.json"),
        )

        # Detect predictor type from LSTM/predictor params
        predictor_params_path = base / "lstm" / "model_hyper_params.json"
        with open(predictor_params_path) as f:
            pred_params = json.load(f)
        predictor_type = pred_params.get("predictor_type", "lstm")

        # Detect normalization. Checks the AE json's `normalize` AND `mode`,
        # falling back to the predictor json -- see resolve_normalize().
        ae_params_path = base / "ae" / "weights" / "model_hyper_params.json"
        with open(ae_params_path) as f:
            ae_params = json.load(f)
        normalize, source = resolve_normalize(ae_params, pred_params)
        logging.info("nap2: feature-map normalize=%s (from %s)", normalize, source)
        embedding_order, order_src = resolve_embedding_order(pred_params)
        logging.info("nap2: embedding order=%s (from %s)", embedding_order, order_src)
        snapshot_interval, iv_src = resolve_snapshot_interval(pred_params)
        logging.info("nap2: snapshot interval=%d mb (from %s)", snapshot_interval, iv_src)
        extra_features, extra_norm = resolve_extra_features(pred_params)
        if extra_features:
            logging.info("nap2: extra per-step features %s (z-scored with the predictor's train stats)",
                         extra_features)

        model_path = str(base / "lstm" / "cp" / "model_state_cp" / "model.pt")
        params_path = str(predictor_params_path)

        if predictor_type == "bigru":
            predictor = BiGRUDualPredictor.load(
                model_path=model_path, params_path=params_path,
            )
        else:
            predictor = LSTMPredictor.load(
                model_path=model_path, params_path=params_path,
            )

        return cls(ae_weights=ae_weights, ae_gradients=ae_gradients,
                    lstm=predictor, normalize=normalize,
                    embedding_order=embedding_order,
                    snapshot_interval=snapshot_interval,
                    extra_features=extra_features, extra_norm=extra_norm)

    def score(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        steps: int = 5,
        training_config: Optional[Dict] = None,
        max_steps: Optional[int] = None,
    ) -> float:
        """Score a single architecture. Full pipeline in-memory.

        Args:
            model: PyTorch model to evaluate.
            dataloader: Training data loader.
            steps: Number of snapshots to collect.
            training_config: Override default training hyperparameters.
            max_steps: If set, zero-pad the embedding sequence to this length
                before prediction (matches the padded length the predictor was
                trained on; see get_embeddings).

        Returns:
            Predicted accuracy as a float in [0, 1].
        """
        if self._search_stats:
            # Deferred: the score comes from finalize_batch() (NaN marks it).
            if max_steps or steps != self._source_first["steps"]:
                raise ValueError("search_stats needs steps == source_first['steps'] and no padding")
            weight_maps, gradient_maps, extra = self.collect_maps(
                model, dataloader, steps, training_config, return_extra=True, hessian=False)
            self._pending.append((self._encode_maps(weight_maps, gradient_maps),
                                  [float(e["L_E"]) for e in extra]))
            return float("nan")
        embeddings = self.get_embeddings(model, dataloader, steps, training_config,
                                         max_steps=max_steps)
        return self._lstm.predict(embeddings)

    def finalize_batch(self) -> list:
        """Scores of the archs queued by ``score()`` since the last call, in order
        (search-statistics mode only; see ``__init__``)."""
        if not self._pending:
            return []
        if self._search_stats == "run" or not self._seen_le:
            self._seen_le += [le for _, le in self._pending]
            t = np.array(self._seen_le, dtype=np.float64)
            m_t, s_t = float(t.mean()), max(float(t.std()), 1e-8)
            m_s, s_s = float(self._source_first["mean"]), float(self._source_first["std"])
            mu, sigma = self._train_norm
            # ((L - m_t) / s_t * s_s + m_s - mu) / sigma  ==  (L - mean) / std
            self._extra_std = torch.tensor([s_t * sigma / s_s], dtype=torch.float64)
            self._extra_mean = torch.tensor([m_t - (m_s - mu) * s_t / s_s], dtype=torch.float64)
            logging.info("nap2 search_stats=%s: L_E of %d archs mean=%.4f std=%.4f -> norm mean=%.4f std=%.4f",
                         self._search_stats, len(t), m_t, s_t,
                         float(self._extra_mean[0]), float(self._extra_std[0]))
        scores = []
        for emb, le in self._pending:
            x = (torch.tensor(le, dtype=torch.float64).unsqueeze(1) - self._extra_mean) / self._extra_std
            scores.append(float(self._lstm.predict(torch.cat([emb, x.to(emb.dtype)], dim=1))))
        self._pending = []
        return scores

    def score_batch(
        self,
        models: Dict[str, nn.Module],
        dataloader: torch.utils.data.DataLoader,
        steps: int = 5,
        training_config: Optional[Dict] = None,
    ) -> Dict[str, float]:
        """Score multiple architectures.

        Args:
            models: Dictionary mapping model IDs to PyTorch models.
            dataloader: Training data loader.
            steps: Number of snapshots to collect.
            training_config: Override default training hyperparameters.

        Returns:
            Dictionary mapping model IDs to predicted accuracy scores.
        """
        return {
            model_id: self.score(model, dataloader, steps, training_config)
            for model_id, model in models.items()
        }

    def get_embeddings(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        steps: int = 5,
        training_config: Optional[Dict] = None,
        max_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Return AE embeddings for novelty scoring.

        Args:
            model: PyTorch model to evaluate.
            dataloader: Training data loader.
            steps: Number of snapshots to collect.
            training_config: Override default training hyperparameters.
            max_steps: If set and greater than the collected sequence length,
                zero-pad the embedding sequence (real steps first, zeros after)
                up to ``max_steps``. train_lstm.py pads every training sequence
                to max_seq_len and trains on truncated-then-zero-padded copies,
                and predict_anytime.py mirrors this at inference; a raw
                ``[steps, D]`` sequence is otherwise out of distribution for the
                GRU's last-hidden-state path.

        Returns:
            Tensor of shape [max(steps, max_steps), 256 + n_extra] with
            concatenated weight+gradient embeddings (+ z-scored extra features).
        """
        if self._extra_features:
            # L_E is a by-product of training; only F1-F4 need the Hessian pass.
            weight_maps, gradient_maps, extra = self.collect_maps(
                model, dataloader, steps, training_config, return_extra=True,
                hessian=any(n not in LOSS_FEATURES for n in self._extra_features))
        else:
            weight_maps, gradient_maps = self.collect_maps(
                model, dataloader, steps, training_config)
            extra = None
        # Encode feature maps (+ extra scalars), then pad below: same order as
        # train_lstm.py, which z-scores before padding.
        embeddings = self.attach_extra(self._encode_maps(weight_maps, gradient_maps), extra)

        # Zero-pad to the length the predictor was trained on (see docstring).
        if max_steps is not None and max_steps > embeddings.shape[0]:
            pad = torch.zeros(
                max_steps - embeddings.shape[0], embeddings.shape[1],
                dtype=embeddings.dtype,
            )
            embeddings = torch.cat([embeddings, pad], dim=0)

        return embeddings

    def collect_maps(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        steps: int = 5,
        training_config: Optional[Dict] = None,
        return_extra: bool = False,
        hessian: bool = True,
    ):
        """Partially train ``model`` and return the raw feature-map sequences.

        The snapshot interval defaults to ``self.snapshot_interval`` (the
        cadence this predictor was trained on); ``training_config`` may
        override it. Returns ``(weight_maps, gradient_maps)``, each of shape
        [steps, 65, 100, 12], un-normalized -- the AE-specific normalization
        is applied in ``_encode_maps``, so one collection can be encoded by
        several predictors (different AEs) of the same cadence. With
        ``return_extra`` a third element is added: the per-snapshot raw extra
        features (list of dicts, one per step; see EXTRA_FEATURES), or
        ``None`` when this predictor uses none. ``hessian=False`` skips the
        F1-F4 computation and returns dicts with ``L_E`` only.
        """
        config = dict(DEFAULT_TRAINING_CONFIG)
        config["snapshot_interval"] = self.snapshot_interval
        if training_config is not None:
            config.update(training_config)
        interval = int(config["snapshot_interval"])

        collector = SnapshotCollector(
            model, interval=interval, max_snapshots=steps,
        )
        extra = self._partial_train(model, dataloader, steps, interval, collector, config,
                                    want_extra=return_extra, hessian=hessian)

        weight_stats = extract_all_stats(collector.get_weight_snapshots())
        gradient_stats = extract_all_stats(collector.get_gradient_snapshots())
        maps = (create_feature_map_sequence(weight_stats),
                create_feature_map_sequence(gradient_stats))
        return maps + (extra,) if return_extra else maps

    def attach_extra(self, embeddings: torch.Tensor, extra) -> torch.Tensor:
        """Append this predictor's z-scored extra features to ``embeddings``.

        ``embeddings`` is the [steps, 256] output of ``encode_maps``; ``extra``
        the per-step raw dicts from ``collect_maps(..., return_extra=True)``.
        A predictor without extra features returns ``embeddings`` unchanged.
        """
        if not self._extra_features:
            return embeddings
        if extra is None or len(extra) != embeddings.shape[0]:
            raise ValueError("attach_extra needs one raw feature dict per step "
                             "(collect_maps(..., return_extra=True))")
        cols = {n: [e[n] for e in extra] for n in self._extra_features if n != "L_CA"}
        if "L_CA" in self._extra_features:
            m = np.array([e["_loss_mean"] for e in extra])
            mu = m.mean()
            sd = max(float(np.sqrt(max(np.mean([e["_loss_sq"] for e in extra]) - mu * mu, 0.0))), 1e-8)
            cols["L_CA"] = np.cumsum((m - mu) / sd).tolist()
        x = torch.tensor([[cols[n][i] for n in self._extra_features] for i in range(len(extra))],
                         dtype=torch.float64)
        x = torch.nan_to_num(x)
        x = (x - self._extra_mean) / self._extra_std
        return torch.cat([embeddings, x.to(embeddings.dtype)], dim=1)

    def encode_maps(self, weight_maps: np.ndarray, gradient_maps: np.ndarray) -> torch.Tensor:
        """Public alias of ``_encode_maps`` (normalize + AE encode + concat)."""
        return self._encode_maps(weight_maps, gradient_maps)

    def _partial_train(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        steps: int,
        interval: int,
        collector: SnapshotCollector,
        config: Dict,
        want_extra: bool = False,
        hessian: bool = True,
    ):
        """Partially train a model, collecting snapshots at regular intervals.

        With ``want_extra`` returns the per-snapshot extra features (list of
        dicts with the keys in EXTRA_FEATURES), else ``None``.
        Mirrors the NAPv2 collector (train_snapshots_nb201.py): F1-F4 on the
        batch just stepped on, F3 with the base lr, F4 from the previous
        snapshot's F2, L_E = sum of the window's mini-batch losses.
        """
        extra = [] if want_extra else None
        losses = []
        prev_lambda_h = None
        model.train()
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config["lr"],
            momentum=config["momentum"],
            nesterov=config["nesterov"],
            weight_decay=config["weight_decay"],
        )
        criterion = nn.CrossEntropyLoss()

        total_batches = steps * interval
        batch_count = 0
        data_iter = iter(dataloader)
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")

        while batch_count < total_batches:
            try:
                inputs, targets = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                inputs, targets = next(data_iter)

            inputs = inputs.to(model_device, non_blocking=True)
            targets = targets.to(model_device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(inputs)
            # NAS-Bench-201 models return (features, logits) tuple
            if isinstance(outputs, tuple):
                outputs = outputs[-1]
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            # MPS executes asynchronously; without a sync the collector's
            # .cpu().numpy() copies can read unfinished buffers (observed:
            # entire conv layers captured as NaN while live training is
            # healthy). CUDA/CPU are unaffected.
            if model_device.type == "mps":
                torch.mps.synchronize()
            collector.step()
            batch_count += 1
            if extra is None:
                continue
            losses.append(loss.item())
            if batch_count % interval == 0 and len(extra) < steps:
                feats = {}
                if hessian:
                    feats = compute_sharpness_features(
                        model, criterion, inputs, targets,
                        learning_rate=config["lr"], prev_lambda_h=prev_lambda_h,
                        snapshot_interval=interval)
                    prev_lambda_h = feats["F2"]
                window = losses[-interval:]
                feats["L_E"] = float(sum(window))
                feats["_loss_mean"] = feats["L_E"] / len(window)              # for L_CA
                feats["_loss_sq"] = float(sum(v * v for v in window)) / len(window)
                extra.append(feats)
        return extra

    @torch.no_grad()
    def _encode_maps(
        self,
        weight_maps: np.ndarray,
        gradient_maps: np.ndarray,
    ) -> torch.Tensor:
        """Encode feature maps with autoencoders and concatenate embeddings.

        Args:
            weight_maps: Array of shape [steps, 65, 100, 12].
            gradient_maps: Array of shape [steps, 65, 100, 12].

        Returns:
            Tensor of shape [steps, 256].
        """
        num_steps = weight_maps.shape[0]
        embeddings = []

        for i in range(num_steps):
            # Reorder: [65, 100, 12] -> [12, 65, 100]
            w_map = np.moveaxis(weight_maps[i], -1, 0)
            g_map = np.moveaxis(gradient_maps[i], -1, 0)

            # Handle NaN -> 0, Inf -> 1e7 (AE training convention)
            w_map = np.where(np.isnan(w_map), 0.0, w_map)
            w_map = np.where(np.isinf(w_map), 1e7, w_map)
            g_map = np.where(np.isnan(g_map), 0.0, g_map)
            g_map = np.where(np.isinf(g_map), 1e7, g_map)

            # Apply feature map normalization (must match AE training)
            if self._normalize == "log":
                w_map = log_normalize(w_map)
                g_map = log_normalize(g_map)

            # Convert to tensors: add batch dim [1, 12, 65, 100]
            w_tensor = torch.tensor(w_map, dtype=torch.float64).unsqueeze(0)
            g_tensor = torch.tensor(g_map, dtype=torch.float64).unsqueeze(0)

            # Encode
            w_emb = self._ae_weights.encode(w_tensor)  # [1, 128]
            g_emb = self._ae_gradients.encode(g_tensor)  # [1, 128]

            # Concatenate: [1, 256] in the checkpoint's order (EMBEDDING_ORDERS).
            # "gw" exists only for michael's deployed checkpoints: verified
            # against his embedding cache (cifar10_via_log_cifar10.pkl), their
            # dims 0-127 are the gradient embedding. Everything trained with
            # the NAPv2 repo is "wg". The wrong order collapses predictions to
            # a near-constant value without any error.
            if self._embedding_order == "gw":
                combined = torch.cat([g_emb, w_emb], dim=1)
            else:
                combined = torch.cat([w_emb, g_emb], dim=1)
            embeddings.append(combined.squeeze(0))

        return torch.stack(embeddings, dim=0)  # [steps, 256]
