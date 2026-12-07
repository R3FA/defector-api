"""Anomaly detection for a single image.

Wraps one trained PatchCore model per category and returns the verdict, the
score, the threshold it was compared against, and the pixel-level anomaly map.

The threshold deserves care. Anomalib normalises pred_score against the
adaptive threshold it computed during validation, using
``((raw - threshold) / (max - min)) + 0.5`` clamped to [0, 1]. Comparing that
normalised score against ``post_processor.image_threshold``, which is on the
raw scale, silently produces wrong verdicts. The correct comparison is against
``normalized_image_threshold`` (0.5 by default), and pred_label already encodes
exactly that, so it is what gets used here.

The boundary is ``1 - image_sensitivity``. The application keeps anomalib's
default sensitivity of 0.5 and exposes no control for it.
"""

import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from anomalib.models import Patchcore

from defector.ml.preprocess import analysed_box
from defector.settings import settings


def load_patchcore(checkpoint: Path) -> Patchcore:
    """Load a trained PatchCore checkpoint for inference, without its evaluator.

    02_train_detectors.py trains with a custom evaluator (AUPRO, F1Max), whose
    metric buffers end up in the state dict. anomalib 2.7 rebuilds the evaluator
    from constructor defaults on load, so a strict load fails on
    ``evaluator.test_metrics.5.fpr_limit``. Inference never computes metrics, so
    the evaluator is dropped and loading is non-strict, but only for extra keys:
    a key the model needs and the checkpoint lacks (the memory bank, the
    normalisation statistics) is still an error.

    weights_only=False is required: the checkpoint carries pickled pre- and
    post-processor configuration, and torch>=2.6 defaults to weights_only=True.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="Found keys that are in the model state dict but not in the checkpoint"
        )
        warnings.filterwarnings(
            "ignore",
            message="Found keys that are not in the model state dict but in the checkpoint",
        )
        return Patchcore.load_from_checkpoint(
            checkpoint, map_location="cpu", weights_only=False, evaluator=False, strict=False
        )


def use_training_transform(model: Patchcore) -> None:
    """Pre-process at inference exactly as during fitting and calibration.

    forward() applies the pre-processor's exportable transform, which anomalib
    builds for ONNX export with antialiasing turned off. The memory bank and the
    threshold were made from antialiased images, so the aliased ones scored
    higher: 37 of 41 good screws rejected at the threshold instead of 7.
    """
    model.pre_processor.export_transform = model.pre_processor.transform


def photo_area(pred_mask: torch.Tensor | None, image_tensor: torch.Tensor) -> int:
    """Flagged pixels counted in photo pixels, not in pixels of the 224x224 map."""
    if pred_mask is None:
        return 0
    mask = pred_mask[0]
    height, width = image_tensor.shape[-2:]
    left, top, right, bottom = analysed_box(width, height)
    scale = (right - left) / mask.shape[-1] * (bottom - top) / mask.shape[-2]
    return round(int(mask.sum()) * scale)


@dataclass(frozen=True, slots=True)
class Detection:
    category: str
    is_defective: bool
    score: float
    threshold: float
    defect_area_px: int
    duration_ms: int
    anomaly_map: torch.Tensor
    pred_mask: torch.Tensor


class Detector:
    """One trained PatchCore model, ready for single-image inference."""

    def __init__(self, category: str, model: Patchcore) -> None:
        self.category = category
        self._model = model

    @classmethod
    def load(cls, category: str) -> "Detector":
        checkpoint = settings.checkpoint_path(category)
        if not checkpoint.is_file():
            msg = f"no checkpoint for {category} at {checkpoint}; run scripts/02_train_detectors.py"
            raise FileNotFoundError(msg)
        model = load_patchcore(checkpoint)
        use_training_transform(model)
        return cls(category, model.eval())

    @property
    def backbone(self) -> str:
        """Backbone the checkpoint was trained with, not the one configured now."""
        return str(self._model.hparams["backbone"])

    @property
    def coreset_sampling_ratio(self) -> float:
        return float(self._model.hparams["coreset_sampling_ratio"])

    @property
    def threshold(self) -> float:
        """Decision boundary on the normalised scale, not the raw one."""
        return float(self._model.post_processor.normalized_image_threshold)

    @property
    def pixel_threshold(self) -> float:
        """Decision boundary for the anomaly map, on the normalised scale."""
        return float(self._model.post_processor.normalized_pixel_threshold)

    def detect(self, image_tensor: torch.Tensor) -> Detection:
        """Score one image. Expects (1, 3, H, W) float in [0, 1].

        inference_mode is entered here rather than by the caller because it is
        thread-local, and the API runs this inside a worker thread.
        """
        started = time.perf_counter()
        with torch.inference_mode():
            output = self._model(image_tensor)
        duration_ms = int((time.perf_counter() - started) * 1000)

        return Detection(
            category=self.category,
            is_defective=bool(output.pred_label[0]),
            score=float(output.pred_score[0]),
            threshold=self.threshold,
            defect_area_px=photo_area(output.pred_mask, image_tensor),
            duration_ms=duration_ms,
            anomaly_map=output.anomaly_map[0],
            pred_mask=output.pred_mask[0] if output.pred_mask is not None else None,
        )
