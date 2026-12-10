"""Loading and test-mode evaluation at the optional Keras integration boundary."""

from __future__ import annotations

from collections.abc import Mapping
from types import GeneratorType
from typing import TYPE_CHECKING

from .checkpoint_ref import CheckpointRef
from .errors import EvaluationError, IntegrationError, InvalidMetricsError
from .evaluation_data import EvaluationData, EvaluationDataFactory
from .evaluation_record import _finite_metrics

if TYPE_CHECKING:
    import keras


def _require_tensorflow_backend() -> None:
    import keras

    if keras.__version__.split(".", 1)[0] != "3" or keras.backend.backend() != "tensorflow":
        raise IntegrationError("EverBest model integration requires Keras 3 with the TensorFlow backend.")


def load_model(checkpoint: CheckpointRef, *, compile: bool, custom_objects: Mapping[str, object] | None) -> keras.Model:
    try:
        import keras
    except ModuleNotFoundError as exc:
        if exc.name not in ("keras", "tensorflow"):
            raise
        raise IntegrationError("Loading .keras checkpoints requires Keras 3 with TensorFlow. Install maslosoft-everbest[tensorflow].") from exc

    _require_tensorflow_backend()

    try:
        model = keras.saving.load_model(
            checkpoint.path,
            custom_objects=dict(custom_objects) if custom_objects is not None else None,
            compile=compile,
            safe_mode=True,
        )
    except Exception as exc:
        raise IntegrationError(
            f"Could not load {checkpoint.model_id!r} revision {checkpoint.revision!r}. Check its saved configuration and required custom_objects."
        ) from exc
    if not isinstance(model, keras.Model):
        raise IntegrationError(f"Checkpoint {checkpoint.path} did not contain a Keras model.")
    return model


def _check_evaluation_model(model: keras.Model, description: str) -> None:
    import keras

    if not model.compiled:
        raise IntegrationError(f"{description} has no usable compile configuration. Compile the model before fitting or saving it.")
    layers = list(model.layers)
    while layers:
        layer = layers.pop()
        if isinstance(layer, (keras.layers.RNN, keras.layers.Bidirectional)) and layer.stateful:
            raise IntegrationError(f"Stateful recurrent layer {layer.name!r} in {description} is unsupported for persistent evaluation.")
        if isinstance(layer, keras.Model):
            layers.extend(layer.layers)
        elif isinstance(layer, keras.layers.Wrapper):
            layers.append(layer.layer)


def _metric_values(result: object) -> Mapping[str, float]:
    import keras
    import numpy as np
    import tensorflow as tf

    if not isinstance(result, Mapping):
        raise InvalidMetricsError("Keras evaluate(return_dict=True) must return a metric mapping.")
    scalars = {}
    for name, value in result.items():
        if isinstance(value, (tf.Tensor, tf.Variable, keras.Variable)):
            try:
                value = value.numpy()
            except (AttributeError, NotImplementedError) as exc:
                raise InvalidMetricsError(f"Metric {name!r} must have a concrete scalar value.") from exc
        if isinstance(value, (np.ndarray, np.generic)):
            # item() alone also accepts a vector of length one and converts nanosecond durations to integers.
            if value.ndim != 0 or value.dtype.kind in "OmM" or np.ma.is_masked(value):
                raise InvalidMetricsError(f"Metric {name!r} must be a real scalar.")
            value = value.item()
        scalars[name] = value
    return _finite_metrics(scalars)


def evaluate_model(
    checkpoint: CheckpointRef, data_factory: EvaluationDataFactory, custom_objects: Mapping[str, object] | None
) -> Mapping[str, float]:
    model = load_model(checkpoint, compile=True, custom_objects=custom_objects)
    _check_evaluation_model(model, f"Checkpoint {checkpoint.path}")
    try:
        data = data_factory()
    except Exception as exc:
        raise EvaluationError(f"Data factory failed for {checkpoint.model_id!r} revision {checkpoint.revision!r}.") from exc
    if not isinstance(data, EvaluationData):
        raise EvaluationError("The evaluation data factory must return EvaluationData.")
    if data.batch_size is not None:
        import keras
        import tensorflow as tf

        if isinstance(data.x, (tf.data.Dataset, keras.utils.PyDataset, GeneratorType)):
            raise EvaluationError("Set the batch size on the evaluation dataset or generator that yields the batches.")
    try:
        result = model.evaluate(
            x=data.x, y=data.y, sample_weight=data.sample_weight, batch_size=data.batch_size, steps=data.steps, verbose=0, return_dict=True
        )
    except Exception as exc:
        raise EvaluationError(
            f"Evaluation failed for {checkpoint.model_id!r} revision {checkpoint.revision!r}. Check the saved compile configuration and evaluation data."
        ) from exc
    return _metric_values(result)
