from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np

from maslosoft_everbest import EvaluationData, EvaluationSpec, ModelStore, maybe_evaluate, rank_models


def validation_data() -> EvaluationData:
    x = np.array([[-1.0], [1.0]], dtype="float32")
    return EvaluationData(x=x, y=10 * x, batch_size=2)


with TemporaryDirectory() as directory:
    root = Path(directory)
    store = ModelStore(root / "models")
    spec = EvaluationSpec(dataset_id="held-out-minus-one-plus-one", protocol_id="mae-original-units-v1")
    model_ids = [f"slope-{slope:02d}" for slope in range(20)]

    for slope, model_id in enumerate(model_ids):
        layer = keras.layers.Dense(1, use_bias=False, kernel_initializer=keras.initializers.Constant(slope))
        model = keras.Sequential([keras.Input(shape=(1,)), layer])
        model.compile(optimizer="sgd", loss="mse", metrics=["mae"], run_eagerly=True)
        source = root / f"{model_id}.keras"
        model.save(source)
        store.adopt(model_id, source)

    for model_id in model_ids:
        maybe_evaluate(store.current(model_id), evaluation=spec, data_factory=validation_data)

    records = store.list_metrics(evaluation=spec)
    best_ten = rank_models(records, metric="mae", mode="min", top_k=10)
    expected_slopes = [10, 9, 11, 8, 12, 7, 13, 6, 14, 5]
    assert [record.checkpoint.model_id for record in best_ten] == [model_ids[slope] for slope in expected_slopes]

    x_new = np.array([[2.0]], dtype="float32")
    for record, slope in zip(best_ten, expected_slopes, strict=True):
        artifact = store.load_checkpoint(record.checkpoint, evaluation=spec, compile=False)
        assert artifact.record == record
        assert artifact.model(x_new, training=False).numpy().item() == 2 * slope
