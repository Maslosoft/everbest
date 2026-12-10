import unittest
from importlib.util import find_spec

from maslosoft_everbest import InvalidMetricsError
from maslosoft_everbest._keras_io import _metric_values


@unittest.skipUnless(find_spec("tensorflow") and find_spec("keras"), "requires the tensorflow extra")
class KerasMetricTests(unittest.TestCase):
    def test_real_scalar_containers_retain_names(self) -> None:
        import numpy as np
        import tensorflow as tf

        result = _metric_values({"val_score": tf.constant(0.25), "output_mae": np.array(3.0), "count": np.int64(7)})
        self.assertEqual(result, {"val_score": 0.25, "output_mae": 3.0, "count": 7.0})

    def test_only_real_finite_scalars_are_metrics(self) -> None:
        import numpy as np
        import tensorflow as tf

        for value in (
            True,
            tf.constant(True),
            np.array([3.0]),
            tf.constant([1.0]),
            np.complex64(1j),
            np.ma.masked,
            np.timedelta64(9, "ns"),
            float("nan"),
            tf.constant(float("inf")),
        ):
            with self.subTest(value=value), self.assertRaises(InvalidMetricsError):
                _metric_values({"custom": value})
        for result in ([], {"": 3.0}, {}, [1, 2]):
            with self.subTest(result=result), self.assertRaises(InvalidMetricsError):
                _metric_values(result)

    def test_stateful_recurrence_is_rejected_before_data_construction(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock

        import keras

        from maslosoft_everbest import EvaluationSpec, IntegrationError, ModelStore, evaluate

        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = keras.Sequential([keras.Input(batch_shape=(1, 2, 1)), keras.layers.SimpleRNN(1, stateful=True)])
            model.compile(optimizer="sgd", loss="mse")
            model.save(root / "stateful.keras")
            store = ModelStore(root / "models")
            ref = store.adopt("rnn", root / "stateful.keras")
            spec = EvaluationSpec("fixed", "mse-v1")
            provider = Mock()
            with self.assertRaisesRegex(IntegrationError, "Stateful recurrent"):
                evaluate(ref, evaluation=spec, data_factory=provider)
            provider.assert_not_called()
            self.assertIsNone(store.read_record(ref, spec))
