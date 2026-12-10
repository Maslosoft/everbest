"""Public failures callers can handle independently."""


class EverBestError(Exception):
    """Base class for EverBest failures."""


class MissingCheckpointError(EverBestError):
    """The requested checkpoint does not exist."""


class MissingEvaluationDataError(EverBestError):
    """The evaluation needs data and no provider was supplied."""


class MetadataError(EverBestError, ValueError):
    """A record or persisted manifest violates the schema."""


class UnsupportedSchemaError(MetadataError):
    """The schema version cannot be interpreted by this reader."""


class InvalidMetricsError(MetadataError):
    """An evaluation has missing, invalid, or nonfinite metrics."""


class IncompatibleRecordError(EverBestError):
    """The records or artifacts have incompatible identities."""


class IntegrityError(EverBestError):
    """Checkpoint bytes do not match the immutable reference."""


class CompetingWriterError(EverBestError):
    """Another writer already owns this logical model."""


class ModelExistsError(EverBestError):
    """Adoption requires a model ID with no current checkpoint."""


class StorageError(EverBestError):
    """A local storage operation or the supplied serializer failed."""


class MissingEvaluationRecordError(EverBestError):
    """A current model lacks metrics for the requested evaluation specification."""


class IntegrationError(EverBestError):
    """The framework or the saved model configuration cannot support the requested operation."""


class EvaluationError(EverBestError):
    """Data construction or model evaluation failed."""
