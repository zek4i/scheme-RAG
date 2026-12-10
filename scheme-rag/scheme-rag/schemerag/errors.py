class MissingDependencyError(RuntimeError):
    """An optional package (sentence-transformers, ...) is needed for the requested feature."""


class GenerationError(RuntimeError):
    """The answer generator failed (network, auth, bad config, ...)."""
