"""Public error categories for configuration, models and file operations."""


class ContentsOnlyError(Exception):
    """Base class for errors raised by the public processor."""


class ConfigurationError(ContentsOnlyError, ValueError):
    """An option, model identifier or combination is invalid."""


class ModelError(ContentsOnlyError):
    """The explicitly required model could not load or run."""


class InputError(ContentsOnlyError, ValueError):
    """The input array does not satisfy the pixel contract."""


class ReadError(ContentsOnlyError, OSError):
    """The input path cannot be opened or decoded."""


class WriteError(ContentsOnlyError, OSError):
    """The proposed output cannot be safely published."""


class OutputConflict(WriteError, FileExistsError):
    """The target already exists or aliases an input."""
