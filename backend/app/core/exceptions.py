class SpeechTranslationError(Exception):
    """Base exception for speech translation system."""

    def __init__(self, message: str = "An error occurred") -> None:
        self.message = message
        super().__init__(self.message)


class AudioCaptureError(SpeechTranslationError):
    """Raised when audio capture fails."""

    def __init__(self, message: str = "Failed to capture audio") -> None:
        super().__init__(message)


class VADProcessError(SpeechTranslationError):
    """Raised when VAD processing fails."""

    def __init__(self, message: str = "VAD processing failed") -> None:
        super().__init__(message)


class ASRError(SpeechTranslationError):
    """Raised when ASR transcription fails."""

    def __init__(self, message: str = "ASR transcription failed") -> None:
        super().__init__(message)


class TranslationError(SpeechTranslationError):
    """Raised when translation fails."""

    def __init__(self, message: str = "Translation failed") -> None:
        super().__init__(message)


class ModelLoadError(SpeechTranslationError):
    """Raised when model loading fails."""

    def __init__(self, model_name: str = "unknown") -> None:
        super().__init__(f"Failed to load model: {model_name}")


class ConfigError(SpeechTranslationError):
    """Raised when configuration is invalid."""

    def __init__(self, message: str = "Invalid configuration") -> None:
        super().__init__(message)
