from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel


def download_whisper(model_size: str = "large-v3") -> None:
    print(f"Downloading Whisper {model_size}...")
    WhisperModel(model_size, device="cpu", compute_type="int8")
    print("Whisper model downloaded successfully.")


def download_nllb(model_name: str = "facebook/nllb-200-distilled-600M") -> None:
    print(f"Downloading NLLB model: {model_name}...")
    snapshot_download(model_name)
    print("NLLB model downloaded successfully.")


if __name__ == "__main__":
    download_whisper()
    download_nllb()
    print("All models downloaded successfully!")
