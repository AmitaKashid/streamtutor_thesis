"""Server routing shared by speech discovery and synthesis."""
import os


def audio_cpp_base_url(model_id: str) -> str:
    """Use a per-model server override, falling back to the common server."""
    override = os.getenv(f"AUDIOCPP_{model_id.upper()}_BASE_URL")
    return (override if override is not None else
            os.getenv("AUDIOCPP_BASE_URL", "http://127.0.0.1:8097")).rstrip("/")
