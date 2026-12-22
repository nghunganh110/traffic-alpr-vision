import base64
import json
import os
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlunparse
from urllib.request import Request, urlopen

from PIL import Image


DEFAULT_PROVIDER = os.environ.get("VLM_PROVIDER", "ollama").strip().lower()
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_MODEL_ID = os.environ.get("VLM_MODEL_ID", "qwen3.5:0.8b")
DEFAULT_GEMINI_MODEL_ID = "gemini-2.5-flash"
DEFAULT_PROMPT = os.environ.get(
    "VLM_PROMPT",
    (
        "Analyze the main vehicle in the image. Return only ONE valid compact JSON object "
        "(never a JSON array) with these keys: vehicle_type, vehicle_color, license_plate. "
        'Use "unknown" when a value is not visible. Do not include markdown, explanation, or extra text.'
    ),
)
DEFAULT_MAX_NEW_TOKENS = int(os.environ.get("VLM_MAX_NEW_TOKENS", "512"))
DEFAULT_OLLAMA_HOST = os.environ.get("VLM_OLLAMA_HOST", "http://0.0.0.0:11434")
DEFAULT_KEEP_ALIVE = os.environ.get("VLM_KEEP_ALIVE", "30m")
DEFAULT_IMAGE_MAX_SIDE = int(os.environ.get("VLM_IMAGE_MAX_SIDE", "1280"))
DEFAULT_IMAGE_QUALITY = int(os.environ.get("VLM_IMAGE_QUALITY", "85"))
THINKING_ENABLED = False
DEFAULT_SAMPLE_IMAGE = Path(
    os.environ.get(
        "VLM_SAMPLE_IMAGE",
        str(Path(__file__).resolve().parents[3] / "data" / "assets" / "demo.jpg"),
    )
)


@dataclass(frozen=True)
class VLMConfig:
    model_id: str = DEFAULT_MODEL_ID
    prompt: str = DEFAULT_PROMPT
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    ollama_host: str = DEFAULT_OLLAMA_HOST
    keep_alive: str = DEFAULT_KEEP_ALIVE
    image_max_side: int = DEFAULT_IMAGE_MAX_SIDE
    image_quality: int = DEFAULT_IMAGE_QUALITY
    think: bool = THINKING_ENABLED
    provider: str = DEFAULT_PROVIDER
    api_key: str = ""
    base_url: str = ""

    def normalized(self) -> "VLMConfig":
        provider = (self.provider or "ollama").strip().lower()
        base_url = self.base_url.strip().rstrip("/")
        model_id = self.model_id.strip()
        api_key = self.api_key.strip()
        if provider == "gemini":
            base_url = base_url or GEMINI_OPENAI_BASE_URL
            api_key = api_key or os.environ.get("VLM_API_KEY", "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
            if not model_id or model_id == "qwen3.5:0.8b":
                model_id = DEFAULT_GEMINI_MODEL_ID
        elif provider == "openai_compat":
            api_key = api_key or os.environ.get("VLM_API_KEY", "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        return VLMConfig(
            model_id=model_id or DEFAULT_MODEL_ID,
            prompt=self.prompt,
            max_new_tokens=self.max_new_tokens,
            ollama_host=base_url if provider in {"gemini", "openai_compat"} and base_url else normalize_ollama_host(self.ollama_host),
            keep_alive=self.keep_alive,
            image_max_side=self.image_max_side,
            image_quality=self.image_quality,
            think=self.think,
            provider=provider,
            api_key=api_key,
            base_url=base_url,
        )


@dataclass(frozen=True)
class VLMResult:
    text: str
    raw_text: str
    elapsed_ms: int
    model_id: str
    prompt: str
    max_new_tokens: int
    ollama_host: str


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


class OllamaVLM:
    """Vision-Language Model adapter supporting local Ollama and OpenAI-compatible Vision APIs (including Gemini)."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        ollama_host: Optional[str] = None,
        config: Optional[VLMConfig] = None,
    ):
        if config is None:
            provider = os.environ.get("VLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
            env_model = os.environ.get("VLM_MODEL_ID", "").strip()
            resolved_model = model_id or env_model or (
                DEFAULT_GEMINI_MODEL_ID if provider == "gemini" else DEFAULT_MODEL_ID
            )
            resolved_host = ollama_host or os.environ.get("VLM_OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
            resolved_base = os.environ.get("VLM_BASE_URL", "").strip()
            resolved_key = (
                os.environ.get("VLM_API_KEY", "").strip()
                or (os.environ.get("GEMINI_API_KEY", "").strip() if provider == "gemini" else "")
            )
            config = VLMConfig(
                model_id=resolved_model,
                ollama_host=resolved_host,
                provider=provider,
                api_key=resolved_key,
                base_url=resolved_base,
            )
        self.config = config.normalized()
        self.provider = self.config.provider
        self.model_id = self.config.model_id
        self.ollama_host = self.config.ollama_host

    def is_available(self) -> bool:
        if self.provider in {"gemini", "openai_compat"}:
            return bool(self.config.base_url and self.config.api_key and self.model_id)
        return self.model_id in self.list_models()

    def list_models(self) -> list[str]:
        if self.provider in {"gemini", "openai_compat"}:
            return [self.model_id]
        data = self._request_json("GET", "/api/tags")
        return [model["name"] for model in data.get("models", []) if model.get("name")]

    def warmup(self) -> None:
        if self.provider in {"gemini", "openai_compat"}:
            return
        payload = self._build_payload(prompt="OK", max_new_tokens=1)
        self._request_json("POST", "/api/generate", payload=payload, timeout=60)

    def generate(
        self,
        image_bytes: bytes,
        prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        *,
        timeout: int = 180,
    ) -> VLMResult:
        prompt = prompt or self.config.prompt
        max_new_tokens = max_new_tokens or self.config.max_new_tokens

        start = time.perf_counter()
        if self.provider in {"gemini", "openai_compat"}:
            text, data = self._generate_openai_compat(image_bytes, prompt, max_new_tokens, timeout=timeout)
        else:
            payload = self._build_payload(prompt, max_new_tokens, image_bytes)
            data = self._request_json("POST", "/api/generate", payload=payload, timeout=timeout)
            text = _strip_json_fences((data.get("response") or "").strip())
        elapsed_ms = round((time.perf_counter() - start) * 1000)

        return VLMResult(
            text=text,
            raw_text=json.dumps(data, ensure_ascii=False),
            elapsed_ms=elapsed_ms,
            model_id=self.model_id,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            ollama_host=self.ollama_host,
        )

    def _generate_openai_compat(
        self,
        image_bytes: bytes,
        prompt: str,
        max_new_tokens: int,
        *,
        timeout: int,
    ) -> tuple[str, dict]:
        if not self.config.base_url:
            raise RuntimeError("VLM_BASE_URL is required for openai_compat provider.")
        if not self.config.api_key:
            raise RuntimeError(
                f"API key missing for VLM_PROVIDER={self.provider}. Set GEMINI_API_KEY or VLM_API_KEY."
            )
        b64 = base64.b64encode(image_bytes).decode("ascii")
        endpoint = (
            self.config.base_url
            if self.config.base_url.endswith("/chat/completions")
            else f"{self.config.base_url}/chat/completions"
        )
        # Thinking models (e.g. Gemini Flash) share max_tokens with reasoning tokens;
        # enforce a safe floor so JSON output is never truncated mid-object.
        payload = {
            "model": self.model_id,
            "temperature": 0,
            "max_tokens": max(max_new_tokens, 512),
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
        }
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        request = Request(endpoint, data=_json_body(payload), headers=headers, method="POST")
        try:
            with urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            message = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"VLM API HTTP {exc.code}: {message}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not connect to VLM API at {endpoint}.") from exc

        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            raw_content = msg.get("content", "")
            if isinstance(raw_content, list):
                content = "".join(
                    str(part.get("text", "")) for part in raw_content if isinstance(part, dict)
                )
            else:
                content = str(raw_content or "")
        return _strip_json_fences(content), data

    def _build_payload(
        self,
        prompt: str,
        max_new_tokens: int,
        image_bytes: Optional[bytes] = None,
    ) -> dict:
        payload = {
            "model": self.model_id,
            "prompt": prompt,
            "stream": False,
            "think": self.config.think,
            "keep_alive": self.config.keep_alive,
            "options": {
                "num_predict": max_new_tokens,
                "temperature": 0,
            },
        }
        if image_bytes:
            payload["images"] = [base64.b64encode(image_bytes).decode("ascii")]
        return payload

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[dict] = None,
        timeout: int = 10,
    ) -> dict:
        request = Request(
            f"{self.ollama_host}{path}",
            data=_json_body(payload),
            headers=_json_headers(payload),
            method=method,
        )

        try:
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            message = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}: {message}") from exc
        except URLError as exc:
            raise RuntimeError(
                f"Could not connect to Ollama at {self.ollama_host}. Start Ollama with `ollama serve`."
            ) from exc


def normalize_ollama_host(host: str) -> str:
    host = host or "http://127.0.0.1:11434"
    if "://" not in host:
        host = f"http://{host}"

    parsed = urlparse(host)
    hostname = "127.0.0.1" if parsed.hostname == "0.0.0.0" else parsed.hostname
    port = f":{parsed.port}" if parsed.port else ""
    netloc = f"{hostname or '127.0.0.1'}{port}"
    return urlunparse((parsed.scheme, netloc, "", "", "", "")).rstrip("/")


def prepare_image_bytes(
    image_bytes: bytes,
    max_side: int = DEFAULT_IMAGE_MAX_SIDE,
    quality: int = DEFAULT_IMAGE_QUALITY,
) -> bytes:
    with Image.open(BytesIO(image_bytes)) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
        return buffer.getvalue()


_vlm: Optional[OllamaVLM] = None
_vlm_cache_key: Optional[tuple[str, str, str, str, bool]] = None


def get_vlm() -> OllamaVLM:
    global _vlm, _vlm_cache_key
    provider = os.environ.get("VLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    key = (
        provider,
        os.environ.get("VLM_MODEL_ID", "").strip(),
        os.environ.get("VLM_BASE_URL", "").strip(),
        os.environ.get("VLM_OLLAMA_HOST", DEFAULT_OLLAMA_HOST).strip(),
        bool(os.environ.get("VLM_API_KEY", "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()),
    )
    if _vlm is None or _vlm_cache_key != key:
        _vlm = OllamaVLM()
        _vlm_cache_key = key
    return _vlm


def read_plate(
    image_path: str | Path = DEFAULT_SAMPLE_IMAGE,
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> VLMResult:
    image_bytes = prepare_image_bytes(Path(image_path).read_bytes())
    return get_vlm().generate(image_bytes, prompt=prompt, max_new_tokens=max_new_tokens)


def _json_body(payload: Optional[dict]) -> Optional[bytes]:
    if payload is None:
        return None
    return json.dumps(payload).encode("utf-8")


def _json_headers(payload: Optional[dict]) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    return headers


if __name__ == "__main__":
    result = read_plate()
    print(result.text)
