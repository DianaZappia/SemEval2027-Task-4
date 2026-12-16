import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, url, timeout):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _call(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            self.url + path, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read().decode("utf-8", "replace")
            raise OllamaError(f"HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError, ConnectionError) as error:
            raise OllamaError(f"{self.url} is not reachable: {error}") from error

    def version(self):
        return self._call("/api/version")["version"]

    def digest(self, model):
        name = model if ":" in model else f"{model}:latest"
        for entry in self._call("/api/tags")["models"]:
            if entry["name"] == name:
                if entry.get("remote_host"):
                    raise OllamaError(f"{model} is a cloud model, not a local one")
                return entry["digest"]
        raise OllamaError(f"{model} is not installed. Run: ollama pull {model}")

    def chat(self, model, messages, options, think):
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if think is not None:
            payload["think"] = think
        response = self._call("/api/chat", payload)
        return response["message"].get("content", ""), response.get("done_reason")
