"""Generate a portrait using a MiniMax subject reference."""

import base64
import os
from io import BytesIO
from uuid import uuid4

import requests
from pydantic import PrivateAttr

from ...storage_handler import FileStorageHandler, LocalStorageHandler
from ...tool import Tool, Toolkit

_ENDPOINTS = {
    "global": "https://api.minimax.io/v1/image_generation",
    "cn": "https://api.minimaxi.com/v1/image_generation",
}


class MiniMaxSubjectReferenceTool(Tool):
    """Generate an image from a prompt and a reference portrait."""

    name: str = "minimax_subject_reference"
    description: str = "Generate an image using a reference portrait and a text prompt."
    inputs: dict = {  # noqa: RUF012 - Tool validates these fields at class creation.
        "prompt": {
            "type": "string",
            "description": "A description of the desired image.",
        },
        "input_image": {
            "type": "string",
            "description": "Public URL or JPEG/PNG base64 data URL of the reference portrait.",
        },
    }
    required: list[str] = ["prompt", "input_image"]  # noqa: RUF012
    _api_key: str = PrivateAttr()
    _endpoint: str = PrivateAttr()
    _storage: FileStorageHandler = PrivateAttr()

    def __init__(
        self,
        api_key: str | None = None,
        region: str = "global",
        save_path: str = "./imgs",
        storage_handler: FileStorageHandler | None = None,
    ):
        """Select the endpoint for the given API key."""
        super().__init__()
        if region not in _ENDPOINTS:
            raise ValueError("MiniMax region must be 'global' or 'cn'.")
        self._api_key = api_key or os.getenv("MINIMAX_API_KEY")
        if not self._api_key:
            raise ValueError("Provide a MiniMax API key or set MINIMAX_API_KEY.")
        self._endpoint = _ENDPOINTS[region]
        self._storage = storage_handler or LocalStorageHandler(base_path=save_path)

    def __call__(self, prompt: str, input_image: str) -> dict:
        """Save the generated portrait and return its storage path."""
        if not prompt.strip() or not input_image.strip():
            return {"error": "A prompt and a reference portrait are required."}
        try:
            response = requests.post(
                self._endpoint,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": "image-01",
                    "prompt": prompt,
                    "subject_reference": [
                        {"type": "character", "image_file": input_image}
                    ],
                    "response_format": "base64",
                    "n": 1,
                },
                timeout=120,
                allow_redirects=False,
            )
            if not 200 <= response.status_code < 300:
                return {"error": f"MiniMax returned HTTP {response.status_code}."}
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            return {"error": f"MiniMax image generation failed: {exc}"}

        if not isinstance(payload, dict):
            return {"error": "Invalid MiniMax image response."}
        status = payload.get("base_resp")
        if isinstance(status, dict) and status.get("status_code") != 0:
            return {
                "error": status.get("status_msg") or "MiniMax image generation failed."
            }
        data = payload.get("data")
        images = data.get("image_base64") if isinstance(data, dict) else None
        if (
            not isinstance(images, list)
            or len(images) != 1
            or not isinstance(images[0], str)
        ):
            return {"error": "MiniMax returned no image."}
        try:
            from PIL import Image

            content = base64.b64decode(images[0], validate=True)
            with Image.open(BytesIO(content)) as image:
                extension = image.format.lower()
                image.verify()
        except (ImportError, OSError, ValueError, SyntaxError) as exc:
            return {"error": f"Invalid MiniMax image: {exc}"}
        filename = f"minimax_{uuid4().hex}.{extension}"
        saved = self._storage.save(filename, content)
        if not saved["success"]:
            return {"error": saved["error"]}
        return {"results": [filename], "count": 1}


class MiniMaxSubjectReferenceToolkit(Toolkit):
    """Expose subject-reference generation through the toolkit registry."""

    def __init__(
        self,
        api_key: str | None = None,
        region: str = "global",
        save_path: str = "./imgs",
        storage_handler: FileStorageHandler | None = None,
    ):
        """Create the tool using an explicit key or MINIMAX_API_KEY."""
        super().__init__(
            name="MiniMaxSubjectReferenceToolkit",
            tools=[
                MiniMaxSubjectReferenceTool(
                    api_key=api_key,
                    region=region,
                    save_path=save_path,
                    storage_handler=storage_handler,
                )
            ],
        )
