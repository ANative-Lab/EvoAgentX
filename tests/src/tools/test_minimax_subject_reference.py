"""Test MiniMax subject-reference requests through the public toolkit."""

import base64
from io import BytesIO
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from evoagentx.tools import MiniMaxSubjectReferenceToolkit


@pytest.mark.parametrize(
    "region,domain,image",
    [
        ("global", "api.minimax.io", "https://example.org/portrait.jpg"),
        ("cn", "api.minimaxi.com", "data:image/png;base64,cG9ydHJhaXQ="),
    ],
)
def test_subject_reference(region, domain, image, tmp_path):
    """Preserve the reference and send a single request to the key's region."""
    tool = MiniMaxSubjectReferenceToolkit(
        api_key="example", region=region, save_path=str(tmp_path)
    ).get_tool("minimax_subject_reference")
    buffer = BytesIO()
    Image.new("RGB", (1, 1)).save(buffer, format="PNG")
    response = Mock(status_code=200)
    response.json.return_value = {
        "base_resp": {"status_code": 0},
        "data": {"image_base64": [base64.b64encode(buffer.getvalue()).decode()]},
    }

    with patch("requests.post", return_value=response) as post:
        result = tool(prompt="A portrait", input_image=image)
    assert result["count"] == 1
    assert (tmp_path / result["results"][0]).read_bytes() == buffer.getvalue()
    post.assert_called_once_with(
        f"https://{domain}/v1/image_generation",
        headers={"Authorization": "Bearer example"},
        json={
            "model": "image-01",
            "prompt": "A portrait",
            "subject_reference": [{"type": "character", "image_file": image}],
            "response_format": "base64",
            "n": 1,
        },
        timeout=120,
        allow_redirects=False,
    )


@pytest.mark.parametrize(
    "payload,expected",
    [
        (
            {"base_resp": {"status_code": 2013, "status_msg": "Invalid image"}},
            "Invalid image",
        ),
        ({"data": {"image_base64": []}}, "MiniMax returned no image."),
    ],
)
def test_generation_error(payload, expected, tmp_path):
    """Report application errors and empty results."""
    tool = MiniMaxSubjectReferenceToolkit(
        api_key="example", save_path=str(tmp_path)
    ).get_tool("minimax_subject_reference")
    response = Mock(status_code=200)
    response.json.return_value = payload
    with patch("requests.post", return_value=response):
        assert tool("A portrait", "https://example.org/reference.png") == {
            "error": expected
        }
