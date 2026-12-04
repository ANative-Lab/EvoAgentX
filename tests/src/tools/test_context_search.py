import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from evoagentx.tools import ContextSearchToolkit, search_context


@pytest.fixture
def endpoint(monkeypatch):
    state = {"requests": [], "status": 200, "body": {"results": []}}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state["requests"].append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "body": json.loads(
                        self.rfile.read(int(self.headers["Content-Length"]))
                    ),
                }
            )
            body = state["body"]
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(state["status"])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    post = search_context.requests.post
    monkeypatch.setattr(
        search_context.requests,
        "post",
        lambda url, **kwargs: post(
            f"http://127.0.0.1:{server.server_port}/v1/web/search", **kwargs
        ),
    )
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def result():
    return {
        "title": "Python docs",
        "url": "https://docs.python.org/3/",
        "description": "Snippet",
        "highlights": {"code": "SUCCESS", "highlights": ["Relevant passage", " "]},
    }


def tool(key="synthetic-key", **kwargs):
    return ContextSearchToolkit(api_key=key, **kwargs).get_tool("context_search")


def test_native_tool_requests_highlights_and_preserves_sources(endpoint):
    endpoint["body"] = {"results": [result(), result()]}
    output = tool()("Python docs", num_search_pages=1)
    assert output == {
        "results": [
            {
                "title": "Python docs",
                "url": "https://docs.python.org/3/",
                "content": "Relevant passage",
            }
        ],
        "error": None,
    }
    assert endpoint["requests"] == [
        {
            "path": "/v1/web/search",
            "authorization": "Bearer synthetic-key",
            "body": {
                "query": "Python docs",
                "numResults": 1,
                "highlightsOptions": {"enabled": True},
            },
        }
    ]


def test_empty_and_unavailable_highlights_are_truthful(endpoint):
    assert tool()("query") == {"results": [], "error": None}
    for highlights in [
        None,
        {"code": "FAILED"},
        {"code": "FUTURE"},
        {"code": "SUCCESS", "highlights": [" "]},
    ]:
        row = result()
        row["highlights"] = highlights
        endpoint["body"] = {"results": [row]}
        assert tool()("query")["results"][0]["content"] == "Search description: Snippet"


def test_native_word_limit_and_valid_url(endpoint):
    row = result()
    row["url"] = "https://example.com:8443/path"
    endpoint["body"] = {"results": [row]}
    assert (
        tool()("query", max_content_words=1)["results"][0]["content"] == "Relevant ..."
    )


def test_malformed_and_partial_responses_fail(endpoint):
    for body in [
        None,
        [],
        {},
        {"results": None},
        {"results": [], "partial": True},
        {"results": [], "partial": None},
        {"results": [None]},
        b"not json",
        b'{"results": []} trailing',
    ]:
        endpoint["body"] = body
        assert tool()("query")["error"]
    for highlights in [
        [],
        {},
        {"code": None},
        {"code": "SUCCESS"},
        {"code": "SUCCESS", "highlights": [1]},
    ]:
        row = result()
        row["highlights"] = highlights
        endpoint["body"] = {"results": [row]}
        assert tool()("query")["error"]


def test_invalid_urls_and_descriptions_fail(endpoint):
    for url in [
        "",
        "file:///tmp/file",
        "https://u:p@example.com",
        "https://example.com/a b",
        "https://example.com/\\x",
        "https://example.com/\x7f",
        "https://exa%20mple.com",
        "https://example.com:0/",
        "https://example.com:65536/",
    ]:
        row = result()
        row["url"] = url
        endpoint["body"] = {"results": [row]}
        assert tool()("query")["error"], repr(url)
    row = result()
    row["description"] = 1
    endpoint["body"] = {"results": [row]}
    assert tool()("query")["error"]


def test_input_and_auth_fail_before_network(endpoint):
    for query in ["", " ", 1, "x" * 501]:
        assert tool()(query)["error"]
    for count in [0, 101, True, "3"]:
        assert tool()("query", num_search_pages=count)["error"]
    for words in [0, -1, True, "3"]:
        assert tool()("query", max_content_words=words)["error"]
    for key in ["", "bad\nkey", "bad\rkey", "é"]:
        assert tool(key)("query")["error"]
    assert endpoint["requests"] == []


def test_failures_never_return_provider_credentials(endpoint):
    key = 'synthetic-"\\-key'
    endpoint["body"] = {"message": key}
    for status in [301, 400, 401, 402, 403, 429, 500]:
        endpoint["status"] = status
        output = tool(key)("query")
        assert output["error"] and str(status) in output["error"]
        assert key not in json.dumps(output)
        assert json.dumps(key)[1:-1] not in json.dumps(output)


def test_oversize_valid_json_prefix_rejected(endpoint):
    endpoint["body"] = b'{"results": []}' + b" " * (2 * 1024 * 1024)
    assert tool()("query")["error"]


def test_tool_schema_and_serialization_exclude_key():
    key = "synthetic-private-key"
    toolkit = ContextSearchToolkit(api_key=key)
    assert toolkit.get_tool_names() == ["context_search"]
    assert toolkit.get_tool_schemas()[0]["function"]["parameters"]["required"] == [
        "query"
    ]
    for output in [
        toolkit.to_json(),
        toolkit.model_dump_json(),
        repr(toolkit),
        json.dumps(toolkit.get_tool_schemas()),
    ]:
        assert key not in output
