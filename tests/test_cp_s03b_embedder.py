"""CP-S03b acceptance tests: explicit Ollama query-embedding backend in ``rag.index.embedder``.

Everything is mocked: no network, no Ollama, no sentence-transformers model, no Qdrant.
``time`` inside the embedder is replaced by a virtual clock so retries and the VRAM eviction
wait are instant (and the 3 s eviction timeout is simulated, not slept).
"""

import logging
import types

import httpx
import pytest

from rag.index import embedder as emb
from rag.index.embedder import EmbedError, embed_query

HOST = "http://localhost:11434"
MODEL = "snowflake-arctic-embed2:568m"
VEC = [0.1, 0.2, 0.3]


# ── Fakes ────────────────────────────────────────────────────────────────────

def _resp(status=200, body=None, method="POST", url=f"{HOST}/api/embed", raw=None):
    req = httpx.Request(method, url)
    if raw is not None:
        return httpx.Response(status, content=raw, request=req)
    return httpx.Response(status, json=body if body is not None else {}, request=req)


class FakeClient:
    """Scripted stand-in for the shared httpx client.

    ``post_script`` / ``get_script`` are lists consumed in order; the last item repeats when the
    list is exhausted. An item is an httpx.Response or an Exception instance (raised).
    """

    def __init__(self, post_script=None, get_script=None):
        self.post_script = list(post_script or [])
        self.get_script = list(get_script or [])
        self.posts = []     # (url, json)
        self.gets = []      # (url, kwargs)

    @staticmethod
    def _next(script):
        item = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(item, Exception):
            raise item
        return item

    def post(self, url, json=None, **kw):
        self.posts.append((url, json))
        return self._next(self.post_script)

    def get(self, url, **kw):
        self.gets.append((url, kw))
        return self._next(self.get_script)


class Clock:
    """Virtual time: sleep() advances monotonic() instantly."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(emb, "time", types.SimpleNamespace(sleep=c.sleep, monotonic=c.monotonic))
    return c


@pytest.fixture
def install(monkeypatch, clock):
    """Install a FakeClient as the embedder's shared query client and return it."""

    def _install(post_script=None, get_script=None):
        fc = FakeClient(post_script, get_script)
        monkeypatch.setattr(emb, "_get_query_client", lambda: fc)
        return fc

    return _install


def _ok(vec=VEC):
    return _resp(200, {"embeddings": [vec]})


def _cfg(**over):
    d = {"backend": "ollama", "host": HOST, "model_id": MODEL, "dim": 1024, "query_keep_alive": -1}
    d.update(over)
    return {"embedding": d}


def _gone_ps():
    return _resp(200, {"models": []}, method="GET", url=f"{HOST}/api/ps")


def _running_ps(name=MODEL):
    return _resp(200, {"models": [{"name": name}]}, method="GET", url=f"{HOST}/api/ps")


# ═════════════════════════════════════════════════════════════════════════════
# 1. Backend selection: sentence-transformers path unchanged
# ═════════════════════════════════════════════════════════════════════════════

class _Vec:
    def __init__(self, v):
        self.v = v

    def tolist(self):
        return list(self.v)


class _FakeST:
    def __init__(self, raises=None):
        self.calls = []
        self.raises = raises

    def encode(self, text, **kw):
        self.calls.append((text, kw))
        if self.raises:
            raise self.raises
        return _Vec([1.0, 2.0])


@pytest.fixture
def st(monkeypatch):
    """Sentence-transformers path with the Ollama path made fatal if touched."""
    model = _FakeST()
    loaded = []
    monkeypatch.setattr(emb, "_get_model", lambda name: (loaded.append(name), model)[1])

    def _boom(*a, **k):
        raise AssertionError("Ollama path must not be used")

    monkeypatch.setattr(emb, "_get_query_client", _boom)
    monkeypatch.setattr(emb, "_embed_query_ollama", _boom)
    model.loaded = loaded
    return model


class TestSentenceTransformersPath:
    def test_no_backend_key_uses_st_with_prefix_and_normalize(self, st):
        cfg = {"embedding": {"model_id": "nomic-ai/nomic-embed-text-v1.5", "dim": 768,
                             "query_prefix": "search_query: ", "passage_prefix": "search_document: "}}
        assert embed_query("hello", cfg) == [1.0, 2.0]
        assert st.loaded == ["nomic-ai/nomic-embed-text-v1.5"]
        assert st.calls == [("search_query: hello", {"normalize_embeddings": True})]

    def test_no_prefix_passes_text_unchanged(self, st):
        embed_query("hello", {"embedding": {"model_id": "m"}})
        assert st.calls == [("hello", {"normalize_embeddings": True})]
        assert st.loaded == ["m"]

    def test_empty_prefix_string_passes_text_unchanged(self, st):
        embed_query("q", {"embedding": {"model_id": "m", "query_prefix": ""}})
        assert st.calls[0][0] == "q"

    def test_default_model_when_config_empty(self, st):
        assert embed_query("q", {}) == [1.0, 2.0]
        assert st.loaded == ["nomic-ai/nomic-embed-text-v1.5"]
        assert st.calls == [("q", {"normalize_embeddings": True})]

    @pytest.mark.parametrize("backend", ["sentence-transformers", None, "", "Ollama", "OLLAMA", "http", 0])
    def test_non_ollama_backend_values_use_st(self, st, backend):
        cfg = {"embedding": {"backend": backend, "model_id": "m", "query_prefix": "p: "}}
        assert embed_query("x", cfg) == [1.0, 2.0]
        assert st.calls == [("p: x", {"normalize_embeddings": True})]

    def test_st_failure_wrapped_in_embed_error(self, monkeypatch):
        model = _FakeST(raises=RuntimeError("cuda oom"))
        monkeypatch.setattr(emb, "_get_model", lambda name: model)
        with pytest.raises(EmbedError, match="embed_query failed: cuda oom"):
            embed_query("x", {"embedding": {"model_id": "m"}})

    def test_st_model_load_failure_wrapped(self, monkeypatch):
        def bad(name):
            raise OSError("no such model")

        monkeypatch.setattr(emb, "_get_model", bad)
        with pytest.raises(EmbedError, match="no such model"):
            embed_query("x", {"embedding": {"model_id": "m"}})


# ═════════════════════════════════════════════════════════════════════════════
# 2. Ollama backend
# ═════════════════════════════════════════════════════════════════════════════

class TestOllamaRequest:
    def test_exact_url_payload_and_returns_first_embedding(self, install):
        fc = install([_resp(200, {"embeddings": [VEC, [9.0]]})])
        out = embed_query("what is x?", _cfg(query_keep_alive=-1))
        assert out == VEC
        assert fc.posts == [(f"{HOST}/api/embed", {"model": MODEL, "input": "what is x?", "keep_alive": -1})]
        assert fc.gets == []                       # no eviction poll for keep_alive -1

    def test_query_prefix_is_never_applied(self, install):
        fc = install([_ok()])
        cfg = _cfg()
        cfg["embedding"]["query_prefix"] = "search_query: "
        cfg["embedding"]["passage_prefix"] = "search_document: "
        embed_query("plain", cfg)
        assert fc.posts[0][1]["input"] == "plain"

    def test_st_model_never_loaded_on_ollama_path(self, install, monkeypatch):
        install([_ok()])
        monkeypatch.setattr(emb, "_get_model", lambda n: pytest.fail("ST model must not load"))
        assert embed_query("q", _cfg()) == VEC

    def test_custom_host_used_verbatim(self, install):
        fc = install([_ok()])
        embed_query("q", _cfg(host="http://gpu-box:9999"))
        assert fc.posts[0][0] == "http://gpu-box:9999/api/embed"

    def test_defaults_when_host_model_keepalive_absent(self, install):
        fc = install([_ok()], [_gone_ps()])
        out = embed_query("q", {"embedding": {"backend": "ollama"}})
        assert out == VEC
        assert fc.posts == [("http://localhost:11434/api/embed",
                             {"model": "snowflake-arctic-embed2:568m", "input": "q", "keep_alive": 0})]
        # default keep_alive 0 => eviction wait against the default host
        assert fc.gets and fc.gets[0][0] == "http://localhost:11434/api/ps"

    def test_unicode_and_empty_text_forwarded(self, install):
        fc = install([_ok()])
        embed_query("naïve 数据 \n", _cfg())
        assert fc.posts[0][1]["input"] == "naïve 数据 \n"


class TestOllamaRetries:
    def test_500_then_success_retries_once_after_1s(self, install, clock):
        fc = install([_resp(500, {"error": "boom"}), _ok()])
        assert embed_query("q", _cfg()) == VEC
        assert len(fc.posts) == 2
        assert fc.posts[0] == fc.posts[1]                  # identical retry payload
        assert clock.sleeps == [1.0]

    def test_second_500_raises_embed_error(self, install, clock):
        fc = install([_resp(500), _resp(500)])
        with pytest.raises(EmbedError, match="Ollama /api/embed failed"):
            embed_query("q", _cfg())
        assert len(fc.posts) == 2
        assert clock.sleeps == [1.0]

    def test_second_500_is_chained(self, install):
        install([_resp(500), _resp(500)])
        with pytest.raises(EmbedError) as ei:
            embed_query("q", _cfg())
        assert isinstance(ei.value.__cause__, httpx.HTTPStatusError)

    @pytest.mark.parametrize("status", [400, 404, 429, 502, 503])
    def test_non_500_http_error_no_retry(self, install, clock, status):
        fc = install([_resp(status), _ok()])
        with pytest.raises(EmbedError, match="failed"):
            embed_query("q", _cfg())
        assert len(fc.posts) == 1
        assert clock.sleeps == []

    def test_500_then_non_500_error_raises(self, install):
        fc = install([_resp(500), _resp(404)])
        with pytest.raises(EmbedError):
            embed_query("q", _cfg())
        assert len(fc.posts) == 2

    def test_500_then_empty_embeddings_raises(self, install):
        install([_resp(500), _resp(200, {"embeddings": []})])
        with pytest.raises(EmbedError, match="No embedding"):
            embed_query("q", _cfg())

    def test_500_then_connection_error_raises(self, install):
        fc = install([_resp(500), httpx.ConnectError("refused")])
        with pytest.raises(EmbedError, match="refused"):
            embed_query("q", _cfg())
        assert len(fc.posts) == 2

    def test_retry_success_still_waits_for_eviction_when_keep_alive_0(self, install):
        fc = install([_resp(500), _ok()], [_gone_ps()])
        assert embed_query("q", _cfg(query_keep_alive=0)) == VEC
        assert len(fc.gets) == 1


class TestOllamaBadResponses:
    @pytest.mark.parametrize("body", [
        {"embeddings": []},
        {"embeddings": None},
        {},
        {"embeddings": [[]]},
        {"embeddings": [None]},
        {"embedding": VEC},          # legacy /api/embeddings shape is not accepted
    ])
    def test_empty_or_missing_embeddings_raises(self, install, clock, body):
        fc = install([_resp(200, body)])
        with pytest.raises(EmbedError, match="No embedding returned"):
            embed_query("q", _cfg())
        assert len(fc.posts) == 1                       # no retry on an empty result
        assert clock.sleeps == []

    @pytest.mark.parametrize("exc", [
        httpx.ConnectError("connection refused"),
        httpx.ConnectTimeout("connect timeout"),
        httpx.ReadTimeout("read timeout"),
        httpx.RemoteProtocolError("server disconnected"),
    ])
    def test_connection_errors_and_timeouts_raise_embed_error(self, install, clock, exc):
        fc = install([exc])
        with pytest.raises(EmbedError, match="Ollama /api/embed failed") as ei:
            embed_query("q", _cfg())
        assert ei.value.__cause__ is exc
        assert len(fc.posts) == 1                       # transport errors are not retried
        assert clock.sleeps == []

    def test_connection_error_does_not_trigger_eviction_wait(self, install):
        fc = install([httpx.ConnectError("refused")], [_gone_ps()])
        with pytest.raises(EmbedError):
            embed_query("q", _cfg(query_keep_alive=0))
        assert fc.gets == []

    def test_error_does_not_trigger_eviction_wait(self, install):
        fc = install([_resp(404)], [_gone_ps()])
        with pytest.raises(EmbedError):
            embed_query("q", _cfg(query_keep_alive=0))
        assert fc.gets == []

    def test_malformed_json_on_200_raises_embed_error(self, install):
        """Spec: EmbedError on any failure. A 200 with a non-JSON body must not leak a ValueError."""
        install([_resp(200, raw=b"<html>proxy error</html>")])
        with pytest.raises(EmbedError):
            embed_query("q", _cfg())

    def test_embeddings_wrong_type_raises_embed_error(self, install):
        install([_resp(200, {"embeddings": {"0": VEC}})])
        with pytest.raises(EmbedError):
            embed_query("q", _cfg())


class TestKeepAliveEviction:
    @pytest.mark.parametrize("ka", [0, "0", "0s"])
    def test_zero_keep_alive_polls_ps_until_model_gone(self, install, clock, ka):
        fc = install([_ok()], [_running_ps(), _running_ps(), _gone_ps()])
        assert embed_query("q", _cfg(query_keep_alive=ka)) == VEC
        assert fc.posts[0][1]["keep_alive"] == ka       # forwarded as configured
        assert [u for u, _ in fc.gets] == [f"{HOST}/api/ps"] * 3
        # two poll sleeps of 50 ms, then the 500 ms CUDA settle
        assert clock.sleeps == [0.05, 0.05, 0.5]

    def test_model_already_gone_returns_after_one_poll(self, install, clock):
        fc = install([_ok()], [_gone_ps()])
        embed_query("q", _cfg(query_keep_alive=0))
        assert len(fc.gets) == 1
        assert clock.sleeps == [0.5]

    def test_other_model_running_does_not_block(self, install, clock):
        fc = install([_ok()], [_running_ps("qwen2.5:7b-instruct")])
        embed_query("q", _cfg(query_keep_alive=0))
        assert len(fc.gets) == 1
        assert clock.sleeps == [0.5]

    def test_never_evicts_logs_warning_and_still_returns_vector(self, install, clock, caplog):
        fc = install([_ok()], [_running_ps()])
        with caplog.at_level(logging.WARNING, logger=emb.logger.name):
            out = embed_query("q", _cfg(query_keep_alive=0))
        assert out == VEC
        assert any("did not evict" in r.getMessage() and MODEL in r.getMessage() for r in caplog.records)
        assert len(fc.gets) >= 10                        # actually polled repeatedly
        assert clock.now - 1000.0 >= emb._EVICT_POLL_TIMEOUT_S - 1e-9
        assert 0.5 not in clock.sleeps                   # never took the "gone" branch

    def test_ps_errors_and_non_200_are_tolerated_then_model_gone(self, install, clock):
        fc = install([_ok()], [
            httpx.ConnectError("ps down"),
            _resp(503, method="GET", url=f"{HOST}/api/ps"),
            _resp(200, raw=b"not json", method="GET", url=f"{HOST}/api/ps"),
            _gone_ps(),
        ])
        assert embed_query("q", _cfg(query_keep_alive=0)) == VEC
        assert len(fc.gets) == 4
        assert clock.sleeps[-1] == 0.5

    def test_ps_always_failing_times_out_with_warning(self, install, clock, caplog):
        install([_ok()], [httpx.ConnectError("ps down")])
        with caplog.at_level(logging.WARNING, logger=emb.logger.name):
            assert embed_query("q", _cfg(query_keep_alive=0)) == VEC
        assert any("did not evict" in r.getMessage() for r in caplog.records)

    def test_eviction_polls_use_configured_host(self, install):
        fc = install([_ok()], [_gone_ps()])
        embed_query("q", _cfg(host="http://gpu-box:9999", query_keep_alive=0))
        assert fc.gets[0][0] == "http://gpu-box:9999/api/ps"

    @pytest.mark.parametrize("ka", [-1, "-1", "10m", "5m", 300, "24h", "1s"])
    def test_non_zero_keep_alive_never_polls(self, install, clock, ka):
        fc = install([_ok()], [_running_ps()])
        assert embed_query("q", _cfg(query_keep_alive=ka)) == VEC
        assert fc.gets == []
        assert clock.sleeps == []
        assert fc.posts[0][1]["keep_alive"] == ka


# ═════════════════════════════════════════════════════════════════════════════
# Lazy shared client
# ═════════════════════════════════════════════════════════════════════════════

class TestQueryClient:
    def test_created_lazily_once_with_120s_timeout(self, monkeypatch):
        created = []

        class FakeHttpxClient:
            def __init__(self, **kw):
                created.append(kw)

        monkeypatch.setattr(emb, "_QUERY_CLIENT", None)
        monkeypatch.setattr(httpx, "Client", FakeHttpxClient)
        a = emb._get_query_client()
        b = emb._get_query_client()
        assert a is b
        assert len(created) == 1
        assert isinstance(created[0]["timeout"], httpx.Timeout)
        assert created[0]["timeout"].read == 120.0 and created[0]["timeout"].connect == 120.0

    def test_existing_client_is_reused_not_replaced(self, monkeypatch):
        sentinel = object()
        monkeypatch.setattr(emb, "_QUERY_CLIENT", sentinel)
        monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("must not create a second client"))
        assert emb._get_query_client() is sentinel
