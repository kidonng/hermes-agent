"""Tests for the Hindsight memory provider plugin.

Tests cover config loading, tool handlers (tags, max_tokens, types),
prefetch (auto_recall, preamble, query truncation), sync_turn (auto_retain,
turn counting, tags), and schema completeness.
"""

import json
import os
import re
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import plugins.memory.hindsight as hindsight_module
from plugins.memory.hindsight import (
    HindsightMemoryProvider,
    RECALL_SCHEMA,
    REFLECT_SCHEMA,
    RETAIN_SCHEMA,
    _load_config,
    _normalize_retain_tags,
    _resolve_bank_id_template,
    _sanitize_bank_segment,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Ensure no stale env vars leak between tests."""
    for key in (
        "HINDSIGHT_API_KEY", "HINDSIGHT_API_URL", "HINDSIGHT_BANK_ID",
        "HINDSIGHT_BUDGET", "HINDSIGHT_MODE", "HINDSIGHT_LLM_API_KEY",
        "HINDSIGHT_RETAIN_TAGS", "HINDSIGHT_RETAIN_SOURCE",
        "HINDSIGHT_RETAIN_USER_PREFIX", "HINDSIGHT_RETAIN_ASSISTANT_PREFIX",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _reset_embedded_runtime_state():
    hindsight_module._embedded_profile_locks.clear()
    hindsight_module._embedded_shared_clients.clear()
    hindsight_module._embedded_client_signatures.clear()
    hindsight_module._embedded_warmup_threads.clear()
    yield
    hindsight_module._embedded_profile_locks.clear()
    hindsight_module._embedded_shared_clients.clear()
    hindsight_module._embedded_client_signatures.clear()
    hindsight_module._embedded_warmup_threads.clear()


def _make_mock_client():
    """Create a mock Hindsight client with async methods."""
    async def _aretain(
        bank_id,
        content,
        timestamp=None,
        context=None,
        document_id=None,
        metadata=None,
        entities=None,
        tags=None,
        update_mode=None,
        retain_async=None,
    ):
        return SimpleNamespace(ok=True)

    client = MagicMock()
    client.aretain = AsyncMock(side_effect=_aretain)
    client.arecall = AsyncMock(
        return_value=SimpleNamespace(
            results=[
                SimpleNamespace(text="Memory 1"),
                SimpleNamespace(text="Memory 2"),
            ]
        )
    )
    client.areflect = AsyncMock(
        return_value=SimpleNamespace(text="Synthesized answer")
    )
    client.aretain_batch = AsyncMock()
    client.aclose = AsyncMock()
    return client


class _FakeSessionDB:
    def __init__(self, messages=None):
        self._messages = list(messages or [])

    def get_messages_as_conversation(self, session_id):
        return list(self._messages)


@pytest.fixture()
def provider(tmp_path, monkeypatch):
    """Create an initialized HindsightMemoryProvider with a mock client."""
    config = {
        "mode": "cloud",
        "apiKey": "test-key",
        "api_url": "http://localhost:9999",
        "bank_id": "test-bank",
        "budget": "mid",
        "memory_mode": "hybrid",
    }
    config_path = tmp_path / "hindsight" / "config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config))

    monkeypatch.setattr(
        "plugins.memory.hindsight.get_hermes_home", lambda: tmp_path
    )

    p = HindsightMemoryProvider()
    p.initialize(session_id="test-session", hermes_home=str(tmp_path), platform="cli")
    p._client = _make_mock_client()
    return p


@pytest.fixture()
def provider_with_config(tmp_path, monkeypatch):
    """Create a provider factory that accepts custom config overrides."""
    def _make(**overrides):
        config = {
            "mode": "cloud",
            "apiKey": "test-key",
            "api_url": "http://localhost:9999",
            "bank_id": "test-bank",
            "budget": "mid",
            "memory_mode": "hybrid",
        }
        config.update(overrides)
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))

        monkeypatch.setattr(
            "plugins.memory.hindsight.get_hermes_home", lambda: tmp_path
        )

        p = HindsightMemoryProvider()
        p.initialize(session_id="test-session", hermes_home=str(tmp_path), platform="cli")
        p._client = _make_mock_client()
        return p
    return _make


def test_normalize_retain_tags_accepts_csv_and_dedupes():
    assert _normalize_retain_tags("agent:abner, source_system:hermes-agent, agent:abner") == [
        "agent:abner",
        "source_system:hermes-agent",
    ]


def test_normalize_retain_tags_accepts_json_array_string():
    value = json.dumps(["agent:abner", "source_system:hermes-agent"])
    assert _normalize_retain_tags(value) == ["agent:abner", "source_system:hermes-agent"]


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------


class TestSchemas:
    def test_retain_schema_has_content(self):
        assert RETAIN_SCHEMA["name"] == "hindsight_retain"
        assert "content" in RETAIN_SCHEMA["parameters"]["properties"]
        assert "tags" in RETAIN_SCHEMA["parameters"]["properties"]
        assert "content" in RETAIN_SCHEMA["parameters"]["required"]

    def test_recall_schema_has_query(self):
        assert RECALL_SCHEMA["name"] == "hindsight_recall"
        assert "query" in RECALL_SCHEMA["parameters"]["properties"]
        assert "query" in RECALL_SCHEMA["parameters"]["required"]

    def test_reflect_schema_has_query(self):
        assert REFLECT_SCHEMA["name"] == "hindsight_reflect"
        assert "query" in REFLECT_SCHEMA["parameters"]["properties"]

    def test_get_tool_schemas_returns_three(self, provider):
        schemas = provider.get_tool_schemas()
        assert len(schemas) == 3
        names = {s["name"] for s in schemas}
        assert names == {"hindsight_retain", "hindsight_recall", "hindsight_reflect"}

    def test_context_mode_returns_no_tools(self, provider_with_config):
        p = provider_with_config(memory_mode="context")
        assert p.get_tool_schemas() == []


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestConfig:
    def test_default_values(self, provider):
        assert provider._auto_retain is True
        assert provider._auto_recall is True
        assert provider._retain_every_n_turns == 1
        assert provider._recall_max_tokens == 4096
        assert provider._recall_max_input_chars == 800
        assert provider._tags is None
        assert provider._recall_tags is None
        assert provider._bank_mission == ""
        assert provider._bank_retain_mission is None
        assert provider._retain_context == "conversation between Hermes Agent and the User"

    def test_custom_config_values(self, provider_with_config):
        p = provider_with_config(
            retain_tags=["tag1", "tag2"],
            retain_source="hermes",
            retain_user_prefix="User (Josh)",
            retain_assistant_prefix="Assistant (Abner)",
            recall_tags=["recall-tag"],
            recall_tags_match="all",
            auto_retain=False,
            auto_recall=False,
            retain_every_n_turns=3,
            retain_context="custom-ctx",
            bank_retain_mission="Extract key facts",
            recall_max_tokens=2048,
            recall_types=["world", "experience"],
            recall_prompt_preamble="Custom preamble:",
            recall_max_input_chars=500,
            bank_mission="Test agent mission",
        )
        assert p._tags == ["tag1", "tag2"]
        assert p._retain_tags == ["tag1", "tag2"]
        assert p._retain_source == "hermes"
        assert p._retain_user_prefix == "User (Josh)"
        assert p._retain_assistant_prefix == "Assistant (Abner)"
        assert p._recall_tags == ["recall-tag"]
        assert p._recall_tags_match == "all"
        assert p._auto_retain is False
        assert p._auto_recall is False
        assert p._retain_every_n_turns == 3
        assert p._retain_context == "custom-ctx"
        assert p._bank_retain_mission == "Extract key facts"
        assert p._recall_max_tokens == 2048
        assert p._recall_types == ["world", "experience"]
        assert p._recall_prompt_preamble == "Custom preamble:"
        assert p._recall_max_input_chars == 500
        assert p._bank_mission == "Test agent mission"

    def test_config_from_env_fallback(self, tmp_path, monkeypatch):
        """When no config file exists, falls back to env vars."""
        monkeypatch.setattr(
            "plugins.memory.hindsight.get_hermes_home",
            lambda: tmp_path / "nonexistent",
        )
        monkeypatch.setenv("HINDSIGHT_MODE", "cloud")
        monkeypatch.setenv("HINDSIGHT_API_KEY", "env-key")
        monkeypatch.setenv("HINDSIGHT_BANK_ID", "env-bank")
        monkeypatch.setenv("HINDSIGHT_BUDGET", "high")

        cfg = _load_config()
        assert cfg["apiKey"] == "env-key"
        assert cfg["banks"]["hermes"]["bankId"] == "env-bank"
        assert cfg["banks"]["hermes"]["budget"] == "high"


# ---------------------------------------------------------------------------
# Tool handler tests
# ---------------------------------------------------------------------------


class TestToolHandlers:
    def test_retain_success(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_retain", {"content": "user likes dark mode"}
        ))
        assert result["result"] == "Memory stored successfully."
        provider._client.aretain.assert_called_once()
        call_kwargs = provider._client.aretain.call_args.kwargs
        assert call_kwargs["bank_id"] == "test-bank"
        assert call_kwargs["content"] == "user likes dark mode"

    def test_retain_with_tags(self, provider_with_config):
        p = provider_with_config(retain_tags=["pref", "ui"])
        p.handle_tool_call("hindsight_retain", {"content": "likes dark mode"})
        call_kwargs = p._client.aretain.call_args.kwargs
        assert call_kwargs["tags"] == ["pref", "ui"]

    def test_retain_merges_per_call_tags_with_config_tags(self, provider_with_config):
        p = provider_with_config(retain_tags=["pref", "ui"])
        p.handle_tool_call(
            "hindsight_retain",
            {"content": "likes dark mode", "tags": ["client:x", "ui"]},
        )
        call_kwargs = p._client.aretain.call_args.kwargs
        assert call_kwargs["tags"] == ["pref", "ui", "client:x"]

    def test_retain_without_tags(self, provider):
        provider.handle_tool_call("hindsight_retain", {"content": "hello"})
        call_kwargs = provider._client.aretain.call_args.kwargs
        assert "tags" not in call_kwargs

    def test_retain_missing_content(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_retain", {}
        ))
        assert "error" in result

    def test_recall_success(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_recall", {"query": "dark mode"}
        ))
        assert "Memory 1" in result["result"]
        assert "Memory 2" in result["result"]

    def test_recall_passes_max_tokens(self, provider_with_config):
        p = provider_with_config(recall_max_tokens=2048)
        p.handle_tool_call("hindsight_recall", {"query": "test"})
        call_kwargs = p._client.arecall.call_args.kwargs
        assert call_kwargs["max_tokens"] == 2048

    def test_recall_passes_tags(self, provider_with_config):
        p = provider_with_config(recall_tags=["tag1"], recall_tags_match="all")
        p.handle_tool_call("hindsight_recall", {"query": "test"})
        call_kwargs = p._client.arecall.call_args.kwargs
        assert call_kwargs["tags"] == ["tag1"]
        assert call_kwargs["tags_match"] == "all"

    def test_recall_passes_types(self, provider_with_config):
        p = provider_with_config(recall_types=["world", "experience"])
        p.handle_tool_call("hindsight_recall", {"query": "test"})
        call_kwargs = p._client.arecall.call_args.kwargs
        assert call_kwargs["types"] == ["world", "experience"]

    def test_recall_no_results(self, provider):
        provider._client.arecall.return_value = SimpleNamespace(results=[])
        result = json.loads(provider.handle_tool_call(
            "hindsight_recall", {"query": "test"}
        ))
        assert result["result"] == "No relevant memories found."

    def test_recall_missing_query(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_recall", {}
        ))
        assert "error" in result

    def test_reflect_success(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_reflect", {"query": "summarize"}
        ))
        assert result["result"] == "Synthesized answer"

    def test_reflect_missing_query(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_reflect", {}
        ))
        assert "error" in result

    def test_unknown_tool(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_unknown", {}
        ))
        assert "error" in result

    def test_retain_error_handling(self, provider):
        provider._client.aretain.side_effect = RuntimeError("connection failed")
        result = json.loads(provider.handle_tool_call(
            "hindsight_retain", {"content": "test"}
        ))
        assert "error" in result
        assert "connection failed" in result["error"]

    def test_recall_error_handling(self, provider):
        provider._client.arecall.side_effect = RuntimeError("timeout")
        result = json.loads(provider.handle_tool_call(
            "hindsight_recall", {"query": "test"}
        ))
        assert "error" in result


# ---------------------------------------------------------------------------
# Prefetch tests
# ---------------------------------------------------------------------------


class TestPrefetch:
    def test_prefetch_returns_empty_when_no_result(self, provider):
        assert provider.prefetch("test") == ""

    def test_prefetch_default_preamble(self, provider):
        provider._prefetch_result = "- some memory"
        result = provider.prefetch("test")
        assert "Hindsight Memory" in result
        assert "- some memory" in result

    def test_prefetch_custom_preamble(self, provider_with_config):
        p = provider_with_config(recall_prompt_preamble="Custom header:")
        p._prefetch_result = "- memory line"
        result = p.prefetch("test")
        assert result.startswith("Custom header:")
        assert "- memory line" in result

    def test_queue_prefetch_skipped_in_tools_mode(self, provider_with_config):
        p = provider_with_config(memory_mode="tools")
        p.queue_prefetch("test")
        # Should not start a thread
        assert p._prefetch_thread is None

    def test_queue_prefetch_skipped_when_auto_recall_off(self, provider_with_config):
        p = provider_with_config(auto_recall=False)
        p.queue_prefetch("test")
        assert p._prefetch_thread is None

    def test_queue_prefetch_truncates_query(self, provider_with_config):
        p = provider_with_config(recall_max_input_chars=10)
        # Mock _run_sync to capture the query
        original_query = None

        def _capture_recall(**kwargs):
            nonlocal original_query
            original_query = kwargs.get("query", "")
            return SimpleNamespace(results=[])

        p._client.arecall = AsyncMock(side_effect=_capture_recall)

        long_query = "a" * 100
        p.queue_prefetch(long_query)
        if p._prefetch_thread:
            p._prefetch_thread.join(timeout=5.0)

        # The query passed to arecall should be truncated
        if original_query is not None:
            assert len(original_query) <= 10

    def test_queue_prefetch_passes_recall_params(self, provider_with_config):
        p = provider_with_config(
            recall_tags=["t1"],
            recall_tags_match="all",
            recall_max_tokens=1024,
            recall_types=["world"],
        )
        p.queue_prefetch("test query")
        if p._prefetch_thread:
            p._prefetch_thread.join(timeout=5.0)

        call_kwargs = p._client.arecall.call_args.kwargs
        assert call_kwargs["max_tokens"] == 1024
        assert call_kwargs["tags"] == ["t1"]
        assert call_kwargs["tags_match"] == "all"
        assert call_kwargs["types"] == ["world"]


# ---------------------------------------------------------------------------
# sync_turn tests
# ---------------------------------------------------------------------------


class TestSyncTurn:
    def test_sync_turn_retains_metadata_rich_turn(self, provider_with_config):
        p = provider_with_config(
            retain_tags=["conv", "session1"],
            retain_source="hermes",
            retain_user_prefix="User (Josh)",
            retain_assistant_prefix="Assistant (Abner)",
        )
        p.initialize(
            session_id="session-1",
            platform="discord",
            user_id="josh-123",
            user_name="Josh",
            chat_id="1485316232612941897",
            chat_name="abner-forums",
            chat_type="thread",
            thread_id="1491249007475949698",
            agent_identity="abner",
        )
        p._client = _make_mock_client()

        p.sync_turn("hello", "hi there")
        p._sync_thread.join(timeout=5.0)

        p._client.aretain_batch.assert_called_once()
        call_kwargs = p._client.aretain_batch.call_args.kwargs
        assert call_kwargs["bank_id"] == "test-bank"
        assert call_kwargs["document_id"] == p._document_id
        assert call_kwargs["document_id"].startswith("session-1-")
        assert call_kwargs["retain_async"] is True
        assert len(call_kwargs["items"]) == 1
        item = call_kwargs["items"][0]
        assert item["context"] == "conversation between Hermes Agent and the User"
        assert item["tags"] == ["conv", "session1", "session:session-1"]
        content = json.loads(item["content"])
        assert len(content) == 1
        assert content[0][0]["role"] == "user"
        assert content[0][0]["content"] == "hello"
        assert content[0][0]["speaker_label"] == "User (Josh)"
        assert content[0][0]["rendered_content"] == "User (Josh): hello"
        assert content[0][1]["role"] == "assistant"
        assert content[0][1]["content"] == "hi there"
        assert content[0][1]["speaker_label"] == "Assistant (Abner)"
        assert content[0][1]["rendered_content"] == "Assistant (Abner): hi there"
        assert item["metadata"]["source"] == "hermes"
        assert item["metadata"]["session_id"] == "session-1"
        assert item["metadata"]["platform"] == "discord"
        assert item["metadata"]["user_id"] == "josh-123"
        assert item["metadata"]["user_name"] == "Josh"
        assert item["metadata"]["chat_id"] == "1485316232612941897"
        assert item["metadata"]["chat_name"] == "abner-forums"
        assert item["metadata"]["chat_type"] == "thread"
        assert item["metadata"]["thread_id"] == "1491249007475949698"
        assert item["metadata"]["agent_identity"] == "abner"
        assert item["metadata"]["turn_index"] == "1"
        assert item["metadata"]["message_count"] == "2"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?\+00:00", content[0][0]["timestamp"])
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", item["metadata"]["retained_at"])

    def test_sync_turn_skipped_when_auto_retain_off(self, provider_with_config):
        p = provider_with_config(auto_retain=False)
        p.sync_turn("hello", "hi")
        assert p._sync_thread is None
        p._client.aretain_batch.assert_not_called()

    def test_sync_turn_with_tags(self, provider_with_config):
        p = provider_with_config(retain_tags=["conv", "session1"])
        p.sync_turn("hello", "hi")
        if p._sync_thread:
            p._sync_thread.join(timeout=5.0)
        item = p._client.aretain_batch.call_args.kwargs["items"][0]
        # User tags + session lineage tag
        assert "conv" in item["tags"]
        assert "session1" in item["tags"]
        assert "session:test-session" in item["tags"]

    def test_sync_turn_uses_aretain_batch(self, provider):
        """sync_turn should use aretain_batch with retain_async."""
        provider.sync_turn("hello", "hi")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5.0)
        provider._client.aretain_batch.assert_called_once()
        call_kwargs = provider._client.aretain_batch.call_args.kwargs
        # document_id is session_id + per-process timestamp suffix
        assert call_kwargs["document_id"].startswith("test-session-")
        assert call_kwargs["retain_async"] is True
        assert len(call_kwargs["items"]) == 1
        assert call_kwargs["items"][0]["context"] == "conversation between Hermes Agent and the User"

    def test_sync_turn_custom_context(self, provider_with_config):
        p = provider_with_config(retain_context="my-agent")
        p.sync_turn("hello", "hi")
        if p._sync_thread:
            p._sync_thread.join(timeout=5.0)
        item = p._client.aretain_batch.call_args.kwargs["items"][0]
        assert item["context"] == "my-agent"

    def test_sync_turn_every_n_turns(self, provider_with_config):
        p = provider_with_config(retain_every_n_turns=3, retain_async=False)
        p.sync_turn("turn1-user", "turn1-asst")
        assert p._sync_thread is None
        p.sync_turn("turn2-user", "turn2-asst")
        assert p._sync_thread is None
        p.sync_turn("turn3-user", "turn3-asst")
        p._sync_thread.join(timeout=5.0)
        p._client.aretain_batch.assert_called_once()
        call_kwargs = p._client.aretain_batch.call_args.kwargs
        assert call_kwargs["document_id"] == p._document_id
        assert call_kwargs["document_id"].startswith("test-session-")
        assert call_kwargs["retain_async"] is False
        item = call_kwargs["items"][0]
        content = json.loads(item["content"])
        assert len(content) == 3
        assert content[-1][0]["content"] == "turn3-user"
        assert content[-1][0]["speaker_label"] == "User"
        assert content[-1][1]["content"] == "turn3-asst"
        assert content[-1][1]["speaker_label"] == "Assistant"
        assert item["metadata"]["turn_index"] == "3"
        assert item["metadata"]["message_count"] == "6"

    def test_sync_turn_accumulates_full_session(self, provider_with_config):
        """Each retain sends the ENTIRE session, not just the latest batch."""
        p = provider_with_config(retain_every_n_turns=2)

        p.sync_turn("turn1-user", "turn1-asst")
        p.sync_turn("turn2-user", "turn2-asst")
        if p._sync_thread:
            p._sync_thread.join(timeout=5.0)

        p._client.aretain_batch.reset_mock()

        p.sync_turn("turn3-user", "turn3-asst")
        p.sync_turn("turn4-user", "turn4-asst")
        if p._sync_thread:
            p._sync_thread.join(timeout=5.0)

        content = p._client.aretain_batch.call_args.kwargs["items"][0]["content"]
        assert "turn1-user" in content
        assert "turn2-user" in content
        assert "turn3-user" in content
        assert "turn4-user" in content

    def test_sync_turn_passes_document_id(self, provider):
        """sync_turn should pass document_id (session_id + per-startup ts)."""
        provider.sync_turn("hello", "hi")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5.0)
        call_kwargs = provider._client.aretain_batch.call_args.kwargs
        assert call_kwargs["document_id"].startswith("test-session-")
        assert call_kwargs["document_id"] == provider._document_id

    def test_resume_creates_new_document(self, tmp_path, monkeypatch):
        """Resuming a session gets a new document_id so content is preserved."""
        config = {"mode": "cloud", "apiKey": "k", "api_url": "http://x", "bank_id": "b"}
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)

        p1 = HindsightMemoryProvider()
        p1.initialize(session_id="resumed-session", hermes_home=str(tmp_path), platform="cli")

        import time
        time.sleep(0.001)

        p2 = HindsightMemoryProvider()
        p2.initialize(session_id="resumed-session", hermes_home=str(tmp_path), platform="cli")

        assert p1._document_id != p2._document_id
        assert p1._document_id.startswith("resumed-session-")
        assert p2._document_id.startswith("resumed-session-")

    def test_sync_turn_session_tag(self, provider):
        """Each retain should be tagged with session:<id> for filtering."""
        provider.sync_turn("hello", "hi")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5.0)
        item = provider._client.aretain_batch.call_args.kwargs["items"][0]
        assert "session:test-session" in item["tags"]

    def test_sync_turn_parent_session_tag(self, tmp_path, monkeypatch):
        """When initialized with parent_session_id, parent tag is added."""
        config = {"mode": "cloud", "apiKey": "k", "api_url": "http://x", "bank_id": "b"}
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)

        p = HindsightMemoryProvider()
        p.initialize(
            session_id="child-session",
            hermes_home=str(tmp_path),
            platform="cli",
            parent_session_id="parent-session",
        )
        p._client = _make_mock_client()
        p.sync_turn("hello", "hi")
        if p._sync_thread:
            p._sync_thread.join(timeout=5.0)

        item = p._client.aretain_batch.call_args.kwargs["items"][0]
        assert "session:child-session" in item["tags"]
        assert "parent:parent-session" in item["tags"]

    def test_sync_turn_session_switch_resets_accumulated_state(self, provider):
        provider.sync_turn("old user", "old assistant")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5.0)

        old_document_id = provider._document_id
        provider._client.aretain_batch.reset_mock()

        provider.sync_turn("new user", "new assistant", session_id="switched-session")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5.0)

        call_kwargs = provider._client.aretain_batch.call_args.kwargs
        assert call_kwargs["document_id"] != old_document_id
        assert call_kwargs["document_id"] == provider._document_id
        assert call_kwargs["document_id"].startswith("switched-session-")
        item = call_kwargs["items"][0]
        assert "session:switched-session" in item["tags"]
        assert "session:test-session" not in item["tags"]
        content = json.loads(item["content"])
        assert len(content) == 1
        assert content[0][0]["content"] == "new user"
        assert content[0][1]["content"] == "new assistant"

    def test_on_session_switch_recomputes_session_bank_id(self, provider_with_config):
        p = provider_with_config(bank_id="fallback-bank", bank_id_template="hermes-{session}")
        assert p._bank_id == "hermes-test-session"

        p.on_session_switch("next-session", parent_session_id="test-session")

        assert p._session_id == "next-session"
        assert p._parent_session_id == "test-session"
        assert p._bank_id == "hermes-next-session"
        assert p._document_id.startswith("next-session-")
        assert p._session_turns == []
        assert p._turn_counter == 0
        assert p._turn_index == 0

    def test_sync_turn_error_does_not_raise(self, provider):
        provider._client.aretain_batch.side_effect = RuntimeError("network error")
        provider.sync_turn("hello", "hi")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# System prompt tests
# ---------------------------------------------------------------------------


class TestSystemPrompt:
    def test_hybrid_mode_prompt(self, provider):
        block = provider.system_prompt_block()
        assert "Hindsight Memory" in block
        assert "hindsight_recall" in block
        assert "automatically injected" in block

    def test_context_mode_prompt(self, provider_with_config):
        p = provider_with_config(memory_mode="context")
        block = p.system_prompt_block()
        assert "context mode" in block
        assert "hindsight_recall" not in block

    def test_tools_mode_prompt(self, provider_with_config):
        p = provider_with_config(memory_mode="tools")
        block = p.system_prompt_block()
        assert "tools mode" in block
        assert "hindsight_recall" in block


# ---------------------------------------------------------------------------
# Config schema tests
# ---------------------------------------------------------------------------


class TestConfigSchema:
    def test_schema_has_all_new_fields(self, provider):
        schema = provider.get_config_schema()
        keys = {f["key"] for f in schema}
        expected_keys = {
            "mode", "api_url", "api_key", "llm_provider", "llm_api_key",
            "llm_model", "bank_id", "bank_id_template", "bank_mission", "bank_retain_mission",
            "recall_budget", "memory_mode", "recall_prefetch_method",
            "retain_tags", "retain_source",
            "retain_user_prefix", "retain_assistant_prefix",
            "recall_tags", "recall_tags_match",
            "auto_recall", "auto_retain",
            "retain_every_n_turns", "retain_async", "retain_context",
            "recall_max_tokens", "recall_max_input_chars",
            "recall_prompt_preamble",
        }
        assert expected_keys.issubset(keys), f"Missing: {expected_keys - keys}"


# ---------------------------------------------------------------------------
# bank_id_template tests
# ---------------------------------------------------------------------------


class TestBankIdTemplate:
    def test_sanitize_bank_segment_passthrough(self):
        assert _sanitize_bank_segment("hermes") == "hermes"
        assert _sanitize_bank_segment("my-agent_1") == "my-agent_1"

    def test_sanitize_bank_segment_strips_unsafe(self):
        assert _sanitize_bank_segment("josh@example.com") == "josh-example-com"
        assert _sanitize_bank_segment("chat:#general") == "chat-general"
        assert _sanitize_bank_segment("  spaces  ") == "spaces"

    def test_sanitize_bank_segment_empty(self):
        assert _sanitize_bank_segment("") == ""
        assert _sanitize_bank_segment(None) == ""

    def test_resolve_empty_template_uses_fallback(self):
        result = _resolve_bank_id_template(
            "", fallback="hermes", profile="coder"
        )
        assert result == "hermes"

    def test_resolve_with_profile(self):
        result = _resolve_bank_id_template(
            "hermes-{profile}", fallback="hermes",
            profile="coder", workspace="", platform="", user="", session="",
        )
        assert result == "hermes-coder"

    def test_resolve_with_multiple_placeholders(self):
        result = _resolve_bank_id_template(
            "{workspace}-{profile}-{platform}",
            fallback="hermes",
            profile="coder", workspace="myorg", platform="cli",
            user="", session="",
        )
        assert result == "myorg-coder-cli"

    def test_resolve_collapses_empty_placeholders(self):
        # When user is empty, "hermes-{user}" becomes "hermes-" -> trimmed to "hermes"
        result = _resolve_bank_id_template(
            "hermes-{user}", fallback="default",
            profile="", workspace="", platform="", user="", session="",
        )
        assert result == "hermes"

    def test_resolve_collapses_double_dashes(self):
        # Two empty placeholders with a dash between them should collapse
        result = _resolve_bank_id_template(
            "{workspace}-{profile}-{user}", fallback="fallback",
            profile="coder", workspace="", platform="", user="", session="",
        )
        assert result == "coder"

    def test_resolve_empty_rendered_falls_back(self):
        result = _resolve_bank_id_template(
            "{user}-{profile}", fallback="fallback",
            profile="", workspace="", platform="", user="", session="",
        )
        assert result == "fallback"

    def test_resolve_sanitizes_placeholder_values(self):
        result = _resolve_bank_id_template(
            "user-{user}", fallback="hermes",
            profile="", workspace="", platform="",
            user="josh@example.com", session="",
        )
        assert result == "user-josh-example-com"

    def test_resolve_invalid_template_returns_fallback(self):
        # Unknown placeholder should fall back without raising
        result = _resolve_bank_id_template(
            "hermes-{unknown}", fallback="hermes",
            profile="", workspace="", platform="", user="", session="",
        )
        assert result == "hermes"

    def test_provider_uses_bank_id_template_from_config(self, tmp_path, monkeypatch):
        config = {
            "mode": "cloud",
            "apiKey": "k",
            "api_url": "http://x",
            "bank_id": "fallback-bank",
            "bank_id_template": "hermes-{profile}",
        }
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)

        p = HindsightMemoryProvider()
        p.initialize(
            session_id="s1",
            hermes_home=str(tmp_path),
            platform="cli",
            agent_identity="coder",
            agent_workspace="hermes",
        )
        assert p._bank_id == "hermes-coder"
        assert p._bank_id_template == "hermes-{profile}"

    def test_provider_without_template_uses_static_bank_id(self, tmp_path, monkeypatch):
        config = {
            "mode": "cloud",
            "apiKey": "k",
            "api_url": "http://x",
            "bank_id": "my-static-bank",
        }
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)

        p = HindsightMemoryProvider()
        p.initialize(
            session_id="s1",
            hermes_home=str(tmp_path),
            platform="cli",
            agent_identity="coder",
        )
        assert p._bank_id == "my-static-bank"

    def test_provider_template_with_missing_profile_falls_back(self, tmp_path, monkeypatch):
        config = {
            "mode": "cloud",
            "apiKey": "k",
            "api_url": "http://x",
            "bank_id": "hermes-fallback",
            "bank_id_template": "hermes-{profile}",
        }
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)

        p = HindsightMemoryProvider()
        # No agent_identity passed — template renders to "hermes-" which collapses to "hermes"
        p.initialize(session_id="s1", hermes_home=str(tmp_path), platform="cli")
        assert p._bank_id == "hermes"


# ---------------------------------------------------------------------------
# Availability tests
# ---------------------------------------------------------------------------


class TestAvailability:
    def test_available_with_api_key(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "plugins.memory.hindsight.get_hermes_home",
            lambda: tmp_path / "nonexistent",
        )
        monkeypatch.setenv("HINDSIGHT_API_KEY", "test-key")
        p = HindsightMemoryProvider()
        assert p.is_available()

    def test_not_available_without_config(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "plugins.memory.hindsight.get_hermes_home",
            lambda: tmp_path / "nonexistent",
        )
        p = HindsightMemoryProvider()
        assert not p.is_available()

    def test_available_in_local_mode(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "plugins.memory.hindsight.get_hermes_home",
            lambda: tmp_path / "nonexistent",
        )
        monkeypatch.setenv("HINDSIGHT_MODE", "local")
        p = HindsightMemoryProvider()
        assert p.is_available()


# ---------------------------------------------------------------------------
# Regression: daemon health check (#7149)
# ---------------------------------------------------------------------------


class TestDaemonHealthCheck:
    """Regression: embedded daemon restarts must be profile-coordinated."""

    def _make_local_provider(self, tmp_path, monkeypatch, **overrides):
        config = {
            "mode": "local_embedded",
            "bank_id": "test-bank",
            "llm_provider": "openai_compatible",
            "llmApiKey": "test-llm-key",
            "llm_model": "gpt-test",
        }
        config.update(overrides)
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))

        monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)
        monkeypatch.setattr(
            HindsightMemoryProvider,
            "_schedule_embedded_daemon_warmup",
            lambda self: None,
        )
        monkeypatch.setattr(
            HindsightMemoryProvider,
            "_write_embedded_profile_env",
            lambda self, profile, client_kwargs: None,
        )

        provider = HindsightMemoryProvider()
        provider.initialize(session_id="test-session", hermes_home=str(tmp_path), platform="cli")
        return provider

    def test_daemon_restarted_when_not_running(self, tmp_path, monkeypatch):
        class FakeEmbeddedClient:
            instances = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self._manager = MagicMock()
                self._manager.is_running.return_value = False
                self._manager.stop = MagicMock()
                self._ensure_started = MagicMock()
                self.close = MagicMock()
                type(self).instances.append(self)

        fake_hindsight = ModuleType("hindsight")
        fake_hindsight.HindsightEmbedded = FakeEmbeddedClient

        with patch.dict(sys.modules, {"hindsight": fake_hindsight}):
            provider = self._make_local_provider(tmp_path, monkeypatch)
            client = provider._get_client()

        assert len(FakeEmbeddedClient.instances) == 1
        client._ensure_started.assert_called_once()
        assert client.kwargs["llm_provider"] == "openai"

    def test_get_client_sets_embedded_startup_timeout(self, tmp_path, monkeypatch):
        import hindsight_embed.daemon_embed_manager as dem

        class FakeEmbeddedClient:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self._manager = MagicMock()
                self._manager.is_running.return_value = True
                self._manager.stop = MagicMock()
                self._ensure_started = MagicMock()
                self.close = MagicMock()

        monkeypatch.setenv("HINDSIGHT_EMBED_DAEMON_STARTUP_TIMEOUT", "480")
        monkeypatch.setattr(dem, "DAEMON_STARTUP_TIMEOUT", 180)

        fake_hindsight = ModuleType("hindsight")
        fake_hindsight.HindsightEmbedded = FakeEmbeddedClient

        with patch.dict(sys.modules, {"hindsight": fake_hindsight}):
            provider = self._make_local_provider(tmp_path, monkeypatch)
            provider._get_client()

        assert dem.DAEMON_STARTUP_TIMEOUT == 480

    def test_build_embedded_daemon_env_defaults_startup_optimizations(self, tmp_path, monkeypatch):
        provider = self._make_local_provider(tmp_path, monkeypatch)

        env_values = provider._build_embedded_daemon_env(
            provider._build_embedded_client_kwargs("hermes")
        )

        assert env_values["HINDSIGHT_API_WORKERS"] == "1"
        assert env_values["HINDSIGHT_API_SKIP_LLM_VERIFICATION"] == "true"
        assert env_values["HINDSIGHT_API_LAZY_RERANKER"] == "true"
        if sys.platform == "darwin":
            assert env_values["HINDSIGHT_API_EMBEDDINGS_LOCAL_FORCE_CPU"] == "true"
            assert env_values["HINDSIGHT_API_RERANKER_LOCAL_FORCE_CPU"] == "true"

    def test_build_embedded_daemon_env_respects_explicit_overrides(self, tmp_path, monkeypatch):
        provider = self._make_local_provider(
            tmp_path,
            monkeypatch,
            workers=3,
            skip_llm_verification=False,
            lazy_reranker=False,
            embeddings_local_force_cpu=False,
            reranker_local_force_cpu=False,
        )

        env_values = provider._build_embedded_daemon_env(
            provider._build_embedded_client_kwargs("hermes")
        )

        assert env_values["HINDSIGHT_API_WORKERS"] == "3"
        assert env_values["HINDSIGHT_API_SKIP_LLM_VERIFICATION"] == "false"
        assert env_values["HINDSIGHT_API_LAZY_RERANKER"] == "false"
        if sys.platform == "darwin":
            assert env_values["HINDSIGHT_API_EMBEDDINGS_LOCAL_FORCE_CPU"] == "false"
            assert env_values["HINDSIGHT_API_RERANKER_LOCAL_FORCE_CPU"] == "false"

    def test_startup_applies_embedded_daemon_env_overrides(self, tmp_path, monkeypatch):
        observed = {}

        class FakeEmbeddedClient:
            instances = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self._manager = MagicMock()
                self._manager.is_running.return_value = False
                self._manager.stop = MagicMock()

                def _capture_env():
                    observed["workers"] = os.environ.get("HINDSIGHT_API_WORKERS")
                    observed["skip"] = os.environ.get("HINDSIGHT_API_SKIP_LLM_VERIFICATION")
                    observed["lazy"] = os.environ.get("HINDSIGHT_API_LAZY_RERANKER")
                    observed["embeddings_cpu"] = os.environ.get("HINDSIGHT_API_EMBEDDINGS_LOCAL_FORCE_CPU")
                    observed["reranker_cpu"] = os.environ.get("HINDSIGHT_API_RERANKER_LOCAL_FORCE_CPU")

                self._ensure_started = MagicMock(side_effect=_capture_env)
                self.close = MagicMock()
                type(self).instances.append(self)

        monkeypatch.setenv("HINDSIGHT_API_SKIP_LLM_VERIFICATION", "outside")
        monkeypatch.delenv("HINDSIGHT_API_LAZY_RERANKER", raising=False)
        monkeypatch.delenv("HINDSIGHT_API_WORKERS", raising=False)
        if sys.platform == "darwin":
            monkeypatch.delenv("HINDSIGHT_API_EMBEDDINGS_LOCAL_FORCE_CPU", raising=False)
            monkeypatch.delenv("HINDSIGHT_API_RERANKER_LOCAL_FORCE_CPU", raising=False)

        fake_hindsight = ModuleType("hindsight")
        fake_hindsight.HindsightEmbedded = FakeEmbeddedClient

        with patch.dict(sys.modules, {"hindsight": fake_hindsight}):
            provider = self._make_local_provider(
                tmp_path,
                monkeypatch,
                skip_llm_verification=False,
            )
            provider._get_client()

        assert observed["workers"] == "1"
        assert observed["skip"] == "false"
        assert observed["lazy"] == "true"
        if sys.platform == "darwin":
            assert observed["embeddings_cpu"] == "true"
            assert observed["reranker_cpu"] == "true"
        assert os.environ["HINDSIGHT_API_SKIP_LLM_VERIFICATION"] == "outside"
        assert "HINDSIGHT_API_LAZY_RERANKER" not in os.environ
        assert "HINDSIGHT_API_WORKERS" not in os.environ

    def test_restart_rearms_cached_embedded_client_after_idle_timeout(self, tmp_path, monkeypatch):
        observed = {}

        class FakeEmbeddedClient:
            instances = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self._manager = MagicMock()
                self._manager.is_running.return_value = False
                self._manager.stop = MagicMock()
                self._started = True
                self._closed = False
                self._client = MagicMock()
                stale_inner = self._client

                def _restart():
                    observed["started_before_restart"] = self._started
                    observed["client_before_restart"] = self._client
                    self._client = MagicMock()
                    self._started = True

                self._ensure_started = MagicMock(side_effect=_restart)
                self.close = MagicMock()
                self._stale_inner = stale_inner
                type(self).instances.append(self)

        fake_hindsight = ModuleType("hindsight")
        fake_hindsight.HindsightEmbedded = FakeEmbeddedClient

        with patch.dict(sys.modules, {"hindsight": fake_hindsight}):
            provider = self._make_local_provider(tmp_path, monkeypatch)
            client = provider._get_client()

        assert len(FakeEmbeddedClient.instances) == 1
        client._stale_inner.close.assert_called_once()
        assert observed["started_before_restart"] is False
        assert observed["client_before_restart"] is None
        client._ensure_started.assert_called_once()
        assert provider._client is client

    def test_shared_client_reused_across_provider_instances(self, tmp_path, monkeypatch):
        class FakeEmbeddedClient:
            instances = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self._manager = MagicMock()
                self._manager.is_running = MagicMock(side_effect=[False, True])
                self._manager.stop = MagicMock()
                self._ensure_started = MagicMock()
                self.close = MagicMock()
                type(self).instances.append(self)

        fake_hindsight = ModuleType("hindsight")
        fake_hindsight.HindsightEmbedded = FakeEmbeddedClient

        with patch.dict(sys.modules, {"hindsight": fake_hindsight}):
            provider_one = self._make_local_provider(tmp_path, monkeypatch)
            provider_two = self._make_local_provider(tmp_path, monkeypatch)

            client_one = provider_one._get_client()
            client_two = provider_two._get_client()

        assert client_one is client_two
        assert len(FakeEmbeddedClient.instances) == 1
        client_one._ensure_started.assert_called_once()

    def test_startup_retries_after_stale_postgres_cleanup(self, tmp_path, monkeypatch):
        class FakeEmbeddedClient:
            instances = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self._manager = MagicMock()
                self._manager.is_running.return_value = False
                self._manager.stop = MagicMock()
                self._ensure_started = MagicMock(
                    side_effect=[RuntimeError("Instance already running (pid: 123)"), None]
                )
                self.close = MagicMock()
                type(self).instances.append(self)

        fake_hindsight = ModuleType("hindsight")
        fake_hindsight.HindsightEmbedded = FakeEmbeddedClient

        with patch.dict(sys.modules, {"hindsight": fake_hindsight}):
            provider = self._make_local_provider(tmp_path, monkeypatch)
            stale_cleanup = MagicMock(return_value=True)
            monkeypatch.setattr(provider, "_stale_embedded_postgres_pid", lambda profile: 123)
            monkeypatch.setattr(provider, "_stop_stale_embedded_postgres", stale_cleanup)

            client = provider._get_client()

        assert client._manager.stop.call_count == 2
        stale_cleanup.assert_called_once_with("hermes")
        assert client._ensure_started.call_count == 2
        assert provider._client is client

    def test_startup_cleans_stale_postgres_before_waiting(self, tmp_path, monkeypatch):
        class FakeEmbeddedClient:
            instances = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self._manager = MagicMock()
                self._manager.is_running.return_value = False
                self._manager.stop = MagicMock()
                self._ensure_started = MagicMock()
                self.close = MagicMock()
                type(self).instances.append(self)

        fake_hindsight = ModuleType("hindsight")
        fake_hindsight.HindsightEmbedded = FakeEmbeddedClient

        with patch.dict(sys.modules, {"hindsight": fake_hindsight}):
            provider = self._make_local_provider(tmp_path, monkeypatch)
            stale_cleanup = MagicMock(return_value=True)
            monkeypatch.setattr(provider, "_stale_embedded_postgres_pid", lambda profile: 123)
            monkeypatch.setattr(provider, "_stop_stale_embedded_postgres", stale_cleanup)

            client = provider._get_client()

        client._manager.stop.assert_called_once_with("hermes")
        stale_cleanup.assert_called_once_with("hermes")
        client._ensure_started.assert_called_once()
        assert provider._client is client

    def test_shutdown_does_not_close_shared_local_client(self, provider):
        provider._mode = "local_embedded"
        provider._client = MagicMock()
        provider._client.close = MagicMock()
        client = provider._client

        provider.shutdown()

        client.close.assert_not_called()
        assert provider._client is None

    def test_no_health_check_for_cloud_mode(self, provider):
        """Health check only runs for local_embedded, not cloud mode."""
        mock_client = _make_mock_client()
        mock_client._manager = MagicMock()

        provider._client = mock_client
        provider._mode = "cloud"

        result = provider._get_client()
        mock_client._manager.is_running.assert_not_called()
        assert result is mock_client
