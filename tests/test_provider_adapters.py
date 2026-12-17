"""Test real adapter entry points using SDK-shaped responses, never a network."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from goal_interpreter.providers.anthropic import AnthropicProvider
from goal_interpreter.providers.openai import OpenAIProvider
from goal_interpreter.providers.runtime import ProviderResponseError


@pytest.fixture(params=["openai", "anthropic"])
def adapter(request, monkeypatch):
    create = Mock()
    if request.param == "openai":
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        constructor = Mock(return_value=client)
        monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=constructor))
        provider = OpenAIProvider("test-only", timeout=10, max_output_tokens=512)
    else:
        client = SimpleNamespace(messages=SimpleNamespace(create=create))
        constructor = Mock(return_value=client)
        monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=constructor))
        provider = AnthropicProvider("test-only", timeout=10, max_output_tokens=512)
    return request.param, provider, create, constructor


def response(kind, text="answer", finish="stop"):
    if kind == "openai":
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8),
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        )
    return SimpleNamespace(
        usage=SimpleNamespace(input_tokens=20, output_tokens=8),
        content=[SimpleNamespace(type="text", text=text)], stop_reason=finish,
    )


@pytest.mark.parametrize("text", [
    "answer", '{"goal":"Ship a fix"}', "```python\nprint(1)\n```",
    "Résumé: correct", "東京", "line one\nline two",
])
def test_adapter_preserves_response_text(adapter, text):
    kind, provider, create, _ = adapter
    create.return_value = response(kind, text)
    assert provider.generate("system", "user") == text
    assert provider.last_usage == {"input_tokens": 20, "output_tokens": 8}


@pytest.mark.parametrize("text", [None, "", " ", "\n"])
def test_adapter_rejects_missing_text(adapter, text):
    kind, provider, create, _ = adapter
    create.return_value = response(kind, text)
    with pytest.raises((ProviderResponseError, TypeError)):
        provider.generate("system", "user")


@pytest.mark.parametrize("timeout,tokens", [(1.0, 16), (4.0, 128), (30.0, 1024)])
def test_adapter_honors_tighter_request_bounds(adapter, timeout, tokens):
    kind, provider, create, constructor = adapter
    create.return_value = response(kind)
    provider.generate_bounded("system", "user", timeout=timeout, max_output_tokens=tokens)
    kwargs = create.call_args.kwargs
    assert kwargs["timeout"] == min(timeout, 10)
    assert kwargs["max_tokens"] == min(tokens, 512)
    assert constructor.call_args.kwargs["max_retries"] == 0
    if kind == "openai":
        assert "extra_body" not in kwargs
        assert kwargs["messages"][0] == {"role": "system", "content": "system"}
    else:
        assert kwargs["system"] == "system"


@pytest.mark.parametrize("provider_type", [OpenAIProvider, AnthropicProvider])
@pytest.mark.parametrize("kwargs", [
    {"timeout": 0}, {"timeout": -1}, {"timeout": float("inf")},
    {"timeout": float("nan")}, {"timeout": True},
    {"max_output_tokens": 0}, {"max_output_tokens": -1},
    {"max_output_tokens": True}, {"max_output_tokens": 1.5},
])
def test_invalid_adapter_limits_rejected_before_sdk_import(provider_type, kwargs):
    with pytest.raises(ValueError):
        provider_type("test-only", **kwargs)


def test_truncated_response_cannot_be_accepted(adapter):
    kind, provider, create, _ = adapter
    create.return_value = response(kind, '{"partial":', "length" if kind == "openai" else "max_tokens")
    with pytest.raises(ProviderResponseError, match="truncated"):
        provider.generate("system", "user")


def test_backend_error_propagates_and_clears_previous_usage(adapter):
    kind, provider, create, _ = adapter
    create.return_value = response(kind)
    provider.generate("s", "u")
    create.side_effect = TimeoutError("temporary")
    with pytest.raises(TimeoutError):
        provider.generate("s", "u")
    assert provider.last_usage is None


def test_openai_empty_choices_is_explicit_error(monkeypatch):
    create = Mock(return_value=SimpleNamespace(usage=None, choices=[]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_: client))
    with pytest.raises(ProviderResponseError, match="choices"):
        OpenAIProvider("test-only").generate("s", "u")


def test_ollama_options_are_opt_in_and_cannot_override_token_cap(monkeypatch):
    create = Mock(return_value=response("openai"))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_: client))
    provider = OpenAIProvider("ollama", ollama_options={"num_ctx": 8192, "num_predict": 9000})
    provider.generate_bounded("s", "u", timeout=2, max_output_tokens=32)
    assert create.call_args.kwargs["extra_body"]["options"] == {"num_ctx": 8192, "num_predict": 32}


def test_anthropic_uses_text_blocks_not_thinking_or_tool_blocks(monkeypatch):
    reply = response("anthropic")
    reply.content = [
        SimpleNamespace(type="thinking", thinking="private"),
        SimpleNamespace(type="text", text="answer"),
        SimpleNamespace(type="tool_use", name="not executed"),
        SimpleNamespace(type="text", text="continued"),
    ]
    create = Mock(return_value=reply)
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(
        Anthropic=lambda **_: SimpleNamespace(messages=SimpleNamespace(create=create))
    ))
    assert AnthropicProvider("test-only").generate("s", "u") == "answer\ncontinued"


@pytest.mark.parametrize("system,structured", [
    ("Return ONLY valid JSON. No markdown.", True),
    ("Output ONLY valid JSON matching this schema:", True),
    ("You are a helpful assistant.", False),
    ("Explain JSON encoding.", False),
])
@pytest.mark.parametrize("ollama", [False, True])
def test_json_mode_requires_ollama_and_system_output_contract(monkeypatch, system, structured, ollama):
    create = Mock(return_value=response("openai", '{"goal":"Find sodium"}'))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_: client))
    provider = OpenAIProvider("test-only", ollama_options={} if ollama else None)
    provider.generate(system, "Return ANSWER: Na. Return ONLY valid JSON.")
    kwargs = create.call_args.kwargs
    if ollama and structured:
        assert kwargs["response_format"] == {"type": "json_object"}
    else:
        assert "response_format" not in kwargs
    assert kwargs["messages"][1]["content"] == "Return ANSWER: Na. Return ONLY valid JSON."
