"""make_llm factory: external vs client provider resolution."""

from __future__ import annotations

import pytest

from kiara.llm.client import LLMClient, make_llm
from kiara.runtime_config import RuntimeSettings


def test_external_backend_uses_llm_base_url():
    rt = RuntimeSettings(llm_base_url="https://llm.example.com/v1/")
    c = make_llm(rt)
    assert isinstance(c, LLMClient)
    assert c.base_url == "https://llm.example.com/v1"


def test_client_provider_uses_mesh_base_url_no_auth():
    rt = RuntimeSettings(
        model_provider="client",
        mesh_base_url="http://edge:8765",
        llm_client_model="qwen3-local",
    )
    c = make_llm(rt)
    # the client serves chat under /v1/chat/completions
    assert c.base_url == "http://edge:8765/v1"
    assert c.api_key == ""  # local client — no auth header
    # one pinned local model drives both roles
    assert c.models["vision"] == c.models["code"] == "qwen3-local"


def test_client_base_url_v1_not_doubled():
    rt = RuntimeSettings(model_provider="client", mesh_base_url="http://edge:8765/v1")
    assert make_llm(rt).base_url == "http://edge:8765/v1"


def test_client_without_client_model_keeps_role_models():
    rt = RuntimeSettings(
        model_provider="client",
        mesh_base_url="http://edge:8765",
        llm_model_vision="vis-x",
        llm_model_code="code-y",
    )
    c = make_llm(rt)
    assert c.models == {"vision": "vis-x", "code": "code-y"}


def test_client_provider_requires_mesh_base_url():
    with pytest.raises(ValueError, match="local client not configured"):
        make_llm(RuntimeSettings(model_provider="client"))


def test_legacy_sidecar_settings_migrate_to_client():
    # rows written before the client-consolidation carried the old lane
    # names — validation must read them as the client provider
    rt = RuntimeSettings.model_validate(
        {
            "llm_backend": "sidecar",
            "llm_sidecar_model": "qwen3-local",
            "mesh_base_url": "http://edge:8765",
        }
    )
    assert rt.model_provider == "client"
    assert rt.llm_client_model == "qwen3-local"
    c = make_llm(rt)
    assert c.base_url == "http://edge:8765/v1"
    assert c.models["vision"] == c.models["code"] == "qwen3-local"


def test_backend_param_overrides_runtime_default():
    # runtime default is external; the per-job override switches to client
    rt = RuntimeSettings(mesh_base_url="http://s:1", llm_base_url="https://ext/v1")
    assert make_llm(rt, backend="client").base_url == "http://s:1/v1"
    # ... and back again on a client-configured runtime
    rt2 = RuntimeSettings(
        model_provider="client", mesh_base_url="http://s:1", llm_base_url="https://ext/v1"
    )
    assert make_llm(rt2, backend="external").base_url == "https://ext/v1"


def test_unknown_backend_falls_through_to_external():
    # defensive: anything but "client" resolves to the external provider
    rt = RuntimeSettings(llm_base_url="https://ext/v1")
    assert make_llm(rt, backend="external").base_url == "https://ext/v1"
