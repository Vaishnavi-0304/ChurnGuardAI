"""
Unified LLM Routing Module for GuardIQ (ChurnGuardAI)
Author: ChurnGuardAI Team
Description:
    Routes GuardIQ requests through LiteLLM with controlled single-provider
    execution and ordered fallback:
        1. Groq (Primary)
        2. Google Gemini (Secondary)
        3. OpenRouter (Third fallback)
        4. Hugging Face (Optional experimental provider)

    Reads API keys exclusively from environment variables or Streamlit secrets.
    Never logs, prints, or returns API keys or raw internal exceptions.
"""

from dataclasses import dataclass
import os
import time
from typing import Dict, List, Optional

# Avoid blocking startup on remote LiteLLM pricing fetch when offline/firewalled
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

try:
    from dotenv import dotenv_values, load_dotenv
    _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _ENV_PATH = os.path.join(_PROJECT_ROOT, ".env")
    load_dotenv(_ENV_PATH, override=False)
except ImportError:
    dotenv_values = None
    _ENV_PATH = ""

try:
    import litellm
    litellm.suppress_debug_info = True
    litellm.drop_params = True
    litellm.num_retries = 0
    LITELLM_AVAILABLE = True
except ImportError:
    litellm = None
    LITELLM_AVAILABLE = False


PLACEHOLDER_MARKERS = (
    "your_",
    "replace_",
    "placeholder",
    "example",
    "xxx",
    "changeme",
    "<your",
)


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    display_name: str
    env_keys: tuple
    default_models: tuple
    model_env_var: str
    is_experimental: bool = False


PROVIDER_PRIORITY: List[ProviderSpec] = [
    ProviderSpec(
        name="groq",
        display_name="Groq",
        env_keys=("GROQ_API_KEY", "GROQ_API_KEYS"),
        default_models=(
            "groq/openai/gpt-oss-120b",
            "groq/openai/gpt-oss-20b",
            "groq/qwen/qwen3.8-27b",
            "groq/llama-3.3-70b-versatile",
            "groq/llama-3.1-8b-instant",
        ),
        model_env_var="GROQ_MODEL",
    ),
    ProviderSpec(
        name="gemini",
        display_name="Google Gemini",
        env_keys=("GEMINI_API_KEY", "GEMINI_API_KEYS"),
        default_models=("gemini/gemini-2.5-flash", "gemini/gemini-2.0-flash"),
        model_env_var="GEMINI_MODEL",
    ),
    ProviderSpec(
        name="openrouter",
        display_name="OpenRouter",
        env_keys=("OPENROUTER_API_KEY", "OPENROUTER_API_KEYS"),
        default_models=("openrouter/meta-llama/llama-3.3-70b-instruct:free",),
        model_env_var="OPENROUTER_MODEL",
    ),
    ProviderSpec(
        name="huggingface",
        display_name="Hugging Face",
        env_keys=("HUGGINGFACE_API_KEY", "HUGGINGFACE_API_KEYS"),
        default_models=("huggingface/Qwen/Qwen2.5-72B-Instruct",),
        model_env_var="HUGGINGFACE_MODEL",
        is_experimental=True,
    ),
]


def _clean_secret_value(raw: Optional[str]) -> str:
    """Strip surrounding whitespace and quotes from an environment or .env secret value."""
    if raw is None:
        return ""
    val = str(raw).strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        val = val[1:-1].strip()
    return val


def _lookup_in_mapping(mapping, key: str) -> str:
    """Search a dict-like or Streamlit Secrets mapping (top-level and nested sections, case-insensitive)."""
    if mapping is None:
        return ""
    key_lower = key.lower()
    try:
        items = list(mapping.items())
    except Exception:
        return ""

    for k, v in items:
        if str(k).lower() == key_lower and not hasattr(v, "items"):
            cleaned = _clean_secret_value(v)
            if cleaned:
                return cleaned

    for _, v in items:
        if hasattr(v, "items"):
            nested = _lookup_in_mapping(v, key)
            if nested:
                return nested
    return ""


def _read_secret_or_env(key: str) -> str:
    """Safely read a config value from environment variables, .env file, or Streamlit secrets."""
    val = _clean_secret_value(os.environ.get(key))
    if val:
        return val

    if dotenv_values is not None and _ENV_PATH and os.path.exists(_ENV_PATH):
        try:
            env_map = dotenv_values(_ENV_PATH)
            fval = _clean_secret_value(env_map.get(key))
            if fval:
                return fval
        except Exception:
            pass

    try:
        import streamlit as st
        if hasattr(st, "secrets"):
            sval = _lookup_in_mapping(st.secrets, key)
            if sval:
                return sval
    except Exception:
        pass
    return ""


def _is_valid_configured_key(value: str) -> bool:
    """Reject empty strings and obvious placeholder values."""
    if not value:
        return False
    lower = value.strip().lower()
    if len(lower) < 8:
        return False
    return not any(marker in lower for marker in PLACEHOLDER_MARKERS)


def _get_provider_keys(spec: ProviderSpec) -> List[str]:
    """
    Collect configured API keys for a provider without logging or exposing them.
    Supports single key (e.g. GROQ_API_KEY) or comma-separated keys / _2 suffixes.
    """
    keys: List[str] = []
    seen = set()

    candidate_vars = list(spec.env_keys) + [
        f"{spec.env_keys[0]}_2",
        f"{spec.env_keys[0]}_3",
    ]
    for var_name in candidate_vars:
        raw = _read_secret_or_env(var_name)
        if not raw:
            continue
        for part in raw.split(","):
            cleaned = part.strip()
            if _is_valid_configured_key(cleaned) and cleaned not in seen:
                seen.add(cleaned)
                keys.append(cleaned)
    return keys


def _get_provider_models(spec: ProviderSpec) -> List[str]:
    """Return ordered LiteLLM model identifiers for a provider."""
    configured = _read_secret_or_env(spec.model_env_var)
    raw_models = [configured] if configured else list(spec.default_models)
    prefix = f"{spec.name}/"
    normalized = []
    for model in raw_models:
        if not model:
            continue
        m = model if model.startswith(prefix) else prefix + model
        if m not in normalized:
            normalized.append(m)
    return normalized


def _get_provider_model(spec: ProviderSpec) -> str:
    """Return primary LiteLLM model identifier for a provider."""
    models = _get_provider_models(spec)
    return models[0] if models else spec.default_models[0]


def get_configured_providers() -> List[Dict]:
    """Return non-sensitive summary of configured providers in priority order."""
    configured = []
    for spec in PROVIDER_PRIORITY:
        keys = _get_provider_keys(spec)
        if keys:
            configured.append(
                {
                    "name": spec.name,
                    "display_name": spec.display_name,
                    "model": _get_provider_model(spec),
                    "key_count": len(keys),
                    "experimental": spec.is_experimental,
                }
            )
    return configured


def _normalize_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Normalize conversation messages for cross-provider compatibility (Groq, Gemini, OpenRouter):
    - Preserve leading system message(s)
    - Drop empty turns
    - Ensure the first non-system turn is a 'user' message
    - Merge consecutive turns with the same role
    """
    system_parts: List[str] = []
    non_system: List[Dict[str, str]] = []

    for msg in messages or []:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
        elif role in ("user", "assistant"):
            if not non_system and role == "assistant":
                # Drop leading assistant turn so providers like Gemini receive user-first turns
                continue
            if non_system and non_system[-1]["role"] == role:
                non_system[-1]["content"] += "\n\n" + content
            else:
                non_system.append({"role": role, "content": content})

    normalized: List[Dict[str, str]] = []
    if system_parts:
        normalized.append({"role": "system", "content": "\n\n".join(system_parts)})
    normalized.extend(non_system)
    return normalized


def _classify_failure(exc: Exception) -> str:
    """Classify provider exceptions into safe user/fallback categories without leaking secrets."""
    msg = str(exc).lower()
    name = exc.__class__.__name__.lower()
    if "ratelimit" in name or "429" in msg or "rate limit" in msg or "quota" in msg or "resource_exhausted" in msg:
        return "rate_limited"
    if "auth" in name or "401" in msg or "403" in msg or "invalid api key" in msg or "api_key_invalid" in msg:
        return "auth_error"
    if "notfound" in name or "404" in msg or "decommissioned" in msg or "does not exist" in msg or "model_not_found" in msg:
        return "model_unavailable"
    if "timeout" in name or "timed out" in msg:
        return "timeout"
    if "apiconnection" in name or "connection" in name or "getaddrinfo" in msg or "dns" in msg:
        return "connection_error"
    if "internalserver" in name or "500" in msg or "502" in msg or "503" in msg or "504" in msg or "unavailable" in msg:
        return "transient"
    return "provider_error"


def _build_friendly_error(categories: List[str]) -> str:
    """Build a clear, non-sensitive error message reflecting the actual failure type."""
    unique = set(categories)
    if unique == {"auth_error"}:
        return (
            "GuardIQ could not authenticate with the configured AI provider(s). "
            "Please verify your API key(s) in `.env` or Streamlit secrets and try again."
        )
    if unique == {"rate_limited"}:
        return (
            "All configured AI providers are temporarily rate-limited or out of quota. "
            "Showing verified ChurnGuardAI data insights below—please retry shortly."
        )
    if unique.issubset({"connection_error", "timeout"}):
        return (
            "GuardIQ could not reach the configured AI providers due to a network or timeout issue. "
            "Showing verified ChurnGuardAI data insights below."
        )
    return (
        "GuardIQ could not obtain an AI response right now due to provider unavailability, "
        "rate limits, or credential issues. Showing verified ChurnGuardAI data insights below."
    )


def generate_chat_response(
    messages: List[Dict[str, str]],
    temperature: float = 0.25,
    max_tokens: int = 1500,
    timeout_seconds: int = 25,
) -> Dict:
    """
    Execute a single chat completion request using the highest-priority configured
    provider, falling back sequentially only when a provider fails or is rate-limited.
    """
    if not LITELLM_AVAILABLE:
        return {
            "success": False,
            "content": "",
            "provider": None,
            "model": None,
            "fallback_used": False,
            "error_code": "missing_dependency",
            "error_message": (
                "The LiteLLM package is not installed in this environment. "
                "Install dependencies with `pip install -r requirements.txt` to enable GuardIQ AI responses."
            ),
        }

    configured_specs = [
        (spec, _get_provider_keys(spec))
        for spec in PROVIDER_PRIORITY
    ]
    configured_specs = [(spec, keys) for spec, keys in configured_specs if keys]

    if not configured_specs:
        return {
            "success": False,
            "content": "",
            "provider": None,
            "model": None,
            "fallback_used": False,
            "error_code": "no_api_key",
            "error_message": (
                "No AI provider API key is currently configured. "
                "Please set `GROQ_API_KEY` (or a fallback key such as `GEMINI_API_KEY` or "
                "`OPENROUTER_API_KEY`) in `.env` or Streamlit secrets."
            ),
        }

    normalized_messages = _normalize_messages(messages)
    primary_provider = configured_specs[0][0].name
    failure_reasons: List[str] = []
    failure_categories: List[str] = []

    for spec, keys in configured_specs:
        model_candidates = _get_provider_models(spec)

        for api_key in keys:
            for model_id in model_candidates:
                try_next_model = False
                # Bounded retry: at most 1 short retry on transient/timeout errors
                for attempt in range(2):
                    try:
                        response = litellm.completion(
                            model=model_id,
                            messages=normalized_messages,
                            api_key=api_key,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            timeout=timeout_seconds,
                            num_retries=0,
                        )
                        choices = getattr(response, "choices", None) or []
                        if not choices:
                            raise RuntimeError("Empty response from provider")

                        content = getattr(choices[0].message, "content", "") or ""
                        content = content.strip()
                        if not content:
                            raise RuntimeError("Blank content returned by provider")

                        return {
                            "success": True,
                            "content": content,
                            "provider": spec.display_name,
                            "model": model_id.split("/", 1)[-1],
                            "fallback_used": spec.name != primary_provider,
                            "error_code": None,
                            "error_message": None,
                        }
                    except Exception as exc:
                        category = _classify_failure(exc)
                        if category in ("transient", "timeout") and attempt == 0:
                            time.sleep(0.5)
                            continue
                        failure_reasons.append(f"{spec.display_name}: {category}")
                        failure_categories.append(category)
                        if category == "model_unavailable":
                            try_next_model = True
                        break

                if not try_next_model:
                    break

    return {
        "success": False,
        "content": "",
        "provider": None,
        "model": None,
        "fallback_used": len(configured_specs) > 1,
        "error_code": "all_providers_failed",
        "error_message": _build_friendly_error(failure_categories),
        "diagnostics": ", ".join(dict.fromkeys(failure_reasons)),
    }
