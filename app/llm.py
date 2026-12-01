"""Pluggable LLM layer. Every provider is reduced to one call: chat(system, user) -> str."""
import base64
import contextvars
import json
import os
import re
import time

from . import config

DEFAULT_MODELS = {
    "copilot": "",  # blank = Copilot's own default/auto model
    "github": "openai/gpt-4.1",
    "openai": "gpt-4.1",
    "azure": "",  # must be the Azure deployment name
    "anthropic": "claude-sonnet-5-5",
    "ollama": "llama3.1",
}


class LLMError(RuntimeError):
    pass


# Per-request model chosen in the UI (sent as the X-LLM-Model header); falls back to .env / provider default.
_model_override: contextvars.ContextVar[str] = contextvars.ContextVar("llm_model_override", default="")
_MODEL_ID = re.compile(r"^[A-Za-z0-9._:/-]{1,80}$")


def set_request_model(model: str | None) -> None:
    _model_override.set(model.strip() if model and _MODEL_ID.match(model.strip()) else "")


def current_model() -> str:
    return _model_override.get() or config.LLM_MODEL or DEFAULT_MODELS.get(config.LLM_PROVIDER, "")


_models_cache: tuple[float, list[dict]] = (0.0, [])


def available_models() -> list[dict]:
    """Models the user can pick. Copilot: live list from the subscription (cached 10 min)."""
    global _models_cache
    if config.LLM_PROVIDER != "copilot":
        m = config.LLM_MODEL or DEFAULT_MODELS.get(config.LLM_PROVIDER, "")
        return [{"id": m, "name": m or "default", "enabled": True}] if m else []
    if time.time() - _models_cache[0] < 600 and _models_cache[1]:
        return _models_cache[1]

    import asyncio

    from copilot import CopilotClient

    async def run():
        token = os.getenv("COPILOT_GITHUB_TOKEN", "").strip()
        async with CopilotClient(mode="coding-agent", github={"token": token} if token else None) as client:
            return await client.list_models()

    try:
        models = asyncio.run(run())
    except Exception as e:
        raise LLMError(f"Could not list Copilot models: {e}") from e
    out = []
    for m in models:
        state = getattr(getattr(getattr(m, "policy", None), "state", None), "value", None)
        out.append({"id": m.id, "name": m.name, "enabled": m.id == "auto" or state == "enabled"})
    out.sort(key=lambda x: x["id"] != "auto")  # Auto first, then Copilot's own order
    _models_cache = (time.time(), out)
    return out


def _require(var: str) -> str:
    value = os.getenv(var, "").strip()
    if not value:
        raise LLMError(f"{var} is not set (LLM_PROVIDER={config.LLM_PROVIDER}). Add it to .env.")
    return value


def _openai_compatible_client(provider: str):
    from openai import AzureOpenAI, OpenAI

    if provider == "github":
        return OpenAI(base_url="https://models.github.ai/inference", api_key=_require("GITHUB_TOKEN"))
    if provider == "openai":
        return OpenAI(api_key=_require("OPENAI_API_KEY"))
    if provider == "azure":
        return AzureOpenAI(
            azure_endpoint=_require("AZURE_OPENAI_ENDPOINT"),
            api_key=_require("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )
    if provider == "ollama":
        return OpenAI(base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), api_key="ollama")
    raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Use github, openai, azure, anthropic or ollama.")


# An image passed to chat(): (raw bytes, mime type like "image/png", display name)
Image = tuple[bytes, str, str]


def _copilot_chat(system: str, user: str, model: str, images: list[Image]) -> str:
    """One prompt through the GitHub Copilot SDK, billed to the user's Copilot subscription.

    Auth: COPILOT_GITHUB_TOKEN if set, otherwise the login saved by `copilot` CLI (/login).
    available_tools=[] -> Copilot only answers in text; it can't touch files or run commands here.
    """
    import asyncio

    from copilot import CopilotClient
    from copilot.session_events import AssistantMessageData

    workdir = config.DATA_DIR / "copilot-work"  # empty dir, so no project files/instructions leak into prompts
    workdir.mkdir(exist_ok=True)

    async def run() -> str:
        token = os.getenv("COPILOT_GITHUB_TOKEN", "").strip()
        client = CopilotClient(mode="coding-agent", github={"token": token} if token else None)
        async with client:
            async with await client.create_session(
                model=model or None,
                system_message={"mode": "append", "content": system},
                working_directory=str(workdir),
                tools={"available_tools": []},
            ) as session:
                attachments = [{"type": "blob", "data": base64.b64encode(data).decode(), "mimeType": mime,
                                "displayName": name} for data, mime, name in images]
                resp = await session.send_and_wait(user, attachments=attachments or None,
                                                   timeout=config.LLM_TIMEOUT_SECONDS)
        if resp is None or not isinstance(resp.data, AssistantMessageData):
            raise LLMError("Copilot returned no answer.")
        return resp.data.content or ""

    return asyncio.run(run())


def chat(system: str, user: str, images: list[Image] | None = None) -> str:
    """images: optional pictures the model should look at (vision-capable models only)."""
    images = images or []
    provider = config.LLM_PROVIDER
    model = current_model()
    if not model and provider != "copilot":
        raise LLMError(f"LLM_MODEL must be set for provider '{provider}'.")
    try:
        if provider == "copilot":
            return _copilot_chat(system, user, model, images)
        if provider == "anthropic":
            import anthropic

            client = anthropic.Anthropic(api_key=_require("ANTHROPIC_API_KEY"))
            resp = client.messages.create(
                model=model,
                max_tokens=config.LLM_MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": [
                    *({"type": "image", "source": {"type": "base64", "media_type": mime,
                                                   "data": base64.b64encode(data).decode()}}
                      for data, mime, _ in images),
                    {"type": "text", "text": user},
                ]}],
            )
            return "".join(b.text for b in resp.content if b.type == "text")

        client = _openai_compatible_client(provider)
        resp = client.chat.completions.create(
            model=model,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": [
                {"type": "text", "text": user},
                *({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}
                  for data, mime, _ in images),
            ] if images else user}],
        )
        if isinstance(resp, str):  # endpoint answered with plain text instead of an API response
            raise LLMError(f"{provider} endpoint returned {resp.strip()[:80]!r} instead of a chat completion. "
                           + ("GitHub Models was retired on 2026-07-30; switch LLM_PROVIDER." if provider == "github" else ""))
        return resp.choices[0].message.content or ""
    except LLMError:
        raise
    except Exception as e:  # SDK/network errors -> one error type for the API layer
        raise LLMError(f"{provider}/{model}: {e}") from e


def parse_json(text: str) -> dict:
    """Pull a JSON object out of a model reply, tolerating code fences and chatter."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise LLMError("Model did not return JSON.")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        raise LLMError(f"Model returned invalid JSON: {e}") from e


def extract_code(text: str) -> tuple[str, str]:
    """Return (code, text_outside_code) from a reply with a ```python block."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if not m:
        return text.strip(), ""
    return m.group(1).strip() + "\n", (text[: m.start()] + text[m.end() :]).strip()
