"""The language model, behind any OpenAI-compatible API (Ollama, OpenRouter, Groq...)."""

from dataclasses import dataclass, field

from openai import OpenAI

from .prompts import TOOLS, parse_arguments


@dataclass(frozen=True)
class Choice:
    """What the model decided: words to say, or a tool to use."""

    text: str = ""
    tool: str | None = None
    arguments: dict = field(default_factory=dict)


class LanguageModel:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 20):
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=1)

    def choose(self, messages: list[dict]) -> Choice:
        reply = self._client.chat.completions.create(
            model=self.model, messages=messages, tools=TOOLS, temperature=0, max_tokens=110
        )
        message = reply.choices[0].message
        if message.tool_calls:
            call = message.tool_calls[0].function
            return Choice(tool=call.name, arguments=parse_arguments(call.arguments))
        return Choice(text=message.content or "")
