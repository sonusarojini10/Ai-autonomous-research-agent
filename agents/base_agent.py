"""
agents/base_agent.py
────────────────────
Shared LLM factory and base class for all agents.
Supports OpenAI, Google Gemini, and Ollama via env config.

Gemini free-tier users: the factory automatically adds retry logic with
exponential back-off to handle 429 rate-limit errors gracefully.
"""

import os
import time
from typing import Optional

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# How many times to retry on rate-limit (429) errors
_MAX_RETRIES = 5
# Starting wait time in seconds (doubles each retry)
_RETRY_BASE_WAIT = 15


def build_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
) -> BaseChatModel:
    """
    Factory: build and return a configured LLM instance.

    Supported providers (set LLM_PROVIDER in .env):
      - gemini  — Google Gemini (requires GOOGLE_API_KEY)
      - openai  — OpenAI (requires OPENAI_API_KEY)
      - ollama  — local Ollama, no API key needed
    """
    provider = provider or os.getenv("LLM_PROVIDER", "gemini")
    temperature = temperature if temperature is not None else float(
        os.getenv("LLM_TEMPERATURE", "0.3")
    )

    # ── Google Gemini ──────────────────────────────────────────────────────────
    if provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            raise ImportError(
                "langchain-google-genai is not installed.\n"
                "Run: pip install langchain-google-genai"
            )

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GOOGLE_API_KEY is not set in your .env file.\n"
                "Get your key at: https://aistudio.google.com/app/apikey"
            )

        model = model or os.getenv("LLM_MODEL", "gemini-2.0-flash")
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            google_api_key=api_key,
            # Gemini requires system messages merged into human turn
            convert_system_message_to_human=True,
        )

    # ── Ollama (local) ─────────────────────────────────────────────────────────
    elif provider == "ollama":
        from langchain_community.chat_models import ChatOllama
        model = model or os.getenv("LLM_MODEL", "llama3")
        return ChatOllama(model=model, temperature=temperature)

    # ── OpenAI (default fallback) ──────────────────────────────────────────────
    else:
        from langchain_openai import ChatOpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set.\n"
                "Copy .env.example → .env and add your OpenAI key."
            )
        model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            openai_api_key=api_key,
        )


class BaseAgent:
    """
    Minimal base class shared by all agents.
    Provides a configured LLM and a chat() helper with automatic
    retry/back-off for Gemini free-tier rate limits (HTTP 429).
    """

    def __init__(self, llm: Optional[BaseChatModel] = None) -> None:
        self.llm = llm or build_llm()
        self._provider = os.getenv("LLM_PROVIDER", "gemini")

    def chat(self, system: str, human: str) -> str:
        """
        Send a system + human message pair to the LLM and return the text.
        Automatically retries on 429 rate-limit errors with exponential back-off.
        """
        # Gemini: merge system prompt into the human message to avoid the
        # convert_system_message_to_human deprecation warning
        if self._provider == "gemini":
            messages = [
                HumanMessage(content=f"{system}\n\n{human}"),
            ]
        else:
            messages = [
                SystemMessage(content=system),
                HumanMessage(content=human),
            ]

        wait = _RETRY_BASE_WAIT
        for attempt in range(_MAX_RETRIES):
            try:
                response = self.llm.invoke(messages)
                return response.content

            except Exception as e:
                err_str = str(e).lower()
                # Catch quota/rate-limit errors from Gemini or OpenAI
                is_rate_limit = (
                    "429" in err_str
                    or "quota" in err_str
                    or "rate" in err_str
                    or "resourceexhausted" in err_str
                    or "rate_limit" in err_str
                )
                if is_rate_limit and attempt < _MAX_RETRIES - 1:
                    print(
                        f"\n[Retry] Rate limited. "
                        f"Waiting {wait}s before retry {attempt + 1}/{_MAX_RETRIES - 1}..."
                    )
                    time.sleep(wait)
                    wait = min(wait * 2, 120)  # cap at 2 minutes
                else:
                    raise  # re-raise non-rate-limit errors immediately