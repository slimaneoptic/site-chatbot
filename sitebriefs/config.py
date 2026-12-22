from typing import Literal

from pydantic import BaseModel


class Config(BaseModel):
    provider: Literal["claude_cli", "anthropic", "openai"] = "claude_cli"
    model: str = "haiku"              # the provider's own model name, e.g. "claude-haiku-5-5" for anthropic
    usd_per_m_input: float = 0.0      # price per million tokens, used to log the cost per company
    usd_per_m_output: float = 0.0     # (claude_cli reports its own cost, so it ignores these two)
    workers: int = 4                  # companies at once (one request at a time per site)
    retries: int = 3
    timeout: float = 20.0
    min_static_words: int = 150       # below this the static page is treated as a JavaScript shell
    retry_dropped: bool = True        # one more try for a dropped fact, in its sentence's own words
    browser_path: str | None = None   # own Chromium if the Playwright one is not installed
    user_agent: str = "site-briefs/0.2"
