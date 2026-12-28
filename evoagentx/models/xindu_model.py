"""Xindu adapter for the OpenAI-compatible Chat Completions API."""

from openai import AsyncOpenAI, OpenAI
from openai.types.completion_usage import CompletionUsage

from ..core.logging import logger
from ..core.registry import register_model
from .model_configs import XinduConfig
from .model_utils import Cost
from .openai_model import OpenAILLM

XINDU_BASE_URL = "https://xindu.xyz/v1"


@register_model(config_cls=XinduConfig, alias=["xindu"])
class XinduLLM(OpenAILLM):
    """Use the shared OpenAI client logic with Xindu credentials and token counts."""

    config: XinduConfig

    def init_model(self):
        """Require a dedicated key before creating either SDK client."""
        self._api_key = (self.config.xindu_key or "").strip()
        if not self._api_key:
            raise ValueError("Set xindu_key in XinduConfig to use Xindu.")
        self._client = None
        self._async_client = None
        self._default_ignore_fields = [
            "llm_type",
            "output_response",
            "openai_key",
            "xindu_key",
        ]
        logger.warning(
            "[XinduLLM] Tracking token usage only. Cost will be recorded as zero."
        )

    def _init_client(self, config) -> OpenAI:
        """Create the synchronous Xindu client."""
        return OpenAI(api_key=self._api_key, base_url=XINDU_BASE_URL)

    def _init_async_client(self, config) -> AsyncOpenAI:
        """Create the asynchronous Xindu client."""
        return AsyncOpenAI(api_key=self._api_key, base_url=XINDU_BASE_URL)

    def _compute_cost(self, usage: CompletionUsage) -> Cost:
        """Count tokens without applying another provider's prices."""
        return Cost(
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cost=0.0,
        )
