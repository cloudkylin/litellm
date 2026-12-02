from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.opencode.common_utils import go_api_key, go_reported_cost
from litellm.types.decisions import DecisionsIRResponse


class OpenCodeGoDecisionsConfig(BaseDecisionsConfig):
    api_base_env = ("OPENCODE_GO_API_BASE",)

    def get_default_api_base(self) -> str:
        return "https://opencode.ai/inference/go/systemone/v1"

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return go_api_key(api_key)

    def provider_reported_cost(self, response: DecisionsIRResponse) -> float | None:
        return go_reported_cost(response.usage.extra) if response.usage is not None else None
