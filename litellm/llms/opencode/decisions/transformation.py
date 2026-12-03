from collections.abc import Mapping
from typing import Final

from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig, openai_response_to_ir
from litellm.llms.opencode.common_utils import go_api_key, go_decisions_url, go_model_info, go_reported_cost
from litellm.llms.opencode.decisions.systemone import OpenCodeGoSystemOneConfig
from litellm.types.decisions import DecisionsIRRequest, DecisionsIRResponse, OpenAIDecisionResponse


class OpenCodeGoDecisionsConfig(OpenAIDecisionsConfig):
    api_base_env = ("OPENCODE_GO_API_BASE",)

    def __init__(self, model: str = "") -> None:
        info: Final = go_model_info(model)
        self._systemone = OpenCodeGoSystemOneConfig(
            uses_assets=info.get("systemone_media_input") == "assets",
            supports_safety_identifier=info.get("supports_systemone_safety_identifier") is not False,
        )
        self.inlines_remote_images = self._systemone.inlines_remote_images
        self.supports_developer_and_system_messages = info.get("supports_system_messages") is True
        self.supports_prompt_cache = info.get("supports_prompt_caching") is True

    def systemone_config(self) -> OpenCodeGoSystemOneConfig:
        return self._systemone

    def supports_box_questions(
        self, model: str, custom_llm_provider: str, headers: Mapping[str, str], deployment_flag: bool | None
    ) -> bool:
        return False

    def get_default_api_base(self) -> str:
        return "https://opencode.ai/inference/go/openai/v1"

    def resolve_api_base(self, api_base: str | None) -> str | None:
        return BaseDecisionsConfig.resolve_api_base(self, api_base)

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return go_api_key(api_key)

    def resolve_credential(
        self, api_key: str | None, api_base: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        return api_key

    def get_complete_url(self, api_base: str, model: str) -> str:
        return go_decisions_url(api_base, "decisions")

    def parse_response(self, payload: object, request: DecisionsIRRequest) -> DecisionsIRResponse:
        return openai_response_to_ir(OpenAIDecisionResponse.model_validate(payload), request, preserve_native=True)

    def provider_reported_cost(self, response: DecisionsIRResponse) -> float | None:
        return go_reported_cost(response.usage.native_openai) if response.usage is not None else None
