from collections.abc import Mapping
from dataclasses import replace
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig
from litellm.llms.opencode.common_utils import go_api_base, go_api_key, go_model_info, go_reported_cost
from litellm.types.decisions import DecisionsIRRequest, DecisionsIRResponse


class _OpenCodeResponseUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    usage: Mapping[str, object] | None = None


class OpenCodeGoDecisionsConfig(OpenAIDecisionsConfig):
    api_base_env = ("OPENCODE_GO_API_BASE",)
    inlines_remote_images = True

    def __init__(self, model: str = "") -> None:
        info: Final = go_model_info(model)
        self.supports_developer_and_system_messages = info.get("supports_system_messages") is True
        self.supports_prompt_cache = info.get("supports_prompt_caching") is True

    def get_default_api_base(self) -> str:
        return "https://opencode.ai/inference/go/openai/v1"

    def resolve_api_base(self, api_base: str | None) -> str | None:
        return go_api_base(api_base)

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return go_api_key(api_key)

    def resolve_credential(
        self, api_key: str | None, api_base: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        return api_key

    def get_complete_url(self, api_base: str, model: str) -> str:
        return ensure_api_route(api_base.rstrip("/").removesuffix("/v1"), "v1/decisions")

    def parse_response(self, payload: object, request: DecisionsIRRequest) -> DecisionsIRResponse:
        response: Final = super().parse_response(payload, request)
        try:
            usage: Final = _OpenCodeResponseUsage.model_validate(payload).usage
        except ValidationError:
            return response
        return replace(response, reported_cost=go_reported_cost(usage))

    def provider_reported_cost(self, response: DecisionsIRResponse) -> float | None:
        return response.reported_cost
