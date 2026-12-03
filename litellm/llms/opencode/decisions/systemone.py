from collections.abc import Mapping
from dataclasses import replace
from itertools import count
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, NonNegativeInt, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig, ir_to_systemone_request
from litellm.llms.opencode.common_utils import go_api_key, go_decisions_url, go_reported_cost
from litellm.llms.typesafe.decisions.transformation import data_url_image_asset
from litellm.types.decisions import (
    DecisionsAsset,
    DecisionsImage,
    DecisionsIRRequest,
    DecisionsIRResponse,
    DecisionsIRState,
    DecisionsUsage,
    OpenAIDecisionInputTokensDetails,
    OpenAIDecisionUsage,
    UnsupportedDecisionsRequest,
)


class _BilledTokens(BaseModel, frozen=True, strict=True):
    input: NonNegativeInt
    output: NonNegativeInt
    cache_read: NonNegativeInt
    cache_write_5m: NonNegativeInt
    cache_write_1h: NonNegativeInt


def _native_cache_details(raw: object) -> OpenAIDecisionInputTokensDetails | None:
    if raw is None:
        return None
    try:
        details: Final = OpenAIDecisionInputTokensDetails.model_validate(raw)
    except ValidationError:
        return None
    return details if details.cached_tokens or details.cache_write_tokens else None


def systemone_usage_for_pricing(usage: DecisionsUsage) -> OpenAIDecisionUsage | DecisionsUsage:
    extra: Final[Mapping[str, object]] = usage.model_extra or {}
    native: Final = _native_cache_details(extra.get("input_tokens_details"))
    if native is not None:
        return OpenAIDecisionUsage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.input_tokens + usage.output_tokens,
            input_tokens_details=native,
        )
    billing: Final = as_str_mapping(extra.get("opencode"))
    try:
        tokens: Final = _BilledTokens.model_validate(billing.get("tokens") if billing else None)
    except ValidationError:
        return usage
    writes: Final = tokens.cache_write_5m + tokens.cache_write_1h
    input_tokens: Final = tokens.input + tokens.cache_read + writes
    return OpenAIDecisionUsage(
        input_tokens=input_tokens,
        output_tokens=tokens.output,
        total_tokens=input_tokens + tokens.output,
        input_tokens_details=OpenAIDecisionInputTokensDetails(
            cached_tokens=tokens.cache_read,
            cache_write_tokens=writes,
        ),
    )


def _image_url(image: DecisionsImage) -> str:
    return image if isinstance(image, str) else f"data:{image.content_type};base64,{image.base64}"


def _image_asset(url: str) -> DecisionsAsset | None:
    try:
        return data_url_image_asset(url)
    except ValidationError:
        return None


def _with_native_images(
    request: DecisionsIRRequest, uses_assets: bool
) -> DecisionsIRRequest | UnsupportedDecisionsRequest:
    state: Final = request.input
    if not isinstance(state, DecisionsIRState) or not state.images:
        return request
    parts: Final = (state.state,) if isinstance(state.state, (str, Mapping)) else tuple(state.state)
    urls: Final = tuple(map(_image_url, state.images))
    if not uses_assets:
        image_parts: Final = tuple({"type": "image_url", "image_url": {"url": url}} for url in urls)
        return replace(request, input=DecisionsIRState(state=(*parts, *image_parts)))
    references: Final = (f"<image-{index}>" for index in count(1))
    available: Final = (ref for ref in references if ref not in request.assets)
    assets: Final = {ref: asset for ref, url in zip(available, urls) if (asset := _image_asset(url)) is not None}
    if len(assets) < len(urls) and not drops_unsupported_params(request.drop_params):
        return UnsupportedDecisionsRequest(reason="an image contains invalid base64 data")
    if not assets:
        return replace(request, input=replace(state, images=()))
    return replace(
        request,
        input=DecisionsIRState(state=(*parts, *assets)),
        assets=MappingProxyType({**request.assets, **assets}),
    )


class OpenCodeGoSystemOneConfig(BaseDecisionsConfig):
    accepts_explicit_refusals = True
    api_base_env = ("OPENCODE_GO_API_BASE",)
    supports_images = True

    def __init__(self, uses_assets: bool, supports_safety_identifier: bool) -> None:
        self.supports_safety_identifier = supports_safety_identifier
        self._uses_assets = uses_assets
        self.inlines_remote_images = uses_assets
        self.image_media_types = frozenset({"image/png", "image/jpeg", "image/jpg"}) if uses_assets else None

    def get_default_api_base(self) -> str:
        return "https://opencode.ai/inference/go/systemone/v1"

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return go_api_key(api_key)

    def get_complete_url(self, api_base: str, model: str) -> str:
        return go_decisions_url(api_base, "systemone")

    def supports_assets(self, headers: Mapping[str, str]) -> bool:
        return self._uses_assets

    def transform_decisions_request(
        self, model: str, request: DecisionsIRRequest, custom_llm_provider: str
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        native: Final = _with_native_images(request, self._uses_assets)
        if isinstance(native, UnsupportedDecisionsRequest):
            return native
        body: Final = ir_to_systemone_request(model, native)
        return body if native.safety_identifier is None else {**body, "safety_identifier": native.safety_identifier}

    def provider_reported_cost(self, response: DecisionsIRResponse) -> float | None:
        return None if response.usage is None else go_reported_cost(response.usage.extra)
