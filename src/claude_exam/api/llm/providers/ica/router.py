from fastapi import APIRouter, Depends, Response

from claude_exam.api.core.dependencies import SettingsDep
from claude_exam.api.core.security import require_api_key
from claude_exam.api.llm.errors import NoAssistant
from claude_exam.api.llm.providers.ica import health as ica_health
from claude_exam.api.llm.providers.ica.dependencies import IcaClientDep
from claude_exam.api.llm.providers.ica.schemas import (
    IcaAgentList,
    IcaAssistant,
    IcaChatRequest,
    IcaChatResponse,
    IcaHealth,
)

# Study/admin routes: they need the API key when one is configured. They use the raw
# ICA client (assistants and agents exist only there; 503 `provider_not_ica` otherwise).
router = APIRouter(prefix="/ica", tags=["ica"], dependencies=[Depends(require_api_key)])


@router.get(
    "/health",
    responses={503: {"model": IcaHealth, "description": "ICA did not answer with the key"}},
)
async def health(ica: IcaClientDep, response: Response) -> IcaHealth:
    """Whether ICA answers with the configured key: one call that asks no model. 200 when
    it does, 503 with the same body when not (`status` says why: `key_rejected`,
    `rate_limited`, `timeout`, `unreachable`, `error`)."""
    result = await ica_health.check(ica)
    if not result.ok:
        response.status_code = 503
    return result


@router.get("/assistants")
async def list_assistants(ica: IcaClientDep) -> list[IcaAssistant]:
    return [
        IcaAssistant(id=a["id"], name=a.get("name", ""), model=a.get("model"))
        for a in await ica.list_assistants()
    ]


@router.get("/agents")
async def list_agents(ica: IcaClientDep) -> IcaAgentList:
    return IcaAgentList(items=await ica.list_agents())


@router.post("/chat")
async def chat(body: IcaChatRequest, ica: IcaClientDep, settings: SettingsDep) -> IcaChatResponse:
    """One prompt to an ICA assistant (`body.assistant`, else `ICA_ASSISTANT`; 400
    `no_assistant` without either)."""
    assistant = body.assistant or settings.ica_assistant
    if not assistant:
        raise NoAssistant()
    reply = await ica.ask_assistant(assistant, body.prompt, body.max_tokens)
    return IcaChatResponse(
        reply=reply.text,
        finish_reason=reply.finish_reason,
        total_tokens=reply.total_tokens,
        assistant_id=reply.model_id,
    )
