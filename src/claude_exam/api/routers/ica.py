from fastapi import APIRouter, Depends

from claude_exam.api.dependencies import IcaClientDep, SettingsDep
from claude_exam.api.llm.errors import NoAssistant
from claude_exam.api.schemas.ica import (
    IcaAgentList,
    IcaAssistant,
    IcaChatRequest,
    IcaChatResponse,
)
from claude_exam.api.security import require_api_key

# Study/admin routes: they need the API key when one is configured. They use the raw
# ICA client (assistants and agents exist only there; 503 `provider_not_ica` otherwise).
router = APIRouter(
    prefix="/ica", tags=["ica"], dependencies=[Depends(require_api_key)]
)


@router.get("/assistants")
async def list_assistants(ica: IcaClientDep) -> list[IcaAssistant]:
    return [
        IcaAssistant(
            id=a["id"], name=a.get("name", ""), model=a.get("model")
        )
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
