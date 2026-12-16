"""The canonical Claude entities: one key and one icon for each recurring Claude thing.

Each question's decomposition names its entities in the question's own words and a
model picks their icons question by question, so the same Claude thing came out under
several icons ("CLAUDE.md" as a file, a repository or a rule; a PreToolUse hook as a
hook, a check or a filter). `compose.py` looks every cast member up here by name: a
match keeps the question's wording and takes the registry's icon and `key` (the cast
member's `entity`), so the game draws one Claude thing the same way everywhere.

Scope: an entry is a Claude, Claude API, Claude Code, Agent SDK or MCP thing that comes
up in at least three questions and means the same thing in all of them. Scenario
actors and objects ("support agent", "refund policy") keep the model's pick, and so do
role names ("web search subagent"), whose icons tell several subagents of one question
apart.

Matching is by whole name only, after `text.normalize`: an entity's own aliases are
written by the model and too noisy ("Support Agent" lists "Claude Agent SDK"). Every
spelling to match is listed, plurals included. Things a question can set side by side
(the CLAUDE.md levels, PreToolUse and PostToolUse, the permission modes, the built-in
tools, the model tiers) get different icons, so a card's components stay apart.
"""

from typing import NamedTuple

from claude_exam.api.icon_catalog import ICON_KEYS, KEY_PATTERN
from claude_exam.api.text import normalize


class EntityDef(NamedTuple):
    key: str
    name: str
    # The decomposition type it usually has (`schemas.decomposition.DecompEntityType`).
    type: str
    icon: str
    # Every other name it goes by, matched whole after `text.normalize`.
    aliases: tuple[str, ...]


ENTITIES: tuple[EntityDef, ...] = (
    # --- Claude Code ---
    EntityDef("claude-code", "Claude Code", "system", "terminal", ("claude code", "claude code cli", "claude cli",)),
    EntityDef("claude-md-project", "Project CLAUDE.md", "artifact", "file", ("claude.md", "project claude.md", "root claude.md", "project root claude.md", "shared claude.md", "claude.md file", "project-level claude.md", "repository claude.md", "repo claude.md", "root-level claude.md", "./claude.md", "project memory", "project memory file",)),
    EntityDef("claude-md-user", "User CLAUDE.md", "artifact", "user-file", ("user claude.md", "user-level claude.md", "personal claude.md", "~/.claude/claude.md", "global claude.md", "user memory", "user memory file", "personal memory file",)),
    EntityDef("claude-md-local", "CLAUDE.local.md", "artifact", "private-file", ("claude.local.md", "local claude.md", "claude.local.md file",)),
    EntityDef("claude-md-directory", "Directory CLAUDE.md", "artifact", "folder", ("directory claude.md", "directory-level claude.md", "per-directory claude.md", "subdirectory claude.md", "directory claude.md files", "nested claude.md", "subdirectory claude.md file",)),
    EntityDef("claude-md-managed", "Managed CLAUDE.md", "artifact", "organization", ("managed claude.md", "managed policy claude.md", "enterprise claude.md",)),
    EntityDef("rules-file", "Path-scoped rules file", "artifact", "rule", ("path-scoped rule file", "path-scoped rules file", "rules file", "rules files", "rule file", ".claude/rules", ".claude/rules file", "path-specific rule file", "path-scoped rule", "path-scoped rules",)),
    EntityDef("hook-pre-tool-use", "PreToolUse hook", "system", "before-tool", ("pretooluse hook", "pretooluse", "pretooluse hooks", "pre-tool-use hook",)),
    EntityDef("hook-post-tool-use", "PostToolUse hook", "system", "after-tool", ("posttooluse hook", "posttooluse", "posttooluse hooks", "post-tool-use hook",)),
    EntityDef("hook-stop", "Stop hook", "system", "stop", ("stop hook",)),
    EntityDef("hook-session-start", "SessionStart hook", "system", "hook", ("sessionstart hook",)),
    EntityDef("hook-user-prompt-submit", "UserPromptSubmit hook", "system", "prompt", ("userpromptsubmit hook",)),
    EntityDef("hook-subagent-stop", "SubagentStop hook", "system", "hook", ("subagentstop hook",)),
    EntityDef("hook", "Hook", "system", "hook", ("hook", "hooks", "precompact hook", "sessionend hook", "notification hook",)),
    EntityDef("plan-mode", "Plan mode", "concept", "plan", ("plan mode",)),
    EntityDef("accept-edits-mode", "acceptEdits mode", "concept", "write", ("acceptedits mode", "accept edits mode", "acceptedits",)),
    EntityDef("dont-ask-mode", "dontAsk mode", "concept", "stop", ("dontask mode", "dontask",)),
    EntityDef("bypass-permissions-mode", "bypassPermissions mode", "concept", "unlocked", ("bypasspermissions mode", "bypasspermissions",)),
    EntityDef("default-permission-mode", "default permission mode", "concept", "settings", ("default permission mode", "default mode",)),
    EntityDef("auto-mode", "auto mode", "concept", "mode", ("auto mode",)),
    EntityDef("compact-command", "/compact", "system", "compress", ("/compact", "compact command", "/compact command",)),
    EntityDef("clear-command", "/clear", "system", "reset", ("/clear", "/clear command", "clear command",)),
    EntityDef("memory-command", "/memory", "system", "command", ("/memory", "/memory command",)),
    EntityDef("compaction", "Context compaction", "concept", "compress", ("compaction", "context compaction", "automatic compaction", "auto-compaction", "server-side compaction", "conversation compaction", "session compaction", "auto compaction",)),
    EntityDef("continue-flag", "--continue", "concept", "cli-flag", ("claude --continue", "--continue", "continue flag",)),
    EntityDef("resume-session", "Resume a session", "concept", "session", ("claude --resume", "--resume", "/resume", "resume flag", "resume command",)),
    EntityDef("fork-session", "Fork a session", "concept", "split", ("fork_session", "session fork", "forked session",)),
    EntityDef("skill", "Skill", "artifact", "plugin", ("skill", "skills", "project skill", "project skills", "custom skill", "agent skill", "agent skills",)),
    EntityDef("skill-personal", "Personal skill", "artifact", "person", ("personal skill", "user skill", "personal skills",)),
    EntityDef("skill-frontmatter", "SKILL.md frontmatter", "concept", "tags", ("skill frontmatter", "skill.md frontmatter",)),
    EntityDef("slash-command", "Slash command", "artifact", "command", ("slash command", "slash commands", "custom slash command", "custom slash commands",)),
    EntityDef("settings-project", "Project settings", "artifact", "config-file", ("project settings", "project settings file", "project settings.json", ".claude/settings.json", "claude/settings.json", "settings.json", "shared settings", "repository settings", "repo settings file",)),
    EntityDef("settings-user", "User settings", "artifact", "settings", ("user settings", "user settings file", "user settings.json", "personal settings", "personal user settings", "user settings files",)),
    EntityDef("settings-local", "Local settings", "artifact", "scope", ("local settings", "local settings file", "settings.local.json", "repo settings.local.json",)),
    EntityDef("settings-managed", "Managed settings", "artifact", "policy", ("managed settings", "managed settings file",)),
    EntityDef("allowed-tools", "allowedTools", "concept", "permission", ("allowedtools", "allowed_tools", "allowedtools setting", "allowedtools rule", "allowed tools",)),
    EntityDef("disallowed-tools", "disallowedTools", "concept", "stop", ("disallowedtools", "disallowed_tools", "disallowed tools",)),
    EntityDef("github-action", "Claude Code GitHub Action", "system", "workflow", ("github action", "github actions", "claude code action", "claude code github action",)),
    # --- Agent SDK and agents ---
    EntityDef("claude-agent-sdk", "Claude Agent SDK", "system", "sdk", ("claude agent sdk", "agent sdk",)),
    EntityDef("agent-definition", "AgentDefinition", "artifact", "schema", ("agentdefinition", "agent definition",)),
    EntityDef("client-sdk", "Anthropic client SDK", "system", "code", ("python sdk", "typescript sdk", "anthropic sdk", "anthropic python client sdk", "anthropic python sdk",)),
    EntityDef("managed-agents", "Claude Managed Agents", "external_service", "cloud", ("claude managed agents", "managed agents",)),
    EntityDef("subagent", "Subagent", "actor", "subagent", ("subagent", "subagents", "parallel subagents", "specialized subagents", "standard subagent",)),
    EntityDef("explore-subagent", "Explore subagent", "actor", "inspect", ("explore subagent",)),
    EntityDef("coordinator", "Coordinator", "actor", "coordinator", ("coordinator", "coordinator agent", "orchestrator", "orchestrator agent", "lead agent",)),
    EntityDef("main-agent", "Main agent", "actor", "main-agent", ("main agent",)),
    EntityDef("agent-tool", "Agent tool", "system", "delegate", ("agent tool", "task tool",)),
    EntityDef("bash-tool", "Bash tool", "system", "shell", ("bash", "bash tool",)),
    EntityDef("read-tool", "Read tool", "system", "read", ("read", "read tool",)),
    EntityDef("write-tool", "Write tool", "system", "new-file", ("write", "write tool",)),
    EntityDef("edit-tool", "Edit tool", "system", "edit-file", ("edit", "edit tool",)),
    EntityDef("grep-tool", "Grep tool", "system", "search", ("grep", "grep tool",)),
    EntityDef("glob-tool", "Glob tool", "system", "filter", ("glob", "glob tool",)),
    EntityDef("web-search-tool", "Web search tool", "system", "web", ("web search tool", "websearch tool", "websearch",)),
    EntityDef("web-fetch-tool", "Web fetch tool", "system", "download", ("web fetch tool", "webfetch tool", "webfetch",)),
    EntityDef("code-execution-tool", "Code execution tool", "system", "container", ("code execution tool", "code execution", "code execution container",)),
    EntityDef("memory-tool", "Memory tool", "system", "memory", ("memory tool",)),
    EntityDef("tool-search-tool", "Tool search tool", "system", "inspect", ("tool search", "tool search tool",)),
    # --- MCP ---
    EntityDef("mcp-server", "MCP server", "system", "server", ("mcp server", "mcp servers", "custom mcp server", "third-party mcp server", "shared mcp server",)),
    EntityDef("mcp-server-local", "Local MCP server", "system", "compute", ("local mcp server", "local stdio mcp server", "stdio mcp server",)),
    EntityDef("mcp-server-remote", "Remote MCP server", "external_service", "cloud", ("remote mcp server", "remote http mcp server", "remote mcp servers",)),
    EntityDef("mcp-tool", "MCP tool", "system", "tool", ("mcp tool", "mcp tools", "custom mcp tools", "mcp backend tools", "backend mcp tools",)),
    EntityDef("mcp-resource", "MCP resource", "artifact", "source", ("mcp resource", "mcp resources",)),
    EntityDef("mcp-prompt", "MCP prompt", "artifact", "prompt", ("mcp prompt", "mcp prompts", "mcp prompt template",)),
    EntityDef("mcp-config", ".mcp.json", "artifact", "config-file", (".mcp.json", "mcp.json", "project .mcp.json", "project mcp file",)),
    EntityDef("mcp-connector", "MCP connector", "system", "protocol", ("mcp connector",)),
    EntityDef("stdio-transport", "stdio transport", "concept", "transfer", ("stdio transport", "stdio",)),
    # --- Claude API ---
    EntityDef("messages-api", "Messages API", "external_service", "api", ("messages api", "claude api", "anthropic api", "claude api endpoint", "messages api call",)),
    EntityDef("message-batches-api", "Message Batches API", "external_service", "batch", ("message batches api", "message batches", "batch api", "batches api",)),
    EntityDef("message-batch", "A message batch", "object", "task", ("message batch", "message batches job",)),
    EntityDef("files-api", "Files API", "external_service", "upload", ("files api",)),
    EntityDef("token-counting", "Token counting endpoint", "external_service", "calculation", ("token counting endpoint", "token counting api", "count_tokens endpoint", "token counting",)),
    EntityDef("prompt-caching", "Prompt caching", "concept", "cache", ("prompt caching", "prompt cache", "caching",)),
    EntityDef("automatic-caching", "Automatic caching", "concept", "cache", ("automatic caching", "top-level cache_control",)),
    EntityDef("cache-breakpoint", "Cache breakpoint", "concept", "bookmark", ("cache breakpoint", "cache breakpoints", "cache_control breakpoint", "cache control", "cache_control", "cache marker",)),
    EntityDef("cache-ttl", "Cache lifetime", "concept", "timer", ("cache lifetime", "one-hour cache lifetime", "one-hour cache duration", "cache ttl",)),
    EntityDef("max-tokens", "max_tokens", "concept", "token-budget", ("max_tokens", "max_tokens limit", "max_tokens setting", "max_tokens cap", "output token limit", "output-token limit",)),
    EntityDef("stop-reason", "stop_reason", "concept", "stop", ("stop_reason", "stop reason",)),
    EntityDef("tool-choice", "tool_choice", "concept", "route", ("tool_choice", "tool_choice setting", "tool choice", "tool choice setting", "forced tool choice", "named tool choice",)),
    EntityDef("disable-parallel-tool-use", "disable_parallel_tool_use", "concept", "feature-flag", ("disable_parallel_tool_use",)),
    EntityDef("temperature", "temperature", "concept", "parameter", ("temperature", "temperature setting", "sampling temperature",)),
    EntityDef("effort", "Effort", "concept", "effort", ("effort setting", "effort level", "effort parameter", "effort field", "model effort level", "effort",)),
    EntityDef("extended-thinking", "Extended thinking", "concept", "thinking", ("extended thinking", "manual extended thinking", "thinking budget", "manual thinking budget", "budget_tokens",)),
    EntityDef("adaptive-thinking", "Adaptive thinking", "concept", "thinking-adaptive", ("adaptive thinking",)),
    EntityDef("thinking-block", "Thinking block", "artifact", "thought", ("thinking block", "thinking blocks",)),
    EntityDef("thinking-display", "Thinking display", "concept", "settings", ("thinking display setting", "thinking display option", "thinking display",)),
    EntityDef("structured-outputs", "Structured outputs", "concept", "structured-output", ("structured outputs", "structured output", "output_config.format", "structured outputs format", "structured output format",)),
    EntityDef("json-schema", "JSON schema", "artifact", "schema", ("json schema", "json schemas",)),
    EntityDef("strict-tool-use", "Strict tool use", "concept", "validate", ("strict tool use", "strict setting", "strict mode", "strict tool", "strict tools", "strict", "strict tool setting",)),
    EntityDef("tool-description", "Tool description", "artifact", "documentation", ("tool description", "tool descriptions", "tool description field", "mcp tool descriptions",)),
    EntityDef("input-schema", "Tool input schema", "artifact", "schema", ("input schema", "tool input schema", "input_schema", "tool schema",)),
    EntityDef("tool-definitions", "Tool definitions", "artifact", "tool", ("tool definitions", "tool definition",)),
    EntityDef("tool-result", "tool_result", "artifact", "result", ("tool result", "tool results", "tool_result", "tool_result block", "tool_result blocks", "tool result block", "tool result blocks",)),
    EntityDef("tool-use-block", "tool_use block", "artifact", "function", ("tool_use block", "tool_use blocks", "tool use block", "tool use blocks",)),
    EntityDef("is-error", "is_error", "concept", "failure", ("is_error", "is_error flag", "is_error field", "iserror",)),
    EntityDef("citations", "Citations", "concept", "citation", ("citations", "citations feature", "citations setting",)),
    EntityDef("document-block", "Document block", "artifact", "source", ("document block", "document blocks",)),
    EntityDef("assistant-prefill", "Assistant prefill", "concept", "prompt", ("assistant prefill", "prefill", "prefilled assistant message",)),
    EntityDef("few-shot-examples", "Few-shot examples", "artifact", "example", ("few-shot examples", "few-shot example", "few-shot transcripts",)),
    EntityDef("xml-tags", "XML tags", "concept", "tags", ("xml tags", "xml tag",)),
    EntityDef("system-prompt", "System prompt", "artifact", "system-prompt", ("system prompt",)),
    EntityDef("context-window", "Context window", "concept", "context", ("context window",)),
    EntityDef("streaming", "Streaming", "concept", "transfer", ("streaming", "response streaming", "streamed response", "sse stream",)),
    EntityDef("api-key", "API key", "object", "credential", ("api key", "api keys", "anthropic api key", "claude api key",)),
    EntityDef("admin-api-key", "Admin API key", "object", "permission", ("admin api key",)),
    EntityDef("workspace", "Workspace", "concept", "folder", ("workspace", "workspaces",)),
    EntityDef("claude-console", "Claude Console", "external_service", "screen", ("console", "claude console",)),
    # --- Models ---
    EntityDef("claude", "Claude", "system", "model", ("claude", "claude model", "claude models",)),
    EntityDef("claude-opus", "Claude Opus", "system", "model-large", ("claude opus 5.5", "opus 5.5", "claude opus", "opus",)),
    EntityDef("claude-sonnet", "Claude Sonnet", "system", "model", ("claude sonnet 5.5", "sonnet 5.5", "claude sonnet", "sonnet",)),
    EntityDef("claude-haiku", "Claude Haiku", "system", "model-small", ("claude haiku 5.5", "haiku 5.5", "claude haiku", "haiku",)),
    EntityDef("claude-legacy-model", "Older Claude model", "system", "legacy", ("claude sonnet 4.5", "claude sonnet 4.6", "sonnet 4.6", "sonnet 4.5", "claude haiku 4.5", "claude opus 5",)),
)


def _index() -> dict[str, EntityDef]:
    index: dict[str, EntityDef] = {}
    for entity in ENTITIES:
        for spelling in (entity.name, *entity.aliases):
            name = normalize(spelling)
            if index.get(name, entity) is not entity:
                raise ValueError(f"{spelling!r} names both {index[name].key} and {entity.key}")
            index[name] = entity
    return index


_BY_NAME = _index()

assert len({e.key for e in ENTITIES}) == len(ENTITIES), "entity keys must be unique"
assert all(KEY_PATTERN.match(e.key) for e in ENTITIES), "entity keys are kebab-case"
assert all(e.icon in ICON_KEYS for e in ENTITIES), "entity icons come from the icon catalog"


def match(name: str) -> EntityDef | None:
    """The canonical entity `name` is a spelling of (None when it is none)."""
    return _BY_NAME.get(normalize(name))
