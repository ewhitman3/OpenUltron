"""UltronSystem — the fully wired system dataclass."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ultron.core.config import UltronConfig
from ultron.core.events import EventBus
from ultron.core.types import Message, Role, ToolCall
from ultron.engine._stubs import InferenceEngine
from ultron.system.bundles import (
    AgentRuntime,
    Observability,
    Scheduling,
    SecurityContext,
)
from ultron.tools._stubs import BaseTool, ToolExecutor

if TYPE_CHECKING:
    from ultron.agents._stubs import BaseAgent
    from ultron.agents.executor import AgentExecutor
    from ultron.agents.manager import AgentManager
    from ultron.agents.scheduler import AgentScheduler
    from ultron.channels._stubs import BaseChannel
    from ultron.channels.voice_character_store import VoiceCharacterStore
    from ultron.learning._stubs import RouterPolicy
    from ultron.learning.learning_orchestrator import LearningOrchestrator
    from ultron.mcp.client import MCPClient
    from ultron.mcp.server import MCPServer
    from ultron.operators.manager import OperatorManager
    from ultron.sandbox.runner import ContainerRunner
    from ultron.scheduler.scheduler import TaskScheduler
    from ultron.scheduler.store import SchedulerStore
    from ultron.security.audit import AuditLogger
    from ultron.security.boundary import BoundaryGuard
    from ultron.security.capabilities import CapabilityPolicy
    from ultron.sessions.session import SessionStore
    from ultron.skills.manager import SkillManager
    from ultron.speech._stubs import SpeechBackend
    from ultron.system.orchestrator import QueryOrchestrator
    from ultron.telemetry.gpu_monitor import GpuMonitor
    from ultron.telemetry.store import TelemetryStore
    from ultron.tools.storage._stubs import MemoryBackend
    from ultron.traces.collector import TraceCollector
    from ultron.traces.store import TraceStore
    from ultron.workflow.engine import WorkflowEngine

logger = logging.getLogger(__name__)


@dataclass
class UltronSystem:
    """Fully wired system -- the single source of truth for primitive composition."""

    config: UltronConfig
    bus: EventBus
    engine: InferenceEngine
    engine_key: str
    model: str
    agent: Optional[BaseAgent] = None
    agent_name: str = ""
    tools: List[BaseTool] = field(default_factory=list)
    tool_executor: Optional[ToolExecutor] = None
    memory_backend: Optional[MemoryBackend] = None
    channel_backend: Optional[BaseChannel] = None
    router: Optional[RouterPolicy] = None
    mcp_server: Optional[MCPServer] = None
    telemetry_store: Optional[TelemetryStore] = None
    trace_store: Optional[TraceStore] = None
    trace_collector: Optional[TraceCollector] = None
    gpu_monitor: Optional[GpuMonitor] = None
    scheduler_store: Optional[SchedulerStore] = None
    scheduler: Optional[TaskScheduler] = None
    container_runner: Optional[ContainerRunner] = None
    workflow_engine: Optional[WorkflowEngine] = None
    session_store: Optional[SessionStore] = None
    capability_policy: Optional[CapabilityPolicy] = None
    audit_logger: Optional[AuditLogger] = None
    boundary_guard: Optional[BoundaryGuard] = None
    operator_manager: Optional[OperatorManager] = None
    agent_manager: Optional[AgentManager] = None
    agent_scheduler: Optional[AgentScheduler] = None
    agent_executor: Optional[AgentExecutor] = None
    speech_backend: Optional[SpeechBackend] = None
    skill_manager: Optional[SkillManager] = None
    _learning_orchestrator: Optional[LearningOrchestrator] = None
    _mcp_clients: List[MCPClient] = field(default_factory=list)
    # Keep newly added fields after every pre-existing positional field so
    # older positional UltronSystem(...) calls retain their original meaning.
    mcp_tools: List[BaseTool] = field(default_factory=list)
    rate_limiter: Optional[Any] = None
    # Shared per-chat active-character store for the /persona command
    # (Task 7) and the Telegram wiring that also needs to read it (Task 8).
    # Lazily constructed in wire_channel(); reach it via this attribute
    # rather than constructing a second VoiceCharacterStore instance.
    voice_character_store: Optional[VoiceCharacterStore] = None

    @property
    def security(self) -> SecurityContext:
        return SecurityContext(
            capability_policy=self.capability_policy,
            audit_logger=self.audit_logger,
            boundary_guard=self.boundary_guard,
            rate_limiter=self.rate_limiter,
        )

    @property
    def observability(self) -> Observability:
        return Observability(
            telemetry_store=self.telemetry_store,
            trace_store=self.trace_store,
            trace_collector=self.trace_collector,
            gpu_monitor=self.gpu_monitor,
        )

    @property
    def agents(self) -> AgentRuntime:
        return AgentRuntime(
            agent=self.agent,
            agent_name=self.agent_name,
            manager=self.agent_manager,
            scheduler=self.agent_scheduler,
            executor=self.agent_executor,
        )

    @property
    def scheduling(self) -> Scheduling:
        return Scheduling(
            store=self.scheduler_store,
            runner=self.scheduler,
        )

    def _get_orchestrator(self) -> QueryOrchestrator:
        orch = self.__dict__.get("_orchestrator")
        if orch is None:
            from ultron.system.orchestrator import QueryOrchestrator

            orch = QueryOrchestrator(self)
            self.__dict__["_orchestrator"] = orch
        return orch

    def ask(
        self,
        query: str,
        *,
        context: bool = True,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        agent: Optional[str] = None,
        tools: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        operator_id: Optional[str] = None,
        prior_messages: Optional[List[Message]] = None,
        chat_persona_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._get_orchestrator().ask(
            query,
            context=context,
            temperature=temperature,
            max_tokens=max_tokens,
            agent=agent,
            tools=tools,
            system_prompt=system_prompt,
            operator_id=operator_id,
            prior_messages=prior_messages,
            chat_persona_prompt=chat_persona_prompt,
        )

    def _detect_agent_intent(self, query: str) -> Optional[str]:
        return self._get_orchestrator()._detect_agent_intent(query)

    def _build_tools(self, tool_names: List[str]) -> List[BaseTool]:
        return self._get_orchestrator()._build_tools(tool_names)

    def _run_agent(
        self,
        query,
        messages,
        agent_name,
        tool_names,
        temperature,
        max_tokens,
        *,
        system_prompt=None,
        operator_id=None,
        prior_messages=None,
    ) -> Dict[str, Any]:
        return self._get_orchestrator()._run_agent(
            query,
            messages,
            agent_name,
            tool_names,
            temperature,
            max_tokens,
            system_prompt=system_prompt,
            operator_id=operator_id,
            prior_messages=prior_messages,
        )

    def wire_channel(self, channel_bridge: Any) -> None:
        """Register a message handler on *channel_bridge* that routes every
        incoming message through this system (agent or engine) and replies.

        Sessions are isolated per ``"<channel>:<conversation_id>"`` key so
        each chat retains its own history.

        Parameters
        ----------
        channel_bridge:
            A connected :class:`~openjarvis.channels._stubs.BaseChannel`
            instance whose ``on_message`` method accepts a callable.
        """
        from ultron.channels.character_prompts import (
            CHARACTER_PROMPTS,
            FALLBACK_CHARACTERS,
            RILEY_FLAVOR_SUFFIX,
            ULTRON_AGENT_TOOL_RULES,
            fetch_valid_characters,
            with_tool_routing_rules,
        )
        from ultron.channels.voice_character_store import VoiceCharacterStore
        from ultron.core.config import JARVIS_MAC_BASE_URL
        from ultron.core.paths import get_config_dir
        from ultron.core.types import Message
        from ultron.prompt.builder import SystemPromptBuilder
        from ultron.sessions.session import SessionStore

        if self.session_store is None:
            from pathlib import Path

            self.session_store = SessionStore(
                db_path=Path(self.config.sessions.db_path).expanduser(),
                max_age_hours=self.config.sessions.max_age_hours,
                consolidation_threshold=self.config.sessions.consolidation_threshold,
            )

        if self.voice_character_store is None:
            self.voice_character_store = VoiceCharacterStore(
                db_path=str(get_config_dir() / "voice_characters.db")
            )

        # Give the channel backend the SAME store instance (Task 8's
        # Mac-voice wiring in TelegramChannel._send_voice reads it) rather
        # than letting it default-construct its own, independent store.
        if hasattr(channel_bridge, "_character_store"):
            channel_bridge._character_store = self.voice_character_store

        _system = self  # capture for closure

        # Characters with no tool access at all: always plain chat for every
        # message in a chat where one of these is active, regardless of
        # message content or the global agent_name setting. riley/ultron
        # keep full tool access, same as vanilla Riley (handled below).
        FLAVOR_ONLY_CHARACTERS = {"rocky", "yoda"}

        def _on_channel_message(cm) -> None:
            content = cm.content.strip()
            tokens = content.split()
            # Match the first whitespace-separated token exactly (so
            # "/personas" is never mistaken for this command), and strip a
            # Telegram "@BotName" command suffix if present.
            command = tokens[0].split("@", 1)[0].lower() if tokens else ""
            if command == "/persona":
                requested = tokens[1].strip().lower() if len(tokens) > 1 else ""
                valid_characters = (
                    fetch_valid_characters(JARVIS_MAC_BASE_URL) or FALLBACK_CHARACTERS
                )
                if requested not in valid_characters:
                    channel_bridge.send(
                        cm.conversation_id,
                        "Unknown persona '{}'. Valid options: {}.".format(
                            requested, ", ".join(sorted(valid_characters))
                        ),
                        conversation_id=getattr(cm, "message_id", ""),
                    )
                else:
                    _system.voice_character_store.set(
                        cm.channel, cm.conversation_id, requested
                    )
                    channel_bridge.send(
                        cm.conversation_id,
                        f"Switched to {requested}.",
                        conversation_id=getattr(cm, "message_id", ""),
                    )
                return

            session_key = f"{cm.channel}:{cm.conversation_id}"
            session = _system.session_store.get_or_create(
                session_key,
                channel=cm.channel,
                channel_user_id=cm.sender,
            )

            # Replay history faithfully: a turn where the agent genuinely
            # called a tool must show up as an actual tool-calling exchange
            # (assistant+tool_calls, tool result, final assistant text), not
            # flattened to one plain text message. Otherwise every historical
            # turn looks identical regardless of what really happened, and a
            # long conversation accumulates false "the assistant never calls
            # tools here" precedent -- the mechanism behind a hallucinated
            # completion claim reinforcing itself turn after turn.
            prior_msgs: List[Message] = []
            for sm in session.messages:
                try:
                    role = Role(sm.role)
                except ValueError:
                    role = Role.USER

                tool_results = (sm.metadata or {}).get("tool_results") or []
                if role == Role.ASSISTANT and tool_results:
                    tool_calls = [
                        ToolCall(
                            id=f"hist_{i}",
                            name=tr.get("tool_name", ""),
                            arguments=json.dumps(tr.get("arguments", {})),
                        )
                        for i, tr in enumerate(tool_results)
                    ]
                    prior_msgs.append(
                        Message(role=Role.ASSISTANT, content="", tool_calls=tool_calls)
                    )
                    for tc, tr in zip(tool_calls, tool_results):
                        prior_msgs.append(
                            Message(
                                role=Role.TOOL,
                                content=tr.get("content", ""),
                                tool_call_id=tc.id,
                                name=tc.name,
                            )
                        )
                    prior_msgs.append(Message(role=Role.ASSISTANT, content=sm.content))
                else:
                    prior_msgs.append(Message(role=role, content=sm.content))

            active_character = _system.voice_character_store.get(
                cm.channel, cm.conversation_id
            )

            reply = ""
            result: Optional[Dict[str, Any]] = None
            try:
                if active_character in FLAVOR_ONLY_CHARACTERS:
                    # rocky/yoda have no tool access at all -- always plain
                    # chat, regardless of agent_name or message content.
                    # agent="none" is required here: ask()'s own fallback
                    # (`use_agent = agent or s.agent_name`) would otherwise
                    # silently route through the full-tool agent anyway
                    # whenever agent_name is globally set, ignoring
                    # chat_persona_prompt entirely.
                    result = _system.ask(
                        cm.content,
                        context=False,
                        agent="none",
                        prior_messages=prior_msgs,
                        chat_persona_prompt=CHARACTER_PROMPTS[active_character],
                    )
                    reply = result.get("content", "")
                elif _system.agent_name and _system.agent_name != "none":
                    # Riley (explicit or default/unset) and Ultron: full tool
                    # access, same as today -- only the system prompt used
                    # for the agent call differs, built fresh each turn so
                    # SOUL.md/MEMORY.md/USER.md still reach the model exactly
                    # as they do for vanilla Riley.
                    system_prompt = None
                    if active_character == "riley":
                        system_prompt = SystemPromptBuilder(
                            agent_template=(
                                with_tool_routing_rules(
                                    _system.config.agent.default_system_prompt
                                )
                                + RILEY_FLAVOR_SUFFIX
                            ),
                            memory_files_config=_system.config.memory_files,
                            system_prompt_config=_system.config.system_prompt,
                        ).build()
                    elif active_character == "ultron":
                        system_prompt = SystemPromptBuilder(
                            agent_template=(
                                CHARACTER_PROMPTS["ultron"]
                                + "\n\n"
                                + ULTRON_AGENT_TOOL_RULES
                            ),
                            memory_files_config=_system.config.memory_files,
                            system_prompt_config=_system.config.system_prompt,
                        ).build()
                    # else: active_character is None/"" -- system_prompt
                    # stays None, identical to today's behavior for a chat
                    # that never set a persona.
                    result = _system.ask(
                        cm.content,
                        context=False,
                        agent=_system.agent_name,
                        prior_messages=prior_msgs,
                        system_prompt=system_prompt,
                    )
                    reply = result.get("content", "")
                else:
                    # Agent routing globally disabled (not the live
                    # production config, but preserve graceful behavior if
                    # it's ever set this way): nobody gets tools in this
                    # branch, same as before this fix existed.
                    chat_persona_prompt: Optional[str] = None
                    if active_character == "riley":
                        chat_persona_prompt = (
                            _system.config.agent.default_system_prompt
                            + RILEY_FLAVOR_SUFFIX
                        )
                    elif active_character == "ultron":
                        # No tool-rules text here -- this branch has no
                        # tool access at all, so ULTRON_AGENT_TOOL_RULES
                        # (which claims real tool access) would be
                        # misleading, same risk this fix exists to avoid.
                        chat_persona_prompt = CHARACTER_PROMPTS["ultron"]
                    result = _system.ask(
                        cm.content,
                        context=False,
                        prior_messages=prior_msgs,
                        chat_persona_prompt=chat_persona_prompt,
                    )
                    reply = result.get("content", "")
            except Exception:
                logger.exception("Channel message handler error")
                reply = "Sorry, I encountered an error processing your message."

            tool_results = (result or {}).get("tool_results", [])

            try:
                _system.session_store.save_message(
                    session.session_id,
                    "user",
                    cm.content,
                    channel=cm.channel,
                )
                _system.session_store.save_message(
                    session.session_id,
                    "assistant",
                    reply,
                    channel=cm.channel,
                    metadata={"tool_results": tool_results},
                )
            except Exception:
                logger.debug("Session save error", exc_info=True)

            if reply:
                try:
                    # Canonical channel send contract (see BaseChannel.send):
                    # the first positional arg is the DESTINATION id, and the
                    # `conversation_id=` kwarg is the inbound message id used as
                    # a reply/thread reference.  ``cm.conversation_id`` holds the
                    # real per-adapter destination (Discord/Slack channel id,
                    # Telegram chat id, ...) while ``cm.channel`` is only the
                    # channel TYPE label ("discord", "telegram", ...).  Passing
                    # the type label as the destination produced HTTP 400s
                    # (#515) and using the channel id as a reply reference
                    # produced MESSAGE_REFERENCE_UNKNOWN_MESSAGE (#516).
                    channel_bridge.send(
                        cm.conversation_id,
                        reply,
                        conversation_id=getattr(cm, "message_id", ""),
                    )
                except Exception:
                    logger.exception("Channel send error")

        channel_bridge.on_message(_on_channel_message)

    def _close_mcp_clients(self) -> None:
        """Close all persistent MCP client connections."""
        for client in self._mcp_clients:
            try:
                client.close()
            except Exception:
                logger.debug("Error closing MCP client", exc_info=True)

    def close(self) -> None:
        """Release resources."""
        if self.scheduler and hasattr(self.scheduler, "stop"):
            self.scheduler.stop()
        for resource in (
            self.scheduler_store,
            self.engine,
            self.gpu_monitor,
            self.telemetry_store,
            self.trace_store,
            self.memory_backend,
            self.session_store,
            self.channel_backend,
            self.workflow_engine,
            self.container_runner,
        ):
            if resource and hasattr(resource, "close"):
                resource.close()
        if self.agent_manager is not None:
            self.agent_manager.close()
        if self.agent_scheduler is not None:
            self.agent_scheduler.stop()
        self._close_mcp_clients()

    def __enter__(self) -> UltronSystem:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


__all__ = ["UltronSystem"]
