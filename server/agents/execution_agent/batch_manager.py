"""Coordinate execution agents and batch their results for the interaction agent."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from .runtime import ExecutionAgentRuntime, ExecutionResult
from ...logging_config import logger
from ...services.execution.log_store import agent_slug
from ...observability import (
    content_if_enabled,
    error_fields,
    helper_labels,
    record_dispatch,
    record_turn_outcome,
    start_turn_work,
    traced_observation,
)


@dataclass
class PendingExecution:
    """Track a pending execution request."""

    request_id: str
    agent_name: str
    instructions: str
    batch_id: str
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class _BatchState:
    """Collect results for a single interaction-agent turn."""

    batch_id: str
    created_at: datetime = field(default_factory=datetime.now)
    pending: int = 0
    results: List[ExecutionResult] = field(default_factory=list)


class ExecutionBatchManager:
    """Run execution agents and deliver their combined outcome."""

    # Initialize batch manager with timeout and coordination state for execution agents
    def __init__(self, timeout_seconds: int = 90) -> None:
        self.timeout_seconds = timeout_seconds
        self._pending: Dict[str, PendingExecution] = {}
        self._batch_lock = asyncio.Lock()
        self._batch_state: Optional[_BatchState] = None

    # Run execution agent with timeout handling and batch coordination for interaction agent
    async def execute_agent(
        self,
        agent_name: str,
        instructions: str,
        request_id: Optional[str] = None,
        dispatch_info: Optional[Dict[str, Any]] = None,
        queued_at: Optional[float] = None,
        turn_id: Optional[str] = None,
    ) -> ExecutionResult:
        """Execute an agent asynchronously and buffer the result for batch dispatch.

        ``dispatch_info``, ``queued_at`` (a ``time.monotonic()`` value) and ``turn_id``
        (from ``start_turn_work``) are only traced.
        """

        queued_at = time.monotonic() if queued_at is None else queued_at
        turn_id = turn_id or start_turn_work()
        if not request_id:
            request_id = str(uuid.uuid4())

        batch_id = await self._register_pending_execution(agent_name, instructions, request_id)

        with traced_observation(
            name="execution.run",
            as_type="agent",
            input=content_if_enabled(instructions),
            metadata={
                "agent_name": agent_name,
                # Names with the same slug share one history file.
                "agent_slug": agent_slug(agent_name),
                "queue_wait_ms": round((time.monotonic() - queued_at) * 1000, 1),
                "batch_id": batch_id,
                "timeout_s": self.timeout_seconds,
                **(dispatch_info or {}),
            },
        ) as span:
            started = time.monotonic()
            runtime: Optional[ExecutionAgentRuntime] = None
            timed_out = False
            info = dispatch_info or {}
            labels = helper_labels.set(
                {"agent_name": agent_name, **{k: info[k] for k in ("prior_requests", "is_new_agent") if k in info}}
            )
            try:
                logger.info(f"[{agent_name}] Execution started")
                runtime = ExecutionAgentRuntime(agent_name=agent_name)
                result = await asyncio.wait_for(
                    runtime.execute(instructions),
                    timeout=self.timeout_seconds,
                )
                status = "SUCCESS" if result.success else "FAILED"
                logger.info(f"[{agent_name}] Execution finished: {status}")
            except asyncio.TimeoutError:
                timed_out = True
                logger.error(f"[{agent_name}] Execution timed out after {self.timeout_seconds}s")
                result = ExecutionResult(
                    agent_name=agent_name,
                    success=False,
                    response=f"Execution timed out after {self.timeout_seconds} seconds",
                    error="Timeout",
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception(f"[{agent_name}] Execution failed unexpectedly")
                result = ExecutionResult(
                    agent_name=agent_name,
                    success=False,
                    response=f"Execution failed: {exc}",
                    error=str(exc),
                )
            finally:
                self._pending.pop(request_id, None)
                helper_labels.reset(labels)  # the interaction agent runs next in this context

            span.update(
                output=content_if_enabled(result.response),
                metadata={
                    "iterations": runtime.llm_calls if runtime else 0,
                    "result_id": result.result_id,
                    "success": result.success,
                    "timed_out": timed_out,
                    "run_time_s": round(time.monotonic() - started, 3),
                    "tools_completed": runtime.tools_completed if runtime else 0,
                    "tools_executed": result.tools_executed or [],
                },
                **error_fields(result.error),
            )

        result.turn_id = turn_id
        record_turn_outcome([turn_id], "timed_out" if timed_out else "completed" if result.success else "failed")

        # Outside the execution span so delivery is its sibling, not its child.
        await self._complete_execution(batch_id, result, agent_name)
        return result

    # Add execution request to current batch or create new batch if none exists
    async def _register_pending_execution(
        self,
        agent_name: str,
        instructions: str,
        request_id: str,
    ) -> str:
        """Attach a new execution to the active batch, opening one when required."""

        async with self._batch_lock:
            if self._batch_state is None:
                batch_id = str(uuid.uuid4())
                self._batch_state = _BatchState(batch_id=batch_id)
            else:
                batch_id = self._batch_state.batch_id

            self._batch_state.pending += 1
            self._pending[request_id] = PendingExecution(
                request_id=request_id,
                agent_name=agent_name,
                instructions=instructions,
                batch_id=batch_id,
            )

            return batch_id

    # Store execution result and send combined batch to interaction agent when complete
    async def _complete_execution(
        self,
        batch_id: str,
        result: ExecutionResult,
        agent_name: str,
    ) -> None:
        """Record the execution result and dispatch when the batch drains."""

        dispatch_payload: Optional[str] = None
        result_ids: List[str] = []
        turn_ids: List[Optional[str]] = []

        async with self._batch_lock:
            state = self._batch_state
            if state is None or state.batch_id != batch_id:
                logger.warning(f"[{agent_name}] Dropping result for unknown batch")
                return

            state.results.append(result)
            state.pending -= 1

            if state.pending == 0:
                dispatch_payload = self._format_batch_payload(state.results)
                agent_names = [entry.agent_name for entry in state.results]
                result_ids = [entry.result_id for entry in state.results]
                turn_ids = [entry.turn_id for entry in state.results]
                logger.info(f"Execution batch completed: {', '.join(agent_names)}")
                self._batch_state = None

        if dispatch_payload:
            with traced_observation(
                name="deliver-results",
                as_type="span",
                metadata={
                    "batch_id": batch_id,
                    "batch_size": len(result_ids),
                    "result_ids": result_ids,
                    "times_dispatched": record_dispatch(result_ids),
                },
            ):
                await self._dispatch_to_interaction_agent(dispatch_payload, result_ids, turn_ids)

    # Return list of currently pending execution requests for monitoring purposes
    def get_pending_executions(self) -> List[Dict[str, str]]:
        """Expose pending executions for observability."""

        return [
            {
                "request_id": pending.request_id,
                "agent_name": pending.agent_name,
                "batch_id": pending.batch_id,
                "created_at": pending.created_at.isoformat(),
                "elapsed_seconds": (datetime.now() - pending.created_at).total_seconds(),
            }
            for pending in self._pending.values()
        ]

    # Clean up all pending executions and batch state on shutdown
    async def shutdown(self) -> None:
        """Clear pending bookkeeping (no background work remains)."""

        self._pending.clear()
        async with self._batch_lock:
            self._batch_state = None

    # Format multiple execution results into single message for interaction agent
    def _format_batch_payload(self, results: List[ExecutionResult]) -> str:
        """Render execution results into the interaction-agent format."""

        entries: List[str] = []
        for result in results:
            status = "SUCCESS" if result.success else "FAILED"
            response_text = (result.response or "(no response provided)").strip()
            entries.append(f"[{status}] {result.agent_name}: {response_text}")
        return "\n".join(entries)

    # Forward combined execution results to interaction agent for user response generation
    async def _dispatch_to_interaction_agent(
        self, payload: str, result_ids: List[str], turn_ids: List[Optional[str]]
    ) -> None:
        """Send the aggregated execution summary to the interaction agent."""

        from ..interaction_agent.runtime import InteractionAgentRuntime

        runtime = InteractionAgentRuntime()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(runtime.handle_agent_message(payload, result_ids=result_ids, turn_ids=turn_ids))
            return

        # create_task copies the current context, so the run nests under deliver-results.
        loop.create_task(runtime.handle_agent_message(payload, result_ids=result_ids, turn_ids=turn_ids))
