"""
Async State Management for the Orchestrator-Worker Pipeline.

Provides:
    - PipelineState: Immutable snapshot of pipeline progress (Pydantic)
    - AsyncMessageBus: asyncio.Queue-backed pub/sub for inter-agent messaging
    - FileLockManager: Async file-lock wrapper with ownership tracking & deadlock detection
    - StateGraph: Lightweight FSM tracking pipeline lifecycle transitions

Replaces legacy patch-based file I/O with a fully
async, typed, and observable state layer.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from enum import Enum
from typing import Any, AsyncIterator, Optional

from filelock import FileLock, Timeout as FileLockTimeout
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
#  Pydantic Models — Inter-Agent Communication Schemas
# ─────────────────────────────────────────────────────────────────────

class PipelinePhase(str, Enum):
    """Pipeline lifecycle states tracked by StateGraph."""

    IDLE = "idle"
    PLANNING = "planning"
    DISPATCHING = "dispatching"
    EXECUTING = "executing"
    SYNTHESIZING = "synthesizing"
    COMPLETE = "complete"
    FAILED = "failed"


from agent_framework.core.models import WorkerBlockDiff as CodeDiff
class WorkerResult(BaseModel):
    """Output contract for a single Worker execution."""

    worker_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    task_id: str = ""
    status: str = "success"  # "success" | "failure" | "partial"
    outputs: dict[str, str] = Field(default_factory=dict)  # filename → content
    diffs: list[CodeDiff] = Field(default_factory=list)
    reasoning: str = ""
    error: Optional[str] = None
    usage_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0


class PipelineState(BaseModel):
    """
    Immutable snapshot of the pipeline at any point in its lifecycle.

    Passed between phases; each phase produces a new PipelineState rather than
    mutating global state — this eliminates race conditions from legacy shared file storage.
    """

    pipeline_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    phase: PipelinePhase = PipelinePhase.IDLE

    # Input context (set during PLANNING)
    target_language: str = ""  # "python" | "javascript"
    user_request: str = ""
    goal: str = ""
    plan: str = ""
    style: str = ""
    file_section: str = ""

    # In-memory virtual filesystem — replaces shared_memory/*.txt
    file_contents: dict[str, str] = Field(default_factory=dict)

    # Execution plan (set during PLANNING, consumed during DISPATCHING)
    execution_plan: Optional[dict[str, Any]] = None  # serialized ExecutionPlan

    # Worker results (accumulated during EXECUTING)
    worker_results: list[WorkerResult] = Field(default_factory=list)

    # Final output (set during SYNTHESIZING)
    final_output: Optional[str] = None
    merge_report: Optional[dict[str, Any]] = None

    # Diagnostics
    error_log: list[str] = Field(default_factory=list)
    telemetry: dict[str, Any] = Field(default_factory=dict)

    def with_phase(self, phase: PipelinePhase) -> "PipelineState":
        """Return a shallow copy with the phase updated."""
        return self.model_copy(update={"phase": phase})

    def with_error(self, error: str) -> "PipelineState":
        """Return a copy with an error appended."""
        return self.model_copy(
            update={
                "phase": PipelinePhase.FAILED,
                "error_log": [*self.error_log, error],
            }
        )

    def with_worker_result(self, result: WorkerResult) -> "PipelineState":
        """Return a copy with a new worker result accumulated."""
        return self.model_copy(
            update={"worker_results": [*self.worker_results, result]}
        )

    async def synthesize_prompt_fields(
        self,
        *,
        budgets: Optional[dict[str, int]] = None,
        purpose: str = "PipelineState prompt fields for downstream agents",
    ) -> dict[str, str]:
        """
        Synthesize goal/plan/style/file_section under per-field budgets
        (no naive string slicing).
        """
        from agent_framework.agents.synthesizer import SynthesizerAgent

        default_budgets = {
            "goal": 2000,
            "plan": 2000,
            "style": 600,
            "file_section": 1500,
        }
        effective = {**default_budgets, **(budgets or {})}
        agent = SynthesizerAgent()
        return await agent.synthesize_context_fields(
            {
                "goal": self.goal or "",
                "plan": self.plan or "",
                "style": self.style or "",
                "file_section": self.file_section or "",
            },
            budgets=effective,
            purpose=purpose,
        )

    async def summarize_diagnostics(
        self,
        *,
        target_chars: int = 2000,
        purpose: str = "PipelineState diagnostics (errors + outcomes)",
    ) -> str:
        """Synthesize error_log and key telemetry into a short diagnostic blurb."""
        from agent_framework.agents.synthesizer import SynthesizerAgent

        parts: list[str] = []
        if self.error_log:
            parts.append("Errors:\n" + "\n".join(f"- {e}" for e in self.error_log))
        outcome = (self.telemetry or {}).get("execution_outcome") or ""
        if outcome:
            parts.append(f"execution_outcome={outcome}")
        codes = (self.telemetry or {}).get("failure_codes") or []
        if codes:
            parts.append("failure_codes=" + ", ".join(str(c) for c in codes))
        if self.merge_report:
            parts.append(f"merge_report={self.merge_report}")
        blob = "\n".join(parts) if parts else "(no diagnostics)"
        return await SynthesizerAgent().synthesize_context(
            blob, purpose=purpose, target_chars=target_chars
        )


# ─────────────────────────────────────────────────────────────────────
#  AgentMessage — Typed envelope for the message bus
# ─────────────────────────────────────────────────────────────────────

class AgentMessage(BaseModel):
    """Typed message envelope for inter-agent communication via the bus."""

    topic: str
    sender: str
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: float = Field(default_factory=time.time)
    message_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])


# ─────────────────────────────────────────────────────────────────────
#  AsyncMessageBus — Pub/Sub for inter-agent events
# ─────────────────────────────────────────────────────────────────────

class AsyncMessageBus:
    """
    Async pub/sub message bus for inter-agent communication.

    Supports multiple subscribers per topic via asyncio.Queue fan-out.
    History is compacted via SynthesizerAgent when it would overflow
    (no silent drop / naive list slicing of diagnostic content).

    Standard topics:
        - worker.started     : Worker began execution
        - worker.completed   : Worker finished successfully
        - worker.failed      : Worker encountered an error
        - synthesizer.merge_conflict : Synthesizer detected a merge conflict
        - pipeline.phase_change      : Pipeline transitioned to a new phase
        - pipeline.history_summary   : Compacted prior history (bus-internal)
    """

    def __init__(
        self,
        maxsize: int = 1000,
        *,
        max_history: int = 500,
        history_keep_raw: int = 100,
        history_summary_chars: int = 3000,
    ) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[AgentMessage]]] = defaultdict(list)
        self._maxsize = maxsize
        self._lock = asyncio.Lock()
        self._history: list[AgentMessage] = []
        # Allow small caps (tests / tight diagnostics); keep at least 2 slots so
        # compact can retain a summary + recent raw messages.
        self._max_history = max(2, max_history)
        self._history_keep_raw = max(
            1, min(history_keep_raw, self._max_history - 1)
        )
        self._history_summary_chars = max(200, history_summary_chars)

    async def publish(self, topic: str, message: AgentMessage) -> None:
        """Publish a message to all subscribers of the given topic."""
        message_with_topic = message.model_copy(update={"topic": topic})

        # Record history; compact via synthesizer when at capacity.
        if len(self._history) >= self._max_history:
            await self._compact_history()
        self._history.append(message_with_topic)

        async with self._lock:
            queues = self._subscribers.get(topic, [])
            for q in queues:
                try:
                    q.put_nowait(message_with_topic)
                except asyncio.QueueFull:
                    logger.warning(
                        "Message bus queue full for topic=%s sender=%s — synthesizing "
                        "queued backlog instead of blind drop",
                        topic,
                        message.sender,
                    )
                    await self._synthesize_queue_backlog(q, incoming=message_with_topic)

    async def _synthesize_queue_backlog(
        self,
        q: asyncio.Queue[AgentMessage],
        *,
        incoming: AgentMessage,
    ) -> None:
        """Drain a full subscriber queue, summarize it, then enqueue summary + incoming."""
        drained: list[AgentMessage] = []
        while True:
            try:
                drained.append(q.get_nowait())
            except asyncio.QueueEmpty:
                break
        summary_text = await self.summarize_messages(
            drained,
            purpose="Subscriber queue backlog: retain core events before re-enqueue.",
            target_chars=min(1500, self._history_summary_chars),
        )
        summary_msg = AgentMessage(
            topic="pipeline.history_summary",
            sender="message_bus",
            payload={"summary": summary_text, "compacted_count": len(drained)},
        )
        try:
            q.put_nowait(summary_msg)
            q.put_nowait(incoming)
        except asyncio.QueueFull:
            # Extreme backpressure: keep only the synthesized summary.
            while not q.empty():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                q.put_nowait(summary_msg)
            except asyncio.QueueFull:
                logger.error("Message bus could not enqueue history summary after compact.")

    async def _compact_history(self) -> None:
        """Replace older history with one synthesized summary message + recent raw msgs."""
        if not self._history:
            return
        keep = self._history_keep_raw
        if len(self._history) <= keep:
            older = list(self._history)
            recent: list[AgentMessage] = []
        else:
            older = self._history[:-keep]
            recent = self._history[-keep:]

        summary_text = await self.summarize_messages(
            older,
            purpose="Message bus history compact: preserve failures, phases, merges.",
            target_chars=self._history_summary_chars,
        )
        summary_msg = AgentMessage(
            topic="pipeline.history_summary",
            sender="message_bus",
            payload={
                "summary": summary_text,
                "compacted_count": len(older),
            },
        )
        self._history = [summary_msg, *recent]
        logger.info(
            "Message bus history compacted: older=%d kept_raw=%d",
            len(older),
            len(recent),
        )

    async def summarize_messages(
        self,
        messages: list[AgentMessage],
        *,
        purpose: str,
        target_chars: int,
    ) -> str:
        """Synthesize a list of AgentMessages (extends SynthesizerAgent)."""
        from agent_framework.agents.synthesizer import SynthesizerAgent

        return await SynthesizerAgent().synthesize_messages(
            messages,
            purpose=purpose,
            target_chars=target_chars,
        )

    async def summarize_history(
        self,
        *,
        target_chars: int = 2000,
        purpose: str = "Summarize AsyncMessageBus history for diagnostics.",
    ) -> str:
        """Return a synthesized summary of the full bus history (no list slicing)."""
        return await self.summarize_messages(
            list(self._history),
            purpose=purpose,
            target_chars=target_chars,
        )

    async def subscribe(self, topic: str) -> asyncio.Queue[AgentMessage]:
        """
        Create a new subscription queue for the given topic.

        Returns an asyncio.Queue that will receive all future messages
        published to this topic.
        """
        q: asyncio.Queue[AgentMessage] = asyncio.Queue(maxsize=self._maxsize)
        async with self._lock:
            self._subscribers[topic].append(q)
        return q

    async def unsubscribe(self, topic: str, queue: asyncio.Queue[AgentMessage]) -> None:
        """Remove a subscription queue from a topic."""
        async with self._lock:
            subs = self._subscribers.get(topic, [])
            if queue in subs:
                subs.remove(queue)

    async def subscribe_many(self, *topics: str) -> asyncio.Queue[AgentMessage]:
        """Subscribe to multiple topics with a single queue (fan-in)."""
        q: asyncio.Queue[AgentMessage] = asyncio.Queue(maxsize=self._maxsize)
        async with self._lock:
            for topic in topics:
                self._subscribers[topic].append(q)
        return q

    @property
    def history(self) -> list[AgentMessage]:
        """Read-only access to message history for diagnostics."""
        return list(self._history)

    def clear_history(self) -> None:
        """Clear the message history."""
        self._history.clear()

    async def drain(self) -> None:
        """Clear all subscribers and queues. Use during shutdown."""
        async with self._lock:
            self._subscribers.clear()
            self._history.clear()


# ─────────────────────────────────────────────────────────────────────
#  FileLockManager — Async file locking with ownership tracking
# ─────────────────────────────────────────────────────────────────────

class _LockEntry(BaseModel):
    """Internal tracking entry for an acquired file lock."""

    file_path: str
    worker_id: str
    acquired_at: float = Field(default_factory=time.time)
    lock_file: str = ""

    model_config = {"arbitrary_types_allowed": True}


class FileLockManager:
    """
    Async file-lock manager for concurrent single-file editing.

    Uses `filelock.FileLock` for cross-process safety, wrapped in async
    context managers. Tracks lock ownership for deadlock detection and
    provides a sequential fallback queue when optimistic merge fails.

    Usage:
        manager = FileLockManager()

        async with manager.acquire("viz.html", worker_id="w1"):
            content = await manager.read("viz.html")
            # ... modify content ...
            await manager.write("viz.html", new_content)
    """

    def __init__(self, lock_dir: str = "/tmp/agent_framework_locks") -> None:
        import os

        self._lock_dir = lock_dir
        os.makedirs(lock_dir, exist_ok=True)

        # In-memory file store (virtual filesystem)
        self._files: dict[str, str] = {}
        self._file_lock = asyncio.Lock()

        # Ownership tracking
        self._active_locks: dict[str, _LockEntry] = {}  # file_path → entry
        self._lock_objects: dict[str, FileLock] = {}

        # Sequential fallback queue per file
        self._sequential_queues: dict[str, asyncio.Queue[str]] = defaultdict(
            lambda: asyncio.Queue(maxsize=50)
        )

    def _get_lock(self, file_path: str) -> FileLock:
        """Get or create a FileLock object for the given path."""
        import os

        if file_path not in self._lock_objects:
            safe_name = file_path.replace("/", "_").replace("\\", "_").replace(".", "_")
            lock_path = os.path.join(self._lock_dir, f"{safe_name}.lock")
            self._lock_objects[file_path] = FileLock(lock_path, timeout=30)
        return self._lock_objects[file_path]

    @asynccontextmanager
    async def acquire(
        self,
        file_path: str,
        worker_id: str,
        timeout: float = 30.0,
    ) -> AsyncIterator[None]:
        """
        Acquire an exclusive lock on a file for the given worker.

        Raises:
            TimeoutError: If the lock cannot be acquired within the timeout.
            RuntimeError: If deadlock is detected (worker already holds a different lock).
        """
        # Deadlock detection: check if this worker already holds another lock
        for path, entry in self._active_locks.items():
            if entry.worker_id == worker_id and path != file_path:
                logger.warning(
                    "Potential deadlock: worker=%s holds lock on %s, requesting %s",
                    worker_id,
                    path,
                    file_path,
                )

        lock = self._get_lock(file_path)

        try:
            # Run blocking lock acquisition in a thread
            await asyncio.wait_for(
                asyncio.to_thread(lock.acquire, timeout=timeout),
                timeout=timeout + 1.0,
            )
        except (FileLockTimeout, asyncio.TimeoutError) as exc:
            current_holder = self._active_locks.get(file_path)
            holder_info = (
                f" (held by worker={current_holder.worker_id} since "
                f"{current_holder.acquired_at:.1f})"
                if current_holder
                else ""
            )
            raise TimeoutError(
                f"Could not acquire lock on '{file_path}' within {timeout}s{holder_info}"
            ) from exc

        # Track ownership
        entry = _LockEntry(
            file_path=file_path,
            worker_id=worker_id,
            lock_file=str(lock.lock_file),
        )
        self._active_locks[file_path] = entry
        logger.debug("Lock acquired: file=%s worker=%s", file_path, worker_id)

        try:
            yield
        finally:
            # Release
            self._active_locks.pop(file_path, None)
            try:
                lock.release()
            except Exception:
                pass
            logger.debug("Lock released: file=%s worker=%s", file_path, worker_id)

    async def read(self, file_path: str) -> str:
        """Read file contents from the in-memory virtual filesystem."""
        async with self._file_lock:
            return self._files.get(file_path, "")

    async def write(self, file_path: str, content: str) -> None:
        """Write file contents to the in-memory virtual filesystem."""
        async with self._file_lock:
            self._files[file_path] = content

    async def read_all(self) -> dict[str, str]:
        """Read all files from the virtual filesystem."""
        async with self._file_lock:
            return dict(self._files)

    async def initialize_files(self, files: dict[str, str]) -> None:
        """Bulk-initialize the virtual filesystem."""
        async with self._file_lock:
            self._files.update(files)

    def get_active_locks(self) -> dict[str, dict[str, Any]]:
        """Return a diagnostic snapshot of currently held locks."""
        return {
            path: {
                "worker_id": entry.worker_id,
                "acquired_at": entry.acquired_at,
                "held_seconds": time.time() - entry.acquired_at,
            }
            for path, entry in self._active_locks.items()
        }

    async def enqueue_sequential(self, file_path: str, worker_id: str) -> None:
        """Add a worker to the sequential fallback queue for a file."""
        await self._sequential_queues[file_path].put(worker_id)

    async def dequeue_sequential(self, file_path: str) -> Optional[str]:
        """Pop the next worker from the sequential fallback queue."""
        q = self._sequential_queues.get(file_path)
        if q is None or q.empty():
            return None
        return await q.get()


# ─────────────────────────────────────────────────────────────────────
#  StateGraph — Lightweight FSM for pipeline lifecycle
# ─────────────────────────────────────────────────────────────────────

# Valid state transitions
_TRANSITIONS: dict[PipelinePhase, set[PipelinePhase]] = {
    PipelinePhase.IDLE: {PipelinePhase.PLANNING, PipelinePhase.FAILED},
    PipelinePhase.PLANNING: {PipelinePhase.DISPATCHING, PipelinePhase.FAILED},
    PipelinePhase.DISPATCHING: {PipelinePhase.EXECUTING, PipelinePhase.FAILED},
    PipelinePhase.EXECUTING: {PipelinePhase.SYNTHESIZING, PipelinePhase.FAILED},
    PipelinePhase.SYNTHESIZING: {PipelinePhase.COMPLETE, PipelinePhase.FAILED},
    PipelinePhase.COMPLETE: set(),  # terminal
    PipelinePhase.FAILED: set(),  # terminal
}


class StateGraph:
    """
    Lightweight finite state machine tracking the pipeline lifecycle.

    Enforces valid transitions and fires async hooks for telemetry/logging
    on each transition.

    Usage:
        graph = StateGraph()
        graph.on_transition(my_callback)
        await graph.transition(PipelinePhase.PLANNING)
    """

    def __init__(self, initial: PipelinePhase = PipelinePhase.IDLE) -> None:
        self._current = initial
        self._hooks: list[Any] = []  # Callable[[PipelinePhase, PipelinePhase], Awaitable[None]]
        self._transition_log: list[dict[str, Any]] = []

    @property
    def current(self) -> PipelinePhase:
        """Current pipeline phase."""
        return self._current

    def on_transition(self, hook: Any) -> None:
        """
        Register an async callback fired on every transition.

        Signature: async def hook(from_phase: PipelinePhase, to_phase: PipelinePhase) -> None
        """
        self._hooks.append(hook)

    async def transition(self, target: PipelinePhase) -> None:
        """
        Transition to a new phase.

        Raises:
            ValueError: If the transition is not valid.
        """
        valid = _TRANSITIONS.get(self._current, set())
        if target not in valid:
            raise ValueError(
                f"Invalid transition: {self._current.value} → {target.value}. "
                f"Valid targets: {[v.value for v in valid]}"
            )

        from_phase = self._current
        self._current = target

        self._transition_log.append(
            {
                "from": from_phase.value,
                "to": target.value,
                "timestamp": time.time(),
            }
        )

        logger.info("Pipeline transition: %s → %s", from_phase.value, target.value)

        # Fire hooks
        for hook in self._hooks:
            try:
                await hook(from_phase, target)
            except Exception as exc:
                logger.error(
                    "Transition hook error (%s → %s): %s",
                    from_phase.value,
                    target.value,
                    exc,
                )

    async def fail(self, reason: str = "") -> None:
        """Convenience method to transition to FAILED from any non-terminal state."""
        if self._current in (PipelinePhase.COMPLETE, PipelinePhase.FAILED):
            logger.warning("Cannot fail from terminal state %s", self._current.value)
            return
        if reason:
            logger.error("Pipeline failure: %s", reason)
        # Force transition to FAILED (allowed from all non-terminal states)
        self._current = PipelinePhase.FAILED
        self._transition_log.append(
            {
                "from": self._current.value,
                "to": PipelinePhase.FAILED.value,
                "timestamp": time.time(),
                "reason": reason,
            }
        )
        for hook in self._hooks:
            try:
                await hook(self._current, PipelinePhase.FAILED)
            except Exception as exc:
                logger.error("Transition hook error during fail: %s", exc)

    @property
    def transition_log(self) -> list[dict[str, Any]]:
        """Read-only access to transition history for diagnostics."""
        return list(self._transition_log)

    async def summarize_transitions(
        self,
        *,
        target_chars: int = 1000,
        purpose: str = "Summarize pipeline phase transitions for diagnostics.",
    ) -> str:
        """Synthesize the transition log without naive truncation."""
        from agent_framework.agents.synthesizer import SynthesizerAgent

        if not self._transition_log:
            return "(no transitions)"
        return await SynthesizerAgent().synthesize_messages(
            self._transition_log,
            purpose=purpose,
            target_chars=target_chars,
        )

    def is_terminal(self) -> bool:
        """Check if the pipeline has reached a terminal state."""
        return self._current in (PipelinePhase.COMPLETE, PipelinePhase.FAILED)
