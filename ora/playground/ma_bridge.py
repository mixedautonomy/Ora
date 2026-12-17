"""Optional, local Mixed Autonomy owner for one Ora Pilot and station."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import websockets

from ora.playground.server import Pilot, _unpack
from ora.robot.protocol import PROTOCOL_VERSION

if TYPE_CHECKING:
    from mixed_autonomy import ClientConfig, CommandConsumer, TaskInstructionText

POLL_SECONDS = 0.01
TURN_TIMEOUT = 120.0
TRACE_RECORD_BYTES = 2048
TRACE_TEXT_BYTES = 1024
TRACE_DELTA_INPUT_BYTES = 8192


class PolicyGate:
    """Local generation and a short watchdog read by the playback thread (no SDK calls)."""

    def __init__(self):
        self.generation = 0
        self._active = (0, 0.0)

    def activate(self) -> int:
        self.generation += 1
        self._active = (self.generation, time.monotonic() + 0.1)
        return self.generation

    def refresh(self, generation: int) -> bool:
        active, until = self._active
        now = time.monotonic()
        if generation == self.generation == active and now < until:
            self._active = (generation, now + 0.1)
            return True
        return False

    def clear(self) -> None:
        self.generation += 1
        self._active = (0, 0.0)

    def allows(self, generation: int) -> bool:
        active, until = self._active
        return type(generation) is int and active == generation and time.monotonic() < until


@dataclass(slots=True)
class Turn:
    instruction: TaskInstructionText
    id: str
    observation_seq: int | None = None
    model_turn_id: int | None = None
    model_route: str | None = None
    applied: bool = False
    truncated: bool = False
    started_at: float = 0.0


class OraPolicyBridge:
    def __init__(self, consumer: CommandConsumer, gate: PolicyGate, *, trace: bool = True):
        self.consumer, self.gate, self.trace_enabled = consumer, gate, trace
        self.pilot = Pilot()
        self.pilot.managed = True
        self.session_id = uuid4().hex
        self.event_sequence = 0
        self.disposition_keys: list[tuple[int, int]] = []
        self.current: Turn | None = None
        self.pending: Turn | None = None
        self.chat: Turn | None = None  # retained through cancellation until the model's terminal event
        self.capture_task: asyncio.Task | None = None
        self.pause_pending = False
        self.draining_observation_seq: int | None = None
        self.draining_turn_id: int | None = None
        self.draining_since = 0.0

    def trace(self, turn: Turn, kind: str, text: str = "") -> None:
        if not self.trace_enabled:
            return
        if kind != "policy_text_delta":
            piece = self._fit_trace_text(turn, kind, text)
            if piece != text:
                turn.truncated = True
                piece = self._fit_trace_text(turn, kind, text)
            self._trace_record(turn, kind, piece)
            return

        remaining = self._utf8_prefix(text, TRACE_DELTA_INPUT_BYTES)
        if remaining != text:
            turn.truncated = True
        while remaining:
            piece = self._fit_trace_text(turn, kind, remaining)
            if not piece:
                turn.truncated = True
                return
            self._trace_record(turn, kind, piece)
            remaining = remaining[len(piece) :]

    @staticmethod
    def _utf8_prefix(text: str, limit: int) -> str:
        data = text.encode("utf-8")
        return text if len(data) <= limit else data[:limit].decode("utf-8", errors="ignore")

    def _event(self, turn: Turn, kind: str, text: str, sequence: int) -> dict:
        event = {
            "version": 1,
            "kind": kind,
            "policy_session_id": self.session_id,
            "policy_turn_id": turn.id,
            "control_epoch": turn.instruction.control_epoch,
            "instruction_sequence": turn.instruction.sequence,
            "event_sequence": sequence,
            "timestamp_ns": time.monotonic_ns(),
            "observation_seq": turn.observation_seq,
            "model_turn_id": turn.model_turn_id,
            "text": text,
            "truncated": turn.truncated,
        }
        if kind == "policy_turn_finished":
            event["elapsed_ms"] = int((time.monotonic() - turn.started_at) * 1000)
        return event

    def _fit_trace_text(self, turn: Turn, kind: str, text: str) -> str:
        text = self._utf8_prefix(text, TRACE_TEXT_BYTES)
        low, high = 0, len(text)
        sequence = self.event_sequence + 1
        while low < high:
            mid = (low + high + 1) // 2
            event = self._event(turn, kind, text[:mid], sequence)
            encoded = json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(encoded) <= TRACE_RECORD_BYTES:
                low = mid
            else:
                high = mid - 1
        return text[:low]

    def _trace_record(self, turn: Turn, kind: str, text: str) -> None:
        self.event_sequence += 1
        event = self._event(turn, kind, text, self.event_sequence)
        if not self.consumer.try_publish_policy_trace(event).ok:
            turn.truncated = True

    def _remember_disposition(self, control_epoch: int, sequence: int) -> bool:
        key = (control_epoch, sequence)
        if key in self.disposition_keys:
            return False
        self.disposition_keys.append(key)
        del self.disposition_keys[:-256]
        return True

    def apply_command(self, meta) -> None:
        from mixed_autonomy import CommandApplied

        if self._remember_disposition(meta.control_epoch, meta.sequence):
            self.consumer.events.try_publish(CommandApplied(control_epoch=meta.control_epoch, sequence=meta.sequence))

    def disposition(self, turn: Turn, rejection: str | None = None) -> None:
        from mixed_autonomy import CommandApplied, CommandRejected, RejectionReason

        epoch, sequence = turn.instruction.control_epoch, turn.instruction.sequence
        if rejection is None:
            if self._remember_disposition(epoch, sequence):
                self.consumer.events.try_publish(CommandApplied(control_epoch=epoch, sequence=sequence))
            turn.applied = True
        elif not turn.applied and self._remember_disposition(epoch, sequence):
            self.consumer.events.try_publish(
                CommandRejected(
                    control_epoch=epoch,
                    sequence=sequence,
                    reason=RejectionReason.CONTROLLER_REJECTION,
                    detail=rejection,
                )
            )

    def clear(self, reason: str, *, error: bool = False) -> None:
        self.pause_pending |= self.pilot.policy_generation is not None
        if self.chat is None and self.draining_observation_seq is None and self.pilot.wait is not None:
            self.draining_observation_seq = self.pilot.wait
            self.draining_turn_id = self.pilot.turn
            self.draining_since = time.monotonic()
        self.gate.clear()
        self.pilot.stop()
        self.pilot.policy_generation = None
        turn = self.current or self.pending
        self.current = self.pending = None
        if turn:
            self.disposition(turn, reason)
            self.trace(turn, "policy_turn_error" if error else "policy_turn_cancelled", reason)

    def valid(self, turn: Turn) -> bool:
        return self.current is turn and self.consumer.instructions.is_current(turn.instruction)

    async def submit(self, turn: Turn) -> None:
        hit = await self.pilot._capture(self.pilot.quality, display=False)
        if not self.valid(turn):
            return
        if hit is None:
            self.clear("Station capture failed", error=True)
            return
        self.chat = turn
        turn.observation_seq = self.pilot.seq + 1
        turn.started_at = time.monotonic()
        self.pilot.on = True  # model event handling only; the station generation is still inactive
        if not await self.pilot._relay(*hit, turn.instruction.text, label="operator_instruction"):
            raise RuntimeError("Ora model disconnected during chat submission")

    async def poll(self) -> None:
        from mixed_autonomy import StopMotion

        while True:
            # Discrete events are bounded; instruction_is_current also checks live lease authority.
            for _ in range(16):
                command = self.consumer.control.read_discrete()
                if command is None:
                    break
                if isinstance(command, StopMotion):
                    self.clear("Motion stopped by operator")
                    self.apply_command(command.meta)
            if (instruction := self.consumer.instructions.read_if_new()) is not None:
                self.clear("Replaced by new guidance" if instruction.text else "Guidance cleared")
                turn = Turn(instruction, uuid4().hex)
                if not instruction.text:
                    self.disposition(turn)
                elif self.consumer.instructions.is_current(instruction):
                    self.pending = turn
                    self.trace(turn, "policy_turn_started", instruction.text)
                else:
                    self.disposition(turn, "Guidance no longer authorized")
            if self.current:
                if not self.valid(self.current):
                    self.clear("Guidance no longer authorized")
                elif self.pilot.policy_generation is not None and not self.gate.refresh(self.pilot.policy_generation):
                    self.clear("Policy watchdog expired", error=True)
            if self.pause_pending:
                self.pause_pending = False
                if not await self.pilot._send(
                    self.pilot.model,
                    {
                        "type": "set_auto_advance",
                        "enabled": False,
                        "protocol_version": PROTOCOL_VERSION,
                        "session_id": self.session_id,
                    },
                ):
                    raise ConnectionError("Ora model disconnected while pausing")
            if self.chat and time.monotonic() - self.chat.started_at > TURN_TIMEOUT:
                raise TimeoutError("Ora chat timed out")
            if self.draining_observation_seq is not None and time.monotonic() - self.draining_since > TURN_TIMEOUT:
                raise TimeoutError("Ora model did not settle after guidance was cleared")
            if self.capture_task and self.capture_task.done():
                self.capture_task.result()
                self.capture_task = None
            if self.pending and not (
                self.chat or self.capture_task or self.pilot.inflight or self.draining_observation_seq is not None
            ):
                self.current, self.pending = self.pending, None
                self.capture_task = asyncio.create_task(self.submit(self.current))
            await asyncio.sleep(POLL_SECONDS)

    async def model_events(self) -> None:
        async for frame in self.pilot.model:
            message = _unpack(frame)
            if message.get("session_id") != self.session_id:
                continue
            kind = message["type"]
            if kind in ("error", "episode_closed"):
                self.clear("Ora model error" if kind == "error" else "Ora episode ended", error=kind == "error")
                self.chat = None
                self.draining_observation_seq = self.draining_turn_id = None
                if kind == "episode_closed":
                    raise RuntimeError("Ora episode ended; restart required")
                continue
            if self.draining_observation_seq is not None:
                if kind == "route" and message.get("observation_seq") == self.draining_observation_seq:
                    self.draining_turn_id = message.get("turn_id")
                terminal = (
                    kind in ("text_done", "action_chunk")
                    and self.draining_turn_id is not None
                    and message.get("turn_id") == self.draining_turn_id
                ) or (
                    kind == "observation_status"
                    and message.get("observation_seq") == self.draining_observation_seq
                    and message.get("status") in ("rejected", "stale")
                )
                if terminal:
                    self.draining_observation_seq = self.draining_turn_id = None
                continue
            turn = self.chat
            if turn is not None:
                if kind == "chat_started" and message.get("observation_seq") == turn.observation_seq:
                    turn.model_turn_id = message["turn_id"]
                    if self.valid(turn):
                        self.disposition(turn)
                if turn.model_turn_id is None or message.get("turn_id") != turn.model_turn_id:
                    continue
                if kind == "text_done":
                    self.chat = None
                    if self.valid(turn) and self.pilot.turn == turn.model_turn_id and turn.model_route == "text":
                        self.trace(turn, "policy_turn_finished")
                        self.pilot.policy_generation = self.gate.activate()
                        await self.pilot.model_down(frame)  # shared auto-advance and same-frame repeat
                    elif self.current is turn:
                        lost_authority = not self.valid(turn)
                        self.clear(
                            "Guidance no longer authorized" if lost_authority else "Missing Ora text route",
                            error=not lost_authority,
                        )
                elif self.valid(turn):
                    if kind == "route":
                        turn.model_route = message["route"]
                        self.trace(turn, "policy_route", turn.model_route)
                        await self.pilot.model_down(frame)
                        if turn.model_route != "text":
                            self.chat = None
                            self.clear("Ora did not accept guidance as a text turn", error=True)
                    elif kind == "text_delta":
                        self.trace(turn, "policy_text_delta", message["text"])
                continue

            turn = self.current
            if turn and self.valid(turn):
                if kind == "route":
                    turn.model_turn_id = message.get("turn_id")
                    turn.model_route = message.get("route")
                    if turn.model_route == "text":
                        self.trace(turn, "policy_route", turn.model_route)
                elif (
                    kind == "text_delta" and turn.model_route == "text" and message.get("turn_id") == turn.model_turn_id
                ):
                    self.trace(turn, "policy_text_delta", message["text"])
                elif (
                    kind == "text_done" and turn.model_route == "text" and message.get("turn_id") == turn.model_turn_id
                ):
                    self.trace(turn, "policy_turn_finished")
                await self.pilot.model_down(frame)
                if not self.pilot.on or (
                    kind == "observation_status"
                    and self.pilot.wait is None
                    and message.get("status") in ("rejected", "stale")
                ):
                    self.clear("Ora policy stopped", error=True)
        raise ConnectionError("Ora model disconnected")

    async def station_events(self) -> None:
        async for frame in self.pilot.station:
            message = _unpack(frame)
            if message.get("type") == "reply" and message.get("id") == self.pilot.inflight:
                if message.get("error") or (message.get("exec_metrics") or {}).get("skipped"):
                    self.clear("Station rejected the action chunk", error=True)
            await self.pilot.station_down(frame)
        raise ConnectionError("Ora station disconnected")

    async def run(
        self,
        model_url: str,
        station_url: str,
        station_token: str,
        robot_id: str,
        headers=None,
        on_ready=None,
    ) -> None:
        from contextlib import AsyncExitStack

        pilot = self.pilot
        async with AsyncExitStack() as stack:
            pilot.station = await stack.enter_async_context(
                websockets.connect(
                    station_url,
                    additional_headers={"Authorization": f"Bearer {station_token}"},
                    max_size=None,
                )
            )
            pilot.model = await stack.enter_async_context(
                websockets.connect(
                    model_url,
                    additional_headers=headers,
                    max_size=50 * 1024 * 1024,
                    compression=None,
                )
            )
            async with asyncio.timeout(TURN_TIMEOUT):
                await self.handshake(robot_id)
            if on_ready is not None:
                on_ready()
            tasks = [asyncio.create_task(fn()) for fn in (self.poll, self.model_events, self.station_events)]
            try:
                await asyncio.gather(*tasks)
            finally:
                self.clear("Ora policy connection ended", error=True)
                for task in tasks:
                    task.cancel()
                if self.capture_task:
                    self.capture_task.cancel()
                    tasks.append(self.capture_task)
                await asyncio.gather(*tasks, return_exceptions=True)

    async def handshake(self, robot_id: str) -> None:
        pilot = self.pilot
        station = _unpack(await pilot.station.recv())
        hello = _unpack(await pilot.model.recv())
        if station["type"] != "station_hello" or hello["type"] != "server_hello":
            raise RuntimeError("Expected Ora station and model hello messages")
        if hello.get("protocol_version") != PROTOCOL_VERSION or not hello.get("jpeg_observations"):
            raise RuntimeError("Ora model does not support this observation protocol")
        cameras = station["cameras"]
        shapes = [cam["shape"] for cam in cameras]
        if (
            [cam["key"] for cam in cameras] != hello["camera_keys"]
            or station["state_dim"] != hello["state_dim"]
            or (not hello.get("max_image_tokens") and shapes != hello["camera_shapes"])
        ):
            raise RuntimeError("Ora station/model camera or state contract mismatch")
        head = {"protocol_version": PROTOCOL_VERSION, "session_id": self.session_id}
        await pilot._send(
            pilot.model,
            {
                **head,
                "type": "start_episode",
                "robot_id": robot_id,
                "action_space_id": hello["action_space_id"],
                "prompt": station.get("prompt") or "Follow the operator's guidance.",
                **({"camera_shapes": shapes} if hello.get("max_image_tokens") else {}),
            },
        )
        started = _unpack(await pilot.model.recv())
        if started.get("type") != "episode_started" or started.get("session_id") != self.session_id:
            raise RuntimeError("Ora model refused to start the policy episode")
        pilot.tmpl = {**head, "type": "observation", "deadline_budget_ms": 1000.0, "image_encoding": "jpeg"}
        if hello.get("decode_options_override"):
            pilot.decode = {
                "text_temperature": 0.1,
                "text_top_k": 10,
                "action_temperature": min(0.6, hello.get("action_temperature_max") or 0.6),
                "action_top_k": 25,
            }


def endpoint_config(
    instance: str,
    shm_path: Path | None,
    cameras: list[dict],
    joint_names: tuple[str, ...],
    *,
    trace: bool,
) -> ClientConfig:
    """Build one immutable manifest shared by all Ora-side SDK roles."""
    import mixed_autonomy as ma

    return ma.ClientConfig(
        instance_name=instance,
        shared_memory_path=shm_path,
        cameras=tuple(ma.CameraConfig(cam["key"], cam["shape"][1], cam["shape"][0]) for cam in cameras),
        state_signals=(
            ma.JointStateSignal(
                name="arm_joints",
                entity_path="robot/arm",
                joint_names=joint_names,
            ),
        ),
        control_capabilities=(
            ma.TextSteerabilityControlCapability(),
            *((ma.PolicyTraceCapability(),) if trace else ()),
        ),
    )
