import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import websockets

from ora.playground.ma_bridge import OraPolicyBridge, PolicyGate, Turn, endpoint_config
from ora.playground.server import _pack, _unpack


class Socket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.sent = []

    async def send(self, frame):
        self.sent.append(_unpack(frame))

    def __aiter__(self):
        return self

    async def __anext__(self):
        return _pack(await self.incoming.get())


async def until(condition):
    async with asyncio.timeout(1):
        while not condition():
            await asyncio.sleep(0.001)


@pytest.mark.parametrize("clear_reason", [None, "explicit", "expiry", "replacement"])
def test_grounded_chat_and_late_completion(clear_reason):
    # Exercise the actual bridge poller + Pilot using fake transports, without a model or robot.
    ma = pytest.importorskip("mixed_autonomy")

    async def scenario():
        mailbox = None
        live = None
        traces = []
        events = []

        def read():
            nonlocal mailbox
            instruction, mailbox = mailbox, None
            return instruction

        def trace(event):
            traces.append(event)
            return SimpleNamespace(ok=True)

        consumer = SimpleNamespace(
            instructions=SimpleNamespace(read_if_new=read, is_current=lambda i: i is live),
            control=SimpleNamespace(read_discrete=lambda: None),
            events=SimpleNamespace(try_publish=events.append),
            try_publish_policy_trace=trace,
        )
        bridge = OraPolicyBridge(consumer, PolicyGate())
        pilot = bridge.pilot
        pilot.model, pilot.station = Socket(), Socket()
        pilot.tmpl = {"type": "observation", "protocol_version": 6, "session_id": bridge.session_id}
        pilot.capture_times[1] = 123
        pilot._capture = AsyncMock(return_value=([b"jpeg"], [0.1, 0.2], 1))
        poll = asyncio.create_task(bridge.poll())
        model = asyncio.create_task(bridge.model_events())

        def emit(kind, **fields):
            pilot.model.incoming.put_nowait({"type": kind, "session_id": bridge.session_id, **fields})

        try:
            mailbox = live = ma.TaskInstructionText("Arrange the cups", 1, 0, 7)
            await until(lambda: bridge.chat is not None)
            obs = pilot.model.sent[0]["observation"]
            assert pilot.model.sent[0]["type"] == "user_chat"
            assert obs["manual"] and obs["images"] == [b"jpeg"] and obs["capture_time_ns"] == 123
            assert not events  # sending a message is not an applied disposition
            emit("chat_started", turn_id=0, observation_seq=obs["observation_seq"])
            emit("route", turn_id=0, observation_seq=obs["observation_seq"], route="text")
            emit("text_delta", turn_id=0, text="Planning")
            await until(lambda: any(t["kind"] == "policy_text_delta" for t in traces))
            assert events == [ma.CommandApplied(sequence=1, control_epoch=7)]
            assert [t["event_sequence"] for t in traces] == [1, 2, 3]
            if clear_reason:
                live = None
                if clear_reason == "explicit":
                    mailbox = ma.TaskInstructionText("", 2, 0, 7)
                if clear_reason == "replacement":
                    mailbox = live = ma.TaskInstructionText("First replacement", 2, 0, 7)
                await until(lambda: bridge.current is None)
                if clear_reason == "explicit":
                    await until(lambda: len(events) == 2)
                    assert events[-1] == ma.CommandApplied(sequence=2, control_epoch=7)
                if clear_reason == "replacement":
                    mailbox = live = ma.TaskInstructionText("Latest only", 3, 0, 7)
                    await until(lambda: bridge.pending and bridge.pending.instruction is live)
                assert len(pilot.model.sent) == 1  # no interleaved chat
                emit("text_done", turn_id=0, observation_seq=obs["observation_seq"])
                if clear_reason == "replacement":
                    await until(lambda: len(pilot.model.sent) > 1)
                    assert pilot.model.sent[1]["type"] == "user_chat"
                    assert pilot.model.sent[1]["text"] == "Latest only"
                    assert pilot._capture.call_count == 2
                else:
                    await until(lambda: bridge.chat is None)
                    assert len(pilot.model.sent) == 1
                assert pilot.policy_generation is None
            else:
                emit("text_done", turn_id=0, observation_seq=obs["observation_seq"])
                await until(lambda: len(pilot.model.sent) == 3)
                repeated = pilot.model.sent[-1]
                assert not repeated["manual"] and repeated["observation_seq"] > obs["observation_seq"]
                assert all(repeated[field] == obs[field] for field in ("images", "state", "capture_time_ns"))
                emit("route", turn_id=1, observation_seq=repeated["observation_seq"], route="action")
                emit("action_chunk", turn_id=1, observation_seq=repeated["observation_seq"], actions=[0])
                await until(lambda: bool(pilot.station.sent))
                execute = pilot.station.sent[0]
                assert execute["type"] == "execute" and "pipeline" not in execute
                assert bridge.gate.allows(execute["policy_generation"])
                live = None  # release while execution is in flight
                await until(lambda: not bridge.gate.allows(execute["policy_generation"]))
                assert pilot.inflight == execute["id"]  # let the station finish at its local boundary
        finally:
            for task in (poll, model):
                task.cancel()
            await asyncio.gather(poll, model, return_exceptions=True)

    asyncio.run(scenario())


def test_active_policy_streams_autonomous_reasoning():
    ma = pytest.importorskip("mixed_autonomy")

    async def scenario():
        instruction = ma.TaskInstructionText("Arrange the cups", 1, 0, 7)
        traces = []
        consumer = SimpleNamespace(
            instructions=SimpleNamespace(read_if_new=lambda: None, is_current=lambda item: item is instruction),
            control=SimpleNamespace(read_discrete=lambda: None),
            events=SimpleNamespace(try_publish=lambda _: None),
            try_publish_policy_trace=lambda event: traces.append(event) or SimpleNamespace(ok=True),
        )
        bridge = OraPolicyBridge(consumer, PolicyGate())
        bridge.current = Turn(
            instruction,
            "policy-turn",
            observation_seq=4,
            applied=True,
            started_at=time.monotonic(),
        )
        pilot = bridge.pilot
        pilot.model, pilot.station = Socket(), Socket()
        pilot.tmpl = {"type": "observation", "protocol_version": 6, "session_id": bridge.session_id}
        pilot.on, pilot.wait, pilot.turn = True, 4, None
        pilot.cur = ([b"jpeg"], [0.1, 0.2], 1)
        pilot.capture_times[1] = 123
        model = asyncio.create_task(bridge.model_events())

        def emit(kind, **fields):
            pilot.model.incoming.put_nowait({"type": kind, "session_id": bridge.session_id, **fields})

        try:
            emit("route", turn_id=9, observation_seq=4, route="text")
            emit("text_delta", turn_id=9, observation_seq=4, text="I should inspect the stack.")
            emit("text_done", turn_id=9, observation_seq=4)
            await until(lambda: len(traces) == 3)
            assert [event["kind"] for event in traces] == [
                "policy_route",
                "policy_text_delta",
                "policy_turn_finished",
            ]
            assert all(event["model_turn_id"] == 9 for event in traces)
            assert pilot.model.sent[-1]["type"] == "observation"
        finally:
            model.cancel()
            await asyncio.gather(model, return_exceptions=True)

    asyncio.run(scenario())


def test_stop_motion_halts_policy_and_deduplicates_voice_clear_disposition():
    ma = pytest.importorskip("mixed_autonomy")

    async def scenario():
        meta = ma.CommandMeta(control_epoch=7, sequence=2, issued_at_ns=1, valid_until_ns=2)
        commands = [ma.StopMotion(meta)]
        mailbox = ma.TaskInstructionText("", 2, 1, 7)
        events = []

        def read_command():
            return commands.pop(0) if commands else None

        def read_instruction():
            nonlocal mailbox
            instruction, mailbox = mailbox, None
            return instruction

        consumer = SimpleNamespace(
            instructions=SimpleNamespace(read_if_new=read_instruction, is_current=lambda _: False),
            control=SimpleNamespace(read_discrete=read_command),
            events=SimpleNamespace(try_publish=events.append),
            try_publish_policy_trace=lambda _: SimpleNamespace(ok=True),
        )
        gate = PolicyGate()
        bridge = OraPolicyBridge(consumer, gate)
        bridge.current = Turn(
            ma.TaskInstructionText("Arrange the cups", 1, 0, 7),
            "policy-turn",
            applied=True,
            started_at=time.monotonic(),
        )
        bridge.pilot.policy_generation = gate.activate()
        poll = asyncio.create_task(bridge.poll())
        try:
            await until(lambda: bridge.current is None and mailbox is None)
            assert not gate.allows(bridge.pilot.policy_generation)
            assert events == [ma.CommandApplied(sequence=2, control_epoch=7)]
        finally:
            poll.cancel()
            await asyncio.gather(poll, return_exceptions=True)

    asyncio.run(scenario())


def test_grounded_chat_rejects_an_action_route():
    ma = pytest.importorskip("mixed_autonomy")

    async def scenario():
        instruction = ma.TaskInstructionText("Arrange the cups", 1, 0, 7)
        traces = []
        consumer = SimpleNamespace(
            instructions=SimpleNamespace(read_if_new=lambda: None, is_current=lambda item: item is instruction),
            control=SimpleNamespace(read_discrete=lambda: None),
            events=SimpleNamespace(try_publish=lambda _: None),
            try_publish_policy_trace=lambda event: traces.append(event) or SimpleNamespace(ok=True),
        )
        bridge = OraPolicyBridge(consumer, PolicyGate())
        turn = bridge.current = bridge.chat = Turn(
            instruction,
            "policy-turn",
            observation_seq=4,
            model_turn_id=9,
            applied=True,
            started_at=time.monotonic(),
        )
        pilot = bridge.pilot
        pilot.model, pilot.station = Socket(), Socket()
        pilot.tmpl = {"type": "observation", "protocol_version": 6, "session_id": bridge.session_id}
        pilot.on, pilot.wait, pilot.turn = True, 4, None
        model = asyncio.create_task(bridge.model_events())

        try:
            pilot.model.incoming.put_nowait(
                {
                    "type": "route",
                    "session_id": bridge.session_id,
                    "turn_id": 9,
                    "observation_seq": 4,
                    "route": "action",
                }
            )
            await until(lambda: bridge.current is None and bridge.draining_observation_seq == 4)
            assert traces[-1]["kind"] == "policy_turn_error"
            assert turn.model_route == "action"
            pilot.model.incoming.put_nowait(
                {
                    "type": "action_chunk",
                    "session_id": bridge.session_id,
                    "turn_id": 9,
                    "observation_seq": 4,
                    "actions": [0],
                }
            )
            await until(lambda: bridge.draining_observation_seq is None)
            assert not pilot.station.sent
        finally:
            model.cancel()
            await asyncio.gather(model, return_exceptions=True)

    asyncio.run(scenario())


def test_replacement_waits_for_cancelled_model_turn_to_finish():
    ma = pytest.importorskip("mixed_autonomy")

    async def scenario():
        mailbox = None
        live = ma.TaskInstructionText("First instruction", 1, 0, 7)

        def read():
            nonlocal mailbox
            instruction, mailbox = mailbox, None
            return instruction

        consumer = SimpleNamespace(
            instructions=SimpleNamespace(read_if_new=read, is_current=lambda item: item is live),
            control=SimpleNamespace(read_discrete=lambda: None),
            events=SimpleNamespace(try_publish=lambda _: None),
            try_publish_policy_trace=lambda _: SimpleNamespace(ok=True),
        )
        bridge = OraPolicyBridge(consumer, PolicyGate())
        bridge.current = Turn(live, "first", applied=True, started_at=time.monotonic())
        pilot = bridge.pilot
        pilot.model, pilot.station = Socket(), Socket()
        pilot.tmpl = {"type": "observation", "protocol_version": 6, "session_id": bridge.session_id}
        pilot.on, pilot.wait, pilot.turn = True, 4, None
        pilot._capture = AsyncMock(return_value=([b"jpeg"], [0.1, 0.2], 1))
        poll = asyncio.create_task(bridge.poll())
        model = asyncio.create_task(bridge.model_events())

        try:
            live = mailbox = ma.TaskInstructionText("Replacement", 2, 0, 7)
            await until(lambda: bridge.draining_observation_seq == 4 and bridge.pending is not None)
            assert not pilot.model.sent

            pilot.model.incoming.put_nowait(
                {
                    "type": "route",
                    "session_id": bridge.session_id,
                    "turn_id": 9,
                    "observation_seq": 4,
                    "route": "action",
                }
            )
            pilot.model.incoming.put_nowait(
                {
                    "type": "action_chunk",
                    "session_id": bridge.session_id,
                    "turn_id": 9,
                    "observation_seq": 4,
                    "actions": [0],
                }
            )
            await until(lambda: bool(pilot.model.sent))
            assert pilot.model.sent[0]["type"] == "user_chat"
            assert pilot.model.sent[0]["text"] == "Replacement"
            assert not pilot.station.sent  # the cancelled action was drained, never executed
        finally:
            for task in (poll, model):
                task.cancel()
            await asyncio.gather(poll, model, return_exceptions=True)

    asyncio.run(scenario())


def test_trace_uses_the_mixed_autonomy_record_limits():
    ma = pytest.importorskip("mixed_autonomy")
    records = []
    consumer = SimpleNamespace(
        try_publish_policy_trace=lambda event: records.append(event) or SimpleNamespace(ok=True),
    )
    bridge = OraPolicyBridge(consumer, PolicyGate())
    turn = Turn(ma.TaskInstructionText("x", 1, 0, 7), "policy-turn", started_at=time.monotonic())
    instruction = "guide " + "cup " * 220
    bridge.trace(turn, "policy_turn_started", instruction)
    assert records[0]["text"] == instruction
    assert len(json.dumps(records[0], ensure_ascii=False, separators=(",", ":")).encode()) <= 2048

    bridge.trace(turn, "policy_text_delta", '"\\' * 1000)
    assert len(records) > 2
    assert all(
        len(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()) <= 2048 for record in records
    )


def test_endpoint_config_matches_mixed_autonomy_sdk():
    ma = pytest.importorskip("mixed_autonomy")
    config = endpoint_config(
        "ora",
        Path("/tmp/ora-ma-test.shm"),
        [{"key": "base_0_rgb", "shape": (450, 600, 3)}],
        ("left_joint1", "left_left_finger"),
        trace=True,
    )
    assert config.cameras[0] == ma.CameraConfig("base_0_rgb", 600, 450)
    assert config.state_signals[0].joint_names == ("left_joint1", "left_left_finger")
    assert config.control_capabilities == (
        ma.TextSteerabilityControlCapability(),
        ma.PolicyTraceCapability(),
    )


def test_old_generation_never_becomes_valid_again():
    gate = PolicyGate()
    first = gate.activate()
    gate.clear()
    gate.refresh(first)
    assert not gate.allows(first)
    second = gate.activate()
    assert not gate.allows(first)
    assert gate.allows(second)
    gate._active = (second, time.monotonic() - 1)
    assert not gate.refresh(second)
    assert not gate.allows(second)


def test_station_denies_legacy_driver_and_rejects_stale_execute():
    from ora.playground.station_server import StationServer

    async def scenario(physics):
        station = StationServer(SimpleNamespace(), 10, 1, physics)
        station.policy_token = "only-the-pilot-knows-this"
        station.policy_gate = PolicyGate()
        first = station.policy_gate.activate()
        station.policy_gate.clear()
        async with websockets.serve(station.handle, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as legacy:
                with pytest.raises(websockets.ConnectionClosedError) as closed:
                    await legacy.recv()
                assert closed.value.rcvd.code == 1008
        sink = Socket()
        await station._execute_streamed(
            sink,
            {"id": "stale", "actions": None, "policy_generation": first},
            asyncio.get_running_loop(),
            [None],
            asyncio.Event(),
        )
        assert "inactive policy generation" in sink.sent[0]["error"]

    with ThreadPoolExecutor(1) as physics:
        asyncio.run(scenario(physics))
