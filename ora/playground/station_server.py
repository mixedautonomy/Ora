"""Serve one station (ABC sim or a real robot) to the agent UI over a MsgPack WebSocket.

The UI owns the model conversation; a station only captures observations and executes action chunks, through
the same interface as the browser's MockStation (static/station.js):

    -> station_hello {name, task, prompt, seed, gripper, cameras: [{key, shape}], state_dim, q, images,
                      catalog?: [{suite, tasks: [{name, prompt, ready}]}], variant?, variants?: [{id, label, gripper}],
                      arms?, view?: {camera, fovy, max, scene}, view_port?, preset?, presets?: {name: {cameras, sim_clock, decode}}}
    <- capture {id, quality}          -> reply {id, images: [JPEG; quality 0: raw HWC uint8 arrays], shapes, state: f32[state_dim], q: f32[14]}
    <- execute {id, actions, anchor, speed?, capture?} -> preview {q, images, metrics}* (at most --preview-hz), reply {id, q, metrics}
       (capture = JPEG quality: the reply is then the post-chunk capture, as for capture, plus exec_metrics;
        pipeline = JPEG quality: -> capture {id, images, shapes, state, q} as the chunk starts, the observation for the
        next chunk, which the model plans while this one runs: action_start_offset_steps = horizon. A second execute
        queues behind the first, so the robot runs chunk after chunk without stopping.)
    <- home {id, speed?}              -> previews, reply {id, q, metrics}   (arms to the home pose, grippers open)
    <- zero {id, speed?}              -> as home: Zero Joint, all 14 joints to 0 (grippers open)
                                         (the rest ramp, >= 3 s; relax: true = then gravity compensation, real station)
    <- reset {id, seed?, task?, variant?}    -> reply {id, q, images, task, prompt, seed, gripper, variant, cameras}
    <- cameras {id, preset?, cameras?: [{render, crop, zoom}]} -> reply {id, cameras, camera_pipeline, ...}
    <- frames {id, quality?}          -> reply {id, images: [JPEG full renders], shapes}
    <- background {id, room?, table?} -> reply {id, q, images, room, table}
    <- task_preview {id, task}        -> reply {id, jpeg}  (a top-camera shot of the task at seed 0: the task list's preview)
    <- preset {id, name, sim_clock?}  -> reply {id, q, images, cameras, camera_pipeline, preset, sim_clock}  (presets.py: the
       station's part; image_quality and decode are the client's)
    <- record {id, on, path?}          -> reply {id, recording: {name, path, captures, dropped, bytes?, error?}}  (recording.py:
       one MCAP per episode; path: that one file (the suite), else --record-dir, a new file at every reset; while on,
       policy captures carry capture_seq) · push recording {active, file?, saved?} on every change
    <- record_event {event}           (no reply) a model protocol message the client saw, for the recording
    real station (hello: hardware_lease, gripper_control?, hardware_status):
    <- gravity {id, on}               -> reply {id, hardware_status}  (on: gravity compensation; off: hold. A chunk turns it off)
    <- gripper_mode {id, mode: MIT|FORCE_POS, torque_cap_nm} / gripper_velocity {id, rad_s} / hardware {id}
                                      -> reply {id, hardware_status: {online, gravity, mode, fault, gripper: {modes,
                                         torque_cap_nm, velocity_limit_rad_s, clog_limiter}}}
    -> fault {faults: [{device, detail, first, active}], held, resumable, home, version}  (pushed on every change,
       and in the hello: a held station plays no chunk; the UI's fault window offers Resume / Home)
    <- resume {id}                    -> reply {id, fault}  (only once every fault cleared)

The 3D view (``view`` in the hello; adapters with ``view_frame``): the station display (the live sim model,
its viewer camera, chunk prediction lines) drawn here by MuJoCo's Filament renderer (viser's look), so a browser needs no WebGL:
    -> view_frame {jpeg, scene, viser?, camera?}  (JPEG at presets.JPEG_QUALITY whenever what it shows changed, at most VIEW_HZ;
                                       scene: the reset it belongs to, the hello's view.scene; or {error} once)
    <- view {camera?, size?, reversed?, grant?}  (no reply) the page's free camera {lookat, distance, azimuth, elevation}
                                       (null: the robot's viewpoint), its size [w, h] px (the next frame shows them),
                                       whether its WebGL depth buffer is reversed (the frames' shadows follow), and
                                       frame credits: VIEW_WINDOW..VIEW_WINDOW_MAX frames in flight, one granted per frame drawn
With ``--view-port`` the same view is also a loopback viser scene (``view_port`` in the hello; stations/viser_view.py), drawn by
the browser's WebGL at native resolution: the page shows it once its meshes are in (view_frame ``viser`` {scene, built}:
the reset it has, scenes sent so far) and sends ``view {pause: true}``; both share one camera (view_frame ``camera``: ours, when it
came from there). A browser without WebGL keeps the frames.
``q`` is the canonical 14D joint vector (6 joints + gripper per arm, 1 = closed) the UI poses its 3D station with.
An adapter is a Python file in ``stations/`` exposing ``make(args) -> StationAdapter``. One client drives the
station at a time. Loopback by default; the UI proxy relays it (``playground/server.py --station ws://...``).

    MUJOCO_GL=egl PYTHONPATH=<ora> <abc-sim python> station_server.py --adapter abc_da --task hang_mug_on_mug_rack
"""

from __future__ import annotations

import os

# One BLAS / OpenMP thread per station process: numpy, scipy and opencv each bring an OpenBLAS pool sized to the
# machine (3 x 112 threads per station here), which wake for every small IK / controller matrix op and fight the
# other stations' pools for the same cores. Set before numpy loads; a launcher's own setting wins.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
import asyncio
import contextlib
import functools
import importlib.util
import inspect
import secrets
import signal
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Protocol

import msgpack
import numpy as np
import websockets

from ora.playground import recording
from ora.playground.presets import JPEG_QUALITY

VIEW_HZ = 30.0  # 3D view frames per second at most (the page shows the newest; a slow link drops stale ones)
VIEW_STEER_HZ = 60.0  # ... while the page drags the camera
VIEW_WINDOW = 2  # view frames in flight (the page grants one back per frame it drew) on a link that queues them ...
VIEW_WINDOW_MAX = 8  # ... and where they come back as fast as the fastest did: a far page still gets every frame of a drag

CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


class StationAdapter(Protocol):
    name: str

    def describe(self) -> dict:
        """{task, prompt, seed, gripper: 'crank'|'linear', shapes: [(h, w, 3) x 3], state_dim, catalog?, variant?,
        variants?, arms?, view?}. Optional ``home(on_tick, speed)`` drives to the home pose; ``view`` + ``view_frame(last)``
        serve the 3D view (stations/abc.py StationView)."""

    def capture(self) -> dict:
        """{images: [HxWx3 uint8 x 3], state: float32[state_dim], q: float32[14], metrics?}; the chunk anchor."""

    def execute(self, actions: np.ndarray, anchor: np.ndarray | None, on_tick: Callable[[], None], speed: float = 1.0, on_start: Callable[[], None] | None = None) -> dict | None:
        """Run one chunk against the last capture, calling ``on_tick()`` after every control step; metrics.
        ``speed`` (0.25..1) slows wall-clock pacing. An adapter that takes
        ``on_start`` calls it once before the first step (the station then advertises ``pipeline``)."""

    def views(self) -> list[np.ndarray]:
        """Current camera images for live previews (any size)."""

    def joints(self) -> np.ndarray:
        """Canonical q14."""

    def reset(self, seed: int | None, task: str | None, variant: str | None = None) -> dict:
        """New episode (scene variation = seed; another task or hardware variant rebuilds the scene); describe()."""

    def close(self) -> None: ...


def _nd(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    return {"__ndarray__": True, "data": a.tobytes(), "dtype": a.dtype.str, "shape": list(a.shape)}


def _from_nd(m) -> np.ndarray | None:
    if m is None:
        return None
    return np.frombuffer(m["data"], dtype=np.dtype(m["dtype"])).reshape(m["shape"])


def _policy_image(image: np.ndarray, quality: int):  # the model's frame: JPEG at quality, or 0 = raw
    from ora.robot.protocol import encode_jpeg_rgb

    return _nd(image) if quality == 0 else encode_jpeg_rgb(image, quality)


# PLAYGROUND_LOCK_SETUP=1: the cameras, preset and sim clock the station starts with are the only ones (a shared public
# deployment: every request then has the same shape and cost, on the setup the model is evaluated with)
LOCKED = os.environ.get("PLAYGROUND_LOCK_SETUP") == "1"


def _pin(role: str) -> None:  # a pool thread onto its role's cores (PLAYGROUND_CPUS_<ROLE>), when set
    cpus = os.environ.get(f"PLAYGROUND_CPUS_{role}")
    if cpus:
        os.sched_setaffinity(0, {int(c) for c in cpus.split(",")})


def _jpeg(image: np.ndarray, quality: int, scale: float = 1.0, bgr: bool = False, sharp: bool = False) -> bytes:
    import cv2

    cv2.setNumThreads(1)  # its own pool too (resize); a JPEG encode is single-threaded anyway
    bgr = np.ascontiguousarray(image) if bgr else cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2BGR)
    if scale != 1.0:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    opts = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    if sharp:  # full-resolution colour (4:4:4): the 3D view's thin edges keep their colour
        opts += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, buf = cv2.imencode(".jpg", bgr, opts)
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def _clean(value):
    """Metrics as msgpack-safe scalars / lists / dicts."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value[:64]]
    if isinstance(value, np.ndarray):
        return _clean(value.reshape(-1)[0].item()) if value.size == 1 else [_clean(v) for v in value.reshape(-1)[:64].tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value if isinstance(value, (bool, int, float, str, type(None))) else str(value)


class StationServer:
    def __init__(self, adapter: StationAdapter, preview_hz: float, preview_scale: float, physics: ThreadPoolExecutor,
                 record_dir: str | None = None):
        self.adapter, self.preview_dt, self.preview_scale = adapter, 1.0 / preview_hz, preview_scale
        self.record_dir, self.rec, self.rec_arm = record_dir, None, False  # rec_arm: a new file at every reset
        self.demo = None  # the top-camera demo video being recorded (demo_video.py)
        self.rec_dir, self.rec_dirs = None, set()  # the folder the operator chose (else --record-dir); folders written
        self.busy = asyncio.Lock()
        self.physics = physics
        self.policy_gate = None
        self.policy_token = None
        self.publish_capture = None
        self.publish_error = None
        self.display_pool, self.display_busy = ThreadPoolExecutor(1, thread_name_prefix="display"), False
        self.view_pool = ThreadPoolExecutor(1, thread_name_prefix="view")  # the 3D view's frames (render)
        self.preview_pool = ThreadPoolExecutor(1, thread_name_prefix="task-preview", initializer=_pin, initargs=("CAMERA",))  # task list shots
        self.view_jpeg_pool = ThreadPoolExecutor(1, thread_name_prefix="view-jpeg", initializer=_pin, initargs=("VIEW",))  # ... their JPEGs

    async def _run(self, fn, *args, **kw):
        """Adapter calls run one at a time on the single physics thread: the EGL render contexts are bound to it."""
        return await asyncio.get_running_loop().run_in_executor(self.physics, functools.partial(fn, *args, **kw))

    def _preview(self, metrics=None, images: bool = True) -> dict:
        if not images:
            return {"type": "preview", "q": _nd(np.asarray(self.adapter.joints(), np.float32)), "metrics": _clean(metrics)}
        t0 = time.monotonic()
        views = self.adapter.views()
        t1 = time.monotonic()
        images = [_jpeg(v, JPEG_QUALITY, self.preview_scale) for v in views]
        tm = getattr(self.adapter, "timing", None)
        if isinstance(tm, dict):
            tm["pv_render_ms"] = tm.get("pv_render_ms", 0) + (t1 - t0) * 1e3
            tm["pv_jpeg_ms"] = tm.get("pv_jpeg_ms", 0) + (time.monotonic() - t1) * 1e3
            tm["pv_n"] = tm.get("pv_n", 0) + 1
        return {"type": "preview", "q": _nd(np.asarray(self.adapter.joints(), np.float32)), "images": images,
                "metrics": _clean(metrics)}  # fmt: skip

    def _hello(self) -> dict:
        d = self.adapter.describe()
        return {"type": "station_hello", "name": self.adapter.name, "task": d.get("task"), "prompt": d.get("prompt"),
                "gripper": d.get("gripper", "crank"), "state_dim": d["state_dim"],
                "cameras": [{"key": k, "shape": list(s)} for k, s in zip(CAMERA_KEYS, d["shapes"])],
                **{k: d[k] for k in ("seed", "spare_seed", "variant", "catalog", "variants", "arms", "view", "view_port", "backgrounds", "room", "table", "camera_pipeline", "camera_presets", "hardware", "preset", "presets", "sim_clock", "sim_clocks", "rig", "home",
                                         "hardware_lease", "gripper_control", "hardware_status", "fault") if k in d},
                **({"locked": True} if LOCKED else {}),
                "pipeline": "on_start" in inspect.signature(self.adapter.execute).parameters,
                "motions": [k for k in ("home", "zero") if hasattr(self.adapter, k)],
                "record": bool(self.record_dir) and recording.available() is None, "recording": self.rec is not None,
                "demo": hasattr(self.adapter, "demo_frame"),  # a top-camera demo video can be recorded (demo_video.py)
                "record_dir": str(Path(self.rec_dir or self.record_dir).expanduser().resolve()) if self.record_dir else None,
                **{k: v for k, v in self._preview().items() if k in ("q", "images")}}  # fmt: skip

    async def handle(self, ws):
        if self.policy_token is not None:
            authorization = ws.request.headers.get("Authorization", "")
            if self.busy.locked() or not secrets.compare_digest(authorization, f"Bearer {self.policy_token}"):
                await ws.close(1008, "station is owned by Mixed Autonomy")
                return
        # The newest tab drives the station: a reload (or a second tab) takes it over instead of waiting for the old
        # socket to time out. The old tab is told why and does not reconnect.
        old = getattr(self, "driver", None)
        if old is not None and self.busy.locked():
            await old.close(4001, "station taken over by a newer tab")
        async with self.busy:
            self.driver = ws
            loop = asyncio.get_running_loop()
            latest, wake = [None], asyncio.Event()

            async def sender():  # newest preview only: stale frames are dropped, never queued
                while True:
                    await wake.wait()
                    wake.clear()
                    msg, latest[0] = latest[0], None
                    if msg is not None:
                        await ws.send(msgpack.packb(msg))

            async def faults():  # real station -> UI: the fault window, on every change (and once on connect)
                seen = None
                while True:
                    if self.adapter.fault_version != seen:
                        seen = self.adapter.fault_version
                        state = await loop.run_in_executor(None, self.adapter.fault_state)
                        await ws.send(msgpack.packb({"type": "fault", **_clean(state)}))
                        if self.rec is not None:  # the recording's /execution + /logs (active faults)
                            why = "; ".join(f"{f.get('device')}: {f.get('detail')}" for f in state.get("faults", []) if f.get("active"))
                            self.rec.put("execution", {"event": "fault", "fault_state": state, "fault": why or None})
                    await asyncio.sleep(0.05)

            pusher, tasks = asyncio.create_task(sender()), set()
            executions = set()
            if hasattr(self.adapter, "fault_state"):
                tasks.add(asyncio.create_task(faults()))
            try:
                await ws.send(msgpack.packb(await self._run(self._hello)))
                flow = {"flight": collections.deque(), "window": float(VIEW_WINDOW), "base": float("inf"), "wake": asyncio.Event(), "granted": loop.time(), "paused": False, "fresh": False}  # the view's frames in flight
                if getattr(self.adapter, "view", None) is not None:
                    tasks.add(asyncio.create_task(self._viewer(ws, loop, flow)))
                async for raw in ws:
                    m = msgpack.unpackb(raw)
                    if self.policy_gate is not None and m.get("type") not in ("capture", "execute"):
                        await ws.send(msgpack.packb({"type": "reply", "id": m.get("id"), "error": "Mixed Autonomy station mode"}))
                        continue
                    if m.get("type") == "view":  # the page's camera / size / frame credits: no reply
                        try:
                            if "grant" in m:  # the page drew a frame: one more may be in flight
                                self._view_granted(flow, max(0, int(m["grant"])), loop.time())
                            if "camera" in m or "size" in m:
                                self.adapter.view.steer(m)
                            if m.get("chunk") is False and hasattr(self.adapter, "hide_chunk"):  # Home / Zero Joint pressed: the dots go now,
                                loop.run_in_executor(None, self.adapter.hide_chunk)  # not when the ramp gets the physics thread
                            if "pause" in m:  # the page shows its own view (viser): no frames; resumed: one at once
                                flow["paused"], flow["fresh"] = bool(m["pause"]), not m["pause"]
                        except (KeyError, TypeError, ValueError) as exc:
                            print(f"[station] view: {exc}"[:300], flush=True)
                        flow["wake"].set()
                        continue
                    if m.get("type") == "record_event":  # fire and forget: into the recorder's bounded queue
                        if self.rec is not None:
                            self.rec.put("event", m.get("event"))
                        continue
                    if m.get("type") == "task_preview":  # a task's top-camera shot: rendered off the loop, replied when done
                        tasks.add(asyncio.create_task(self._task_preview(ws, m, loop)))
                        tasks.difference_update([t for t in tasks if t.done()])
                        continue
                    if m.get("type") == "execute" and hasattr(self.adapter, "submit"):
                        if self.policy_gate is not None and any(not task.done() for task in executions):
                            reply = {"type": "reply", "id": m.get("id"), "error": "action chunk already in flight"}
                            await ws.send(msgpack.packb(reply))
                            continue
                        # FOH lookahead: chunk k+1 is planned and queued while chunk k plays, so the
                        # successor joins at the boundary; its reply goes out when it finishes.
                        task = asyncio.create_task(self._execute_streamed(ws, m, loop, latest, wake))
                        tasks.add(task)
                        if self.policy_gate is not None:
                            executions.add(task)
                            task.add_done_callback(executions.discard)
                        tasks.difference_update([t for t in tasks if t.done()])
                        continue
                    try:
                        reply = await self.dispatch(m, loop, latest, wake)
                    except Exception as exc:  # report to the UI; the station stays up
                        reply = {"error": f"{type(exc).__name__}: {exc}"[:500]}
                    await ws.send(msgpack.packb({"type": "reply", "id": m.get("id"), **reply}))
            except websockets.ConnectionClosed:
                pass
            finally:
                if self.policy_gate is not None:
                    self.policy_gate.clear()
                pusher.cancel()
                for t in tasks:
                    t.cancel()
                if self.rec is not None:  # the driver is gone: its episode file ends here
                    self.rec_arm = False
                    await self._rec_finish(self._rec_detach(), "disconnected", push=False)
                if hasattr(self.adapter, "set_gravity"):  # no connected client = gravity compensation
                    await self._run(self.adapter.set_gravity, True)

    async def _viewer(self, ws, loop, flow):
        """The 3D view while this client drives: a frame whenever what it shows changed (rendered on the view thread, its JPEG encoded on the
        view thread), at most VIEW_HZ (VIEW_STEER_HZ while the page steers), and only while the page has credits (it
        grants one per frame drawn, _view_granted: a slow link or tab never queues stale frames; without grants, one frame a second).
        A failure goes to the page once (display only: the station runs on)."""
        last, err, sent, ship = None, None, -1.0, None
        try:
            await asyncio.sleep(0.02)  # the page's first view message (its size, sent on connect) is read first
            while True:
                if ship is not None and ship.done() and not ship.cancelled() and ship.exception() is not None:
                    raise ship.exception()  # the client is gone
                steered = flow["wake"].is_set()
                flow["wake"].clear()
                if flow["paused"]:
                    await self._view_wait(flow, 5.0)
                    continue
                if flow["fresh"]:
                    flow["fresh"], last = False, None
                if len(flow["flight"]) >= int(flow["window"]):
                    if loop.time() - max(flow["granted"], sent) < 1.0:
                        await self._view_wait(flow, 1.0)
                        continue
                    flow["flight"].clear()  # a page that never grants (or lost one): a trickle
                    flow["window"] = float(VIEW_WINDOW)
                t = loop.time()
                try:
                    image, last = await loop.run_in_executor(self.view_pool, self.adapter.view_frame, last)
                except Exception as exc:  # noqa: BLE001 - a GL failure, a scene mid-swap: report, retry
                    why = f"{type(exc).__name__}: {exc}"[:300]
                    if why != err:
                        err = why
                        print(f"[station] 3D view: {why}", flush=True)
                        await ws.send(msgpack.packb({"type": "view_frame", "error": why}))
                    await asyncio.sleep(1.0)
                    continue
                if image is not None:  # its JPEG is encoded on the view-jpeg thread while the next frame draws
                    err, sent = None, loop.time()
                    flow["flight"].append(sent)
                    ship = asyncio.ensure_future(self._view_ship(ws, loop, ship, image, {"scene": last[1], **self._view_extra()}))
                period = 1.0 / (VIEW_STEER_HZ if steered or flow["wake"].is_set() else VIEW_HZ)
                await asyncio.sleep(max(0.0, period - (loop.time() - t)))  # a frame that took the whole period: the next at once
                if image is None:  # nothing moved: the next pose poll, or at once when the page steers
                    await self._view_wait(flow, max(0.0, 1.0 / VIEW_HZ - (loop.time() - t)))
        except websockets.ConnectionClosed:
            pass
        finally:
            if ship is not None:
                ship.cancel()

    async def _task_preview(self, ws, m, loop):
        try:
            if not hasattr(self.adapter, "task_preview"):
                raise ValueError("this station has no task previews")
            reply = {"jpeg": await loop.run_in_executor(self.preview_pool, self.adapter.task_preview, str(m.get("task")))}
        except Exception as exc:  # noqa: BLE001 - display only
            reply = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        with contextlib.suppress(websockets.ConnectionClosed):
            await ws.send(msgpack.packb({"type": "reply", "id": m.get("id"), **reply}))

    @staticmethod
    def _view_granted(flow, n: int, now: float) -> None:
        """The page drew ``n`` frames. How long each took to come back sets how many may be in flight: one more (to
        VIEW_WINDOW_MAX) per four that took about as long as the fastest so far, so a drag keeps its frame rate over a
        long round trip; fewer (to VIEW_WINDOW) once they take longer: they queue on the way, and a queue is lag."""
        for _ in range(min(n, len(flow["flight"]))):
            took = now - flow["flight"].popleft()
            flow["base"] = min(flow["base"], took)
            if took <= 1.25 * flow["base"] + 0.03:
                flow["window"] = min(float(VIEW_WINDOW_MAX), flow["window"] + 0.25)
            elif took > 1.5 * flow["base"] + 0.06:
                flow["window"] = max(float(VIEW_WINDOW), 0.7 * flow["window"])
        flow["granted"] = now

    def _view_extra(self) -> dict:
        """With the browser's own view (viser): which scene it has ({scene, built}), and our camera when it came from there."""
        vz, v = getattr(self.adapter, "viser", None), self.adapter.view
        return {} if vz is None else {"viser": vz.state(), **({"camera": v.camera} if v.followed and v.camera else {})}

    async def _view_ship(self, ws, loop, prev, image, extra):
        """One view frame to the page: encoded off the view thread, sent after the frame before it."""
        jpeg = await loop.run_in_executor(self.view_jpeg_pool, lambda: _jpeg(image, JPEG_QUALITY, bgr=True, sharp=True))
        if prev is not None and not prev.done():
            await asyncio.wait([prev])
        await ws.send(msgpack.packb({"type": "view_frame", "jpeg": jpeg, **extra}))

    @staticmethod
    async def _view_wait(flow, timeout):
        try:
            await asyncio.wait_for(flow["wake"].wait(), timeout)
        except asyncio.TimeoutError:
            pass

    def _view_jpeg(self, last):  # view thread: the adapter's next frame (None: unchanged), its scene and key
        image, key = self.adapter.view_frame(last)
        return (None, None, last) if image is None else (_jpeg(image, JPEG_QUALITY, bgr=True, sharp=True), key[1], key)  # view frames: BGR

    async def _execute_streamed(self, ws, m, loop, latest, wake):
        """execute through ``adapter.submit``: plan + enqueue now, the pipelined capture at the chunk's first row
        (the copy taken on the physics thread), q previews while it plays, the reply when it finishes."""
        a = self.adapter
        try:
            speed = float(m.get("speed", 1.0))
            if not 0.25 <= speed <= 1.0:
                raise ValueError("playback speed must be between 0.25 and 1.0")
            t0 = time.monotonic()
            actions = _from_nd(m["actions"])
            extra = {}
            if self.policy_gate is not None:
                generation = m.get("policy_generation")
                if m.get("pipeline") is not None or not self.policy_gate.allows(generation):
                    raise ValueError("inactive policy generation or pipelined execution")
                extra["policy_guard"] = lambda: self.policy_gate.allows(generation)
            job = await self._run(a.submit, actions, speed, m.get("pipeline") is not None, **extra)
            if self.rec is not None:
                self.rec.chunk(m, actions, job)
            timing = dict(getattr(a, "timing", None) or {})
            if m.get("pipeline") is not None:
                # The policy frame first: rendered and JPEG-encoded on the adapter's camera threads the moment the
                # chunk-start copy exists, packed and sent. Display JPEGs (display: the page's small frames) follow
                # as their own message, off this path, and are skipped while a previous one is still encoding.
                quality = int(m["pipeline"])
                if hasattr(a, "capture_started"):
                    cap = await asyncio.wrap_future(a.capture_started(job, lambda im: _policy_image(im, quality)))
                    images = cap and cap["jpegs"]
                else:
                    snap = await asyncio.wrap_future(job.started)
                    cap = None if snap is None else await self._run(a.capture, snap)  # None: dropped (reset / home)
                    images = cap and [_policy_image(im, quality) for im in cap["images"]]
            if m.get("pipeline") is not None and cap is not None:
                display, rec = bool(m.get("display")), self.rec
                seq = {} if rec is None else {"capture_seq": rec.observation(cap, m.get("id"), quality)}
                if rec is not None:
                    rec.put("execution", {"event": "chunk_start", "chunk": job.identity, "copy_monotonic_s": cap.get("t_copy")})
                data = msgpack.packb({"type": "capture", "id": m.get("id"), **seq, "images": images, "shapes": [list(im.shape) for im in cap["images"]],
                                      "state": _nd(np.asarray(cap["state"], np.float32)), "q": _nd(np.asarray(cap["q"], np.float32)),
                                      "metrics": _clean(cap.get("metrics")), "prompt": cap.get("prompt"),
                                      **({"display_follows": True} if display else {})})  # fmt: skip
                sent, t1 = time.monotonic(), cap.get("t_copy")
                if t1 is not None:  # copy at the chunk start -> policy capture handed to the socket
                    timing.update(start_ms=(t1 - t0) * 1e3, cap_render_ms=(sent - t1) * 1e3, cap_send_ms=(sent - t1) * 1e3)
                await ws.send(data)
                if display and not self.display_busy:
                    self.display_busy = True
                    asyncio.create_task(self._display(ws, m.get("id"), cap["images"]))
            while not job.done.done():
                await asyncio.sleep(1 / 30)
                msg = self._preview(a.metrics, False)
                latest[0] = msg
                wake.set()
            metrics = await asyncio.wrap_future(job.done)
            timing["execute_ms"] = (time.monotonic() - t0) * 1e3
            if self.rec is not None:
                self.rec.put("execution", {"event": "chunk_done", "chunk": job.identity, "metrics": dict(metrics or {})})
            if m.get("capture") is not None:
                reply = {**await self._capture(int(m["capture"]), bool(m.get("display")), m.get("id")), "exec_metrics": _clean(metrics), "timing": _clean(timing)}
            else:
                reply = {"q": _nd(np.asarray(a.joints(), np.float32)), "metrics": _clean(metrics), "timing": _clean(timing)}
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # report to the UI; the station stays up
            reply = {"error": f"{type(exc).__name__}: {exc}"[:500]}
            if self.rec is not None:
                self.rec.put("execution", {"event": "error", "fault": reply["error"]})
        try:
            await ws.send(msgpack.packb({"type": "reply", "id": m.get("id"), **reply}))
        except websockets.ConnectionClosed:
            pass

    async def _display(self, ws, mid, images):
        """The page's preview-size JPEGs of a policy capture, encoded off the loop after the policy frame went out."""
        try:
            loop = asyncio.get_running_loop()
            jpegs = await loop.run_in_executor(self.display_pool, lambda: [_jpeg(im, JPEG_QUALITY, self.preview_scale) for im in images])
            await ws.send(msgpack.packb({"type": "capture_display", "id": mid, "display": jpegs}))
        except Exception:  # display only: a closed socket or a failed encode never touches the robot loop
            pass
        finally:
            self.display_busy = False

    def _ticker(self, loop, latest, wake, images: bool = True):
        last = [0.0]

        def on_tick(metrics=None):  # physics thread: render at most preview_hz, hand the newest to the sender
            now = time.monotonic()
            if not images or now - last[0] >= self.preview_dt:  # q-only previews are free: every tick
                last[0] = now
                msg = self._preview(metrics, images)
                loop.call_soon_threadsafe(lambda: (latest.__setitem__(0, msg), wake.set()))

        return on_tick

    async def _capture(self, quality: int, display: bool = False, mid=None) -> dict:
        cap = await self._run(self.adapter.capture)
        if self.publish_capture is not None:
            try:
                self.publish_capture(cap)  # reuse the policy snapshot; outside the physics/control thread
                self.publish_error = None
            except Exception as exc:  # observability loss must not reject an otherwise valid policy capture
                why = f"{type(exc).__name__}: {exc}"[:300]
                if why != self.publish_error:
                    print(f"[station] Mixed Autonomy publication: {why}", flush=True)
                self.publish_error = why
        return self._capture_now(cap, quality, display, mid)

    def _capture_now(self, cap: dict, quality: int, display: bool = False, mid=None) -> dict:
        """display: also preview-size JPEGs (~1/4 the bytes), what the page shows; the model gets ``images``."""
        rec = self.rec
        now = time.monotonic()
        captured_at = time.time_ns() - int((now - (cap.get("t_copy") or now)) * 1e9)
        return {**({} if rec is None else {"capture_seq": rec.observation(cap, mid, quality)}), "images": [_policy_image(im, quality) for im in cap["images"]], "shapes": [list(im.shape) for im in cap["images"]],
                "state": _nd(np.asarray(cap["state"], np.float32)), "q": _nd(np.asarray(cap["q"], np.float32)),
                "metrics": _clean(cap.get("metrics")), "prompt": cap.get("prompt"),
                "capture_time_ns": captured_at,
                **({"display": [_jpeg(im, JPEG_QUALITY, self.preview_scale) for im in cap["images"]]} if display else {})}  # fmt: skip

    async def _phased(self, loop, fn) -> dict:
        """A scene change, its phases (adapter.on_phase keys, then "frames") pushed to the driver tab's wait box ahead
        of the reply; returns the new hello."""
        a = self.adapter

        def phase(key):  # physics thread (or the loop): sends keep their order
            loop.call_soon_threadsafe(asyncio.ensure_future, self.driver.send(msgpack.packb({"type": "progress", "phase": key})))

        a.on_phase = phase
        try:
            await self._run(fn)
            phase("frames")
            return await self._run(self._hello)
        finally:
            a.on_phase = None

    async def dispatch(self, m, loop, latest, wake) -> dict:
        a = self.adapter
        if m["type"] == "capture":
            return await self._capture(int(m.get("quality", 85)), bool(m.get("display")), m.get("id"))
        if m["type"] == "execute":
            # pipelined: every chunk start already renders a capture, so previews carry only q (a 3-camera render
            # is ~50 ms on the physics thread: three per chunk halved the robot's speed)
            on_tick = self._ticker(loop, latest, wake, images=m.get("pipeline") is None)
            speed = float(m.get("speed", 1.0))
            if not 0.25 <= speed <= 1.0:
                raise ValueError("playback speed must be between 0.25 and 1.0")
            on_start = None
            if m.get("pipeline") is not None:  # physics thread, before the first step: capture, encode, hand to the loop
                def on_start(q=int(m["pipeline"]), mid=m.get("id")):
                    t0 = time.monotonic()
                    cap = a.capture()
                    t1 = time.monotonic()
                    msg = {"type": "capture", "id": mid, **self._capture_now(cap, q, True, mid)}
                    a.timing.update(cap_render_ms=(t1 - t0) * 1e3, cap_jpeg_ms=(time.monotonic() - t1) * 1e3)
                    loop.call_soon_threadsafe(asyncio.ensure_future, self.driver.send(msgpack.packb(msg)))
            t0, actions = time.monotonic(), _from_nd(m["actions"])
            if self.rec is not None:
                self.rec.chunk(m, actions)
            metrics = await self._run(a.execute, actions, _from_nd(m.get("anchor")), on_tick, speed, *([on_start] if on_start else []))
            timing = {**(getattr(a, "timing", None) or {}), "execute_ms": (time.monotonic() - t0) * 1e3}
            if self.rec is not None:
                self.rec.put("execution", {"event": "chunk_done", "metrics": dict(metrics or {})})
            if m.get("capture") is not None:  # the next observation rides on the reply: one round trip less per step
                return {**await self._capture(int(m["capture"]), bool(m.get("display")), m.get("id")), "exec_metrics": _clean(metrics), "timing": _clean(timing)}
            return {"q": _nd(np.asarray(a.joints(), np.float32)), "metrics": _clean(metrics), "timing": _clean(timing)}
        if m["type"] in ("home", "zero"):  # Return to Home / Zero Joint: ramp the joints there, grippers open
            if not hasattr(a, m["type"]):
                raise ValueError(f"this station has no {m['type']} motion")
            speed = float(m.get("speed", 1.0))
            if self.rec is not None:
                self.rec.put("execution", {"event": m["type"]})
            metrics = await self._run(getattr(a, m["type"]), self._ticker(loop, latest, wake), speed, **{k: True for k in ("relax", "if_away") if m.get(k)})
            return {"q": _nd(np.asarray(a.joints(), np.float32)), "metrics": _clean(metrics), "timing": _clean(getattr(a, "timing", None))}
        if m["type"] in ("cameras", "preset") and LOCKED:
            raise ValueError("this station's cameras, preset and sim clock are fixed")
        if m["type"] == "cameras":  # per-camera render -> crop -> zoom (the camera pipeline), or a preset
            if not hasattr(a, "set_cameras"):
                raise ValueError("this station has fixed cameras")
            await self._run(a.set_cameras, m.get("preset"), m.get("cameras"))
            hello = await self._run(self._hello)
            return {k: hello.get(k) for k in ("q", "images", "cameras", "camera_pipeline", "camera_presets", "task", "prompt", "seed")}
        if m["type"] == "frames":  # full render frames (before crop / zoom), to draw a crop on
            frames = await self._run(a.frames)
            return {"images": [_jpeg(f, int(m.get("quality", 85))) for f in frames], "shapes": [list(f.shape) for f in frames]}
        if m["type"] == "preset":  # a playground preset (presets.py): the station's part (cameras, sim clock)
            if not hasattr(a, "set_preset"):
                raise ValueError("this station has no presets")
            await self._run(a.set_preset, m.get("name"), m.get("sim_clock"))
            hello = await self._run(self._hello)
            return {k: hello.get(k) for k in ("q", "images", "cameras", "camera_pipeline", "camera_presets", "preset", "sim_clock")}
        if m["type"] == "background":  # room / table appearance (visual only)
            if not hasattr(a, "background"):
                raise ValueError("this station has no backgrounds")
            hello = await self._phased(loop, lambda: a.background(m.get("room"), m.get("table")))
            return {k: hello.get(k) for k in ("q", "images", "room", "table")}
        if m["type"] == "reset":
            extra = {"variant": m.get("variant"), "randomization": m["randomization"]} if m.get("randomization") else {"variant": m["variant"]} if m.get("variant") else {}
            old = self._rec_detach()  # the episode's file ends with its scene, finalized in the background
            if old is not None:
                asyncio.create_task(self._rec_finish(old, "reset"))
            hello = await self._phased(loop, lambda: a.reset(m.get("seed"), m.get("task"), *extra.values()))
            if self.rec_arm:
                self._rec_open(await self._run(a.describe))
            return {k: hello.get(k) for k in ("q", "images", "task", "prompt", "seed", "spare_seed", "gripper", "variant", "hardware", "cameras", "name", "view", "view_port", "room", "table", "camera_pipeline", "camera_presets", "preset", "sim_clock")}
        if m["type"] in ("gravity", "gripper_mode", "gripper_velocity", "hardware"):  # real station: lease, gripper drives
            if not hasattr(a, "hardware"):
                raise ValueError("this station has no hardware controls")
            call = {"gravity": lambda: a.set_gravity(bool(m.get("on", True))), "hardware": a.hardware,
                    "gripper_mode": lambda: a.gripper_mode(m.get("mode"), float(m.get("torque_cap_nm", 3.0))),
                    "gripper_velocity": lambda: a.gripper_velocity(float(m.get("rad_s", 0.0)))}[m["type"]]
            return {"hardware_status": _clean(await asyncio.get_running_loop().run_in_executor(None, call))}
        if m["type"] == "resume":  # real station: the operator resumes a held station (every fault cleared)
            if not hasattr(a, "resume"):
                raise ValueError("this station has no fault hold")
            return {"fault": _clean(await asyncio.get_running_loop().run_in_executor(None, a.resume))}
        if m["type"] == "record":
            return {"recording": await self._record(m)}
        if m["type"] == "demo":
            return {"demo": await self._demo(m)}
        if m["type"] == "reveal":
            return {"opened": await asyncio.to_thread(self._reveal, str(m.get("path") or ""))}
        if m["type"] == "drain":  # the driver sends no more chunks: lockstep plays the queued ones out
            if hasattr(a, "drain"):
                await self._run(a.drain)
            return {}
        raise ValueError(f"unknown station message {m['type']!r}")


    # episode recording (recording.py): the station only enqueues; files open / close off the robot's threads ------
    async def _record(self, m) -> dict:
        if not m.get("on"):
            self.rec_arm, rec = False, self._rec_detach()
            return await self._rec_finish(rec, "stopped") if rec is not None else {}
        if self.rec is not None:
            return self.rec.status()
        err = recording.available() or (None if m.get("path") or self.record_dir else "this station runs without --record-dir")
        if err:
            raise RuntimeError(err)
        if m.get("dir"):
            self.rec_dir = await asyncio.to_thread(self._writable, str(m["dir"]))
        self.rec_arm = not m.get("path")  # an explicit file is one episode; the UI's recording rolls at every reset
        self._rec_open(await self._run(self.adapter.describe), m.get("path"))
        return self.rec.status()

    @staticmethod
    def _writable(folder: str) -> str:
        """The operator's folder on this machine as an absolute path: created if missing, proven writable."""
        path = Path(folder).expanduser()
        if not path.is_absolute():
            raise RuntimeError(f"give the full path of the folder (got {folder!r})")
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / f".write-test-{secrets.token_hex(4)}"
            probe.write_bytes(b"")
            probe.unlink()
        except OSError as exc:
            raise RuntimeError(f"cannot write in {path}: {exc.strerror or exc}") from None
        return str(path.resolve())

    def _reveal(self, path: str) -> str:
        """Open a recording's folder in this machine's file manager (only folders this station recorded into)."""
        folder = Path(path).expanduser().resolve()
        folder = folder if folder.is_dir() else folder.parent
        if str(folder) not in self.rec_dirs:
            raise RuntimeError("not a folder of this station's recordings")
        if sys.platform.startswith("win"):
            os.startfile(str(folder))  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:  # a station started from a terminal multiplexer or ssh has no display set: use this user's desktop session
            env, run = dict(os.environ), Path(f"/run/user/{os.getuid()}")
            if not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
                x = sorted(Path("/tmp/.X11-unix").glob("X*")) if Path("/tmp/.X11-unix").is_dir() else []
                if not x or not shutil.which("xdg-open"):
                    raise RuntimeError(f"this machine has no desktop session to open a file manager in; the folder is {folder}")
                env["DISPLAY"] = ":" + x[0].name[1:]
                auth = next((p for p in (run / "gdm/Xauthority", Path.home() / ".Xauthority") if p.exists()), None)
                if auth and "XAUTHORITY" not in env:
                    env["XAUTHORITY"] = str(auth)
            if (run / "bus").exists():
                env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={run / 'bus'}")
            subprocess.Popen(["xdg-open", str(folder)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return str(folder)

    def _rec_open(self, d: dict, path=None):
        if path is None:
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            seed = "" if d.get("hardware_lease") else f"-seed{int(d.get('seed') or 0):03d}"  # a real cell has no seed
            path = Path(self.rec_dir or self.record_dir).expanduser().resolve() / f"{d.get('task') or 'episode'}{seed}-{stamp}-{secrets.token_hex(2)}.mcap"
        self.rec_dirs.add(str(Path(path).resolve().parent))
        meta = {k: d.get(k) for k in ("task", "prompt", "seed", "variant", "gripper", "preset", "sim_clock", "rig", "camera_pipeline", "room", "table")}
        self.rec = recording.Recorder(path, {"station": self.adapter.name, **meta})
        self.adapter.rec_tap = self.rec.ring.push  # the control loop's per-tick row (None: off)
        env = getattr(self.adapter, "env", None)
        if env is not None and hasattr(self.adapter, "sim_tap"):  # sim: the scene + full state for a re-render
            self.rec.sim = recording.SimStateLog(path, env.model)
            self.adapter.sim_tap = self.rec.sim.tap
        asyncio.ensure_future(self._rec_push())

    def _rec_detach(self):
        rec, self.rec = self.rec, None
        self.adapter.rec_tap = None
        if hasattr(self.adapter, "sim_tap"):
            self.adapter.sim_tap = None
        return rec

    async def _rec_finish(self, rec, reason: str, push: bool = True) -> dict:
        saved = await asyncio.get_running_loop().run_in_executor(None, rec.close, reason)  # never the physics thread
        print(f"recording {reason}: {saved}", flush=True)
        if push:
            await self._rec_push(saved)
        return saved

    async def _demo(self, m) -> dict:
        """Top-camera demo video on / off (demo_video.py): its own thread; the finished file is pushed as demo {saved}."""
        from ora.playground import demo_video

        if not m.get("on"):
            if self.demo is not None:
                self.demo.stop()
            return {"active": self.demo is not None and self.demo.active}
        if self.demo is not None and self.demo.active:
            return {"active": True}
        a, loop = self.adapter, asyncio.get_running_loop()
        if not a.demo_idle():
            raise RuntimeError("Pause the robot first: a demo is recorded while it is not running")
        folder = await asyncio.to_thread(self._writable, str(m.get("dir") or self.rec_dir or self.record_dir or ""))
        self.rec_dirs.add(folder)

        def done(rec):  # the recorder's thread
            asyncio.run_coroutine_threadsafe(self._demo_push(rec.result()), loop)

        self.demo = demo_video.TopCameraRecorder(a.demo_frame, a.demo_idle, folder, on_done=done)
        asyncio.ensure_future(self._demo_tick(self.demo))
        return {"active": True, "size": list(demo_video.SIZE), "fps": demo_video.FPS, "max_seconds": demo_video.MAX_SECONDS}

    async def _demo_tick(self, rec):  # progress, once a second
        while rec.active:
            await self._demo_push(None, rec)
            await asyncio.sleep(1.0)

    async def _demo_push(self, saved=None, rec=None):
        msg = {"type": "demo", "active": saved is None, **({"seconds": round(rec.seconds, 1), "frames": rec.frames} if rec else {}), **({"saved": saved} if saved else {})}
        try:
            await self.driver.send(msgpack.packb(_clean(msg)))
        except (AttributeError, websockets.ConnectionClosed):
            pass

    async def _rec_push(self, saved=None):
        rec = self.rec
        msg = {"type": "recording", "active": rec is not None, **({"file": rec.path.name} if rec else {}), **({"saved": saved} if saved else {})}
        try:
            await self.driver.send(msgpack.packb(_clean(msg)))
        except (AttributeError, websockets.ConnectionClosed):
            pass


def load_adapter(name: str, args) -> StationAdapter:
    module_name = "abc_da" if name == "abc" else name
    path = Path(__file__).with_name("stations") / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"agent_ui_station_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make(args)


async def main_async(args):
    cpus = os.environ.get("PLAYGROUND_CPUS_SERVER")  # the event loop and the pools it starts (stations pin their own)
    if cpus:
        os.sched_setaffinity(0, {int(c) for c in cpus.split(",")})
    physics = ThreadPoolExecutor(1, thread_name_prefix="physics")  # owns the sim and its GL contexts, start to end
    adapter = await asyncio.get_running_loop().run_in_executor(physics, load_adapter, args.adapter, args)
    server = StationServer(adapter, args.preview_hz, args.preview_scale, physics, args.record_dir)
    try:
        await asyncio.get_running_loop().run_in_executor(physics, server._hello)  # warm the GL renderers: first hello 1.7 s -> ~70 ms
        if getattr(adapter, "view", None) is not None:  # warm the 3D view's Vulkan context, tone table and scene
            adapter.view.render_executor = server.view_pool
            await asyncio.get_running_loop().run_in_executor(server.view_pool, server._view_jpeg, None)
        if hasattr(adapter, "settle"):  # real station: the warm-up above stalled its threads; ready = every device healthy again
            await asyncio.get_running_loop().run_in_executor(None, adapter.settle)
        if args.ma_model:
            await run_mixed_autonomy(server, args)
            return
        async with websockets.serve(server.handle, args.host, args.port, max_size=None, compression=None, ping_timeout=120):
            print(f"STATION_READY ws://{args.host}:{args.port} adapter={args.adapter} name={adapter.name}", flush=True)
            await asyncio.Future()
    finally:  # Ctrl-C / SIGTERM: a real station disables its motors here
        physics.submit(adapter.close).result()


async def run_mixed_autonomy(server: StationServer, args) -> None:
    import json
    from contextlib import ExitStack

    from mixed_autonomy import CommandConsumer, JointState, MediaProducer, StatePublisher

    from ora.playground.ma_bridge import OraPolicyBridge, PolicyGate, endpoint_config

    description = await server._run(server.adapter.describe)
    config = endpoint_config(
        args.ma_robot, args.ma_shm,
        [{"key": key, "shape": shape} for key, shape in zip(CAMERA_KEYS, description["shapes"], strict=True)],
        tuple(server.adapter.policy_joint_names), trace=not args.ma_no_trace,
    )
    server.policy_gate = PolicyGate()
    server.policy_token = secrets.token_urlsafe(32)
    with ExitStack() as roles:
        consumer = roles.enter_context(CommandConsumer(config))
        state = roles.enter_context(StatePublisher(config))
        media = roles.enter_context(MediaProducer(config))

        def publish(cap):
            stamp = int(cap.get("t_copy", time.monotonic()) * 1e9)
            joints = JointState("arm_joints", position=tuple(map(float, cap["q"])))
            outcomes = [("state", state.try_publish_state(timestamp_ns=stamp, values=(joints,)))]
            outcomes.extend(
                (name, camera.try_publish(np.ascontiguousarray(image), timestamp_ns=stamp))
                for (name, camera), image in zip(media.cameras.items(), cap["images"], strict=True)
            )
            failed = [
                f"{name}={outcome.status.name.lower()}:{outcome.reason.value}"
                for name, outcome in outcomes
                if not outcome.ok
            ]
            if failed:
                raise RuntimeError(", ".join(failed))

        server.publish_capture = publish
        # The private, authenticated station socket shares the bridge process and accepts no legacy drivers.
        async with websockets.serve(
            server.handle,
            "127.0.0.1",
            0,
            max_size=16 * 1024 * 1024,
            compression=None,
        ) as local:
            port = local.sockets[0].getsockname()[1]
            headers = json.loads(args.ma_model_headers.read_text()) if args.ma_model_headers else None
            bridge = OraPolicyBridge(consumer, server.policy_gate, trace=not args.ma_no_trace)
            await bridge.run(
                args.ma_model,
                f"ws://127.0.0.1:{port}",
                server.policy_token,
                args.ma_ora_robot_id,
                headers,
                on_ready=lambda: print(
                    f"ORA_MA_READY robot={args.ma_robot} model={args.ma_model} adapter={args.adapter}",
                    flush=True,
                ),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--adapter", default="abc_da", help="stations/<name>.py")
    p.add_argument("--preview-hz", type=float, default=10.0, help="live camera previews while a chunk executes")
    p.add_argument("--preview-scale", type=float, default=1.0)
    p.add_argument("--task", default="hang_mug_on_mug_rack", help="ABC task")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", default=None, help="YAM hardware preset (ora VARIANT_LABELS): gripper + camera mounts (sim: abc_crank; a real station's 3D view: the YAM cell with linear grippers)")
    p.add_argument("--view-port", type=int, help="also serve the 3D view as a loopback viser scene on this port (drawn by the browser's WebGL; the UI host proxies it under /view/)")
    p.add_argument("--no-view", dest="view", action="store_false", help="no 3D view (drawn here and sent as JPEG frames by default)")
    p.add_argument("--rig", default="yam_box", help="yam_real: ora.robot.yam_hardware.RIGS (yam_box, yam)")
    p.add_argument("--scenes", default=None, help="yam_real: directory of exported sim scenes (tools/export_scenes.py) the 3D view draws; "
                   "default: the rig's own plain model")
    p.add_argument("--rest-pose", default=None, help="yam_real: JSON {rest: [14 joints]} for Home (default: the sim home pose)")
    p.add_argument("--gripper-modes", action=argparse.BooleanOptionalAction, default=None,
                   help="yam_real: MIT / FORCE_POS gripper drives (default the rig's: yam_box on; off: the SDK's MIT + clog limiter only)")
    p.add_argument("--preset", default=None, help="playground preset (presets.py; abc_da: abc-sim)")
    p.add_argument("--sim-clock", default=None, help="sim station clock: lockstep or realtime (default: the preset's)")
    p.add_argument("--record-dir", default=None, help="the UI's episode MCAPs (record button) are written here first")
    p.add_argument("--ma-model", help="Ora model WebSocket URL; enables Mixed Autonomy station ownership")
    p.add_argument("--ma-robot", default="ora", help="Mixed Autonomy robot and SDK endpoint name")
    p.add_argument("--ma-ora-robot-id", default="yam-hardware", help="robot_id sent to the Ora model session")
    p.add_argument("--ma-shm", type=Path, help="explicit SDK control mapping path")
    p.add_argument("--ma-model-headers", type=Path, help="optional JSON model WebSocket headers")
    p.add_argument("--ma-no-trace", action="store_true", help="disable live policy traces")
    args = p.parse_args()
    if args.ma_model and args.adapter not in ("abc", "abc_da"):
        p.error("Mixed Autonomy requires a station adapter with a playback generation gate (ABC simulator)")
    if args.ma_model:
        args.view, args.view_port = False, None
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # systemd stop = Ctrl-C
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
