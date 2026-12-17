"""Serve the agent UI and relay its browser connections to allow-listed model and station servers.

The browser speaks the streaming MsgPack protocol (ora.robot.protocol) itself (static/protocol.js) and renders everything
(cameras, 3D station, FK, overlays). This process only serves files and relays bytes: model and station
WebSockets frame for frame, the model's HTTP ``/health`` and ``/video-estimate``, and appended bytes of
allow-listed diagnostics JSONL files. ``/tools`` adds two local media utilities: dictation with a local
voice transcriber (whisper.cpp ``whisper-cli`` + ``ggml-tiny.en-q5_1``, same flags as the station voice worker)
and video conversion to H.264 MP4 (ffmpeg) for uploads the model server should not have to guess at. Loopback by
default.

    python -m ora.playground.server --port 8770 --model ws://127.0.0.1:18361 \\
        [--station ws://127.0.0.1:8790] [--diagnostics /path/gripper.jsonl]
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import hashlib
import ipaddress
import json
import mimetypes
import os
import re
import secrets
import shutil
import tempfile
import time
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import msgpack
import websockets
from websockets.datastructures import Headers
from websockets.http11 import Response

STATIC = Path(__file__).with_name("static")
DIAG_CHUNK = 4 << 20
MEDIA_MAX = 100_000_000  # ora.robot.protocol.CHAT_ATTACHMENT_MAX_BYTES
VOICE_SECONDS = 15  # voice_worker.MAX_SECONDS
VOICE_ROOT = Path.home() / ".local/share/yam-voice"


async def _run(*args, timeout=120):
    proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    try:
        _, err = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError(f"{Path(args[0]).name} timed out")
    if proc.returncode:
        raise RuntimeError(f"{Path(args[0]).name} failed: {err.decode(errors='replace').strip().splitlines()[-1:]}")


class MediaTools:
    """Dictation (whisper.cpp) and video -> MP4 (ffmpeg), on this host."""

    def __init__(self, whisper: str | None, model: str | None):
        self.ffmpeg = shutil.which("ffmpeg")
        self.whisper = whisper or os.environ.get("YAM_WHISPER_CLI") or shutil.which("whisper-cli") or str(
            VOICE_ROOT / "whisper.cpp/build/bin/whisper-cli")  # fmt: skip
        self.model = model or os.environ.get("YAM_WHISPER_MODEL") or str(VOICE_ROOT / "ggml-tiny.en-q5_1.bin")

    def status(self) -> dict:
        voice = bool(self.ffmpeg) and Path(self.whisper).is_file() and Path(self.model).is_file()
        return {"transcribe": voice, "convert": bool(self.ffmpeg), "voice_model": Path(self.model).name if voice else None}

    async def transcribe(self, audio: bytes) -> str:
        if not self.status()["transcribe"]:
            raise RuntimeError("dictation needs ffmpeg, whisper-cli and the tiny.en model (YAM_WHISPER_CLI / YAM_WHISPER_MODEL)")
        with tempfile.TemporaryDirectory(prefix="agent-ui-voice-") as tmp:
            src, wav, prefix = Path(tmp, "mic.webm"), Path(tmp, "mic.wav"), Path(tmp, "draft")
            src.write_bytes(audio)  # browser MediaRecorder (webm/opus) -> 16 kHz mono s16 WAV, at most 15 s
            await _run(self.ffmpeg, "-nostdin", "-v", "error", "-i", str(src), "-t", str(VOICE_SECONDS), "-ar", "16000",
                       "-ac", "1", "-c:a", "pcm_s16le", str(wav), timeout=30)  # fmt: skip
            await _run(self.whisper, "-m", self.model, "-f", str(wav), "-ng", "-t", "4", "-p", "1", "-l", "en", "-nt",
                       "-otxt", "-of", str(prefix), timeout=60)  # fmt: skip
            text = prefix.with_suffix(".txt").read_text().strip()
        return "" if text == "[BLANK_AUDIO]" else text[:2048]

    async def to_mp4(self, data: bytes, name: str) -> bytes:
        if not self.ffmpeg:
            raise RuntimeError("video conversion needs ffmpeg on the UI host")
        with tempfile.TemporaryDirectory(prefix="agent-ui-video-") as tmp:
            src, out = Path(tmp, "in" + (Path(name).suffix or ".bin")), Path(tmp, "out.mp4")
            src.write_bytes(data)  # H.264 yuv420p, even size, faststart: what the recorded top-camera demos are
            await _run(self.ffmpeg, "-nostdin", "-v", "error", "-i", str(src), "-map", "0:v:0", "-c:v", "libx264",
                       "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                       "-an", "-movflags", "+faststart", str(out), timeout=300)  # fmt: skip
            result = out.read_bytes()
        if len(result) > MEDIA_MAX:
            raise RuntimeError("the converted MP4 exceeds the 100 MB attachment limit")
        return result


def _response(status, body: bytes, content_type: str, extra: dict | None = None) -> Response:
    headers = Headers({"Content-Type": content_type, "Content-Length": str(len(body)), "Cache-Control": "no-store",
                       **(extra or {})})  # fmt: skip
    return Response(status.value, status.phrase, headers, body)


# Fast first load: static files are cached in memory, gzip'd once and revalidated by ETag; the
# index inlines /api/config and preloads every module so the browser fetches them in one parallel wave.
_CACHE: dict = {}
# Injected into viser's index (the 3D view drawn by the browser): CSS hides viser's own panels (never painted, so never seen) and pins
# the canvas opaque (viser fades it in with an inline opacity that stalls at ~0.3 in Firefox: the white "mist"). The script tells the
# UI when a scene is in. viser's websocket lives in a Worker, so it reads the worker's decoded batches: the station ends scene n's
# messages with the frame node /scene/<n> (viser_view.MARK), and every mesh node sent before that mark has to be loaded, which is
# when viser mounts an object for it (another one than it had when the mesh came, if the node replaces a mesh). Then, or 8 s after
# the mark, the UI gets {viser: 'scene', scene: n}.
VIEW_HOOK = (b"<style>.mantine-Notifications-root,.mantine-Paper-root:not(:has(canvas)){display:none!important}canvas{opacity:1!important}html,body{background:#f2ebd5!important}</style>"
             b"<script>(()=>{const W=Worker,sent=new Map(),refs=()=>(window.__viserMutable||{}).nodeRefFromName||{};"
             b"const wait=(n,was,t)=>{const r=refs();if(was.every(([k,o])=>r[k]&&r[k]!==o)||performance.now()-t>8000)parent.postMessage({viser:'scene',scene:n},'*');"
             b"else requestAnimationFrame(()=>wait(n,was,t))};"
             b"window.Worker=class extends W{constructor(...a){super(...a);this.addEventListener('message',e=>{for(const m of(e.data||{}).messages||[]){"
             b"if(m.type==='GlbMessage'||m.type==='BatchedGlbMessage')sent.set(m.name,refs()[m.name]);else if(m.type==='RemoveSceneNodeMessage')sent.delete(m.name);"
             b"else if(m.type==='FrameMessage'&&m.name.startsWith('/scene/')){wait(+m.name.slice(7),[...sent],performance.now());sent.clear()}}})}}})()</script>")  # fmt: skip


def _cached(key, version, build) -> tuple[bytes, bytes, str]:
    """(raw, gzip, etag) for ``key``, rebuilt when ``version`` changes."""
    hit = _CACHE.get(key)
    if hit is None or hit[0] != version:
        raw = build()
        hit = _CACHE[key] = (version, raw, gzip.compress(raw, 6), '"' + hashlib.blake2b(raw, digest_size=8).hexdigest() + '"')
    return hit[1:]


def _send(request, entry, content_type: str, cache: str = "no-cache", revalidate: bool = True) -> Response:
    raw, packed, etag = entry
    if revalidate and request.headers.get("If-None-Match") == etag:
        return Response(304, "Not Modified", Headers({"ETag": etag, "Cache-Control": cache}), b"")
    zipped = "gzip" in request.headers.get("Accept-Encoding", "")
    return _response(HTTPStatus.OK, packed if zipped else raw, content_type,
                     {"ETag": etag, "Cache-Control": cache, "Vary": "Accept-Encoding", **({"Content-Encoding": "gzip"} if zipped else {})})  # fmt: skip


def _client(request) -> str | None:
    """Whose request: the page's tab id (?tab=, one per browser tab, kept across its reloads)."""
    tab = parse_qs(urlparse(request.path).query).get("tab", [""])[0]
    return tab if tab.isalnum() and len(tab) <= 32 else None


def _json(payload, status=HTTPStatus.OK) -> Response:
    return _response(status, json.dumps(payload).encode(), "application/json")


def _http(url: str, path: str) -> str:
    return url.replace("wss://", "https://").replace("ws://", "http://").rstrip("/") + path


MODEL_HEADERS = None  # --model-headers: a JSON file of handshake headers for the model server (a gateway's token)


def _model_headers() -> dict | None:
    """Read at every connect, so a refreshed token applies without a restart."""
    try:
        return {str(k): str(v) for k, v in json.loads(Path(MODEL_HEADERS).read_text()).items()} if MODEL_HEADERS else None
    except (OSError, ValueError, AttributeError):
        return None


async def _ahttp(url: str, body: bytes | None = None, limit: int = 1 << 16, timeout: float = 5.0, headers: dict | None = None) -> tuple[int, bytes, str]:  # fmt: skip
    """Minimal HTTP/1.1 GET / POST on the event loop: no thread per request, so many clients' health checks, view
    fetches and relays never queue behind a thread pool."""
    u = urlparse(url)
    tls = u.scheme == "https"
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(u.hostname, u.port or (443 if tls else 80), ssl=tls or None), timeout)
    except (OSError, asyncio.TimeoutError) as exc:
        return HTTPStatus.BAD_GATEWAY.value, str(exc)[:200].encode(), "text/plain"
    try:
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        head = f"{'POST' if body is not None else 'GET'} {path} HTTP/1.1\r\nHost: {u.netloc}\r\nConnection: close\r\n"
        head += f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n" if body is not None else ""
        head += "".join(f"{k}: {v}\r\n" for k, v in (headers or {}).items())
        writer.write(head.encode() + b"\r\n" + (body or b""))
        raw = await asyncio.wait_for(_read_upto(reader, limit + 16384), timeout)
    except (OSError, asyncio.TimeoutError) as exc:
        return HTTPStatus.BAD_GATEWAY.value, str(exc)[:200].encode(), "text/plain"
    finally:
        writer.close()
    header, _, content = raw.partition(b"\r\n\r\n")
    lines = header.decode("latin-1").split("\r\n")
    try:
        status = int(lines[0].split()[1])
    except (IndexError, ValueError):
        return HTTPStatus.BAD_GATEWAY.value, b"bad upstream reply", "text/plain"
    fields = {k.strip().lower(): v.strip() for k, _, v in (ln.partition(":") for ln in lines[1:])}
    if "chunked" in fields.get("transfer-encoding", ""):
        content = _unchunk(content)
    return status, content[:limit], fields.get("content-type", "application/json")


async def _read_upto(reader, n: int) -> bytes:
    parts, size = [], 0
    while size < n:
        chunk = await reader.read(min(1 << 20, n - size))
        if not chunk:
            break
        parts.append(chunk)
        size += len(chunk)
    return b"".join(parts)


def _unchunk(data: bytes) -> bytes:
    out, i = [], 0
    while True:
        j = data.find(b"\r\n", i)
        size = int(data[i:j].split(b";")[0] or b"0", 16) if j >= 0 else 0
        if size == 0:
            return b"".join(out)
        out.append(data[j + 2 : j + 2 + size])
        i = j + 4 + size


async def _health(url: str) -> dict:
    """GET /health on the model server's HTTP side (same port as its WebSocket)."""
    status, body, _ = await _ahttp(_http(url, "/health"), limit=256, timeout=2.0, headers=_model_headers())
    return {"url": url, "ready": status == 200, "detail": body.decode(errors="replace")[:200]}


def _tail(path: Path, offset: int) -> tuple[bytes, dict]:
    """Bytes appended since ``offset`` (whole file again after rotation); the browser parses complete lines."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return b"", {"X-Size": "0", "X-Ident": ""}
    ident = f"{stat.st_dev}:{stat.st_ino}"
    offset = 0 if offset > stat.st_size else offset
    with path.open("rb") as stream:
        stream.seek(offset)
        data = stream.read(DIAG_CHUNK)
    return data, {"X-Size": str(stat.st_size), "X-Offset": str(offset), "X-Ident": ident}


_unpack = lambda b: msgpack.unpackb(b, raw=False, strict_map_key=False)  # noqa: E731
_pack = lambda m: msgpack.packb(m, use_bin_type=True)  # noqa: E731


def _address(request, peer):
    """The visitor's address: the last public hop of X-Forwarded-For (a proxy appends the peer it saw; what comes
    before is the client's own claim), else the socket's peer."""
    hops = []
    for a in (*request.headers.get("X-Forwarded-For", "").split(","), str(peer[0]) if peer else ""):
        try:
            hops.append(ipaddress.ip_address(a.strip()))
        except ValueError:
            pass
    return next((ip for ip in reversed(hops) if ip.is_global), hops[-1] if hops else None)


BUSY = "Server busy, please try again later."


class Usage:
    """The operator's own totals since the first start, kept across restarts in $PLAYGROUND_USAGE_FILE (unset: nothing is
    counted) and never served to a client: visitors (distinct client addresses, held only as salted hashes), sessions
    and the engine's own token counts."""

    def __init__(self, path: str):
        self.path, self.dirty = Path(path), False
        try:
            saved = json.loads(self.path.read_text())
        except (OSError, ValueError):
            saved = {}
        self.salt = saved.get("salt") or secrets.token_hex(16)
        self.seen = set(saved.get("seen", ()))
        self.n = {k: int(saved.get(k, 0)) for k in ("sessions", "tokens_in", "tokens_out")}

    def visit(self, request, peer):
        """Count the request's address (_address). Loopback is this host's own checks."""
        pick = _address(request, peer)
        if pick is None or pick.is_loopback:
            return
        tag = hashlib.blake2b((self.salt + str(pick)).encode(), digest_size=8).hexdigest()
        if tag not in self.seen:
            self.seen.add(tag)
            self.dirty = True

    def meter(self, down):
        """A model link's downstream, counted: each action turn's debug frame carries its session's token totals."""
        last = {"sid": None, "n": (0, 0)}

        async def metered(frame):
            if isinstance(frame, bytes) and len(frame) < 8192 and b"tokens.in" in frame:
                f = (_unpack(frame) or {}).get("fields") or {}
                cur = (int(f.get("tokens.in", 0)), int(f.get("tokens.out", 0)))
                if f.get("server.session") != last["sid"] or cur[0] < last["n"][0]:  # a new episode: its counts start over
                    last["sid"], last["n"] = f.get("server.session"), (0, 0)
                    self.n["sessions"] += 1
                self.n["tokens_in"] += cur[0] - last["n"][0]
                self.n["tokens_out"] += cur[1] - last["n"][1]
                last["n"], self.dirty = cur, True
            return await down(frame)

        return metered

    def totals(self) -> dict:
        return {"visitors": len(self.seen), **self.n}

    async def keep(self, every: float = 20.0):
        """Saves the totals when they changed, and at each full hour adds a line of them to <file>-hourly.jsonl."""
        hour = time.time() // 3600
        while True:
            await asyncio.sleep(every)
            try:
                if self.dirty:
                    self.dirty = False
                    await asyncio.to_thread(self._write, self.path, json.dumps({**self.totals(), "salt": self.salt, "seen": sorted(self.seen)}))
                if time.time() // 3600 != hour:
                    log = self.path.with_name(self.path.stem + "-hourly.jsonl")
                    line = json.dumps({"t": time.strftime("%Y-%m-%dT%H:00Z", time.gmtime()), **self.totals()}) + "\n"
                    await asyncio.to_thread(lambda: self._write(log, (log.read_text() if log.exists() else "") + line))
                    hour = time.time() // 3600
            except OSError:
                self.dirty = True

    @staticmethod
    def _write(path: Path, body: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(body)
        os.replace(tmp, path)


class Link:
    """One logical browser socket (``?link=<id>``) whose upstream (model / station) outlives the browser's WebSocket:
    after a network blip the browser reconnects with the same id and is re-attached here, with whatever arrived
    meanwhile replayed in order; nothing upstream notices (the episode, its context and the server-side robot loop
    keep going). Detached links expire after ``grace`` s. Sending to the browser never blocks the upstream reader
    (so a slow viewer never slows the robot loop): frames queue for a sender task, and while the queue is over
    ``LAG`` bytes the stale live previews are dropped, newest kept. Text frames are relay control:
    ``{"relay_link": {"resumed"}}`` on attach, ``{"relay_closed": {code, reason}}`` before a real close."""

    LAG = 1 << 20

    def __init__(self, key, upstream, down, links: dict, grace: float = 120.0):
        self.key, self.up, self.down, self.links, self.grace = key, upstream, down, links, grace
        self.browser, self.queue, self.bytes, self.wake, self.expiry = None, collections.deque(), 0, asyncio.Event(), None
        self.reader = asyncio.create_task(self._read())
        self.sender = asyncio.create_task(self._sender())

    async def send(self, data, droppable=False):  # never waits on the browser; droppable: True | "view"
        if droppable and (self.browser is None or self.bytes > self.LAG):
            return  # nobody is watching, or the viewer is behind: this live frame is stale before it would arrive
        if droppable == "view" and any(k == "view" for _, k in list(self.queue)[1:]):  # the 3D view: only the newest
            self.queue = collections.deque(x for i, x in enumerate(self.queue) if i == 0 or x[1] != "view")  # frame waits
            self.bytes = sum(len(x[0]) for x in self.queue)
        self.queue.append((data, droppable))
        self.bytes += len(data)
        if self.bytes > 64 << 20:  # detached for long: drop the oldest
            while self.bytes > 32 << 20 and self.queue:
                self.bytes -= len(self.queue.popleft()[0])
        self.wake.set()

    async def _sender(self):
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.queue and self.browser is not None:
                data, droppable = self.queue[0]
                b = self.browser
                try:
                    await b.send(data)
                except websockets.ConnectionClosed:
                    if self.browser is b:
                        self.browser = None
                    break
                if self.queue and self.queue[0][0] is data:
                    self.queue.popleft()
                    self.bytes -= len(data)

    async def attach(self, browser, resumed: bool):
        old, self.browser = self.browser, browser
        if self.expiry:
            self.expiry.cancel()
            self.expiry = None
        await browser.send(json.dumps({"relay_link": {"resumed": resumed}}))
        self.wake.set()
        if old is not None and old is not browser:
            await old.close(4000, "replaced by a newer socket")

    def detach(self, browser):
        if self.browser is browser:
            self.browser = None  # a socket that never started an episode (a pre-warmed one) has nothing to resume
            grace = self.grace if getattr(self, "started", True) else 5.0
            self.expiry = asyncio.get_running_loop().call_later(grace, lambda: asyncio.ensure_future(self.up.close()))

    async def _read(self):
        try:
            async for frame in self.up:
                frame = await self.down(frame) if self.down else frame
                if frame is not None:
                    head = frame[:24] if isinstance(frame, bytes) else b""
                    # live views: stale ones may drop; the 3D view's frames also never queue behind a newer one
                    await self.send(frame, "view" if b"view_frame" in head else b"preview" in head or b"capture" in head)
        except websockets.ConnectionClosed:
            pass
        finally:
            self.links.pop(self.key, None)
            code = self.up.close_code if self.up.close_code in (1000, 1001, 1002, 1003, 1007, 1008, 1011, 4001) else 1011
            reason = (self.up.close_reason or "")[:120]
            for _ in range(50):  # let the sender flush what the upstream said last
                if not self.queue or self.browser is None:
                    break
                await asyncio.sleep(0.02)
            self.sender.cancel()
            b = self.browser
            if b is not None:
                try:
                    await b.send(json.dumps({"relay_closed": {"code": code, "reason": reason}}))
                    await b.close(code, reason)
                except websockets.ConnectionClosed:
                    pass


DECODE = ("text_temperature", "text_top_k", "action_temperature", "action_top_k")
# model -> client messages a recording station gets as record_event (= recording.REC_DOWN; this file runs standalone)
REC_DOWN = {"route", "text_delta", "text_done", "action_chunk", "observation_status", "debug", "error", "episode_started",
            "episode_closed", "chat_started", "prefill_applied"}
# the model's context is full (= suite.TOKEN_LIMIT: SGLang session budget; TRT fixed K/V capacity)
CONTEXT_LIMIT = re.compile(r"context budget exhausted|remaining context|K/V capacity|resident K/V length")
REC_UP = (b"start_episode", b"user_chat", b"assistant_prefill", b"reset_episode", b"close_episode")


CHAT_PART = 1 << 20  # a chat with an upload travels in parts of this size (the page's CHUNK)
LATE_CHUNKS = 3  # chunks in a row the network made late: the server-side loop stops (the arms hold) and the page asks
STATION_MS = 20.0  # the station's share of a step (capture, encoding, planning) on top of the model round trip
MIN_SPEED = 0.25  # the slowest playback (the chunk player's limit)


class Pilot:
    """One tab's robot loop, run here next to the model and the station instead of through the
    browser: every step used to cross the browser's link three times (station reply -> capture -> observation
    upload, model chunk -> execute). While on, an action_chunk goes straight to the station as ``execute`` with
    the post-chunk capture, and that capture straight back to the model as the next observation (the browser's
    last observation is the template: decode options, deadline, proprio). The browser still sees every message
    (the chunk marked ``piloted``) plus ``pilot_observation {observation_seq, frame_ref}`` per step.
    Also caches each capture's JPEGs under ``frame_ref`` so a browser observation sends ``images_ref``, not bytes.
    The browser turns it on / off with ``{type: "pilot", on, speed, capture}`` on the model socket (not forwarded).
    Pipelined when the model plans a full horizon ahead (action_start_offset_steps == replan_stride) and the station
    can capture as a chunk starts: the next observation is taken at the start of chunk k and planned while k runs,
    chunk k+1 queues on the station, and the robot never waits for the model.
    A task prompt the simulator advances (multi-drawer search) goes to the model as a user chat grounded on that
    capture; its reply re-enables auto-advance (the chat paused it) and the next action acts on the same frame."""

    def __init__(self):
        self.on, self.speed, self.quality = False, 1.0, 85
        self.model = self.station = self.browser_model = None
        self.frames, self.ref = {}, 0  # frame_ref -> (images, state), the last 16 captures
        self.capture_times = {}
        self.policy_generation = None  # only set by the lease-backed headless owner
        self.managed = False
        self.tmpl, self.seq, self.wait, self.turn, self.anchor, self.n, self.cur = None, -1, None, None, None, 0, None
        self.decode = {}  # the browser's current sampling: overrides the template from the next piloted observation on
        self.t, self.prof = {}, []  # pod-local timestamps of the current step / finished steps
        self.model_ahead = self.station_pipe = False  # model: offset == stride; station: capture at chunk start
        self.stride_ms, self.lates = 0.0, []  # one chunk of playback at speed 1; the network's extra on the chunks in a row it made late
        self.servers, self.ping_ms, self.ping_of = [], None, None  # the model's recent chunk times; the link's live ping (its source)
        self.pending: dict[str, asyncio.Future] = {}  # live-N station captures the relay asked for
        self.parts = bytearray()  # a chat upload being joined (_chat_part)
        self.held: dict | None = None  # a piloted capture waiting for its capture_display (the page's small frames)
        self.recording, self.saved, self.cseq = False, {}, {}  # station recording on; name -> file; frame_ref -> capture_seq
        # the simulator's own task prompt (captures report it): a change mid-episode (multi-drawer search's next target)
        # reaches the model as a grounded chat. None means no prompt has arrived yet.
        self.task_prompt, self.relaying = None, False
        # a full model context ends the episode: the piloted robot goes home (after its running chunk) and relaxes
        self.inflight, self.ctx_home = None, False  # the executing chunk's id; Home waits for its reply

    def open_model(self, link):
        self.browser_model, self.model, self.on = link, link.up, False

    def open_station(self, link):
        self.station = link.up

    def stop(self):
        self.on, self.wait, self.turn, self.last_cap, self.done, self.lates = False, None, None, None, None, []

    @staticmethod
    async def _send(ws, m) -> bool:
        try:
            await ws.send(_pack(m))
            return True
        except (AttributeError, websockets.ConnectionClosed):  # that side is gone: the loop stops, the relay stays
            return False

    def _mark(self, key):
        self.t[key] = time.monotonic()

    async def station_up(self, frame):
        """Browser -> station: home / zero / reset ends the pod-side loop first (its queued chunk is then
        stale and the station skips it), so the loop and Home / Zero Joint never race. A browser's record names
        no file: at most a folder (dir) on the station's machine, where the station names each episode's file."""
        if isinstance(frame, bytes) and len(frame) < 4096 and any(k in frame[:40] for k in (b"home", b"zero", b"reset", b"record")):
            m = _unpack(frame)
            if m.get("type") in ("home", "zero", "reset"):
                self.stop()
                self.ctx_home = False  # the operator's motion replaces a pending automatic Home
            if m.get("type") == "reset":
                self.task_prompt = None
            if m.get("type") == "record" and m.pop("path", None) is not None:
                return _pack(m)
        return frame

    async def _rec(self, event: dict):
        """A model protocol message (or the observation sent, images stripped) into the station's recording."""
        await self._send(self.station, {"type": "record_event", "event": event})

    async def _rec_obs(self, obs: dict, ref):
        await self._rec({**{k: v for k, v in obs.items() if k not in ("images", "images_ref")}, "type": "observation",
                         "frame_ref": ref, "capture_seq": self.cseq.get(ref)})  # fmt: skip

    async def _chat_part(self, frame):
        """A chat with an upload arrives in 1 MiB parts (user_chat_part). Its observation may name the station's
        frame by reference (images_ref), which only the whole message shows: join the parts, fill the observation in
        as for any chat, and send the result on in parts again."""
        part = _unpack(frame)
        if part.get("type") != "user_chat_part":
            return frame
        if part["offset"] == 0:
            self.parts = bytearray()
        self.parts += part["data"]
        if len(self.parts) < part["total_bytes"]:
            return None
        whole, self.parts = bytes(self.parts), bytearray()
        out = await self.model_up(whole)
        if out is None:  # refused (no station frame): the page was told
            return None
        head = {k: part[k] for k in ("protocol_version", "session_id") if k in part}
        for off in range(0, len(out), CHAT_PART):
            if not await self._send(self.model, {**head, "type": "user_chat_part", "offset": off, "total_bytes": len(out), "data": out[off : off + CHAT_PART]}):
                break
        return None

    async def model_up(self, frame):
        if self.recording and isinstance(frame, bytes) and len(frame) < 1 << 16 and any(k in frame[:64] for k in REC_UP):
            m = _unpack(frame)
            await self._rec({k: v for k, v in m.items() if k not in ("attachment", "observation")})
        if isinstance(frame, bytes) and b"user_chat_part" in frame[:96]:
            return await self._chat_part(frame)
        if not isinstance(frame, bytes) or (b"pilot" not in frame and b"images_ref" not in frame and b"observation" not in frame):
            return frame
        m = _unpack(frame)
        if m.get("type") == "pilot_sampling":  # a mid-episode slider change: the very next piloted observation carries it
            self.decode = {k: m[k] for k in DECODE if k in m}
            await self._send(self.browser_model, {"type": "pilot_sampling_applied", "from_observation_seq": self.seq + 1, "sampling": self.decode})
            return None
        if m.get("type") == "pilot":
            on, self.speed, self.quality = bool(m.get("on")), float(m.get("speed", 1.0)), int(m.get("capture", 85))
            self.lates = []  # a new start or playback speed: the count starts over
            self.decode = {k: m[k] for k in DECODE if k in m} or self.decode
            if not on:
                self.stop()
            self.on = on
            return None
        obs = m if m.get("type") == "observation" else m.get("observation")
        if not isinstance(obs, dict):
            return frame
        if obs.get("images_ref") == "live":  # capture here, pod-local: no browser round trip before the model sees it
            obs.pop("images_ref")
            hit = await self._capture(int(obs.get("jpeg_quality", self.quality)))
            if hit is None:
                await self._send(self.browser_model, {"type": "observation_status", "observation_seq": obs.get("observation_seq"), "status": "rejected", "reason": "station capture failed"})
                return None
            obs["images"], obs["state"] = hit[0], hit[1]
            self.cur = hit
        elif "images_ref" in obs:
            hit = self.frames.get(obs_ref := obs.pop("images_ref"))
            if hit is None:  # older than the last 16 captures: the browser retries with a fresh one
                await self._send(self.browser_model, {"type": "observation_status", "observation_seq": obs.get("observation_seq"), "status": "rejected", "reason": "frame expired"})
                return None
            obs["images"] = hit[0]
            self.cur = (hit[0], obs.get("state"), obs_ref)
        elif "images" in obs:
            self.cur = (obs["images"], obs.get("state"), None)
        self.seq = max(self.seq, int(obs.get("observation_seq", -1)))
        if self.recording:
            await self._rec_obs(obs, self.cur[2] if self.cur else None)
        if m.get("type") == "observation":
            self.tmpl = {k: v for k, v in obs.items() if k != "images"}
            self.decode = {k: obs[k] for k in DECODE if k in obs}  # the browser's own observation is the newest truth
            self.wait, self.turn, self.anchor = obs["observation_seq"], None, obs.get("state")
            self.t = {"obs": time.monotonic()}
        return _pack(m)

    async def _capture(self, quality: int, *, display: bool = True):
        """A station capture for an observation the browser sent as images_ref "live": (images, state, ref) or None."""
        self.n += 1
        mid, fut = f"live-{self.n}", asyncio.get_running_loop().create_future()
        self.pending[mid] = fut
        try:
            if not await self._send(self.station, {"type": "capture", "id": mid, "quality": quality, "display": display}):
                return None
            return await asyncio.wait_for(fut, 15)
        except (asyncio.TimeoutError, RuntimeError):
            return None
        finally:
            self.pending.pop(mid, None)

    def _observation(self, images, state, ref, *, manual):
        self.seq += 1
        return {**self.tmpl, **self.decode, "observation_seq": self.seq,
                "capture_time_ns": self.capture_times.get(ref) or time.time_ns(),
                "images": images, "state": state, "manual": manual}

    async def _observe(self, images, state, ref):
        if not self.on:
            return
        obs = self._observation(images, state, ref, manual=False)
        self.wait, self.turn, self.anchor, self.cur = self.seq, None, state, (images, state, ref)
        self.t = {"obs": time.monotonic()}
        if not await self._send(self.model, obs):
            return self.stop()
        if self.recording:
            await self._rec_obs(obs, ref)
        await self._send(self.browser_model, {"type": "pilot_observation", "observation_seq": self.seq, "frame_ref": ref,
                                              "sampling": {k: obs[k] for k in DECODE if k in obs}})  # what the model got

    async def _relay(self, images, state, ref, text, *, label="task_prompt") -> bool:
        """Submit grounded chat; its reply can resume with this same observation."""
        obs = self._observation(images, state, ref, manual=True)
        self.wait, self.turn, self.anchor, self.cur, self.relaying = self.seq, None, state, (images, state, ref), True
        self.t = {"obs": time.monotonic()}
        head = {k: self.tmpl[k] for k in ("protocol_version", "session_id") if k in self.tmpl}
        if not await self._send(self.model, {**head, "type": "user_chat", "text": text, "observation": obs}):
            self.stop()
            return False
        if self.recording:
            await self._rec({"type": "user_chat", "text": text, "observation_seq": self.seq, "frame_ref": ref, "capture_seq": self.cseq.get(ref)})
        if self.browser_model is not None:
            await self._send(self.browser_model, {"type": label, "text": text, "observation_seq": self.seq, "frame_ref": ref})
        return True

    @property
    def pipelined(self) -> bool:
        return self.model_ahead and self.station_pipe

    def _link(self, m) -> dict:
        """One chunk's round trip, split: the model server's own time (its ``latency_ms`` / ``timing.total_ms``) and the
        network's extra. The run is judged on the network alone. Pipelined, the next chunk must reach the station one row
        before the playing one ends (the player looks one row ahead): ``budget_ms``; the network may use what the station (STATION_MS: capture, planning) and
        the model's usual time (the median of its recent chunks) leave of it: ``allowance_ms``. LATE_CHUNKS chunks in a
        row over it (stop-go playback on every chunk shakes the arms) end the loop: ``stop``, the arms hold their last
        command, with ``fit``, the playback speed this link keeps up with (None: not even MIN_SPEED), for the operator
        to accept. A slow model turn (an opening plan, reasoning, a long prefill) is the model's time and never counts:
        its time is not in the network's share, and a chunk counts only while the link's live ping is high too."""
        round_ms = (self.t["chunk"] - self.t["obs"]) * 1e3
        if self.ping_of is not None:
            self.ping_ms = self.ping_of()
        server_ms = m.get("latency_ms", (m.get("timing") or {}).get("total_ms"))
        server_ms = float(server_ms) if isinstance(server_ms, (int, float)) else None
        budget = self.stride_ms / max(self.speed, 1e-6) if self.pipelined and self.stride_ms else None
        network = None if server_ms is None else max(0.0, round_ms - server_ms)
        med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
        if server_ms is not None:
            self.servers = (self.servers + [server_ms])[-20:]
        usual = med(self.servers) if self.servers else None
        allowance = None if budget is None or usual is None else budget - STATION_MS - usual
        # the live ping has to agree: time the server spent outside its reported timing (a long prefill) is not the network's
        late = network is not None and allowance is not None and network > allowance > 0 and (self.ping_ms is None or self.ping_ms > allowance / 2)
        self.lates = self.lates + [network] if late else []
        self.t["link"] = {"server_ms": server_ms, "net_ms": network}
        link = {"round_ms": round_ms, "server_ms": server_ms, "network_ms": network, "budget_ms": budget, "allowance_ms": allowance,
                "ping_ms": self.ping_ms, "late": late, "speed": self.speed}
        if len(self.lates) >= LATE_CHUNKS:
            fit = int(self.stride_ms / ((usual + med(self.lates) + STATION_MS) * 1.1) * 20) / 20  # 10 % spare, steps of 0.05
            link["stop"], link["fit"], self.lates = True, fit if fit >= MIN_SPEED else None, []
        return link

    async def _context_limit(self, m):
        """The model's context is full: this episode cannot continue. A piloted robot goes home here (the browser may
        be gone) once its running chunk ends (no motion cut off), then relaxes into gravity compensation (the real
        station's idle state; an arm that did not reach home keeps holding). The browser shows it (``context_limit``)
        and homes a loop it drives itself (``pilot_homing`` false)."""
        piloted = self.on and self.station is not None
        self.stop()
        if piloted:
            self.ctx_home = True
            if self.inflight is None:
                await self._home_after_limit()
        m["context_limit"], m["pilot_homing"] = True, piloted
        return _pack(m)

    async def _home_after_limit(self):
        self.ctx_home = False
        await self._send(self.station, {"type": "home", "id": "context-limit-home", "relax": True})

    async def model_down(self, frame):
        if isinstance(frame, bytes) and b"\xa5error" in frame[:64]:  # msgpack "error" string: only error frames unpack
            m = _unpack(frame)
            if isinstance(m, dict) and m.get("type") == "error" and CONTEXT_LIMIT.search(str(m.get("message", ""))):
                if self.recording:
                    await self._rec(dict(m))
                if self.managed:
                    self.stop()  # a model limit cannot trigger Home in Mixed Autonomy mode
                    return frame
                return await self._context_limit(m)
        if self.recording and isinstance(frame, bytes) and len(frame) < 1 << 20:
            m = _unpack(frame)
            if isinstance(m, dict) and m.get("type") in REC_DOWN:
                await self._rec({k: v for k, v in m.items() if k not in ("actions", "images")})
        if isinstance(frame, bytes) and b"server_hello" in frame[:256]:
            h = _unpack(frame)
            if h.get("type") == "server_hello":
                self.model_ahead = h.get("action_start_offset_steps") is not None and h.get("action_start_offset_steps") == h.get("replan_stride")
                rows = float(h.get("replan_stride") or 0)  # the player needs the next chunk one row before this one ends
                self.stride_ms = max(rows - 1, 0) / float(h.get("control_hz") or 30.0) * 1e3  # the time a chunk has, at speed 1
            return frame
        if not isinstance(frame, bytes) or not self.on or self.wait is None:
            return frame
        m = _unpack(frame)
        kind = m.get("type")
        if kind == "route" and m.get("observation_seq") == self.wait:
            self.turn = m.get("turn_id")
            self._mark("route")
        elif kind == "observation_status" and m.get("observation_seq") == self.wait and m.get("status") in ("rejected", "stale"):
            self.wait = None  # the browser re-pumps its own observation
        elif kind == "error":
            self.stop()
        elif kind == "action_chunk" and self.turn is not None and m.get("turn_id") == self.turn and self.station is not None:
            self._mark("chunk")
            link = m["link"] = self._link(m)
            if link.get("stop"):  # the network cannot keep this pace: no more chunks, the arms hold their last command
                self.stop()
                await self._send(self.browser_model, {"type": "pilot_stopped", "link": link, "reason": (
                    f"network too slow for playback speed {self.speed:g}: it added {link['network_ms']:.0f} ms to {LATE_CHUNKS} chunks in a row "
                    f"(it may add {link['allowance_ms']:.0f} ms)")})
                m["piloted"] = True  # not executed, and not the browser's to execute
                return _pack(m)
            self.n += 1
            ex = {"type": "execute", "id": f"pilot-{self.n}", "actions": m["actions"], "speed": self.speed, "display": True,
                  "turn_id": m.get("turn_id"), "observation_seq": m.get("observation_seq"),
                  **({"pipeline": self.quality} if self.pipelined else {"capture": self.quality})}  # fmt: skip
            if self.managed:
                ex["policy_generation"] = self.policy_generation
                ex["display"] = False
            if self.anchor is not None:
                ex["anchor"] = self.anchor
            self.wait = self.turn = None
            self.inflight = ex["id"]
            if not await self._send(self.station, ex):
                self.inflight = None
                self.stop()
                await self._send(self.browser_model, {"type": "pilot_stopped", "reason": "station disconnected"})
                return frame
            self._mark("exec")
            m["piloted"] = True
            return _pack(m)
        elif kind == "text_done" and self.turn is not None and m.get("turn_id") == self.turn:  # reasoning: act on the same frame
            m["piloted"] = True
            await self._send(self.browser_model, m)
            if self.relaying:  # the task-prompt chat paused auto-advance: resume it, as the reference does after its chat
                self.relaying = False
                head = {k: self.tmpl[k] for k in ("protocol_version", "session_id") if k in self.tmpl}
                if not await self._send(self.model, {**head, "type": "set_auto_advance", "enabled": True}):
                    return self.stop()
            await self._observe(*self.cur)
            return None
        return frame

    async def station_down(self, frame):
        if isinstance(frame, bytes) and b"view_frame" in frame[:24]:  # the 3D view: straight to the page
            return frame
        if isinstance(frame, bytes) and b"recording" in frame[:24]:  # the station's recording state (recording.py)
            m = _unpack(frame)
            if m.get("type") == "recording":
                self.recording = bool(m.get("active"))
                if (m.get("saved") or {}).get("bytes"):  # a finished file this browser may download
                    self.saved[m["saved"]["name"]] = m["saved"]["path"]
                return frame
        if isinstance(frame, bytes) and len(frame) < 4096 and b"demo" in frame[:16]:  # a finished top-camera demo video
            m = _unpack(frame)
            if m.get("type") == "demo" and (m.get("saved") or {}).get("bytes"):
                self.saved[m["saved"]["name"]] = m["saved"]["path"]
            return frame
        if not isinstance(frame, bytes) or len(frame) < 4096 and b"pilot-" not in frame and b"live-" not in frame:
            return frame
        m = _unpack(frame)
        kind = m.get("type") if isinstance(m, dict) else None
        if kind == "station_hello":
            self.station_pipe = bool(m.get("pipeline"))
            return frame
        if kind == "capture_display":  # the page's frames for a held policy capture (sent to the model already)
            held = self.held if self.held is not None and self.held.get("id") == m.get("id") else None
            if held is None:
                return None
            self.held, held["images"] = None, m.get("display")
            return _pack(held)
        if kind not in ("reply", "capture"):
            return frame
        piloted = str(m.get("id", "")).startswith("pilot-")
        if "images" in m and "state" in m and "shapes" in m:
            self.ref += 1
            self.frames[self.ref] = (m["images"], m["state"])
            self.frames.pop(self.ref - 16, None)
            self.capture_times[self.ref] = m.get("capture_time_ns")
            self.capture_times.pop(self.ref - 16, None)
            if "capture_seq" in m:  # recording: which station capture this frame is
                self.cseq[self.ref] = m["capture_seq"]
                self.cseq.pop(self.ref - 16, None)
            if self.task_prompt is None and m.get("prompt"):  # the episode's first capture: its prompt is the start
                self.task_prompt = m["prompt"]
            m["frame_ref"], m["srv_ms"] = self.ref, time.time() * 1e3  # srv_ms: when the pod had it (display latency)
        full = m.get("images")
        if "display" in m:  # the model already has (or gets) the full frame from here: the page needs only the small one
            m["images"] = m.pop("display")
        fut = self.pending.get(str(m.get("id")))
        if fut is not None:  # a live capture: to the model first (the waiting observation), then to the browser
            m["live"] = True
            if not fut.done():
                fut.set_result((full, m["state"], m["frame_ref"]) if "frame_ref" in m else None)
            return _pack(m)
        if not piloted:
            return _pack(m) if "frame_ref" in m else frame
        m["pilot"] = True
        now, t = time.monotonic(), self.t
        if m.get("error"):
            self.stop()
            await self._send(self.browser_model, {"type": "pilot_stopped", "reason": m["error"]})
        elif "frame_ref" in m:  # the next observation: at this chunk's start (pipelined) or after it (sequential)
            if "chunk" in t:
                gap = (now - self.done) * 1e3 if kind == "capture" and getattr(self, "done", None) else None
                self.prof = (self.prof + [{"model_ms": (t["chunk"] - t["obs"]) * 1e3, "route_ms": (t.get("route", t["chunk"]) - t["obs"]) * 1e3,
                                           "station_ms": (now - t["exec"]) * 1e3, "step_ms": (now - t["obs"]) * 1e3,
                                           **{k: v for k, v in t.get("link", {}).items() if v is not None},
                                           **({"robot_idle_ms": gap} if gap is not None else {}),
                                           **({"period_ms": (now - self.last_cap) * 1e3} if getattr(self, "last_cap", None) else {})}])[-200:]  # fmt: skip
            self.last_cap = now
            if self.on:
                new = m.get("prompt")
                if new and new != self.task_prompt and not self.managed:
                    self.task_prompt = new
                    await self._relay(full, m["state"], m["frame_ref"], new)
                else:
                    await self._observe(full, m["state"], m["frame_ref"])
        if kind == "reply":
            self.done = now  # the chunk finished: until the next chunk's capture the robot stands still
            if m.get("id") == self.inflight:
                self.inflight = None
                if self.ctx_home:  # the context filled while this chunk ran: now it stands still, go home
                    await self._home_after_limit()
            if self.prof and isinstance(m.get("timing"), dict):
                self.prof[-1].update({f"st_{k}": v for k, v in m["timing"].items() if isinstance(v, (int, float))})
        if m.pop("display_follows", False) and "frame_ref" in m:  # the station sends the small frames next
            self.held = m  # only the newest waits; an older one whose display was skipped is dropped (display only)
            return None
        return _pack(m)  # the browser gets the frame after the model already has it


class AgentUIServer:
    def __init__(self, models: list[str], stations: list[str], diagnostics: list[Path], tools: MediaTools, views: list[int] = ()):
        self.models, self.stations, self.diagnostics, self.tools, self.views = models, stations, diagnostics, tools, list(views)
        self.voice: str | None = None  # the voice service's loopback URL (--voice)
        self.views_open: dict[int, int] = {}  # view port -> open viser sockets
        self.task: str | None = None  # default task of every new session (--task)
        self.leases: dict[str, list] = {}  # station -> [tab id, last seen]: each tab gets its own station
        self.active: dict[str, int] = {}  # station -> open station sockets
        self.pilots: dict[str, Pilot] = {}  # tab id -> its server-side robot loop and capture cache
        self.pings: dict[str, float | None] = {}  # model URL -> its network round trip, measured every second (_probe)
        self.links: dict[tuple, Link] = {}  # (tab id, kind, target, link id) -> upstream that survives reconnects
        self.usage = Usage(os.environ["PLAYGROUND_USAGE_FILE"]) if os.environ.get("PLAYGROUND_USAGE_FILE") else None
        # a shared public deployment: PLAYGROUND_PLAY_SECONDS at a station per visit (0: no limit), then the station is
        # taken back and the visitor's address waits PLAYGROUND_COOLDOWN_SECONDS for another; PLAYGROUND_MAX_PER_IP
        # stations at once per address (0: no cap). Every station taken: the page waits, nothing is oversubscribed.
        env = lambda k, d: float(os.environ.get(k) or d)  # noqa: E731
        self.play_s, self.cooldown_s, self.per_ip = env("PLAYGROUND_PLAY_SECONDS", 0), env("PLAYGROUND_COOLDOWN_SECONDS", 60), int(env("PLAYGROUND_MAX_PER_IP", 0))
        self.since: dict[str, float] = {}  # tab id -> when it got its station
        self.addr: dict[str, str] = {}  # tab id -> its visitor address
        self.barred: dict[str, float] = {}  # tab id / address -> when it may take a station again

    def _view_of(self, station: str) -> int | None:  # --station i pairs with --view-port i
        if not self.views:
            return None
        return self.views[self.stations.index(station)] if len(self.views) == len(self.stations) else self.views[0]

    def _view(self, path: str) -> tuple[int, str] | None:
        """``/view/<port>/<rest>`` -> (allow-listed loopback viser port, rest): a station's 3D view for the browser's WebGL."""
        parts = path.split("/", 3)  # "", "view", port, rest
        if len(parts) < 3 or parts[1] != "view" or not parts[2].isdigit() or int(parts[2]) not in self.views:
            return None
        return int(parts[2]), "/" + (parts[3] if len(parts) > 3 else "")

    async def _viewer(self, port: int):
        """(raw, gzip, etag) of the station's viser index with the scene hook; refetched from loopback every 30 s."""
        hit = self.__dict__.setdefault("_viewers", {}).get(port)
        if hit is None or time.monotonic() - hit[0] > 30:
            status, body, _ = await _ahttp(f"http://127.0.0.1:{port}/", limit=64 << 20)
            if status != 200:
                return hit and hit[1]
            hit = self._viewers[port] = (time.monotonic(), _cached(("view", port), hashlib.blake2b(body, digest_size=8).digest(),
                                                                lambda: body.replace(b"<head>", b"<head>" + VIEW_HOOK, 1)))  # fmt: skip
        return hit[1]

    def _assign(self, cid: str, addr: str | None = None) -> str | None:
        """The tab's own station: the one it already holds, else a free one (no open socket, lease idle > 45 s), else
        none (every station is in use, or this visitor's time is up: the page waits). Sticky across reloads; two tabs
        never share one."""
        now = time.monotonic()
        if max(self.barred.get(cid, 0), self.barred.get(addr, 0)) > now:  # its time is up: others first
            return None
        for st, lease in self.leases.items():
            if lease[0] == cid:
                lease[1] = now
                return st
        held = lambda st: self.active.get(st) or now - self.leases.get(st, [None, -1e9])[1] <= 45  # noqa: E731
        if self.per_ip and addr and sum(1 for st, lease in self.leases.items() if held(st) and self.addr.get(lease[0]) == addr) >= self.per_ip:
            return None
        free = [st for st in self.stations if not held(st)]
        if free:
            self.since[cid], self.addr[cid] = now, addr
            old = self.leases.get(free[0], [None])[0]
            if old not in (None, cid) and not any(lease[0] == old for st, lease in self.leases.items() if st != free[0]):
                self.pilots.pop(old, Pilot()).stop()  # its tab is gone (links detached, in their resume grace): the station
                for key, link in list(self.links.items()):  # changes hands, so its robot loop and episode end now
                    if key[0] == old:
                        asyncio.ensure_future(link.up.close())
            self.leases[free[0]] = [cid, now]
        return free[0] if free else None

    async def _time_limit(self):
        """Takes a station back when its visitor's time is up: the robot loop stops, the tab's links close and its
        address waits out the cooldown, so the next visitor gets a station that is free."""
        while True:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            self.barred = {k: t for k, t in self.barred.items() if t > now}
            for st, lease in list(self.leases.items()):
                cid = lease[0]
                if cid is None or now - self.since.setdefault(cid, now) < self.play_s:
                    continue
                self.barred[cid] = now + self.cooldown_s
                if self.addr.get(cid):
                    self.barred[self.addr[cid]] = now + self.cooldown_s
                self.pilots.pop(cid, Pilot()).stop()
                for key, link in list(self.links.items()):
                    if key[0] == cid:
                        asyncio.ensure_future(link.up.close())
                self.leases.pop(st, None)
                self.since.pop(cid, None)
                self.addr.pop(cid, None)

    async def process_request(self, connection, request):
        url = urlparse(request.path)
        query = parse_qs(url.query)
        if url.path in ("/ws", "/station", "/tools", "/voice"):
            return None  # upgrade; handled by relay() / media()
        if url.path.startswith("/view/"):  # a station's viser view, proxied (GET + its WebSocket)
            view = self._view(url.path)
            if view is None:
                return _response(HTTPStatus.FORBIDDEN, b"view port not allow-listed", "text/plain")
            if request.headers.get("Upgrade", "").lower() == "websocket":
                return None
            if view[1] in ("/", "/index.html"):  # viser's single-file client: hooked, gzip'd, immutable under ?v=<hash>
                entry = await self._viewer(view[0])
                if entry is None:
                    return _response(HTTPStatus.BAD_GATEWAY, b"station view unreachable", "text/plain")
                return _send(request, entry, "text/html", "public, max-age=31536000, immutable" if "v" in query else "no-cache")
            target = f"http://127.0.0.1:{view[0]}{view[1]}" + (f"?{url.query}" if url.query else "")
            status, body, kind = await _ahttp(target, limit=64 << 20)
            return _response(HTTPStatus(status), body, kind)
        if url.path == "/api/view-alive":  # is a viser socket open for the view port (its station's tab)?
            try:
                port = int(query.get("port", ["0"])[0])
            except ValueError:
                port = 0
            return _json({"alive": self.views_open.get(port, 0) > 0})
        if url.path == "/api/config":  # ?tab=: this tab's own station (none free: busy, the page asks again)
            cid = _client(request)
            if cid and self.usage:
                self.usage.visit(request, connection.remote_address)
            if not (cid and self.stations):
                return _json(self._config())
            addr = _address(request, connection.remote_address)
            cfg = self._config(self._assign(cid, str(addr) if addr else None), mine=True)
            if self.play_s or self.per_ip:  # limited: the page asks every 5 s whether its station was taken back
                cfg = {**cfg, "limited": True, **({"message": BUSY} if cfg["busy"] else {})}
            return _json(cfg)
        if url.path == "/api/debug/sockets" and os.environ.get("AGENT_UI_DEBUG"):
            return _json(sorted(urlparse(ws.request.path).path for ws in getattr(self, "sockets", ())))
        if url.path == "/api/debug/drop" and os.environ.get("AGENT_UI_DEBUG"):  # e2e: a proxy blip, every socket at once
            for ws in list(getattr(self, "sockets", ())):
                asyncio.ensure_future(ws.close(1000))
            return _json({"dropped": len(getattr(self, "sockets", ()))})
        if url.path == "/api/time":  # server clock (ms) for latency probes
            return _json({"ms": time.time() * 1e3})
        if url.path == "/api/profile":  # pod-local per-step timings of the server-side loop (this browser's, or all)
            cid = _client(request)
            pick = {cid: self.pilots[cid]} if cid in self.pilots and "all" not in query else self.pilots
            med = lambda xs: round(sorted(xs)[len(xs) // 2], 1) if xs else None  # noqa: E731
            return _json({c[:4]: {"steps": len(p.prof), **{k: med([x[k] for x in p.prof[-50:] if k in x]) for k in ("model_ms", "server_ms", "net_ms", "route_ms", "station_ms", "step_ms", "period_ms", "robot_idle_ms", "st_execute_ms", "st_start_ms", "st_physics_ms", "st_view_ms", "st_preview_ms", "st_sleep_ms", "st_dt_ms", "st_pv_render_ms", "st_pv_jpeg_ms", "st_pv_n", "st_cap_render_ms", "st_cap_jpeg_ms") if any(k in x for x in p.prof)}, "pipelined": p.pipelined} for c, p in pick.items()})
        if url.path == "/api/recording":  # a finished episode MCAP of this tab's station, as a download
            name = query.get("name", [""])[0]
            path = self.pilots.get(_client(request) or "?", Pilot()).saved.get(name)
            if path is None:
                return _response(HTTPStatus.NOT_FOUND, b"no such recording", "text/plain")
            data = await asyncio.to_thread(Path(path).read_bytes)
            return _response(HTTPStatus.OK, data, "application/octet-stream", {"Content-Disposition": f'attachment; filename="{name}"'})
        if url.path == "/api/health":
            return _json(await self._health())
        if url.path == "/api/link":  # each model link's network round trip (ms; null: unreachable), live
            return _json(self.pings)
        if url.path == "/api/video-estimate":  # GET relay to the model's /video-estimate (clip headers only)
            model = query.pop("model", [""])[0]
            if model not in self.models:
                return _response(HTTPStatus.FORBIDDEN, b"model not allow-listed", "text/plain")
            target = _http(model, "/video-estimate?" + urlencode({k: v[0] for k, v in query.items()}))
            status, body, kind = await _ahttp(target)
            return _response(HTTPStatus(status), body, kind)
        if url.path == "/api/diag":
            try:
                path = self.diagnostics[int(query.get("i", ["0"])[0])]
                offset = max(0, int(query.get("offset", ["0"])[0]))
            except (ValueError, IndexError):
                return _response(HTTPStatus.NOT_FOUND, b"no such diagnostics file", "text/plain")
            data, extra = await asyncio.to_thread(_tail, path, offset)
            return _response(HTTPStatus.OK, data, "application/x-ndjson", extra)
        name = "index.html" if url.path in ("", "/") else url.path.lstrip("/")
        path = (STATIC / name).resolve()
        if STATIC.resolve() not in path.parents or not path.is_file():
            return _response(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if name == "index.html":
            return _send(request, _cached("index", self._static_stamp(), lambda: self._index(path)), kind, revalidate=True)
        cache = "public, max-age=31536000, immutable" if "v" in query else "no-cache"  # ?v=<content hash> from the import map
        return _send(request, _cached(path, path.stat().st_mtime_ns, path.read_bytes), kind, cache)

    def _config(self, station: str | None = None, mine: bool = False) -> dict:
        """mine: one tab's config (its own station, or busy: all ``total`` are in use); else every station."""
        stations, views = ([station], [self._view_of(station)] if self.views else []) if station else ([], []) if mine else (self.stations, self.views)
        return {"models": self.models, "stations": stations, "tools": self.tools.status(), "views": views, "busy": mine and not station, "voice": bool(self.voice),
                "total": len(self.stations), "diagnostics": [str(p) for p in self.diagnostics], "task": self.task}  # fmt: skip

    def _index(self, path: Path) -> bytes:
        """index.html for a fast first paint: every module preloaded in one parallel wave (the page's own config is
        fetched beside them, by its tab id), and assets versioned by content hash through the import map (cached
        immutable, so a reload refetches only this page)."""
        ver = lambda rel: hashlib.blake2b((STATIC / rel).read_bytes(), digest_size=6).hexdigest()  # noqa: E731
        mods = sorted(p.relative_to(STATIC).as_posix() for p in STATIC.rglob("*.js"))
        imports = {f"/{m}": f"/{m}?v={ver(m)}" for m in mods}
        eager = [imports[f"/{m}"] for m in mods if m != "diagnostics.js"]
        head = f'<script type="importmap">{json.dumps({"imports": imports})}</script>'  # before any module load
        head += "".join(f'<link rel="modulepreload" href="{m}">' for m in eager)
        html = path.read_text()
        css = (STATIC / "app.css").read_text()  # inlined: the first paint is already styled (Firefox painted the bare HTML first)
        html = html.replace('<link rel="stylesheet" href="app.css">', f"<style>{css}</style>", 1).replace("</head>", head + "</head>", 1)
        html = html.replace('<script type="module" src="app.js"></script>', f'<script type="module" src="{imports["/app.js"]}"></script>', 1)
        return html.encode()

    async def media(self, ws):
        """``{"op": "transcribe"|"mp4", "id", "name"?}`` then one binary frame -> ``{"id", "text"|"error"}`` (+ MP4 bytes).
        Camera frames are JPEG 85, fixed (presets.JPEG_QUALITY): no image encoding control."""
        header = None
        async for frame in ws:
            if isinstance(frame, str):
                header = json.loads(frame)
                continue
            if header is None or len(frame) > MEDIA_MAX:
                await ws.send(json.dumps({"id": header and header.get("id"), "error": "send a header, then at most 100 MB"}))
                continue
            op, rid, header = header.get("op"), header.get("id"), None
            try:
                if op == "transcribe":
                    await ws.send(json.dumps({"id": rid, "text": await self.tools.transcribe(frame)}))
                elif op == "mp4":
                    data = await self.tools.to_mp4(frame, "upload")
                    await ws.send(json.dumps({"id": rid, "bytes": len(data)}))
                    await ws.send(data)
                else:
                    raise RuntimeError(f"unknown tool {op!r}")
            except Exception as exc:  # report to the page; the tool socket stays open
                await ws.send(json.dumps({"id": rid, "error": str(exc)[:300]}))

    async def relay(self, browser):
        self.__dict__.setdefault("sockets", set()).add(browser)
        try:
            return await self._relay(browser)
        except websockets.ConnectionClosed:  # the page went away mid-message (tab closed, network drop): not an error
            return None
        finally:
            self.sockets.discard(browser)

    async def _relay(self, browser):
        url = urlparse(browser.request.path)
        if url.path == "/tools":
            return await self.media(browser)
        if url.path == "/voice":  # the voice service (voice_worker.py): live dictation and spoken replies, one socket per tab
            if not self.voice:
                await browser.close(1008, "no voice service")
                return
            return await self._pump(browser, self.voice)
        if url.path.startswith("/view/"):
            view = self._view(url.path)
            if view is None:
                await browser.close(1008, "view port not allow-listed")
                return
            protocols = [p.strip() for p in browser.request.headers.get("Sec-WebSocket-Protocol", "").split(",") if p.strip()]
            vkey = view[0]  # viser never reconnects: the page asks /api/view-alive
            self.views_open[vkey] = self.views_open.get(vkey, 0) + 1
            try:
                return await self._pump(browser, f"ws://127.0.0.1:{view[0]}{view[1]}", subprotocols=protocols or None)
            finally:
                self.views_open[vkey] -= 1
        key, allowed = ("model", self.models) if url.path == "/ws" else ("url", self.stations)
        target = parse_qs(url.query).get(key, [""])[0]
        if target not in allowed:  # never an open relay
            await browser.close(1008, f"{key} not allow-listed")
            return
        cid = _client(browser.request)
        if cid is None:  # a page loaded before tabs had ids
            await browser.close(1008, "reload the page")
            return
        if self.play_s or self.per_ip:  # a shared deployment: only the tab a station was given to, at most 2 model links
            mine = self.leases.get(target, [None])[0] == cid if key == "url" else any(lease[0] == cid for lease in self.leases.values())
            many = key == "model" and sum(1 for k in self.links if k[0] == cid and k[1] == "model") >= 2
            if not mine or many or self.barred.get(cid, 0) > time.monotonic():
                await browser.close(1008, BUSY)
                return
        pilot = self._pilot(cid)
        lid = parse_qs(url.query).get("link", [""])[0][:64] or secrets.token_hex(8)
        if key == "model":
            pilot.ping_of = lambda: self.pings.get(target)
            down = self.usage.meter(pilot.model_down) if self.usage else pilot.model_down
            return await self._linked(browser, (cid, key, target, lid), target, pilot.model_up, down, pilot.open_model)
        self.active[target] = self.active.get(target, 0) + 1
        self.leases[target] = [cid, time.monotonic()]
        try:
            await self._linked(browser, (cid, key, target, lid), target, pilot.station_up, pilot.station_down, pilot.open_station)
        finally:
            self.active[target] -= 1
            if self.leases.get(target, [None])[0] == cid:
                self.leases[target][1] = time.monotonic()

    async def _linked(self, browser, key, target: str, up, down, opened):
        """Browser socket -> its Link (re-attached when the id is known, else a new upstream)."""
        link = self.links.get(key)
        resumed = link is not None
        if link is None:
            try:
                upstream = await websockets.connect(target, max_size=None, open_timeout=30, ping_interval=None, compression=None,
                                                    additional_headers=_model_headers() if key[1] == "model" else None)  # fmt: skip
            except (OSError, websockets.InvalidHandshake) as exc:
                await browser.close(1011, f"cannot reach {target}: {exc}"[:120])
                return
            link = self.links[key] = Link(key, upstream, down, self.links)
            link.started = key[1] != "model"  # model sockets: an episode starts with start_episode
            opened(link)
        await link.attach(browser, resumed)
        try:
            async for frame in browser:
                if isinstance(frame, str):
                    continue  # control from the browser (none yet)
                if not link.started and isinstance(frame, bytes) and b"start_episode" in frame[:120]:
                    link.started = True
                frame = await up(frame) if up else frame
                if frame is not None:
                    await link.up.send(frame)
        except websockets.ConnectionClosed:
            pass
        finally:
            link.detach(browser)

    async def _probe(self, url: str):
        """A model link's network round trip, every second from startup: GET /health on one kept-open connection (the
        server answers in a few ms, so this is the network: no model time, no payload). The page shows it and the
        server-side loop judges late chunks with it (Pilot._link)."""
        u = urlparse(_http(url, "/health"))
        tls = u.scheme == "https"
        while True:
            try:
                reader, writer = await asyncio.wait_for(asyncio.open_connection(u.hostname, u.port or (443 if tls else 80), ssl=tls or None), 5.0)
                try:
                    while True:
                        extra = "".join(f"{k}: {v}\r\n" for k, v in (_model_headers() or {}).items())
                        t = time.monotonic()
                        writer.write(f"GET {u.path} HTTP/1.1\r\nHost: {u.netloc}\r\n{extra}\r\n".encode())
                        head = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5.0)).decode("latin-1").lower()
                        self.pings[url] = (time.monotonic() - t) * 1e3
                        size = re.search(r"content-length:\s*(\d+)", head)
                        if size is None or "connection: close" in head:
                            break  # no body length to skip by: a new connection per sample
                        await asyncio.wait_for(reader.readexactly(int(size.group(1))), 5.0)
                        await asyncio.sleep(1.0)
                finally:
                    writer.close()
            except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
                self.pings[url] = None
            await asyncio.sleep(1.0)

    async def _health(self) -> list:
        """All models' readiness, shared by every client: one check in flight, reused for 2 s."""
        hit = self.__dict__.get("_health_hit")
        if hit is None or time.monotonic() - hit[0] > 2.0:
            hit = self._health_hit = (time.monotonic(), asyncio.ensure_future(asyncio.gather(*(_health(m) for m in self.models))))
        return await asyncio.shield(hit[1])

    def _static_stamp(self) -> tuple:
        """mtimes of the static files, rescanned at most every 2 s (a scan is ~10 ms of NFS stats per page load)."""
        hit = self.__dict__.get("_stamp_hit")
        if hit is None or time.monotonic() - hit[0] > 2.0:
            hit = self._stamp_hit = (time.monotonic(), tuple(sorted((str(p), p.stat().st_mtime_ns) for p in STATIC.rglob("*") if p.is_file())))
        return hit[1]

    def _pilot(self, cid: str) -> "Pilot":
        return self.pilots.setdefault(cid, Pilot())

    async def _pump(self, browser, target: str, subprotocols=None, up=None, down=None, opened=None):
        try:
            upstream = await websockets.connect(target, max_size=None, open_timeout=30, ping_interval=None,
                                                subprotocols=subprotocols, compression=None)  # fmt: skip
        except OSError as exc:
            await browser.close(1011, f"cannot reach {target}: {exc}"[:120])
            return
        async with upstream:
            if opened:
                opened(browser, upstream)

            async def pump(src, dst, f):
                async for frame in src:
                    frame = await f(frame) if f else frame
                    if frame is not None:
                        await dst.send(frame)

            tasks = [asyncio.create_task(pump(browser, upstream, up)), asyncio.create_task(pump(upstream, browser, down))]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if upstream.close_code is not None:  # forward why the upstream ended (protocol errors, task done)
                code = upstream.close_code if upstream.close_code in (1000, 1001, 1002, 1003, 1007, 1008, 1011) else 1011
                await browser.close(code, (upstream.close_reason or "")[:120])


async def main_async(args):
    global MODEL_HEADERS
    MODEL_HEADERS = args.model_headers
    tools = MediaTools(args.whisper_cli, args.whisper_model)
    app = AgentUIServer(args.model, args.station, [Path(p).resolve() for p in args.diagnostics], tools, args.view_port)
    app.task, app.voice = args.task, args.voice
    probes = [asyncio.create_task(app._probe(m)) for m in args.model]  # noqa: F841 (kept: the tasks live as long as the server)
    if app.usage:
        probes.append(asyncio.create_task(app.usage.keep()))
    if app.play_s:
        probes.append(asyncio.create_task(app._time_limit()))
    pick = lambda _, offered: next((p for p in offered if p.startswith("viser-v")), None)  # noqa: E731 (viser's subprotocol)
    async with websockets.serve(app.relay, args.host, args.port, process_request=app.process_request, max_size=None, ping_interval=None,
                                select_subprotocol=pick):
        print(f"AGENT_UI_READY http://{args.host}:{args.port} models={args.model} stations={args.station} "
              f"tools={tools.status()}", flush=True)  # fmt: skip
        await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--model", action="append", default=[], help="Allow-listed model WebSocket URL; repeatable.")
    parser.add_argument("--model-headers", help="JSON file of WebSocket handshake headers for the model server "
                        "(an authenticating gateway's token); read at every connect.")  # fmt: skip
    parser.add_argument("--station", action="append", default=[],
                        help="Allow-listed station adapter WebSocket URL (station_server.py); repeatable. "
                        "Without one the page shows no robot.")  # fmt: skip
    parser.add_argument("--view-port", type=int, action="append", default=[],
                        help="Allow-listed loopback viser port of a station's 3D view (served under /view/<port>/); repeatable, one per --station.")
    parser.add_argument("--task", help="Task every new session starts on (a station task name, e.g. spell_yam).")
    parser.add_argument("--diagnostics", action="append", default=[],
                        help="Routing / gripper diagnostics JSONL the UI may tail; repeatable.")  # fmt: skip
    parser.add_argument("--voice", help="Loopback WebSocket URL of the voice service (voice_worker.py): live dictation and a neural "
                        "voice for replies. Without it: whisper-cli dictation on this host, the browser's own voice.")  # fmt: skip
    parser.add_argument("--whisper-cli", help="whisper.cpp whisper-cli for dictation (default: $YAM_WHISPER_CLI, PATH, "
                        "~/.local/share/yam-voice/whisper.cpp/build/bin/whisper-cli)")  # fmt: skip
    parser.add_argument("--whisper-model", help="ggml model (default: $YAM_WHISPER_MODEL, ~/.local/share/yam-voice/ggml-tiny.en-q5_1.bin)")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
