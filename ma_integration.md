# Mixed Autonomy integration plan for Ora

## Status

Reviewed against Mixed Autonomy `feature/ora-support`. Protocol v9/shared-memory schema v8 now provide `operator_text`, explicit guidance clear, instruction epochs/current-authority checks, and ordered live policy traces. This Ora checkout implements the ABC-simulator text-steering bridge, local action-generation gate, state/media publication, and streamed chat plus autonomous Ora reasoning. Full Ora UI parity, spatial steering, attachments, policy lifecycle controls, and real-hardware support remain future work.

## Goals

1. Let an authorized Mixed Autonomy operator steer an Ora policy with typed text.
2. Show Ora's streamed route, reasoning text, completion, and errors in an Ora-like UI.
3. Keep the Mixed Autonomy authority boundary intact:
   - the backend authorizes control;
   - the relay and SDK validate leases, ordering, limits, and expiry;
   - robot-side code remains the final physical safety authority.
4. Preserve Ora's grounded interaction model: an instruction is paired with a coherent camera/proprioceptive observation, and the first action after the reply reuses that observation.
5. Add bounding-box and point steering without encoding coordinates into an untyped text-only transport.
6. Keep the Ora inference server generic and unaware of Mixed Autonomy leases, users, relays, or WebTransport.

## Non-goals

- Do not put the Mixed Autonomy SDK in `ora/inference/streaming/server.py` or a model backend.
- Do not let the browser send Ora action chunks or actuator commands directly.
- Do not create two Mixed Autonomy `CommandConsumer` owners for one robot endpoint.
- Do not use typed state, controller disposition events, or `stop_motion` as a reasoning-text transport.
- Do not treat the command `source` string as authentication. Authentication and authority continue to come from the backend-issued lease.
- Do not make the robot control loop perform network I/O or wait for trace publication.

## Existing integration points

### Ora

| Area | Current responsibility | Integration decision |
| --- | --- | --- |
| `ora/playground/server.py::Pilot` | Joins model and station connections, grounds chat on station captures, forwards model events, executes action chunks, and repeats an observation after reasoning | Put the semantic bridge here. Generalize the existing task-prompt `_relay` path into a reusable grounded-operator-chat path. |
| `ora/playground/static/protocol.js` | Implements `start_episode`, grounded `user_chat`, pause/resume, reasoning turns, and action execution semantics | Use as the behavioral reference for a headless policy session and for the Mixed Autonomy UI. |
| `ora/inference/streaming/session.py` | Produces ordered `route`, `text_delta`, `text_done`, and `action_chunk` events | Forward these events unchanged in meaning through a new policy-trace channel. Do not add Mixed Autonomy dependencies here. |
| `ora/playground/station_server.py` | Captures coherent images/state and executes chunks through a station adapter | Add optional state/media publication and a local policy-generation gate. It must not create another `CommandConsumer`. |
| `ora/playground/static/app.js` and `index.html` | Ora layout, transcript, reasoning panel, camera overlays, point/box tools, and grounding serialization | Treat as the UI reference. Port the interactions to the Mixed Autonomy React UI rather than embedding an iframe that bypasses Mixed Autonomy control. |
| `ora/robot/client.py` | Headless model client, but currently aggregates reasoning and does not own station execution | Reuse protocol helpers where useful. Do not duplicate the richer `Pilot` behavior in a second independent policy loop. |

### Mixed Autonomy

Mixed Autonomy already provides:

- a versioned `text_steerability` capability;
- a bounded, lease-validated `task_instruction_text` path;
- `CommandConsumer.instructions.read_if_new()`;
- empty-text clears on release, expiry, disconnect, and safety-stop paths;
- state and media publisher roles that can be owned independently from the command role.

The reviewed Mixed Autonomy implementation provides the first text-and-trace slice. Remaining and completed gaps are tracked below.

## Target architecture

```mermaid
flowchart LR
    UI[Mixed Autonomy Web UI\nOra-style policy workspace]
    BACKEND[Backend\nauth, sessions, leases]
    RELAY[Relay\nvalidation and fan-out]
    SIDECAR[Robot sidecar]
    SHM[Bounded shared memory]

    BRIDGE[OraPolicyBridge\nsole CommandConsumer]
    PILOT[Ora Pilot / policy session]
    MODEL[Generic Ora model server]
    STATION[Ora station\nfinal local safety]
    PUB[Station state/media publishers]

    UI <-->|auth and lease| BACKEND
    UI <-->|commands, media, state, policy traces| RELAY
    BACKEND <-->|lease lifecycle| RELAY
    RELAY <-->|QUIC| SIDECAR
    SIDECAR <-->|instructions and policy traces| SHM
    SHM <--> BRIDGE
    BRIDGE <--> PILOT
    PILOT <--> MODEL
    PILOT <--> STATION
    STATION --> PUB
    PUB --> SHM
```

### Process placement

The SDK and sidecar remain on the robot/edge host. For the minimal prototype, run the Ora `Pilot`, bridge, and station in the same edge deployment so the bridge can claim the local shared-memory command role.

If `Pilot` must remain on another host, keep `OraPolicyBridge` on the edge and add a dedicated authenticated bridge-to-Pilot connection. Do not move the SDK into the remote model server. The semantic translation still belongs at the `Pilot` boundary; only its process placement changes.

### Role ownership

- `OraPolicyBridge`: exactly one `CommandConsumer`; reads lifecycle events and policy instructions; publishes policy traces and command dispositions.
- Ora station process: optional `StatePublisher` plus one `MediaProducer` per configured camera.
- Mixed Autonomy sidecar: exactly one sidecar for the endpoint.
- Ora inference service: no Mixed Autonomy role.

Every role must use the same immutable Mixed Autonomy endpoint manifest.

## Text-steering contract

### Browser command

Keep `text_steerability` device-agnostic. Add an approved browser input source for prepared text:

```javascript
const OPERATOR_TEXT_SOURCE = Object.freeze({
  id: 'operator_text',
  kind: 'browser_text',
});
```

A submitted instruction remains:

- command type: `policy_instruction_text`;
- level: `semantic_command`;
- source: `operator_text` or `voice`;
- lease-bound, sequenced, deadline-limited, rate-limited, and capability-gated;
- bounded by `max_text_bytes`.

The initial relay change is to replace the hard-coded voice-only check in `mixed-autonomy-relay/src/browser.rs` with an allowlist of semantic instruction sources. All existing lease, deadman/confirmation, capability, rate, deadline, and size checks remain.

For typed text, `deadman: true` means the operator made an explicit submit gesture while the control surface was armed. It does not create a sustained actuator command.

### Explicit clear

Add a distinct browser command such as `policy_instruction_clear`. It must reach the SDK as the existing empty `TaskInstructionText` representation. Do not require the UI to send whitespace, masquerade as voice, or send `stop_motion` to clear guidance.

The relay currently rejects empty text even though the robot SDK uses an empty instruction as the clear signal. The explicit command resolves that mismatch without weakening non-empty text validation.

### Instruction metadata

The current Python `TaskInstructionText` exposes text, sequence, and issue time, but not the control epoch, lease/session identity, or source. Source does not need to reach the robot for authorization, but a stable command identity is useful for dispositions and trace correlation.

For the first vertical slice, use a bridge-generated `policy_turn_id` and retain the instruction sequence. Before production, add the control epoch or another globally unique command identifier to the SDK instruction metadata so traces cannot be confused across lease epochs.

## OraPolicyBridge behavior

Create `ora/playground/ma_bridge.py` with an optional integration that is enabled only by explicit configuration.

Responsibilities:

1. Construct and claim the endpoint's sole Mixed Autonomy `CommandConsumer`.
2. Poll `read_discrete()` and `instructions.read_if_new()` from an asyncio task. Reads are synchronous and bounded; no SDK operation enters the station control thread.
3. Convert each accepted non-empty instruction into a grounded Ora `user_chat` request.
4. Convert clear/release/expiry behavior into a policy pause and local generation invalidation.
5. Correlate Ora model events with the originating policy turn and publish ordered policy traces.
6. Publish `CommandApplied` only after Ora accepts the instruction into the active policy session; publish `CommandRejected` when local mode, station state, model state, or safety policy refuses it.
7. Never parse operator text into direct actuator commands.

### Grounding an instruction

On a non-empty instruction:

1. Validate that the local station is connected, healthy, and in a mode that accepts remote Ora policy guidance.
2. Pause creation of new action observations.
3. Let an already executing chunk reach the station's configured safe boundary; do not abruptly cut a physical trajectory unless robot-local safety requires it.
4. Capture a fresh coherent station observation: all policy camera images, policy state, capture timestamp, and frame reference.
5. Send the instruction through the same model protocol as Ora's existing grounded `user_chat`, with `manual: true` on its observation.
6. Stream the model's route and text events to the policy-trace publisher.
7. On `text_done`, resume auto-advance only if the instruction is still current, the lease/guidance has not been cleared, and the station's policy generation remains active.
8. Reuse the chat's observation for the first action turn, matching `protocol.js` and current `Pilot` semantics.

Generalize `Pilot._relay()` instead of adding a parallel chat implementation. Simulator task prompts and Mixed Autonomy operator instructions should call a shared method but retain different metadata and UI labels.

### Ordering and replacement

Use one active semantic turn per robot policy session.

- If another instruction arrives before the pending turn starts, replace the pending instruction with the newest one.
- If a model chat is already generating, retain only the newest next instruction and submit it after the active text turn reaches a terminal event.
- Do not interleave two grounded chats on one Ora session.
- A clear drops pending instructions and suppresses resume after the active chat. Because a `user_chat` is text-routed, its late completion must not start motion after a clear.

### Clear, release, and lease expiry

Treat every empty instruction as a safety clear:

- stop submitting new observations;
- disable auto-advance;
- drop pending semantic instructions;
- invalidate the current policy generation at the station;
- prevent a late `text_done` or queued action from resuming motion;
- emit a cancelled/cleared terminal trace.

Keep the Ora conversation context by default. A later non-empty instruction may continue the same conversation but is grounded on a fresh frame. Context deletion is a separate, explicit **New session / Reset context** operation.

`stop_motion` remains a separate safety command, not the guidance-clear transport. The bridge nevertheless treats a received stop as an immediate local policy halt so generated motion cannot restart on the next chunk, and reports the stop command disposition. If a voice stop also carries the SDK's empty-instruction side effect, the bridge deduplicates the shared command sequence rather than reporting it twice.

This policy is intentionally conservative because the current SDK does not distinguish an operator clear from a release/expiry clear. If future product behavior needs that distinction, extend the instruction/lifecycle metadata rather than inferring it from timing.

### Station-side generation gate

Instructions are lease-validated, but Ora action chunks are generated after the instruction. A stale queued chunk must not execute after guidance is cleared.

Add a robot-local policy generation:

- activating guidance creates or advances a generation;
- every `execute` request from the Mixed Autonomy-controlled Pilot carries that generation;
- clearing guidance advances/deactivates the generation;
- `station_server.py` rejects queued or newly received chunks from inactive/older generations;
- the station adapter still applies its existing joint, workspace, collision, fault, and mode checks.

In Mixed Autonomy mode, disable or make monitor-only any legacy Ora browser path that could independently start the same robot policy. There must be one policy owner and one command-consumer owner.

## Headless Pilot lifecycle

The current `Pilot` intercepts browser-created model and station links. The Mixed Autonomy UI will not open Ora's `/ws` and station sockets, so the server needs a headless lifecycle owner.

Refactor in small steps:

1. Extract the browser-independent session behavior from `Pilot`: model/station links, capture, grounded chat, action loop, pause, and model-event handling.
2. Introduce output sinks for:
   - Ora browser updates, when the legacy UI is used;
   - Mixed Autonomy policy traces;
   - recording events and diagnostics.
3. Let an `OraPolicySession` open the configured model and station WebSockets, perform `server_hello -> start_episode -> episode_started`, and initialize sampling/camera shapes without a browser.
4. Keep the existing Ora UI adapter using the same session core so there is not a second implementation of reasoning-repeat or action execution semantics.
5. Key the first release to one active Ora policy session per robot. Add multi-session/history support only after ownership and reset semantics are explicit.

`ora/robot/client.py` can supply protocol helpers, but it should not become a separate action loop with behavior that diverges from `Pilot`.

## Policy trace channel required in Mixed Autonomy

The existing `sdk.events` channel only represents `CommandApplied` and `CommandRejected`, and its short detail field is not suitable for streamed reasoning. Add a dedicated reliable, ordered, bounded robot-to-operator channel.

### Proposed events

- `policy_turn_started`
- `policy_route`
- `policy_text_delta`
- `policy_turn_finished`
- `policy_turn_cancelled`
- `policy_turn_error`

Minimum common fields:

- schema version;
- `policy_session_id`;
- bridge-generated `policy_turn_id`;
- originating instruction sequence and, when available, control epoch;
- monotonically increasing event sequence within the policy session;
- robot monotonic timestamp;
- Ora model `turn_id` and `observation_seq` when available.

Event-specific fields include route, text delta, terminal reason, token/timing summary, and a `truncated`/`gap` indicator.

### Transport requirements

- Add a bounded shared-memory policy-trace ring and Python/Rust publisher API.
- Sidecar drains it onto a new reliable protocol record.
- Relay validates size/order and fans traces only to authorized policy/teleoperation subscribers.
- Browser receives traces in order and detects gaps.
- Trace publication must never block station execution or the control loop.
- Under pressure, coalesce adjacent text deltas or mark a turn truncated; never silently reorder deltas.
- Terminal events should still be attempted after dropped deltas.
- Do not persist raw reasoning by default. If history is added, make retention an explicit deployment policy.

An optional `policy_trace` capability should tell the Web UI whether streamed reasoning is available. The UI can still provide text steering when traces are disabled.

## Station state and media publication

To reproduce Ora's camera-centric UI, the Mixed Autonomy endpoint must advertise Ora's policy cameras and useful typed state.

Add an optional station integration layer, either in `station_server.py` or a small adjacent module:

- `StatePublisher` publishes coherent canonical joint state and available transforms from existing station snapshots.
- `MediaProducer` publishes the existing rendered/captured camera frames; it must not trigger duplicate renders solely for Mixed Autonomy.
- Camera names should map stably to Ora names such as `base_0_rgb`, `left_wrist_0_rgb`, and `right_wrist_0_rgb`.
- Publication uses latest-only/bounded queues outside the physics/control thread.
- The station does not claim `CommandConsumer`.

For the text phase, exact media-to-model frame identity is not required because the bridge captures the model grounding locally. It becomes mandatory for point and box steering.

## Mixed Autonomy Web UI plan

Port the Ora experience into the existing authenticated Mixed Autonomy application. Do not embed the existing Ora page as a controlling iframe.

### Preserve Mixed Autonomy shell and safety state

Always retain visible:

- selected robot and connection state;
- lease holder, lease expiry, and acquire/release controls;
- robot fault/mode state;
- command acceptance/rejection feedback;
- an unambiguous indication when Ora policy guidance is active or cleared.

### Ora-style policy workspace

Replicate these Ora elements as closely as practical:

- full-window robot/station stage;
- camera tiles over the stage;
- bottom composer with text input, voice, box, point, send, start/pause, and home/reset affordances;
- conversation/reasoning panel directly above the composer;
- streamed `Reasoning...` state and fold/expand behavior;
- user, reasoning, reply, action, error, and system turns;
- camera overlay highlighting linked to grounding chips in the transcript;
- capability-driven disabled states and explanatory tooltips.

Port the visual language from `ora/playground/static/app.css`, but implement it in React components and Mixed Autonomy state management. Extract and test format-independent grounding parsing/overlay utilities from Ora rather than copying DOM-specific code.

### Phase-one controls

Initially enable only controls backed by a real Mixed Autonomy contract:

- typed Send;
- explicit Clear guidance;
- lease acquire/release;
- reasoning fold/expand;
- camera and state display.

Do not make Ora's Start, Pause, Home, reset, session, image, or video controls look functional by mapping them to unrelated commands. Add each only with a typed policy-lifecycle or attachment contract. Until then, hide it or show it disabled with a reason.

## Bounding-box and point steering

Ora currently serializes user groundings as normalized model-input coordinates:

```json
{"point_2d": [x, y], "label": "mug handle", "camera": "base_0_rgb"}
```

```json
{"bbox_2d": [x1, y1, x2, y2], "label": "red cup", "camera": "base_0_rgb"}
```

Coordinates are integers in `[0, 1000]`. The UI inserts each grounding as an atomic chip at the text cursor, and the final text plus groundings are submitted as one grounded chat.

### Required Mixed Autonomy contract

Add a separate versioned capability, for example `grounded_steerability` v1, rather than overloading opaque text:

- allowed geometry types: point and bounding box initially;
- allowed camera names;
- maximum number of groundings;
- maximum label bytes;
- normalized coordinate convention;
- maximum instruction bytes and command rate;
- maximum acceptable frame age.

Add an atomic command such as `policy_instruction_grounded` containing:

- instruction text;
- one or more typed groundings;
- camera name for each grounding;
- exact media frame sequence/capture timestamp and representation;
- coordinate-space/version metadata.

### Frame identity and transforms

The browser must draw against the exact frame named by the command. The edge bridge must either:

1. use that same frame as the Ora model observation, or
2. apply a declared, versioned transform from displayed media coordinates to the Ora camera pipeline's model-input coordinates.

The bridge rejects stale frames, unknown cameras, invalid labels, out-of-range coordinates, and camera-pipeline mismatches. It then renders the typed groundings into Ora's canonical inline JSON and submits one grounded `user_chat`.

Do not rely only on “latest frame” for spatial steering: network delay can otherwise make a valid box refer to the wrong scene.

### Model-generated groundings

The trace/UI path should also support Ora-generated `point_2d`, `bbox_2d`, and `path_2d` content so the Mixed Autonomy UI can reproduce model overlay highlighting. These are display annotations, not operator commands, and should travel as typed trace annotations or be parsed from completed text with the same tested parser used by Ora.

## Mixed Autonomy feature status

| Feature | Why Ora needs it | Status |
| --- | --- | --- |
| Approved typed semantic source | Typed composer commands must not masquerade as voice | Implemented as `operator_text`, with lease, confirmation, capability, rate, size, sequence, and deadline validation retained. |
| Explicit browser clear command | Operators need to clear guidance without sending `stop_motion` | Implemented as `policy_instruction_clear`, delivered as empty instruction text. |
| Ordered policy trace uplink | Ora streams route and reasoning deltas | Implemented as optional `policy_trace` v1 over a bounded SDK ring and reliable relay/browser stream. |
| Instruction epoch/current-authority metadata | Trace/disposition correlation and lease loss must be unambiguous | Implemented with `control_epoch` and `InstructionReader.is_current()`. |
| Policy lifecycle contract | Ora has pause/resume, reset context, and home semantics | Not implemented; keep these controls disabled rather than reusing unrelated commands. |
| Frame-addressed spatial command | Point/box commands must refer to an exact image | Not implemented; add `grounded_steerability` and atomic grounded commands. |
| Ora model camera-pipeline metadata | Display coordinates may differ from model-input coordinates | Not implemented; the text slice publishes exact policy frames but does not yet accept spatial commands. |
| Policy session/history model | Ora UI exposes sessions and model context | Not implemented; the bridge owns one live session per station process. |
| Separate reasoning and controller events | Reasoning does not fit command dispositions | Implemented; controller events remain applied/rejected outcomes only. |
| Local stale-action invalidation | A queued chunk could outlive guidance authority | Implemented in Ora with a generation/watchdog gate checked before ABC playback admission. |

## Phased implementation

### Phase 0: contracts and safety seams — implemented

1. Document one active Ora policy session and one `CommandConsumer` per robot.
2. Add `operator_text` and explicit clear to the Mixed Autonomy browser/relay contract.
3. Define policy trace schemas and bounded transport limits.
4. Define bridge/station policy-generation behavior.
5. Add optional Mixed Autonomy configuration to Ora launch scripts without making it a base Ora dependency.

Exit criteria: typed commands can be validated end-to-end in Mixed Autonomy tests, and stale action chunks have a documented local rejection path.

### Phase 1: text-steering vertical slice — implemented for ABC simulation

1. Add `OraPolicyBridge` and headless policy-session startup.
2. Generalize `Pilot` grounded chat submission.
3. Consume `TaskInstructionText` and capture a fresh station observation.
4. Submit grounded `user_chat`, wait for `text_done`, and resume only while guidance remains active.
5. Add clear/release/expiry handling and station generation invalidation.
6. Publish `CommandApplied`/`CommandRejected` outcomes.
7. Add a minimal Mixed Autonomy text composer using `operator_text`.

Exit criteria: with a valid lease, typed text produces an Ora grounded chat and subsequent locally safe actions; without a valid lease, after clear, or after expiry, it cannot start or resume actions.

### Phase 2: streamed reasoning and Ora-style UI — trace transport implemented, UI parity partial

1. Implement the policy trace channel through SDK, sidecar, relay, and browser.
2. Translate Ora `route`, `text_delta`, `text_done`, cancellation, and errors into trace events.
3. Build the transcript/reasoning panel and camera-centric layout in the Mixed Autonomy Web UI.
4. Add reconnect/gap behavior and trace truncation indicators.
5. Add optional station state/media publishers if the endpoint does not already provide them.

Exit criteria: the Mixed Autonomy UI shows ordered live reasoning and terminal state while preserving lease/fault visibility.

### Phase 3: point and bounding-box steering

1. Add `grounded_steerability` v1 and exact frame references.
2. Add point/box drawing, inline label entry, chips, removal, and overlay highlighting.
3. Convert browser geometry to Ora's normalized model coordinate space at the edge.
4. Reject stale or mismatched frames.
5. Render model-produced point/box/path annotations.

Exit criteria: a point or box drawn on a named camera frame reaches Ora as the same labeled grounding and is displayed consistently in the transcript and camera overlay.

### Phase 4: remaining Ora modes

Add separately capability-gated support for:

- local voice transcription using the same semantic instruction contract;
- image and video attachments with bounded upload and observation-grounding rules;
- explicit start, pause, reset-context, new-session, home, and zero operations;
- session list/history and recording controls;
- camera pipeline review/crop tools where the robot advertises support.

Each mode gets a typed contract and robot-local safety behavior before its UI control is enabled.

## Test plan

### Mixed Autonomy contract tests

- accept `operator_text` only with an active lease, `semantic_command`, explicit submit/deadman, and advertised `text_steerability`;
- continue accepting voice through the same capability;
- reject unknown sources, wrong levels, missing lease, stale deadlines, oversized text, unsupported capability, and invalid rates;
- deliver explicit clear as an empty instruction;
- clear on release, expiry, controller loss, backend loss, and safety-stop paths;
- preserve instruction ordering and prevent replay across generations;
- policy traces remain ordered across chunking and reconnects;
- overflow produces a visible gap/truncated marker rather than silent reordering.

### Ora bridge tests

- only one `CommandConsumer` can attach;
- a new instruction uses a fresh coherent capture;
- the grounded chat uses the correct session, observation sequence, images, and state;
- the first action after chat reuses the grounded frame;
- a clear during generation suppresses auto-resume;
- a clear during execution invalidates queued/next chunks;
- a stale station generation is rejected;
- latest pending instruction replacement is deterministic;
- model/station disconnects produce rejected/error terminal states without motion replay;
- context reset is separate from guidance clear.

### UI tests

- text controls appear only for matching capabilities;
- the composer is disabled without a valid lease;
- reasoning deltas render in exact event order;
- gaps, truncation, cancellation, and errors are visible;
- lease/fault status remains visible in the Ora-style workspace;
- point/box coordinate normalization is correct under resize and letterboxing;
- stale-frame spatial commands are rejected and explained.

### Safety/fault-injection tests

- expire the lease while a model chat is generating;
- expire the lease while a chunk is queued and while one is executing;
- restart the sidecar, relay, bridge, station, and model independently;
- disconnect the browser while Ora continues or pauses according to lease state;
- fill the trace ring and verify robot execution is unaffected;
- attempt control through the legacy Ora UI while Mixed Autonomy mode is active and verify it is monitor-only or rejected.

## Acceptance criteria for the initial release

- The Mixed Autonomy Web UI can send typed Ora guidance using a documented `operator_text` source.
- The relay retains lease, capability, size, rate, deadline, and submit/deadman validation.
- `OraPolicyBridge` is the endpoint's only command consumer.
- The Ora model server has no Mixed Autonomy dependency.
- Every accepted instruction is grounded on a coherent local station observation.
- Reasoning arrives through a dedicated ordered trace channel, not typed state or controller events.
- Release, expiry, disconnect, or explicit clear prevents late model output and stale queued chunks from resuming policy motion.
- The station remains the final safety authority.
- The Mixed Autonomy policy workspace closely matches Ora's camera/composer/reasoning layout while keeping lease and fault state visible.

## Recommended first pull requests

1. **Mixed Autonomy: typed semantic source and clear**  
   Add `operator_text`, relay validation/tests, Web UI source constant, and `policy_instruction_clear`.
2. **Mixed Autonomy: policy trace protocol**  
   Add schemas, bounded SDK publisher, shared-memory ring, sidecar/relay transport, browser decoder, and ordering tests.
3. **Ora: bridge and Pilot seam**  
   Add optional `ma_bridge.py`, headless policy-session lifecycle, generalized grounded chat, clear handling, and station generation gate.
4. **Mixed Autonomy Web UI: Ora text workspace**  
   Add the camera/composer/reasoning layout with capability and lease gating.
5. **Mixed Autonomy + Ora: grounded steering**  
   Add frame-addressed point/box contracts, coordinate transforms, overlays, and stale-frame tests.
