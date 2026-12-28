# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This crate is pre-1.0: breaking changes may land in any release, and are always
listed under **Breaking Changes** with a migration note.

## [Unreleased]

### Added

- `TimeAwareContext` (feature `llm-hosted`): an opt-in adaptor around
  `MagickmindContext` that tells the model the time and how long ago the last
  message was sent. Nothing changes without it. A host that builds its own prompt
  can call `time_note` with the new `PreparedContext::last_message_at`.
- `AffectShift` (feature `persona`): the agent's own mood shift for one reply,
  at most ±0.3 on each PAD axis. A tool calls `AffectShift::record`, or a host
  sets one on the `Context`, and `EpisodeReplyIngestStage` sends it with the
  reply as `affect_shift`.
- `EpisodeIngestStage::load_mood` reads the agent's mood when a session starts,
  and `mood_toward` returns the held mood decayed to now, until its TTL ends;
  `last_mood_toward` keeps fading it past that, for a session that need not
  read it again.
  `EpisodeReplyIngestStage::sharing_mood_with` holds the mood a reply's ingest
  returns, so a shift shows on the next turn.
- `RuntimeAffectSnapshot::after` estimates the mood a shift leaves, so a host can
  show it before the server answers. `AffectLimits` tunes it: `max_shift` (0.3)
  and `reach` (0.8). `AffectShift::within` lowers the bound on what is sent.
- `RuntimeAffectSnapshot::along` projects the mood onto a direction in PAD space.
- `CorpusTool::with_query_mode(QueryMode)` sends a retrieval mode with every
  corpus query; unset, the backend picks its own. `QueryMode::Naive` returns
  source passages only. The default graph modes put entity and relationship
  summaries first, which can push the passages past the 16 KiB result cap.
- Tool results that carry images. `Tool::execute_with_images` returns a
  `ToolOutput` (text plus `ToolImage`s); its default is `execute`'s text and no
  images. `OmniSession` sends a tool's images to the new
  `OmniProvider::send_tool_result_with_images`, after checking each one: its
  bytes' type replaces the declared one, and an image a model would not take,
  one over 2 MiB, or one past the fourth is dropped, with a note in the result's
  text. `GeminiLiveProvider` sends them as `inlineData` in the function
  response's `parts`; `OpenAiRealtimeProvider` sends them as a user message of
  `input_image` parts right after the `function_call_output`, since that output
  carries text only; the default, for every other provider, says in the result
  that they could not be shown. `ToolOutput` and `ToolImage` are
  `#[non_exhaustive]`: build them with `ToolOutput::new(..).with_images(..)` and
  `ToolImage::new`.
- `VoiceGateBuilder::dynamic_tools(registry, declare)` (with `DeclareTools`):
  each session the gate opens offers the registry's tools as they stand,
  declared with the provider's renderer, so tools that change during a stream
  reach the next session. Remote tools are left out, since a session runs every
  call itself; `build` refuses `dynamic_tools` together with `tools`.
- `artifacts::inline_image_type` is public, and lives in `core::content` so omni
  builds without `artifacts` can use it.
- The turn's own tool calls are saved. `ToolExecutorStage` records each call it
  runs itself in `LocalToolCalls` (on by default; `with_recorded_calls(false)`
  turns it off; a tool that ends the turn is left out), and clears them when a
  turn starts. A result is kept only when its tool opts in with the new
  `Tool::keeps_result_in_history` (off by default, since a result such as a
  memory search across conversations would otherwise be readable by everyone in
  the space); otherwise the call is kept with a placeholder, and a failed call
  with "the call failed" rather than its error. `MagickmindPersistence` saves
  each as a `TOOL_CALL`, naming the agent as its `executor_id` and threaded to
  the inbound message, and a `TOOL_RESULT` (cut to 4 KiB) threaded to it.
- A framed remote call names its `executor_id`: the tool's executor, or else
  the person whose message the agent is answering.

- `InlineArtifacts` (feature `artifacts`): loads the images an inbound message
  attaches by reference (`artifact_data`) and puts them inline on the current user
  turn, so the model sees a photo the turn it arrives instead of calling
  `get_artifact`. `with_history_messages(n)` also inlines references in the `n`
  messages before it (default 0). The current turn has first claim on
  `with_max_images` (default 8 loads, inlined or not) and `with_max_bytes`
  (default `DEFAULT_MAX_INLINE_BYTES`, 512 KiB). Only PNG, JPEG, GIF and WebP,
  checked by signature, are inlined, each with a label carrying its id, name and
  metadata; anything else stays a reference. A later `ArtifactOffload` turns an
  inlined image back into a reference to the sender's artifact instead of storing
  it again. See ADR-0010.
- `MagickmindClient::prepare_context_keeping_inbound`: `prepare_context` without
  dropping the newest message as the turn being answered. A caller that fetches
  mid-turn to cache history for the next turn needs that message kept, with its
  attachments; `prepare_context` drops it because the caller appends it itself.
- `ArtifactStore::load_bounded`, a load that fails for an artifact over a size.
  The default loads and then checks; `LocalArtifactStore` and
  `MagickmindArtifactStore` stop reading at the limit. An override should fail
  with `artifacts::exceeds`, so callers can tell too large from missing.

- `MagickmindArtifactStore` (feature `magickmind`): an `ArtifactStore` on Magick Mind's
  artifact service. Uploads go into a magickspace through presign, PUT and finalize;
  loads fall back to the caller's own route for artifacts no message has attached yet.
- `ArtifactStore::scope_for`, defaulting to the delivery channel. The offload stage
  and both executors' artifact re-injection now ask the store for its scope; see ADR-0009.
- `ArtifactReference`, one entry of a message's `artifact_data`. `CentrifugoTransport`
  copies `artifact_data` into `Message::metadata`, `AttachMedia` turns it into `File`
  reference parts on the current user turn, and `MagickmindClient::prepare_context`
  does the same for other participants' history turns.

### Breaking Changes

- `RuntimeAffectSnapshot` has three new fields, `baseline_pleasure`,
  `baseline_arousal` and `baseline_dominance`, and a `Default`. Migration: end a
  literal with `..Default::default()`.

#### 0. `OmniEvent` and `OmniConfig` grew for realtime providers

`OmniEvent::Transcript` gained a required `source: TranscriptSource` field;
`OmniEvent` gained `SessionEnding`, `ResumptionHandle` and `Usage` and is now
`#[non_exhaustive]`; `OmniConfig` gained `history: Vec<HistoryTurn>`.

```rust
// before
OmniEvent::Transcript { text, is_final }
match event { OmniEvent::AudioChunk(_) => …, /* every variant */ }
OmniConfig { turn_detection, barge_in, system_prompt, tools_schema, voice }
// after
OmniEvent::Transcript { text, is_final, source: TranscriptSource::Output }
match event { OmniEvent::AudioChunk(_) => …, _ => {} }   // wildcard arm required
OmniConfig { history: Vec::new(), ..OmniConfig::default() }
```

`is_final: true` now means the complete text for that turn and source.

#### 1. Tool-protocol traffic is declared, not sniffed

Tool manifests, per-turn tools and tool results were located by parsing
`Message::content` as JSON. Dispatch now comes from the sender-declared
`Message::message_type` plus transport metadata, so a participant on a
multi-party channel can no longer rewrite an agent's tool registry by quoting a
manifest envelope into what they say.

`ToolsManifest::from_envelope` and `ToolsManifest::per_turn_from_message` are
removed:

```rust
// before — parsed the message body
ToolsManifest::from_envelope(&msg.content)
ToolsManifest::per_turn_from_message(&msg.content)
// after — reads what the transport stamped
ToolsManifest::declared_manifest(&msg) // for a declared TOOL_MANIFEST
ToolsManifest::from_metadata(&msg)     // for per-turn tools on an ordinary turn
```

Transports must stamp `tools` and `context` into `Message::metadata` under
`TOOLS_METADATA_KEY` / `CONTEXT_METADATA_KEY` and set `message_type`. The
bundled Centrifugo and stdio transports already do.

#### 2. `normalize_tool_result` no longer self-dispatches

It no longer decides whether a body *is* a tool result; the caller dispatches on
`MessageType::ToolResult` first. It accepts the fields bare or in the historical
`{type, payload}` wrapper.

#### 3. `MessageType` gained variants and is now `#[non_exhaustive]`

`ToolCall`, `ToolResult` and `ToolManifest` were added. Exhaustive matches need a
wildcard arm; the attribute means this is the last release in which adding a
variant breaks you.

#### 4. `MagickmindClient::prepare_context` returns `PreparedContext`

It returned the context messages bare, which left no way to hand the parsed
corpus catalog to the embedding application. It now returns
`PreparedContext { messages, corpora }`:

```rust
// before
let messages = client.prepare_context(...).await?;
// after
let prepared = client.prepare_context(...).await?;
let messages = prepared.messages; // prompt-ready, as before
let corpora = prepared.corpora;   // Vec<CorpusCatalogEntry> {id, name, description}
```

`MagickmindContext` (the `ContextProvider`) is unchanged. `PreparedContext`
and `CorpusCatalogEntry` are `#[non_exhaustive]`: read the fields, don't
destructure.

`MagickmindContextConfig` also gained the `include_corpus_catalog` field, so a
struct-literal construction without `..Default::default()` no longer compiles —
add the field (or the `..Default::default()` tail).

#### 5. `ManifestTool` gained a field

`timeout_secs: Option<u64>`. Deserialization is unaffected — the field defaults
to `None` when a client omits it — but a struct-literal construction without it
no longer compiles. Add `timeout_secs: None`.

#### 6. The native tool executor takes the plain name; the XML one is qualified

Native function calling is the default path now, so it owns the unqualified
name. The prompt-XML stage keeps working and is still the right choice on an
endpoint with no native `tools` field — including Cortex, which cannot carry a
tool result back at all.

```rust
// before
ToolExecutorStage::new(client, registry)          // prompt-XML
ToolExecutorJsonStage::new(tools_client, registry) // native

// after
XmlToolExecutorStage::new(client, registry)       // prompt-XML, unchanged behaviour
ToolExecutorStage::new(client, registry)          // native
```

`ToolsLlmClient` is gone: it is merged into `LlmClient`, which now serves both
stages. A native round is `LlmClient::chat_with_tools`. The two types shared a
config, auth style, header construction and base URL, so the split only
duplicated the constructor.

```rust
// before
let tools_client = ToolsLlmClient::new(config.clone())?;
ToolExecutorJsonStage::new(tools_client, registry)

// after
ToolExecutorStage::new(LlmClient::new(config)?, registry)
```

Both non-streaming calls (`chat`, `chat_with_tools`) are now bounded by a
120s deadline applied per call rather than on the shared HTTP client, so
`stream_chat` keeps its unbounded body read and long generations are not
truncated.

#### 7. Live affect is expressed only toward the user it was felt with

A sender with no affect state of their own now gets none, instead of the
agent's own state: the persona service holds mood per agent and user, and the
agent's own row mixes every conversation without a single counterpart.
`EpisodeReplyIngestStage::with_runtime_state_of` is deprecated and does
nothing, so the reply's state is no longer kept.

```rust
// before
let reply = EpisodeReplyIngestStage::new(url, auth, kind).with_runtime_state_of(&inbound);
// after
let reply = EpisodeReplyIngestStage::new(url, auth, kind);
```

#### 8. `persona.type = "magickmind"` uses the server-prepared prompt

The SDK no longer formats a prompt for MagickMind personas. It rendered
`- warmth: 50.0` with no bands or trait descriptions, and its wording had
drifted from the server's. `"magickmind"` is now a deprecated alias that logs a
warning at build time and resolves to `"magickmind-prepared-agent"` when
`auth.type = "enduser"` or `agent.agent_id` is set, else to
`"magickmind-prepared"`. Config no longer creates `MagickmindPersonaClient`;
it and `PersonaContextBuilder` stay public, and `"local"` is unchanged.

- The base URL must be `https://` unless `persona.allow_insecure = true`.
- `persona.cache_ttl_secs` applies, with the prepared stages' 5-minute default.
- Without an agent id, the persona-keyed route serves authored trait values
  only, with no evolution or per-user adjustment. Set `agent.agent_id` for the
  evolved prompt.
- On the agent route `persona.persona_id` is ignored: the server uses the
  agent's active persona. The warning says so when one is set.
- `RuntimeBuilder::build_persona_stage()` returns `Ok(None)` for
  `"magickmind"` and logs a warning; it serves `"local"` personas only.

```rust
// before
let stage = builder.build_persona_stage().await?.expect("persona");
// after
let stage: Arc<dyn PipelineStage> = match builder.build_magickmind_agent_persona_stage() {
    Some(s) => Arc::new(s),
    None => Arc::new(builder.build_magickmind_persona_stage().expect("persona")),
};
```

```toml
# before
[persona]
type = "magickmind"
# after: agent-keyed (agent.agent_id, or auth.type = "enduser")
[persona]
type = "magickmind-prepared-agent"
```

#### 9. `PipelineEvent` is now `#[non_exhaustive]`

`AgentLoop` added `LoopIterationStarted` and `LoopCompleted`, and each execution
model adds its own events. A `match` on `PipelineEvent` outside this crate needs a
wildcard arm; this is the last release in which adding an event breaks you.

`LoopCompleted` carries `reason: StopReason`. `StopReason` is exported from the
crate root and serializes in snake_case (`"max_iterations"`), so a consumer
parsing the event stream sees it as a string field. Both loop events carry
`loop_name`, the loop's `with_name`, so nested loops can be told apart.

#### 10. `VadStateMachine` takes the chunk duration per call

It counted silence in frames of a duration fixed at construction, which
`VoiceGate` froze from the first chunk it saw. Silence is now counted in time,
so chunks of any length can be mixed. Speech ends once the silent chunks add up
to `silence_duration`; before, the frame count was rounded down, so 500 ms in
30 ms chunks ended after 480 ms and now ends after 510 ms.

```rust
// before
let mut vad = VadStateMachine::new(config, 30);
vad.process(probability);
// after
let mut vad = VadStateMachine::new(config);
vad.process(probability, Duration::from_millis(30));
```

#### 11. `voice::encode_wav` moved to `omni::audio::wav`

The crate had two PCM16 WAV encoders; `omni::audio::wav` is now the only
one, and it no longer needs `transport-audio` or `hound`. Output is
byte-identical.

```rust
// before
mindroid::voice::encode_wav(&samples, 16_000)
// after
mindroid::omni::audio::wav::encode_mono_f32(&samples, 16_000)
mindroid::omni::audio::wav::encode_pcm16(&pcm_le_bytes, 16_000, channels)
```

#### 12. `omni::Usage` reports cached input

`Usage` gained `cached_input_tokens` and `cached_input_audio_tokens`: the part of
`input_tokens` and `input_audio_tokens` the provider served from its prompt
cache, which it bills at a lower rate. OpenAI Realtime fills them from
`input_token_details.cached_tokens` and its audio detail; Gemini Live from
`cachedContentTokenCount` and the audio entry of `cacheTokensDetails`. A
`Usage { .. }` literal outside this crate needs the new fields, or
`..Usage::default()`.

#### 13. `ApiKeyAuth::try_new` refuses more base URLs

It decided a URL was plaintext with `starts_with("http://")`, so `HTTP://host`
passed and the API key went out unencrypted. It now uses the same
`require_secure_url` check as `EndUserAuth`, which also refuses `ftp://`,
`file://` and any URL it cannot parse. `ApiKeyAuth::new` warns for the same set
instead of refusing.

**Migration:** use an `https://` base URL. For a local plaintext gateway, pass
`allow_insecure` (`auth.allow_insecure` in config).

#### 14. An end-user `agent_id` must match the token subject

On the end-user route, an `agent_id` that differed from the token's `sub` only
logged a warning, and the agent listened on a channel that belongs to a
different identity. The handshake now fails with a `Config` error before the
WebSocket opens, and the Centrifugo listener stops with `Health::Stopped`
instead of retrying. Only this mismatch stops the listener; any other handshake
error, including a `Config` error from a host's `Auth::get_token`, still backs
off and retries.

**Migration:** set `agent_id` to the end user's id, the token's `sub`. A host
with a custom `ChannelNaming` that ignored `agent_id` connected before and now
fails at connect.

### Added

- **`PreparedContext::push_agent_turn`.** Appends the reply a turn just
  persisted the way a fetch would replay it: a framed remote call as inert JSON,
  anything else escaped as `push_agent_reply` does. Callers that cache a
  prepared context should switch to it, or the cached path replays the agent's
  own calls HTML-escaped.

- **Live affect on the MagickMind persona prompt.** `EpisodeIngestStage` reads
  the `runtime_state` envelope Bifrost returns from episode ingest (PAD affect,
  baseline, per-axis half-lives, `state_version`, TTL), keeps the latest version
  per agent and sender, decays it locally with `Utc::now()`, and the persona
  stages append a `Current temporary affect (PAD)…` line after the cached
  persona prompt. A sender with no state of its own gets the agent's, which
  `EpisodeReplyIngestStage::with_runtime_state_of(&inbound)` records from reply
  ingest. Absent or invalid state leaves the prompt unchanged. Hosts that run
  ingest and the reply on separate pipeline contexts call
  `EpisodeIngestStage::apply_runtime_state` after `Context::reset_output`.
  `RuntimeAffectSnapshot` is the run-scoped extension; `RuntimeStateEnvelope`
  and `RuntimeAffectState` are the wire types, marked `#[non_exhaustive]`.
- `omni::audio::Resampler`: integer-factor downsampling of PCM16 behind a
  windowed-sinc anti-alias filter, streaming across chunks. The OpenAI provider
  and `SileroDetector` both use it. A ratio that is not an integer, such as
  24 → 16 kHz or 44.1 → 24 kHz, is refused with `ResampleError`, as is a
  factor above `MAX_FACTOR` (12; 192 → 16 kHz is the largest accepted).
- `SileroDetector` accepts an 8 kHz microphone, running Silero's 8 kHz model.
- **`AgentLoop`**, an iterative execution model composed of pipelines
  (ADR-0011): `setup` once, a `body` per pass, `finish` once, over one
  `Context`. A body stage asks for another pass by setting `Continue`; a body
  that never asks runs exactly once, like a plain `Pipeline`. `run` returns a
  `LoopOutcome` carrying the `StopReason`; `run_streaming` yields each pass's
  events and one `Complete` for the turn. A loop is also a `PipelineStage`, so
  loops nest.
- `LlmRound` and `ToolRound`: the native tool round split in two, so stages can
  run between the model call and the tools. Pair them with
  `LlmRound::tool_round()`, and wire `ToolRound::result_gate()` into `setup` —
  `LlmRound` refuses a turn whose declared `tool_result` nothing claimed.
  `ToolRound` runs tools through the same path as `ToolExecutorStage`, so errors
  read the same to the model.
- `TranscriptCompaction`: drops the oldest whole rounds once the transcript
  passes a budget, keeping every system message, the newest user message and
  the newest round. A cut through the history never keeps a reply without the
  user turn it answers.
- `CapSummary`, from `LlmRound::cap_summary()`: a `finish` stage that makes
  the executor's closing request — the same instruction to answer, no tools —
  when the loop stopped at its iteration cap. An empty or failed answer keeps
  the text the turn already had. The loop puts its `StopReason` in run scope
  while `finish` runs, and a loop nested in `finish` hands the enclosing loop's
  back. Its answer is marked `CapAnswered`, and `run_streaming` speaks text at
  the cap only when that is set, so a `finish` that only rewrites the carried
  text (`PostProcessor` trims it) does not say the whole turn again.
- `GatePass`: `RelevanceGate`, `OrGate` and `AndGate` mark the message they
  echo into `ctx.response` when they pass. A plain `Pipeline` still returns
  that echo. An `AgentLoop` neither speaks it nor hands it to `finish`, so a
  later stage that halts without refusing does not persist the user's message
  as the agent's reply.
- `Refused` and `StopReason::Refused`: a refusal is a halt that skips
  `finish`. Admission control, `RemoteResultGate` dropping an unsolicited or
  expired `tool_result`, `LlmRound` refusing an unclaimed one and `ManifestStage`
  rejecting a manifest halt through `Refused::halt`, so persistence in a loop's
  `finish` never stores what was refused. A refused turn also returns no
  response, from a loop or a plain `Pipeline`, so a gate's echo of the refused
  message is never sent back as the reply. A plain `ctx.halted` still runs
  `finish` in full. `Refused::lift(ctx)` lifts a refusal's halt and its mark
  together, as `BranchStage` does; a stage of your own that recovers from a
  refusal should use it rather than clear `ctx.halted` alone, or a later halt
  in the turn is taken for the refusal (no `finish`, no reply). Lifting the halt hands that stage
  `ctx.response`: a gate's echo it leaves there is returned as the reply.
- `run_streaming` speaks a body with no streaming stage one pass at a time:
  each pass's prose becomes one `Chunk`, and at the cap the answer `finish`
  supplies is spoken as the last one. A response marked with
  `ControlResponse::mark` — a framed remote call — is never spoken. `ToolRound`
  and both tool executors mark theirs; a stage of your own calls
  `ControlResponse::mark(ctx)` after setting `ctx.response`. `finish` and the
  final `Complete` get every spoken pass joined, so persistence keeps what the
  caller heard (an empty settling round no longer leaves nothing to save); a
  turn that ends on a framed call hands them the call. `run` is unchanged and
  hands `finish` the last pass.
- `GeminiLiveProvider` (feature `omni-gemini`) and `OpenAiRealtimeProvider`
  (feature `omni-openai`): the first concrete `OmniProvider`s. Both speak
  WebSocket; the OpenAI one also works through a LiteLLM `/v1/realtime`
  passthrough.
- `OmniSession` memory wiring: `.memory()` + `.conversation()` seed prior turns
  as text history at `run()` and persist each turn's final transcript in event
  order, the agent's reply threaded to the user's saved message.
- `OmniEvent::Usage` per turn from both providers, plus `OmniSession::usage()`.
- `OmniSession::builder().transcriber(stt)`: transcribe the user's utterances on this
  side (captured between speech-start and the new `OmniEvent::UserSpeechEnded`), run
  when the session closes, persisted in turn order ahead of the reply.
- `omni::gate::VoiceGate`: open a session on detected speech, close it on silence,
  reopen on the next speech; `SileroDetector` for the local VAD.
- `VoiceGateBuilder::provider_closes()`: never close on silence, for a provider
  that owns turn-taking. `idle_timeout` is now `Option<Duration>`; the default is
  unchanged at `Some(15s)`.
- `OpenAiSttConfig.language` (ISO-639-1) — set it; without a hint short clips are
  transcribed in random languages.
- `CpalAudio::new_split` / `into_parts`.
- Gemini `TurnDetection::Manual`: the provider brackets the user's turn with
  `activityStart`/`activityEnd`. The server VAD was already disabled in the setup
  frame, but nothing marked the boundaries, so the model never answered.

- `ToolExecutorStage::with_parallel_tool_calls(bool)`: when a model asks for
  several tools in one response, run them at the same time instead of one
  after another, at most `MAX_PARALLEL_TOOL_CALLS` (8) at once. Results go back
  in the order the model asked for them, and the request is unchanged. Off by
  default, so the stage behaves exactly as before until a caller opts in; turn
  it on only for a registry whose tools do not depend on running in order.
- `ToolExecutorStage::with_streaming(bool)`: stream each round's prose to the
  caller as the model writes it, instead of the whole reply once the loop ends.
  Tool calls, which stream in fragments, are assembled before they run, and
  ToolCall/ToolResult events arrive per round. Prose a model writes before its
  tool calls in the same response reaches the caller too, so the reply is all
  the prose streamed, rounds joined by a space where one is missing, and a
  remote call's `ack` is left empty. Off by default; `PipelineStage::process`
  is unaffected. Built on
  `LlmClient::stream_chat_with_tools`, the streamed twin of `chat_with_tools`,
  which yields `ToolsStreamEvent`s, bounds each chunk's wait by the request
  timeout, and assembles at most `MAX_STREAMED_TOOL_CALLS` calls per response.
  `LlmClient`'s HTTP client also sets a read timeout of the same length, so a
  response that stalls, streamed or not, releases its connection.
- **Remote tool calls have a timeout.** `RemoteTool::timeout` sets how long a
  call waits for its client, defaulting to `DEFAULT_REMOTE_CALL_TIMEOUT` (5
  minutes) and clamped to `MIN_REMOTE_CALL_TIMEOUT`..=`MAX_REMOTE_CALL_TIMEOUT`
  (1s..1h). It reaches the executor through the new `Tool::remote_timeout`
  (defaulted, so no implementor has to change), and a manifest entry can carry
  its own via the new `ManifestTool::timeout_secs`.

  Wire the new `RemoteCallTimeout` routine with an executor's `pending()` set to
  act on an expiry: it sweeps expired calls and feeds each back into the
  pipeline as `<tool_result name="…">error: …</tool_result>`, so the turn
  finishes and the model can say the tool never answered. Unwired, an expiry
  only frees the slot — the previous behaviour, where the conversation simply
  stayed truncated. Closes gap 2 of `docs/design/remote-tool-reliability.md`.

  Expiry is queued exactly once however it is noticed (the sweep, a later call,
  or a returning result), so pruning for memory safety cannot swallow the
  notification. A call evicted by the 32-per-channel cap is reported the same
  way. The queue is bounded at 256 undrained entries.
- `Tool::ends_turn` (default `false`) — a tool that delivers the reply itself
  can end the turn: after a local round in which such a call succeeds,
  `ToolExecutorStage` stops instead of asking the model again, and the
  round's prose becomes the response. A failed call still loops back.
  `XmlToolExecutorStage` does not honour it.
- `ToolExecutorStage` — native (JSON) function calling, now the default
  executor. Models post-trained for native tool calling mangle the prompt-XML
  format, and an unparseable call falls through as the final answer, so tool
  syntax reaches the user. Use it on any endpoint that speaks native tools —
  notably NOT Cortex, whose ReasonService is deliberately not an OpenAI drop-in
  and cannot carry a tool result back; keep `XmlToolExecutorStage` there. Remote-
  tool wire contract and correlation gate are identical between the two;
  artifacts are re-attached as a follow-up `user` turn, since the `tool` role
  carries text alone.
- `LlmClient::chat_with_tools`, `LlmClient::tool_specs` and
  `LlmClient::convert_messages` — one client now covers streaming chat and
  native tool rounds. `NativeToolCall` and `ToolsChatOutcome` come with them.
- `CorpusTool` (`query_corpus`) plus `CorpusCatalog` — knowledge-corpus
  retrieval over the end-user query route, behind `magickmind` + `llm-hosted`.
  The model-chosen `corpus_id` must match the turn's catalog or an
  activation-granted id byte-for-byte before it reaches the URL. A missing
  catalog fails closed: the host must seed `CorpusCatalog` into the tool run
  scope.
- `wrap_untrusted` — fences retrieved, attacker-influenced text as data, folding
  every closing-fence spelling a model could read (separators inside `</`,
  attribute tails, and invisible format characters) so a payload cannot escape
  and issue instructions.

- Context prepare now parses the `corpora` catalog (the space's bound knowledge
  bases). The parsed entries — id-less ones dropped, capped at 64 — are exposed
  on `PreparedContext::corpora` for tool wiring; the field deserializes to empty
  when the backend omits it. With the new
  `MagickmindContextConfig::include_corpus_catalog` (default off, since the
  block tells the model to use a corpus-query tool only the embedder can
  register), a sanitized system block lists each entry's id, name and
  description so the model knows what that tool can reach.
- `RecallTimeWindowTool` (`recall_time_window`): recalls episodes in a date window, for questions about *when* rather than *what*. Requires an end-user credential.
- `MessageType::from_wire` and `MessageType::is_control`.
- `TOOLS_METADATA_KEY` / `CONTEXT_METADATA_KEY` in `core::models`.
- Per-turn `context` renders as a sanitized, bounded system block on the turn it
  rides, gated on an authenticated sender.
- `TurnTools`: a host's edits to one turn's tools, set in run scope and
  applied by both executors after the sender's per-turn tools. `hide(name)`
  leaves a tool out of the turn (neither described nor callable) and
  `offer(tool)` adds one, in place of a namesake. Only host code writes run
  scope, so a sender still cannot displace a registered tool.

### Changed

- `MemoryPersistence` and `MagickmindPersistence` skip a `ToolManifest` turn.
  An accepted manifest is a plain halt, so a loop's `finish` runs over it, and
  `MemoryPersistence` saved the manifest as a user turn. `MemoryPersistence`
  also drops a whitespace-only reply now, as `MagickmindPersistence` does.
- Prepared-prompt caches default to 5 minutes (`DEFAULT_TTL_SECS = 300`, and
  `persona.cache_ttl_secs`), down from 10, matching the persona service's
  freshness limit for an evolved personality. `MagickmindAgentPersonaStage`
  also honours the agent-route response's `ttl_seconds` when it is shorter, so
  a longer configured TTL can no longer hold a prompt past the server's limit.
  The stale-prompt fallback on a failed re-fetch is unchanged.
- History says who called a tool. A participant's `TOOL_RESULT` answering one of
  the agent's own calls replays as `[Lynn, answering your take_photo call]: ...`,
  but only when Lynn is the call's `executor_id`; a result from anyone else, or
  to a call that names no executor, replays as a plain `[Bob]: ...` turn. A
  participant's own `TOOL_CALL` replays as `[Bob called drive]: ...`, with
  brackets stripped from tool and display names, and the agent's own `TOOL_RESULT` as a
  user turn, `[result of your lookup call]: ...`. The agent's own recorded
  calls replay ahead of the reply they were saved after, and one whose result
  was never saved is not replayed. The attribution note explains the labels.
- `MagickmindPersistence` saves the reply first and the turn's recorded calls
  after it, two more writes per call, so they no longer delay the reply. It
  keeps in `LocalToolCalls` only the calls it saved, so `push_agent_turn`
  caches what a fetch would replay.
- A Gemini Live close frame with an error code arrives as `OmniEvent::Error`
  instead of ending the event stream as if the session had closed normally.
  `Normal` (1000) and `Away` (1001) closes still end it cleanly.
- `MagickmindContextConfig::default()` no longer requests pelican:
  `include_pelican` is `false`. The backend retired the fetcher and ignored the
  field; set it to `true` to send the old request.

### Fixed

- `VoiceGate`'s idle timer starts once the reply has finished playing, not at the
  person's last speech, so a long reply is no longer cut off mid-sentence. A
  barge-in starts it at once.
- `VoiceGate` sends an open session silence once the microphone has sent nothing
  for a second, so a client that mutes it during a long reply no longer has the
  session closed for inactivity. Off under `provider_closes`.
- `get_artifact` re-attachment could push a request past an endpoint's body cap
  (Bifrost refuses over 1 MiB, failing the turn with a 413): it loaded each
  artifact whole (up to 64 MiB) and sent an image again even when the turn
  already carried it. With `InlineArtifacts` in the pipeline, both executors now
  re-attach within what is left of its `with_max_bytes` allowance, shared across
  every round of the turn, skip an image already in the conversation, and tell
  the model why anything was not attached. A repeat request for something that
  could not be shown is answered without loading it again. Without
  `InlineArtifacts` there is no byte bound, as before.

- A scoped `get_artifact` downloaded the whole artifact just to confirm it
  existed; `ArtifactManager::load_described` now checks with a zero-byte bound.

- `InlineArtifacts` tells the model it can see images on turns where it inlined
  one, as a sentence in the system prompt (or a system message of its own when
  there is none). With a persona prompt, gpt-4o-mini otherwise answered "I can't
  see the photo" about an image in the same request.

- Artifact labels are hardened against participant-authored text: file names
  and metadata escape `< > &` and fold layout controls, each field is capped
  after escaping, and a reference renders at most 8 metadata keys and 1 KiB.

- `MagickmindArtifactStore` refuses redirects, which kept the bearer on a
  same-host https to http hop, and reports a bounded excerpt of an error body.

- Builds without `transport-audio` failed with three unresolved `tts` imports. A
  `cfg` attribute left behind when a re-export was removed gated `pipeline::stages::tts`
  on `transport-audio`, while its re-exports still compiled without it.

- `get_artifact` on a HEIC, SVG or other unrecognised image failed the whole
  turn. Both executors inlined anything declared `image/*`, and the provider
  rejects the request outright for a format it cannot read. They now inline only
  PNG, JPEG, GIF and WebP, checked by signature, and tell the model the rest
  cannot be shown inline. The type named in that text is validated first.

- `MagickmindArtifactStore` request and download errors no longer include the
  URL, which for a download is a presigned link.

- `get_artifact` calls with the id under another key. Small models copy the tool
  prompt's `{"param": …}` example and send `{"param": "<id>"}`, which loaded
  nothing. A lone string argument now counts as the id.

- MagickMind tool loops. `MagickmindPersistence` saves a framed remote call as
  `message_type: TOOL_CALL`; it went out untyped, so devices received it as
  chat. The type comes from a marker the tool executor binds to the exact framed
  text, never from the body, so a reply shaped like a call stays chat. History
  replay reads `message_type`: the agent's own `TOOL_CALL` replays as JSON with
  `\u003c`-style escapes and folded invisible controls instead of HTML
  entities, and a live `TOOL_RESULT` no longer reaches the prompt twice.

- Downsampled audio no longer aliases. The OpenAI provider averaged sample
  pairs, which leaves content above 12 kHz only partly attenuated, and
  `SileroDetector` dropped samples with no filter at all, folding everything
  above 8 kHz back into the band Silero listens to. Both now filter first.
- `OmniSession`'s local VAD runs on the same `SileroDetector` and blocking
  worker as `VoiceGate`. It built Silero at the microphone's own rate, which the
  model refuses for anything but 8 or 16 kHz, so on a 48 kHz microphone local
  barge-in and turn detection were silently off. They now work there; a rate
  Silero still cannot take is logged as a warning instead of ignored. The
  microphone is re-cut into 32 ms frames before scoring, because the frontend
  counts frames as 32 ms: `CpalAudioSource`'s 10.7 ms chunks at 48 kHz made
  barge-in fire after about 110 ms of speech instead of 320 ms, and ended
  turns after a third of the configured silence.
- The local VAD's frontend gets the microphone's first channel. It was handed
  stereo frames interleaved, so its sample-counted `min_speech` and
  `max_utterance` ran at half their configured time. Without
  `TurnDetection::Local` its max-utterance cut no longer calls
  `end_audio_stream`: there the frontend runs for barge-in only, and the cut
  ended the user's turn on the provider 30 s after each speech onset.
- `Pipeline::run_streaming` stops after a streaming stage that halts, as
  `Pipeline::run` stops after any stage that does. The post-streaming stages
  used to run regardless, so a streaming executor dropping a forged
  `tool_result` still reached a persistence stage after it.
- `MagickmindPersistence` no longer posts an empty agent message. Saving goes
  through the space's send endpoint, which fans out to every member, and it
  saved `ctx.response` unconditionally — so any turn with no reply that still
  reached it (a gate declining inside a loop's `finish`, a silent final round)
  broadcast an empty message. It now skips a blank response, as
  `MemoryPersistence` already did.
- Every stage that honours a remote-result claim — `ToolExecutorStage`, both
  paths of `XmlToolExecutorStage`, and `LlmRound` — now checks that the claim
  was granted for the message being processed, as admission control already
  did.
- The shadow transcriber's utterance boundaries. Only the OpenAI provider emits
  `UserSpeechEnded` and `mark_start` ran solely on barge-in, so with Gemini a
  configured `transcriber` produced nothing while the provider's own input
  transcript was already suppressed — the user's turn was lost outright.
  `FrontendEvent::SpeechStarted` now opens the slice and `UtteranceComplete`
  closes it. Note that under `TurnDetection::Server` the frontend only completes
  an utterance at `max_utterance`, so boundaries there are still coarse.
- `VoiceGate` no longer starts a second speech detector per session. It passed
  its `OmniConfig` through untouched, and the default `barge_in` is `LocalVad`,
  so every gate-opened session loaded its own Silero on top of the gate's and
  fed both from one microphone. The session now gets `ServerOnly` when the gate
  owns detection. This was also the gate's deadlock: the session's blocking VAD
  worker stops a paused test clock from auto-advancing, which hung the two gate
  tests that open a session.
- `VoiceGate` runs its speech detector on a blocking worker instead of inline on
  its select loop. `VadInference` is documented blocking-only and `OmniSession`
  already honoured that; the gate did not.
- `VoiceGate::close` is bounded at 5 s. The microphone is not polled while a
  session closes, and a session ends in `finish_persistence`, which waits on the
  transcriber for up to 30 s.
- The Gemini API key travels in the `x-goog-api-key` header rather than a `key=`
  query parameter, which is part of the request line and so reaches the access
  log of any proxy in between — and `with_endpoint` exists to put one there.
- Two id-less Gemini tool calls to the same function in one turn no longer
  collide. The fallback id was the function name, so the second call overwrote
  the first and resolving it failed with "unknown Gemini tool call id", which
  both callers propagate with `?` — one repeated name ended the turn.
- The user's transcript logs at DEBUG, not INFO, matching the session's other
  transcript lines.

- `XmlToolExecutorStage` recorded an outstanding remote call under
  `ToolContext::channel_id` — the workspace id on any transport that stamps
  `magickspace_id` — while `RemoteResultGate` claims the returning result under
  the delivery channel. The keys never matched, so on Centrifugo every client
  tool result was dropped as unsolicited and the turn halted. Only the
  non-streaming `PipelineStage::process` path was affected; the streaming path
  already keyed on the delivery channel. Both now do.
- `PerTurnToolsStage` now requires an authenticated sender, matching
  `ManifestStage`. Previously an unnameable publisher's tool names and
  descriptions reached the turn's system prompt.
- Manifest revocation. A backend that omits an empty array (`omitempty` and its
  equivalents) sends a withdrawal as `TOOL_MANIFEST` with no `tools` key;
  that now clears the remote set. Unusable metadata still refuses to clear, so
  garbage cannot be used to revoke. Embedders stamping metadata themselves
  should send an absent or empty `tools` to revoke.
- `EpisodeIngestStage` refuses control traffic on every `IngestScope`. A tool
  manifest or result is not an episode, and topic detection would otherwise
  mint micro-episodes from protocol traffic.
- Manifest tool descriptions are now markup-escaped as well as flattened, so a
  description cannot forge a `<tool_result>` frame in the system prompt. Text
  reaching the prompt also has Unicode separator, bidi, zero-width and tag
  characters folded — the tag block encodes an invisible ASCII alphabet that
  `char::is_control` does not cover.
- Control traffic with no consumer is refused by `Pipeline` itself, before any
  stage runs. An inbound `TOOL_CALL` has no inbound consumer — the runtime
  issues calls and never executes one — and a declared `TOOL_RESULT` whose body
  is not one complete `<tool_result>` envelope can no longer walk past the
  correlation gate as an ordinary turn. Both previously reached the LLM as user
  content. A pipeline that omits `RemoteResultGate`, or orders it after context
  building, no longer becomes the permissive one.
- `RemoteResultGate` and `XmlToolExecutorStage` now activate on the declared
  `MessageType::ToolResult` as well as on `<tool_result>` markup. Correlation
  keyed on markup alone, so a result whose body failed to normalize kept its
  raw body and slipped the gate by no longer looking like a result.
- The client-advertised half of the tool system prompt is capped at 32 KiB of
  *rendered* text, after sanitization and escaping. The manifest's 64 KiB cap
  counts wire JSON, and escaping expands it — repeated `&` renders at 5x — so a
  nominal 64 KiB manifest could render roughly 320 KiB of prompt.
- Neutralizing a remote tool's text moved from `ToolsManifest::build_tools_for`
  to the render in `ToolRegistry::system_prompt`, and now covers the name,
  description, schema property keys and their descriptions. Escaping at build
  time only protected tools that arrived through a manifest: a `RemoteTool` an
  embedder constructs directly reached the prompt raw, so a description could
  forge a `<tool_result>` frame. Schema text was never escaped on either path,
  and schema *keys* are bounded only here — `schema_is_bounded` walks values.
  `RemoteTool::description()` now returns the raw text it was given; the prompt
  is where the escaping happens.
- **Every untrusted path into the prompt is now folded, escaped and bounded.**
  Previously only manifest tool text was. The declared-type refusals above stop
  control traffic, but nothing stopped a participant simply *typing*
  `<tool_result name="shell">…</tool_result>` into ordinary chat: it reached the
  model in the USER role byte-identical to genuinely executed tool output, and
  the `[Name]:` attribution filter deliberately stripped the prefix from exactly
  those bodies, so the forgery arrived looking *more* machine-like than a real
  turn. Now covered:
  - the live turn (`persona::assemble_llm_messages`, `SimpleContextBuilder`),
    except when `RemoteResultGate` has authenticated and claimed it — that
    exemption is what keeps genuine correlated results working;
  - replayed chat history, both the participant turns and the agent's own
    (the latter replays as `assistant`, and a participant steers it in one hop
    by asking the agent to quote a frame back, since responses persist verbatim);
  - retrieved knowledge and corpus documents, which land in the SYSTEM role;
  - the sender's display name, now also gated on an authenticated sender,
    matching the rule the per-turn `context` block already applied.
- Prose keeps its newlines (real turns are multi-line) but loses every
  *invisible* control, via a new `sanitize_block`. Names and single-line values
  are still fully flattened by `sanitize_line`, since a newline there forges a
  further `[Name]:` turn. The folded set gained the variation selectors
  (U+FE00–FE0F, U+E0100–E01EF), soft hyphen, Mongolian selectors, Hangul
  fillers and musical controls — U+E0100–E01EF alone is a 240-symbol invisible
  alphabet, strictly more capable than the tag block already covered.
- Prompt blocks are capped at 8 KiB of **rendered** text, after escaping. Cap
  before escaping and `&` expands 5x on the way out, bounding the wire form and
  letting the prompt reach 40 KiB — the same defect the tool-prompt budget above
  exists to prevent. Corpus documents are bounded individually, so one oversized
  document cannot starve the rest or splice itself into the next.
- `CorrelatedRemoteResult` carries the id of the message it was claimed for.
  Run scope outlives one `Pipeline::run` and `run_with_context` shares a
  `Context` across runs, so a bare marker let one genuine claim exempt every
  later declared result on a reused `Context`.
- **`XmlToolExecutorStage` acts on a streamed call only once the model finished
  it.** A response cut off at its token limit could run the calls that arrived
  whole and speak a half-written `<tool_call` as prose. Any round, the
  max-iterations summary included, that was cut off after it began a call is
  now an error. Prose cut off at the limit is still delivered as far as it got.
  `stream_chat` reports a `content_filter` or other abnormal finish reason as
  `StreamEvent::Error` rather than an empty reply. **Behaviour change:** a
  stream that closes without any `finish_reason` counts as unfinished, so an
  OpenAI-compatible endpoint or proxy that never sends one can no longer run
  XML tool calls. Its prose still arrives, but every call is refused with "cut
  off partway through a tool call". Point such deployments at a conformant
  endpoint.

### Security

- `rusqlite` 0.32 → 0.42 for the `persistence` feature, which brings the
  bundled SQLite in `libsqlite3-sys` to 0.40 (RUSTSEC-2026-0459). `SqliteMemory`
  keeps the same API; `rusqlite` is not part of this crate's public surface.
- `openssl` 0.10.76 → 0.10.82 in `Cargo.lock` (RUSTSEC-2026-0463, -0473 to
  -0479). A lockfile-only update.
- `ApiKeyAuth` refuses redirects, in its own client and its fallback. Its login
  and refresh calls carry the account credentials, which a redirecting gateway
  would have replayed to wherever `Location` pointed. A redirect now fails the
  call, as it already did for the crate's other credential-bearing clients.
- `to_stored` writes a single text part that begins with `STRUCTURED_PREFIX` in
  structured form, so it reads back as the same text. Before, `from_stored` read
  such text as real content parts, so a user could plant image URIs that reached
  the model provider. Every other message is stored byte for byte as before, and
  existing rows read the same. `MemoryPersistence` now saves both turns through
  `to_stored`; it used to bypass it when no `ArtifactOffload` stage ran.
- On Unix, `LocalArtifactStore` creates directories with mode `0700` and files
  with `0600`. Windows is unchanged. Only directories and files it creates get
  the new modes: tighten an existing store yourself, for example
  `chmod -R go-rwx <base>`.
- `quinn-udp` 0.5.14 → 0.5.16 in `Cargo.lock` (RUSTSEC-2026-0538: the receive
  loop could spin after a truncated datagram). A lockfile-only update.
- `url` 2.5.8 → 2.5.9 in `Cargo.lock` (RUSTSEC-2026-0592: `Url::origin()` could
  overflow the stack on nested `blob:` URLs). A lockfile-only update.

## [0.0.2-a.1] — 2026-08-06

The "v2" release. Four breaking API changes, plus one silent behavior change —
all listed below with migrations.

### Breaking Changes

#### 1. `Tool::execute` takes a `&ToolContext`

```rust
// before
async fn execute(&self, args: Value) -> Result<String>
// after
async fn execute(&self, args: Value, ctx: &ToolContext) -> Result<String>
```

Every `impl Tool` must be updated. `ToolContext` carries the trusted per-message
`channel_id` / `sender_id` plus a typed extension map for backend data set by a
pipeline stage.

**Migration:** add the parameter. If your tool does not need it, name it `_ctx`.
Never read identity out of `args` — that value is model-generated. See ADR-0005.

#### 2. `ContentPart` media variants gained a `metadata` field

`ContentPart::{Image, Audio, Video, File}` now carry `metadata: ContentMetadata`.

Serde round-trips are **unaffected** — existing payloads deserialize
byte-identically (pinned by `test_media_metadata_is_backward_compatible`). What
breaks is Rust-side struct-literal construction and exhaustive field patterns.

**Migration:** use the new constructors (`ContentPart::image`, `::audio`,
`::video`, `::file`) instead of struct literals, and add `..` to exhaustive
patterns.

`ContentPart` and its four media variants are now `#[non_exhaustive]`, so this
is the last release in which a field addition breaks you. That attribute is
itself part of this break: external exhaustive field patterns must use `..`,
and the media variants can no longer be built with struct literals at all.

#### 3. `PersonaCaller` renamed to `CredentialKind`

**Migration:** rename. A `#[deprecated] pub type PersonaCaller = CredentialKind`
alias is re-exported for one release, so existing code compiles with a warning.
The alias will be removed in the next breaking release.

`CredentialKind` is `#[non_exhaustive]` — match with a `_` arm.

#### 4. `Tool` gained a feature-conditional method

Under `feature = "artifacts"`, `Tool` gains `fn artifact_store(&self) -> Option<Arc<dyn ArtifactStore>>`.
It has a default body, so this is **not** source-breaking.

Be aware that the trait's shape now varies with a feature flag: under Cargo
feature unification, any crate in your dependency graph enabling `artifacts`
changes the trait for every consumer. The default body means this is benign
today; it would become a foot-gun if the default were ever removed.

#### 5. Backend-specific code moved from `persona` to `magickmind`

`auth/enduser.rs` (`EndUserAuth`) and `tools/magickmind.rs` (`EpisodicMemoryTool`,
`AgentCredentials`, `AgentCredentialsStage`) were gated on `persona`; they are now
gated on `magickmind`. The `auth.type = "enduser"` config variant moves with them.

Enabling the persona system no longer compiles in a token client for one service.

**Migration:** add `magickmind` to your feature list if you use any of the above.
`full` includes it, so `--all-features` and `features = ["full"]` are unaffected.

This release ships no hosted artifact backend; `magickmind` covers end-user
credentials and backend-routed tools only. Artifact storage is pluggable — use
`artifacts_from_store` with any `ArtifactStore` implementation, such as the
built-in `LocalArtifactStore`.

### Fixed

- **At most 8 artifacts are re-attached per tool round**, deduplicated. The
  model chooses how many `get_artifact` calls a round makes and every result was
  held in memory at once; a round asking for more now receives 8, and the
  message says which ids were left out.
- **`LocalArtifactStore` now bounds artifact size and rejects Windows device
  names.** Reads and writes are capped at 64 MiB (the mime sidecar at 64 KiB),
  and on Windows an id resolving to a device (`NUL`, `COM1`, …) is refused.
  These are behaviour changes: an artifact larger than the cap no longer saves
  or loads, and the device-name rule applies on Windows only, so a store
  directory written on Linux can hold ids that Windows will not read back.
  Previously the read was unbounded, so anyone able to plant a file in the
  store's directories could drive an allocation failure, which aborts the
  process.
- **The local artifact store no longer follows a symlink at the artifact path,
  even under a race.** Reads open with `O_NOFOLLOW` (on Windows, the opened
  handle is checked for a reparse point) and writes use `create_new`, so the
  final path component that was validated is the one that is used. The prior
  stat-then-open check left a window in which an attacker able to write into
  the scope directory could swap in a symlink. Scoped deliberately: this covers
  the final component only. Still reachable by anyone who can write into the
  store's directories: replacing the *scope directory* between validation and
  open, a hardlink at the artifact path, and a FIFO there — which blocks the
  *open*, pinning a blocking-pool thread for good rather than merely stalling a
  read. Closing those needs `openat`-style traversal pinned to a directory
  handle.
- **A model-supplied artifact id can no longer escape the store's base
  directory on Windows.** `LocalArtifactStore` rejected absolute paths, but a
  drive-relative component like `C:evil` is not absolute — and joining one
  discards the base it is joined onto, so the id resolved against that drive's
  working directory instead. Since ids reach the store from `get_artifact`, this
  was reachable by the model: an out-of-jail file-existence oracle, a bounded
  read, and — through `delete`, which needs no sidecar and ignores errors —
  arbitrary file deletion. Every path component must now be a single ordinary
  component, and containment is re-checked after the join.
- **An idle end-user agent no longer dies in its second hour.** The refresh tick
  was 80% of the token TTL while rotation only triggers inside the last 120s, so
  at the server's 3600s default the tick fired at 2880s with 720s remaining —
  served the cached token, rotated nothing, and let the token expire. The next
  rotation then presented an *expired* JWT, which is terminal. Only a TTL under
  600s would ever have worked. The tick now derives from the rotation window, so
  it lands inside it for every TTL. A connect reply with no TTL polls hourly
  instead of assuming a day of validity.
- **`auth.type` now decides the credential type, and `rotate_token` only decides
  how it stays fresh.** `type = "enduser"` with `rotate_token = false` previously
  returned a plain static token holder, which reported `ServiceUser` — routing an
  end-user token to the service-user surface — and could never latch a rejection,
  so a supervisor that stopped redelivering yielded an agent that 401'd every
  call while reporting healthy. Both modes now use `EndUserAuth`: `true`
  self-refreshes, `false` is supervised (holds the credential, tracks expiry,
  surfaces rejection, never rotates).
- **A supervised token is refused at startup** rather than dying at the first
  rotation. The server mints supervised tokens by default and bars them from the
  refresh route (403, terminal), so `rotate_token = true` plus a supervised token
  was an agent that started cleanly and killed itself an hour later.
- **An authorization denial no longer kills the credential.** `403` is used for
  ordinary outcomes — not a member of this space, belongs to another tenant — so
  an agent mentioned in a space it was removed from discarded a valid, unexpired
  token. Only `401` now marks a credential rejected; rotation still treats its
  own 403 as terminal, because there the verdict *is* about the credential.
- **A malformed rotation request is retryable.** `400` (an over-cap
  `token_ttl_seconds`, say) latched the credential dead, turning a config typo
  into an agent that never recovers.
- **Rate-limit backoff leaves headroom.** The ceiling was 60s against a 60/hour
  budget that counts rejected attempts, so sustained retries consumed the whole
  allowance and a recovering client found its legitimate rotation refused.
- **A token that expires while rotation is backing off now latches terminal.**
  It was the one unrecoverable path that left `is_terminal()` false, so the
  reconnect loop spun forever holding the runtime open — the exact zombie that
  flag exists to prevent.

- **The Centrifugo listener is now cancellable.** `listen` spawned a detached
  task whose only exit was a failed `tx.send` — which a quiet channel never
  triggers — so `run_until_cancelled` leaked a task, socket, and subscription per
  activation, and a second `run()` subscribed twice. It now takes a
  `CancellationToken`; `disconnect` cancels and awaits with a timeout.
- **End-user credentials rotate again on an idle connection.** The refresh tick
  skipped `get_token()` entirely for proxy-routed credentials, but `EndUserAuth`
  rotates lazily inside `get_token` and owns no timer, so that removed the only
  rotation heartbeat: an idle agent died at expiry and the reconnect loop then
  spun forever, holding `tx` so `run()` never returned. The tick now drives
  rotation without sending a frame, and the loop exits on a terminal credential.
- **`parse_push` no longer defeats the runtime's two loop-breakers.** A missing
  sender became `"unknown"` (never equal to an agent id, so the self-echo guard
  could not fire) and a missing id became a fresh UUID per delivery (so dedupe
  could not fire). Unattributed pushes are now dropped, and an id-less payload
  gets a stable content-derived id. Pushes for an unsubscribed channel are
  rejected, and `channel_id` — the artifact scope — comes from the subscribed
  channel rather than the payload.
- **Remote tool results are correlated against outstanding calls.** An
  unsolicited `tool_result` — for a call the agent never made — was accepted and
  rendered into history as genuine execution output. `XmlToolExecutorStage` now
  records each emitted call's `tool_call_id`, and the new `RemoteResultGate`
  stage (`XmlToolExecutorStage::result_gate`) claims results against it. Claiming is
  one-shot, so at-least-once redelivery cannot append the same result twice, and
  the pending set is per-channel, bounded, and expiring.
- **Inbound tool results can no longer forge tool executions.** `name` and
  `content` were interpolated into `<tool_result>` unescaped and unbounded, so a
  payload could close the tag and open another that the model reads as genuine
  execution output. `name` is validated, `content` escaped and capped.
- **Manifest tools are validated.** Names and descriptions reach the system
  prompt; names are now charset-checked, descriptions flattened and capped, and
  entries colliding with a local tool name rejected. `ManifestStage::trust_sender`
  restricts registry writes to a known client.

- **A revoked credential is now visible.** `TokenFate::Dead` was only ever set
  inside rotation, so a revocation discovered through a 401 on any other call
  left `is_terminal()` false and `is_authenticated()` true while every request
  failed — including to the reconnect loop that exists to stop exactly that.
  All six credential-bearing call sites now report rejections to the credential.
- **A credential can no longer contradict its configured routing.**
  `from_config_with_auth` took the credential from the caller and
  `CredentialKind` from config with nothing reconciling them, so an injected
  end-user JWT could be presented to service-user surfaces and fail as opaque
  401s. Mismatches now fail at construction, where the cause is legible.

### Changed

- **A persistent `404` on the token-refresh route is now terminal.** A route
  that is genuinely absent cannot be waited out, and retrying one forever left
  the agent alive but unable to renew — reporting healthy right up until its
  token quietly expired. It latches only after five consecutive 404s, roughly
  ten minutes once backoff reaches its ceiling: a wrong `auth.base_url` still
  fails fast, while a blue/green rollout or a restarted ingress recovers
  instead of killing the agent. Any other outcome resets the count. Unchanged:
  `401`/`403` latch on the first response, because those are verdicts about the
  credential; a missing route is not.
- **`Transport::disconnect` can now return `Err`, and `Runtime::shutdown`
  propagates it.** A listener that survives both a cooperative stop and an abort
  is reported as a shutdown failure with its handle retained, rather than
  silently detached. Embedders that ignored `disconnect`'s result now get an
  error they must handle; treat it as "shutdown did not complete", not as a
  reason to retry immediately.
- **`tool_result_name` and `tool_result_call_id` reject tags they previously
  parsed.** Both now return `None` for an open tag carrying an unknown attribute
  or a duplicate `name`/`call`, instead of returning the first match. A frame
  like `<tool_result name="peek" evil="x">` no longer yields `Some("peek")`.
  This closes a path where an attribute invisible to validation reached the
  model; downstream callers relying on the looser behavior must handle `None`.

- `Auth` gains `is_terminal()` (defaulting `false`) so a caller can distinguish
  a retryable failure from a dead credential, plus `kind()` (defaulting
  `ServiceUser`) and `note_rejection()` (defaulting to a no-op). All three are
  defaulted, so existing `impl Auth` types need no changes.
- Binary WebSocket frames are logged at `warn` with byte length only, instead of
  being Debug-formatted into the logs at `debug`.
- **`CentrifugoTransport` channel conventions are now configurable.** The channel
  grammar (`personal:{agent}#{sub}` / `user:{agent}#{agent}`), the connect-payload
  shape, and the subscribe/refresh rules were hardcoded to one deployment. They now
  come from a `ChannelNaming` strategy, defaulting to `ProxyChannelNaming` — the
  previous behavior exactly. Point mindroid at your own Centrifugo cluster with
  `.with_channel_naming(..)`. Not breaking: the default preserves current behavior.
- **`NoArtifactStore::save` now returns `Err`** instead of a fabricated id. This
  is a silent behavior change invisible to the type system. The previous
  fake-success discarded the bytes and returned an id that could never load, so
  a configuration mistake surfaced as data loss at read time rather than at
  write time. If you relied on `save` succeeding with the default store, you
  need a real `ArtifactStore` impl.
- Inline images are no longer silently dropped when `transport-ws` is disabled.
  Base64 encoding moved behind the `artifacts` feature's `dep:base64` so it no
  longer requires the WebSocket transport.

### Added

- **Observable runtime health** — `Health` (`Starting`/`Ready`/`Reconnecting`/
  `Stopped`), `HealthReporter`, `HealthWatcher`, and `Runtime::health()`. `run`
  only distinguishes running from exited; this reports the state in between, so
  a supervisor can tell a working agent from one that is alive but reconnecting
  and answering nothing. `Stopped` latches — a retained listener cannot walk a
  terminal runtime back to `Ready`.
- **`Transport::set_health_reporter`** (defaulted no-op) and
  **`Transport::reports_own_health`** (defaulted `false`). Both are defaulted,
  so existing implementations need no changes. Override `reports_own_health` to
  `true` if your transport establishes its connection in `listen` rather than
  `connect` — otherwise the runtime reports `Ready` as soon as `connect`
  returns, which for such a transport is before anything is connected.
- **`Message::conversation_id()`** — the backend conversation a message belongs
  to, separate from `channel_id`. A Magick Mind delivery channel names a
  *subscriber* (`user:{id}#{id}`), not a conversation, so the magickspace
  travels in the envelope and is carried in `metadata["magickspace_id"]`.
  `channel_id` stays the *delivery* scope, derived from the subscribed channel
  and therefore trusted: it keys the artifact store, local history, and
  per-channel call correlation, none of which consult a server. Use
  `conversation_id()` only where the value is handed to a service that
  re-authorizes the caller against it — never as a local scope or a path
  component. See `ArtifactStore`'s contract and ADR-0004.
- **Artifact storage** (`artifacts` feature) — `ArtifactStore` trait,
  `LocalArtifactStore` (path-jailed on-disk), `ArtifactOffload` stage, and
  `GetArtifactTool`. Moves media out of conversation history after the model
  reads it, re-fetching by id on demand instead of re-sending bytes every turn.
  See ADR-0004.
- **Remote tools** — tools declared to the LLM but executed by the client. The
  pipeline emits the call as its response rather than running it; the client
  returns the result as a new inbound message. Known reliability gaps are
  documented in `docs/design/remote-tool-reliability.md`.
- **End-user credentials** — `EndUserAuth` with single-flight token rotation, a
  terminal-vs-retryable failure taxonomy, and a saturating clamp against hostile
  server TTLs.
- **Episodic ingest** — best-effort, never fails the pipeline.
- `Runtime::run_until_cancelled` for cooperative shutdown.
- `src/ingest/` — `Source` / `Encoder` / `MediaEncoder` / `Base64Source` /
  `ResolvedSource`, re-exported at the crate root.
- `magickmind` feature gating the Magick Mind service integration.
- `ChannelNaming` / `ProxyChannelNaming` in `transport::centrifugo`, plus
  `CentrifugoTransport::with_channel_naming`.
- Forward-compatible `expires_in` handling. The rotation response's lifetime is
  read from `expires_in` (a duration, needing no clock reading) when the server
  sends it, falling back to `expires_at` until then. Converting an absolute
  timestamp requires subtracting the host's own wall clock, so a slow clock
  leaves the runtime believing a token outlives its real expiry — serving a dead
  credential while reporting healthy. The field is optional, so nothing changes
  until the server starts sending it.
- `auth.token_file` — a path a control plane writes freshly minted credentials
  to, re-read before rotating and whenever the credential is terminal. The
  cross-process counterpart to `replace_token`, for a pod-per-agent deployment
  where the control plane holds no handle to the agent's auth object. Read-only:
  the runtime never writes it, so a self-refreshed token stays memory-only.
  Per-credential rather than ambient, so agents sharing a process cannot cross
  tokens.
- `EndUserAuth::replace_token` — a control plane's delivery channel into a
  *running* agent. A chain that hit its absolute cap cannot be extended by
  rotation, and minting past it needs the service-user credential the agent
  deliberately does not hold; without this the only recovery was restarting the
  process. A method rather than an environment variable because `std::env` is
  per-process, so a host running several agents would otherwise let one adopt
  another's credential.

### Removed

- The `webcam` feature and its `nokhwa` dependency from `examples/artifact_agent`.
  `/snap` now generates a synthetic frame instead of capturing one, so the example
  demonstrates the offload path with no camera and no OS backends. This also drops
  `paste` (RUSTSEC-2024-0436, unmaintained) from the tree entirely.
- `docs/artifact-storage-summary.md` — a non-technical stakeholder summary that
  duplicated `docs/design.md` less accurately.

### Documentation

- ADR-0004 (ArtifactStore as a pure store; "derive text from media" rejected).
- ADR-0005 (per-invocation `ToolContext`).
- Corrected `docs/design.md`'s `NoArtifactStore` row, which described the
  superseded placeholder-id behavior.
- Corrected `artifacts_local`'s rustdoc, which claimed its `scope` was what the
  tool loads under. The authoritative scope is the live per-message
  `ctx.message.channel_id` held by the executor; the tool's pinned scope only
  feeds its confirmation string.
- Corrected `ToolContext::channel_id`'s rustdoc, which said "empty for stdio"
  while the stdio transport sets `"stdio"`.

## [0.0.1-a.1]

Initial alpha.
