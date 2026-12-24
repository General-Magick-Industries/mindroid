use async_trait::async_trait;
use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

use crate::auth::Auth;
use crate::config::IngestScope;
use crate::core::context::Context;
use crate::core::prompt_text::sanitize_line;
use crate::error::{MindroidError, Result};
use crate::models::ChannelType;
use crate::models::CredentialKind;
use crate::models::Message;
use crate::persona::{AffectShift, RuntimeAffectSnapshot, RuntimeStateEnvelope};
use crate::pipeline::PipelineStage;

/// Shared HTTP client for the episode-ingest endpoint.
///
/// Ingest is best-effort: the stages that use this log and continue on failure,
/// so a memory outage never blocks message processing.
///
/// The route follows the credential, exactly like the persona prepare stage:
///
/// - [`CredentialKind::ServiceUser`] — `POST /v1/episodes/process`, `agent_id` in
///   the body names the memory owner.
/// - [`CredentialKind::EndUser`] — `POST /v1/end-user/episodes/process`, owner is
///   the token subject, so no `agent_id` is sent.
struct EpisodeClient {
    http: reqwest::Client,
    base_url: String,
    identity: Arc<dyn Auth>,
    credential_kind: CredentialKind,
    allow_insecure: bool,
    /// Ask the server NOT to resolve and attach the agent's persona to each
    /// stored episode. Persona resolution runs per message and costs a lookup;
    /// opt out when the persona snapshot isn't needed.
    skip_persona: bool,
    mood_not_found_logged: AtomicBool,
}

impl EpisodeClient {
    const HTTP_TIMEOUT_SECS: u64 = 10;
    /// A session start waits on the mood read, so it gives up sooner than an ingest.
    const MOOD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

    fn new(base_url: &str, identity: Arc<dyn Auth>, credential_kind: CredentialKind) -> Self {
        Self {
            http: crate::core::net::secure_json_client(std::time::Duration::from_secs(
                Self::HTTP_TIMEOUT_SECS,
            )),
            base_url: base_url.trim_end_matches('/').to_string(),
            identity,
            credential_kind,
            allow_insecure: false,
            skip_persona: false,
            mood_not_found_logged: AtomicBool::new(false),
        }
    }

    fn process_url(&self) -> Result<reqwest::Url> {
        match self.credential_kind {
            CredentialKind::ServiceUser => self.url(&["v1", "episodes", "process"]),
            CredentialKind::EndUser => self.url(&["v1", "end-user", "episodes", "process"]),
        }
    }

    fn url(&self, path: &[&str]) -> Result<reqwest::Url> {
        let mut u = reqwest::Url::parse(&self.base_url).map_err(|e| MindroidError::Api {
            message: format!("invalid base_url: {e}"),
            status_code: None,
        })?;
        u.path_segments_mut()
            .map_err(|_| MindroidError::Api {
                message: "base_url cannot be a base URL".to_string(),
                status_code: None,
            })?
            .extend(path);
        Ok(u)
    }

    /// The agent's mood toward the space's other participant (its own in a
    /// group), as `GET /v1/end-user/mood` reports it. Only the end-user route
    /// exists, so a service-user client reads none.
    async fn mood(
        &self,
        magickspace_id: &str,
        is_group: bool,
    ) -> Result<Option<RuntimeStateEnvelope>> {
        if self.credential_kind != CredentialKind::EndUser {
            return Ok(None);
        }
        crate::core::net::require_secure_url(
            &self.base_url,
            self.allow_insecure,
            "episodes.allow_insecure",
        )?;
        let mut url = self.url(&["v1", "end-user", "mood"])?;
        url.query_pairs_mut()
            .append_pair("magickspace_id", magickspace_id)
            .append_pair("is_group", if is_group { "true" } else { "false" });
        let headers = crate::auth::build_auth_header_map(self.identity.as_ref()).await?;
        let resp = self
            .http
            .get(url)
            .timeout(Self::MOOD_TIMEOUT)
            .headers(headers)
            .send()
            .await
            .map_err(|e| MindroidError::Api {
                message: e.to_string(),
                status_code: None,
            })?;
        let status = resp.status();
        crate::core::net::note_auth_status(self.identity.as_ref(), status);
        if status == reqwest::StatusCode::NOT_FOUND {
            if !self.mood_not_found_logged.swap(true, Ordering::Relaxed) {
                info!(
                    "EpisodeClient: the server has no mood to read (404); continuing without one"
                );
            }
            return Ok(None);
        }
        if !status.is_success() {
            let text = crate::core::net::error_excerpt(&resp.text().await.unwrap_or_default());
            return Err(MindroidError::Api {
                message: format!("mood read failed: {text}"),
                status_code: Some(status.as_u16()),
            });
        }
        Ok(read_runtime_state(resp).await)
    }

    /// Send one message to the ingest endpoint.
    ///
    /// `agent_id` names the memory owner on the service-user route and is
    /// omitted on the end-user route (the token subject owns).
    async fn ingest(
        &self,
        agent_id: &str,
        msg: &EpisodeMessage<'_>,
    ) -> Result<Option<RuntimeStateEnvelope>> {
        // Defense in depth: the builder already refuses a non-TLS base_url at
        // startup, but a directly-constructed client has not been through it.
        crate::core::net::require_secure_url(
            &self.base_url,
            self.allow_insecure,
            "episodes.allow_insecure",
        )?;

        let url = self.process_url()?;
        let headers = crate::auth::build_auth_header_map(self.identity.as_ref()).await?;
        let body = ProcessEpisodeRequest {
            agent_id: match self.credential_kind {
                CredentialKind::ServiceUser => Some(agent_id),
                CredentialKind::EndUser => None,
            },
            magickspace_id: msg.magickspace_id,
            sender_id: msg.sender_id,
            message: msg.message,
            message_id: msg.message_id,
            display_name: msg.display_name,
            is_group: msg.is_group,
            skip_persona: self.skip_persona,
            affect_shift: msg.affect_shift,
        };

        let resp = self
            .http
            .post(url)
            .headers(headers)
            .json(&body)
            .send()
            .await
            .map_err(|e| MindroidError::Api {
                message: e.to_string(),
                status_code: None,
            })?;

        let status = resp.status();
        crate::core::net::note_auth_status(self.identity.as_ref(), status);
        if !status.is_success() {
            let text = crate::core::net::error_excerpt(&resp.text().await.unwrap_or_default());
            return Err(MindroidError::Api {
                message: format!("episode ingest failed: {text}"),
                status_code: Some(status.as_u16()),
            });
        }
        // The write has succeeded by now; what follows only adds affect state.
        Ok(read_runtime_state(resp).await)
    }
}

/// The `runtime_state` a 2xx carries, if any. Never an error: the request has
/// already succeeded, and what is read here only adds affect state.
async fn read_runtime_state(resp: reqwest::Response) -> Option<RuntimeStateEnvelope> {
    // The response is a few hundred bytes, so anything large is not ours.
    if resp
        .content_length()
        .is_some_and(|len| len > MAX_RESPONSE_BYTES)
    {
        warn!("EpisodeClient: response too large to carry runtime state; ignoring it");
        return None;
    }
    let body = match read_capped(resp, MAX_RESPONSE_BYTES).await {
        Ok(Some(body)) => body,
        Ok(None) => {
            warn!("EpisodeClient: response too large to carry runtime state; ignoring it");
            return None;
        }
        Err(e) => {
            warn!("EpisodeClient: request succeeded but its response could not be read: {e}");
            return None;
        }
    };
    // An older server answered with an empty 2xx.
    if body.iter().all(u8::is_ascii_whitespace) {
        return None;
    }
    match serde_json::from_slice::<RuntimeStateResponse>(&body) {
        Ok(response) => response.runtime_state,
        Err(e) => {
            let text = crate::core::net::error_excerpt(&e.to_string());
            warn!("EpisodeClient: request succeeded but its response was not decodable: {text}");
            None
        }
    }
}

const MAX_RESPONSE_BYTES: u64 = 64 * 1024;

/// The body, or `None` once it grows past `cap`; a chunked response has no
/// length to check up front.
async fn read_capped(
    mut resp: reqwest::Response,
    cap: u64,
) -> std::result::Result<Option<Vec<u8>>, reqwest::Error> {
    let mut body = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        if (body.len() + chunk.len()) as u64 > cap {
            return Ok(None);
        }
        body.extend_from_slice(&chunk);
    }
    Ok(Some(body))
}

const MAX_RUNTIME_STATES: usize = 256;

/// Which of the server's mood rows a held state is. In a direct conversation it
/// is the agent's mood toward that sender, never expressed toward anyone else.
/// A group has no single counterpart, so the server answers with the agent's own
/// row, which all its groups share: `sender_id` is `None`. Versions count per
/// row, so filing one row under another's key would make the newer look stale.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct RuntimeStateKey {
    agent_id: String,
    sender_id: Option<String>,
}

impl RuntimeStateKey {
    fn new(agent_id: &str, sender_id: &str, is_group: bool) -> Self {
        Self {
            agent_id: agent_id.to_string(),
            sender_id: (!is_group).then(|| sender_id.to_string()),
        }
    }

    fn of_turn(ctx: &Context) -> Self {
        Self::new(
            &ctx.agent_config.agent_id,
            &ctx.message.sender_id,
            ctx.message.channel_type == ChannelType::Group,
        )
    }
}

/// Affect states as last reported by the server, one per persona row.
#[derive(Default)]
struct RuntimeStateCache {
    states: RwLock<HashMap<RuntimeStateKey, RuntimeStateEnvelope>>,
}

enum AcceptOutcome {
    Accepted,
    /// Stored, but already past its TTL on arrival: this host's clock is more
    /// than one TTL ahead of the persona service's, so no affect will ever
    /// render until that is fixed.
    AcceptedExpired,
    Stale,
    Invalid(&'static str),
}

impl RuntimeStateCache {
    async fn accept(
        &self,
        key: RuntimeStateKey,
        state: RuntimeStateEnvelope,
        now: DateTime<Utc>,
    ) -> AcceptOutcome {
        if let Err(reason) = state.validate_at(now) {
            return AcceptOutcome::Invalid(reason);
        }

        let mut states = self.states.write().await;
        if let Some(held) = states.get(&key)
            && !held.is_expired_at(now)
            && (state.state_version < held.state_version
                || (state.state_version == held.state_version
                    && state.computed_at < held.computed_at))
        {
            return AcceptOutcome::Stale;
        }
        if states.len() >= MAX_RUNTIME_STATES && !states.contains_key(&key) {
            states.retain(|_, held| !held.is_expired_at(now));
            if states.len() >= MAX_RUNTIME_STATES
                && let Some(oldest) = states
                    .iter()
                    .min_by_key(|(_, held)| held.computed_at)
                    .map(|(key, _)| key.clone())
            {
                states.remove(&oldest);
            }
        }
        let arrived_expired = state.is_expired_at(now);
        states.insert(key, state);
        if arrived_expired {
            return AcceptOutcome::AcceptedExpired;
        }
        AcceptOutcome::Accepted
    }

    async fn is_held(&self, key: &RuntimeStateKey) -> bool {
        self.states.read().await.contains_key(key)
    }

    async fn current(
        &self,
        sender: &RuntimeStateKey,
        at: DateTime<Utc>,
    ) -> Option<RuntimeAffectSnapshot> {
        self.states.read().await.get(sender)?.decayed_at(at)
    }

    async fn last(
        &self,
        key: &RuntimeStateKey,
        at: DateTime<Utc>,
    ) -> Option<RuntimeAffectSnapshot> {
        self.states.read().await.get(key)?.faded_at(at)
    }
}

fn log_accept(stage: &str, outcome: AcceptOutcome) {
    match outcome {
        AcceptOutcome::Accepted => debug!("{stage}: accepted runtime affect state"),
        AcceptOutcome::AcceptedExpired => warn!(
            "{stage}: runtime affect state was already expired on arrival; check clock \
             skew against the persona service"
        ),
        AcceptOutcome::Stale => debug!("{stage}: ignored stale runtime affect state"),
        AcceptOutcome::Invalid(reason) => {
            warn!("{stage}: ignored invalid runtime affect state: {reason}")
        }
    }
}

/// The fields of one message to ingest, mapped from a pipeline [`Context`].
struct EpisodeMessage<'a> {
    magickspace_id: &'a str,
    sender_id: &'a str,
    message: &'a str,
    message_id: &'a str,
    display_name: Option<&'a str>,
    is_group: bool,
    affect_shift: Option<AffectShift>,
}

/// Pipeline stage that ingests **inbound** messages into episodic memory.
///
/// Place this early — before any gate that may halt the pipeline — so every
/// received message is remembered regardless of whether the agent responds.
/// The agent's own outbound reply is dropped before the pipeline runs
/// ([`runtime`](crate::core::runtime)), so it is captured separately by
/// [`EpisodeReplyIngestStage`].
///
/// Ingest is best-effort: a failure is logged and the message proceeds.
pub struct EpisodeIngestStage {
    client: EpisodeClient,
    scope: IngestScope,
    runtime_states: Arc<RuntimeStateCache>,
}

impl EpisodeIngestStage {
    /// Create a stage that ingests inbound messages via the given credential route.
    pub fn new(base_url: &str, identity: Arc<dyn Auth>, credential_kind: CredentialKind) -> Self {
        Self {
            client: EpisodeClient::new(base_url, identity, credential_kind),
            scope: IngestScope::All,
            runtime_states: Arc::default(),
        }
    }

    /// Permit sending auth headers over plaintext `http://` (local dev only).
    pub fn with_allow_insecure(mut self, allow_insecure: bool) -> Self {
        self.client.allow_insecure = allow_insecure;
        self
    }

    /// Ask the server not to resolve and attach the agent's persona to each
    /// stored episode. Saves a per-message persona lookup when the snapshot
    /// isn't needed. Default: `false` (persona is attached).
    ///
    /// Also turns off live affect: with no persona resolved, the server returns
    /// no `runtime_state`.
    pub fn with_skip_persona(mut self, skip_persona: bool) -> Self {
        self.client.skip_persona = skip_persona;
        self
    }

    /// Restrict which messages are ingested. Default: [`IngestScope::All`].
    ///
    /// [`IngestScope::DirectOnly`] is enforced here. [`IngestScope::Addressed`]
    /// cannot be — this stage runs before any gate, so it has no way to know
    /// whether the agent was addressed; the caller enforces it by invoking the
    /// stage only after the gate passes. [`Self::runs_after_gate`] reports
    /// which placement the configured scope requires.
    pub fn with_scope(mut self, scope: IngestScope) -> Self {
        self.scope = scope;
        self
    }

    /// Whether the configured scope requires this stage to be called *after*
    /// the agent's gate rather than before it.
    ///
    /// `true` only for [`IngestScope::Addressed`]. Calling the stage pre-gate
    /// under that scope would silently record everything.
    pub fn runs_after_gate(&self) -> bool {
        self.scope == IngestScope::Addressed
    }

    /// Whether this message should be ingested at all.
    ///
    /// Being control traffic is a property of the message, so it is checked
    /// before scope — a manifest is not an episode on any scope setting.
    fn should_ingest(&self, ctx: &Context) -> bool {
        // Control traffic is protocol, not something anyone said. A manifest or
        // a tool result is not an episode, and topic detection would otherwise
        // mint micro-episodes from them.
        if ctx.message.message_type.is_control() {
            return false;
        }
        match self.scope {
            // Addressed is enforced by call-site placement, not here: at this
            // point nothing has evaluated whether the agent was addressed.
            IngestScope::All | IngestScope::Addressed => true,
            IngestScope::DirectOnly => ctx.message.channel_type == ChannelType::Direct,
        }
    }

    /// Put the agent's latest valid, locally decayed affect toward this
    /// message's sender (its own in a group) into the run-scoped pipeline
    /// context. With none held, none is applied: another user's mood is never
    /// borrowed.
    ///
    /// `Context::reset_output` clears run-scoped extensions. Call this again
    /// after such a reset when ingest and persona execution use separate
    /// pipeline runs.
    pub async fn apply_runtime_state(&self, ctx: &mut Context) {
        let _ = ctx.take_ext::<RuntimeAffectSnapshot>();
        let key = RuntimeStateKey::of_turn(ctx);
        match self.runtime_states.current(&key, Utc::now()).await {
            Some(affect) => ctx.set_ext(affect),
            None if self.runtime_states.is_held(&key).await => {
                debug!("EpisodeIngestStage: held runtime affect state has expired; none applied")
            }
            None => debug!("EpisodeIngestStage: no runtime affect state to apply"),
        }
    }

    /// Read the agent's mood in this space where a session starts, before any
    /// message has been ingested, and hold it like one an ingest returned.
    ///
    /// The server picks the mood from the space: toward its other participant,
    /// or the agent's own in a group. `agent_id` and `sender_id` only say whom
    /// to hold it under, so they must match the messages that follow.
    ///
    /// End-user credentials only; best-effort, so a failure, or no answer
    /// within 3 seconds, reads as no mood.
    pub async fn load_mood(
        &self,
        agent_id: &str,
        sender_id: &str,
        magickspace_id: &str,
        is_group: bool,
    ) -> Option<RuntimeAffectSnapshot> {
        match self.client.mood(magickspace_id, is_group).await {
            Ok(Some(state)) => {
                let key = RuntimeStateKey::new(agent_id, sender_id, is_group);
                let outcome = self.runtime_states.accept(key, state, Utc::now()).await;
                log_accept(self.name(), outcome);
            }
            Ok(None) => debug!("EpisodeIngestStage: no mood to load"),
            Err(e) => warn!("EpisodeIngestStage: mood read failed (continuing): {e}"),
        }
        self.mood_toward(agent_id, sender_id, is_group).await
    }

    /// The agent's held mood toward `sender_id`, or its own in a group, decayed
    /// to now; `None` when none is held or it has expired.
    pub async fn mood_toward(
        &self,
        agent_id: &str,
        sender_id: &str,
        is_group: bool,
    ) -> Option<RuntimeAffectSnapshot> {
        self.runtime_states
            .current(
                &RuntimeStateKey::new(agent_id, sender_id, is_group),
                Utc::now(),
            )
            .await
    }

    /// As [`Self::mood_toward`], but the last one held however old, faded to now
    /// by the server's own half-lives. The TTL says when the server may know
    /// better, not when the mood ends, so a session that is the only one moving
    /// this mood can follow it here without reading it again.
    ///
    /// It misses whatever moved the mood elsewhere since; call
    /// [`Self::load_mood`] where that matters.
    pub async fn last_mood_toward(
        &self,
        agent_id: &str,
        sender_id: &str,
        is_group: bool,
    ) -> Option<RuntimeAffectSnapshot> {
        self.runtime_states
            .last(
                &RuntimeStateKey::new(agent_id, sender_id, is_group),
                Utc::now(),
            )
            .await
    }
}

#[async_trait]
impl PipelineStage for EpisodeIngestStage {
    fn name(&self) -> &str {
        "EpisodeIngestStage"
    }

    async fn process(&self, ctx: &mut Context) -> Result<()> {
        if !self.should_ingest(ctx) {
            debug!(
                "EpisodeIngestStage: not ingesting {} ({:?}, scope {:?})",
                ctx.message.id, ctx.message.message_type, self.scope
            );
            self.apply_runtime_state(ctx).await;
            return Ok(());
        }

        let is_group = ctx.message.channel_type == ChannelType::Group;
        let display_name = trusted_display_name(&ctx.message);
        let msg = EpisodeMessage {
            magickspace_id: ctx.message.conversation_id(),
            sender_id: &ctx.message.sender_id,
            message: &ctx.message.content,
            message_id: &ctx.message.id,
            // Never the raw sender_id as a fallback: an opaque platform id
            // written as if it were a display name is hard to backfill out of
            // permanent memory, and the server resolves a name of its own from
            // the sender's record when this is unset.
            display_name: display_name.as_deref(),
            is_group,
            affect_shift: None,
        };

        match self.client.ingest(&ctx.agent_config.agent_id, &msg).await {
            Ok(runtime_state) => {
                debug!("EpisodeIngestStage: ingested inbound {}", ctx.message.id);
                if let Some(state) = runtime_state {
                    let key = RuntimeStateKey::of_turn(ctx);
                    let outcome = self.runtime_states.accept(key, state, Utc::now()).await;
                    log_accept(self.name(), outcome);
                }
            }
            Err(e) => warn!("EpisodeIngestStage: ingest failed (continuing): {e}"),
        }
        self.apply_runtime_state(ctx).await;
        Ok(())
    }
}

/// The sender's display name as the backend stamped it on the envelope.
///
/// Publisher-supplied, so it is read only from a sender the transport can name
/// — the rule display names already follow into the prompt — and flattened to
/// one line: episodic stores it as `<id>:<name>: message`, where a newline in a
/// name would forge a second speaker in permanent memory.
fn trusted_display_name(message: &Message) -> Option<String> {
    message.trusted_sender_id()?;
    let name = message
        .metadata
        .get("sent_by_user_name")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_line)?;
    (!name.is_empty()).then_some(name)
}

/// Pipeline stage that ingests the agent's **outbound reply** into episodic
/// memory. Place it after response generation (near persistence).
///
/// The reply has no message id of its own, so one is derived deterministically
/// as `{inbound_id}:reply` — a retry of the same turn de-dupes instead of
/// storing the reply twice. Ingest is best-effort.
///
/// The turn's [`AffectShift`], if a tool recorded one, travels with the reply
/// and moves the agent's mood toward the conversation's counterpart.
pub struct EpisodeReplyIngestStage {
    client: EpisodeClient,
    runtime_states: Option<Arc<RuntimeStateCache>>,
}

impl EpisodeReplyIngestStage {
    pub fn new(base_url: &str, identity: Arc<dyn Auth>, credential_kind: CredentialKind) -> Self {
        Self {
            client: EpisodeClient::new(base_url, identity, credential_kind),
            runtime_states: None,
        }
    }

    /// Hold the mood the reply's ingest returns in `inbound`'s state, so a shift
    /// sent with this reply shows on the next turn without waiting for the next
    /// inbound ingest.
    ///
    /// The server answers a reply with the same mood as the message it replies
    /// to: toward the space's other participant, or the agent's own in a group.
    pub fn sharing_mood_with(mut self, inbound: &EpisodeIngestStage) -> Self {
        self.runtime_states = Some(inbound.runtime_states.clone());
        self
    }

    /// Formerly kept the reply's affect state as a fallback for senders the
    /// inbound stage held none for, which could show one user the mood felt with
    /// another. It now does nothing; [`Self::sharing_mood_with`] holds the
    /// reply's mood under the conversation it belongs to.
    #[deprecated(note = "does nothing; use `sharing_mood_with`")]
    pub fn with_runtime_state_of(self, _inbound: &EpisodeIngestStage) -> Self {
        self
    }

    pub fn with_allow_insecure(mut self, allow_insecure: bool) -> Self {
        self.client.allow_insecure = allow_insecure;
        self
    }

    /// Ask the server not to resolve and attach the agent's persona to each
    /// stored episode. Default: `false` (persona is attached).
    pub fn with_skip_persona(mut self, skip_persona: bool) -> Self {
        self.client.skip_persona = skip_persona;
        self
    }
}

#[async_trait]
impl PipelineStage for EpisodeReplyIngestStage {
    fn name(&self) -> &str {
        "EpisodeReplyIngestStage"
    }

    async fn process(&self, ctx: &mut Context) -> Result<()> {
        let Some(reply) = ctx.response.as_deref() else {
            debug!("EpisodeReplyIngestStage: no response to ingest");
            return Ok(());
        };
        if reply.is_empty() {
            return Ok(());
        }

        let reply_id = format!("{}:reply", ctx.message.id);
        let is_group = ctx.message.channel_type == ChannelType::Group;
        let msg = EpisodeMessage {
            magickspace_id: ctx.message.conversation_id(),
            // The agent is the sender of its own reply.
            sender_id: &ctx.agent_config.agent_id,
            message: reply,
            message_id: &reply_id,
            display_name: Some(&ctx.agent_config.name),
            is_group,
            affect_shift: AffectShift::of_turn(ctx),
        };

        match self.client.ingest(&ctx.agent_config.agent_id, &msg).await {
            Ok(runtime_state) => {
                debug!("EpisodeReplyIngestStage: ingested reply {reply_id}");
                if let (Some(states), Some(state)) = (&self.runtime_states, runtime_state) {
                    let outcome = states
                        .accept(RuntimeStateKey::of_turn(ctx), state, Utc::now())
                        .await;
                    log_accept(self.name(), outcome);
                }
            }
            Err(e) => warn!("EpisodeReplyIngestStage: ingest failed (continuing): {e}"),
        }
        Ok(())
    }
}

/// Request body for both `/process` routes. `agent_id` is omitted on the
/// end-user route, where the owner is the token subject.
#[derive(Serialize)]
struct ProcessEpisodeRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_id: Option<&'a str>,
    magickspace_id: &'a str,
    sender_id: &'a str,
    message: &'a str,
    message_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    display_name: Option<&'a str>,
    is_group: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    skip_persona: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    affect_shift: Option<AffectShift>,
}

/// The `/process` response, and the mood route's: both carry the mood as
/// `runtime_state`.
#[derive(Deserialize)]
struct RuntimeStateResponse {
    runtime_state: Option<RuntimeStateEnvelope>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::static_id::StaticAuth;
    use crate::config::AgentConfig;
    use crate::models::{Message, MessageType};
    use crate::persona::RuntimeAffectState;
    use crate::tools::ToolContext;

    fn client(credential_kind: CredentialKind) -> EpisodeClient {
        EpisodeClient::new("https://x", Arc::new(StaticAuth::new("t")), credential_kind)
    }

    fn http_200(body: &[u8]) -> Vec<u8> {
        let mut response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        response.extend_from_slice(body);
        response
    }

    fn http_200_chunked(body: &[u8]) -> Vec<u8> {
        let mut response =
            b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ntransfer-encoding: chunked\r\n\r\n"
                .to_vec();
        for chunk in body.chunks(8 * 1024) {
            response.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
            response.extend_from_slice(chunk);
            response.extend_from_slice(b"\r\n");
        }
        response.extend_from_slice(b"0\r\n\r\n");
        response
    }

    async fn serve_once(response: Vec<u8>) -> (String, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req = Vec::new();
            let mut buf = [0u8; 4096];
            while !req.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = sock.read(&mut buf).await.unwrap();
                if n == 0 {
                    return;
                }
                req.extend_from_slice(&buf[..n]);
            }
            sock.write_all(&response).await.ok();
            sock.shutdown().await.ok();
        });
        (format!("http://{addr}"), server)
    }

    async fn ingest_against(response: Vec<u8>) -> Result<Option<RuntimeStateEnvelope>> {
        let (url, server) = serve_once(response).await;
        let mut c = EpisodeClient::new(
            &url,
            Arc::new(StaticAuth::new("t")),
            CredentialKind::ServiceUser,
        );
        c.allow_insecure = true;
        let msg = EpisodeMessage {
            magickspace_id: "ms",
            sender_id: "u",
            message: "hi",
            message_id: "m1",
            display_name: None,
            is_group: false,
            affect_shift: None,
        };
        let out = c.ingest("agent-1", &msg).await;
        server.await.unwrap();
        out
    }

    fn envelope_json(computed_at: DateTime<Utc>) -> serde_json::Value {
        let at = computed_at.to_rfc3339();
        serde_json::json!({
            "runtime_state": {
                "affect": {
                    "pleasure": 0.8, "arousal": 0.4, "dominance": -0.2,
                    "baseline_pleasure": 0.0, "baseline_arousal": 0.0, "baseline_dominance": 0.0,
                    "pleasure_half_life_seconds": 600,
                    "arousal_half_life_seconds": 1200,
                    "dominance_half_life_seconds": 1800,
                    "updated_at": at
                },
                "state_version": 3,
                "computed_at": at,
                "ttl_seconds": 60
            }
        })
    }

    fn envelope_body() -> Vec<u8> {
        serde_json::to_vec(&envelope_json(Utc::now())).unwrap()
    }

    fn key(agent_id: &str, sender_id: Option<&str>) -> RuntimeStateKey {
        RuntimeStateKey {
            agent_id: agent_id.into(),
            sender_id: sender_id.map(Into::into),
        }
    }

    #[tokio::test]
    async fn a_2xx_envelope_is_returned() {
        let state = ingest_against(http_200(&envelope_body())).await.unwrap();
        assert_eq!(state.unwrap().state_version, 3);
    }

    #[tokio::test]
    async fn an_undecodable_2xx_is_a_successful_ingest_with_no_affect() {
        let mut body = envelope_json(Utc::now());
        body["runtime_state"]["state_version"] = serde_json::json!("x".repeat(70_000));
        let body = serde_json::to_vec(&body).unwrap();
        assert!(ingest_against(http_200(&body)).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn an_oversized_2xx_is_a_successful_ingest_with_no_affect() {
        let mut body = envelope_body();
        body.resize(MAX_RESPONSE_BYTES as usize + 1, b' ');
        assert!(ingest_against(http_200(&body)).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn a_chunked_2xx_is_capped_while_it_streams() {
        let within = ingest_against(http_200_chunked(&envelope_body())).await;
        assert!(within.unwrap().is_some());

        let mut body = envelope_body();
        body.resize(MAX_RESPONSE_BYTES as usize + 1, b' ');
        let over = ingest_against(http_200_chunked(&body)).await;
        assert!(over.unwrap().is_none());
    }

    #[tokio::test]
    async fn an_envelope_expired_on_arrival_is_stored_but_reported() {
        let cache = RuntimeStateCache::default();
        let now = Utc::now();
        let k = key("agent-1", Some("user-1"));
        // Host clock more than one ttl ahead of the server's.
        let state = runtime_state(1, now - chrono::Duration::seconds(120));
        assert!(matches!(
            cache.accept(k.clone(), state, now).await,
            AcceptOutcome::AcceptedExpired
        ));
        assert!(cache.is_held(&k).await, "stored despite being expired");
        assert!(cache.current(&k, now).await.is_none(), "nothing renders");
    }

    #[tokio::test]
    async fn out_of_range_affect_is_rejected_as_invalid() {
        let cache = RuntimeStateCache::default();
        let now = Utc::now();
        let k = key("agent-1", Some("user-1"));

        let mut over = runtime_state(1, now);
        over.affect.pleasure = 1.5;
        let mut under = runtime_state(1, now);
        under.affect.baseline_dominance = -1.5;
        let mut zero_half_life = runtime_state(1, now);
        zero_half_life.affect.arousal_half_life_seconds = 0;
        let from_the_future = runtime_state(1, now + chrono::Duration::seconds(60));

        for state in [over, under, zero_half_life, from_the_future] {
            assert!(matches!(
                cache.accept(k.clone(), state, now).await,
                AcceptOutcome::Invalid(_)
            ));
        }
        assert!(!cache.is_held(&k).await, "nothing invalid was stored");
    }

    fn runtime_state(version: i64, computed_at: DateTime<Utc>) -> RuntimeStateEnvelope {
        RuntimeStateEnvelope {
            affect: RuntimeAffectState {
                pleasure: 0.8,
                arousal: 0.4,
                dominance: -0.2,
                baseline_pleasure: 0.0,
                baseline_arousal: 0.0,
                baseline_dominance: 0.0,
                pleasure_half_life_seconds: 600,
                arousal_half_life_seconds: 1_200,
                dominance_half_life_seconds: 1_800,
                updated_at: computed_at,
            },
            state_version: version,
            computed_at,
            ttl_seconds: 60,
        }
    }

    /// A context whose ingest is guaranteed to fail: port 1 is unreachable.
    fn failing_ctx(content: &str) -> (Context, String) {
        let mut msg = Message::new(content, "user-1", "space-1");
        msg.id = "msg-1".into();
        msg.channel_type = ChannelType::Group;
        let cfg = Arc::new(AgentConfig {
            agent_id: "agent-1".into(),
            name: "Agent One".into(),
            ..Default::default()
        });
        (
            Context::new(Arc::new(msg), cfg),
            "https://127.0.0.1:1".into(),
        )
    }

    /// The module's core contract: an ingest failure must never fail the
    /// pipeline, or a memory outage would stop the agent responding.
    #[tokio::test]
    async fn inbound_ingest_failure_does_not_fail_the_pipeline() {
        let (mut ctx, url) = failing_ctx("hello");
        let stage = EpisodeIngestStage::new(
            &url,
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        );
        assert!(stage.process(&mut ctx).await.is_ok());
    }

    #[tokio::test]
    async fn reply_ingest_failure_does_not_fail_the_pipeline() {
        let (mut ctx, url) = failing_ctx("hello");
        ctx.response = Some("a reply".into());
        let stage = EpisodeReplyIngestStage::new(
            &url,
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        );
        assert!(stage.process(&mut ctx).await.is_ok());
    }

    /// A plaintext base_url is refused at send time, and that refusal is still
    /// swallowed by the best-effort contract rather than failing the message.
    #[tokio::test]
    async fn plaintext_url_is_refused_but_still_best_effort() {
        let (mut ctx, _) = failing_ctx("hello");
        let stage = EpisodeIngestStage::new(
            "http://memory.internal",
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        );
        assert!(stage.process(&mut ctx).await.is_ok());

        // ...but the underlying client does reject it.
        let c = EpisodeClient::new(
            "http://memory.internal",
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        );
        let msg = EpisodeMessage {
            magickspace_id: "ms",
            sender_id: "u",
            message: "hi",
            message_id: "m1",
            display_name: None,
            is_group: false,
            affect_shift: None,
        };
        let err = c.ingest("agent-1", &msg).await.unwrap_err().to_string();
        assert!(err.contains("episodes.allow_insecure"), "got: {err}");
    }

    fn named(name: &str) -> Message {
        let mut msg = Message::new("hi", "user-1", "space-1");
        msg.metadata
            .insert("sent_by_user_name".into(), serde_json::json!(name));
        msg
    }

    /// The name the backend stamped is what gets stored, so the summary can say
    /// who spoke instead of naming an opaque id.
    #[test]
    fn a_stamped_name_is_sent_as_the_display_name() {
        assert_eq!(
            trusted_display_name(&named("Alice")).as_deref(),
            Some("Alice")
        );
    }

    /// A publisher the transport cannot name does not get to label a speaker in
    /// permanent memory; the server resolves one from the sender record instead.
    #[test]
    fn an_unauthenticated_publishers_name_is_ignored() {
        let mut msg = named("Alice");
        msg.platform = Some("centrifugo".into());
        assert_eq!(trusted_display_name(&msg), None);

        msg.metadata.insert(
            "authenticated_sender_id".into(),
            serde_json::json!("user-1"),
        );
        assert_eq!(trusted_display_name(&msg).as_deref(), Some("Alice"));
    }

    /// Stored as `<id>:<name>: message`, so a newline in a name would forge a
    /// second speaker in the transcript a summary is written from.
    #[test]
    fn a_name_cannot_forge_a_second_speaker() {
        let forged = trusted_display_name(&named("Alice\nuser-9:Bob"))
            .expect("a name is still sent, just flattened");
        assert!(!forged.contains('\n'), "got: {forged}");
    }

    /// Nothing usable is left unset rather than sent blank: the server's own
    /// fallback is better than an empty label.
    #[test]
    fn a_blank_or_absent_name_is_left_to_the_server() {
        assert_eq!(trusted_display_name(&named("   ")), None);
        assert_eq!(trusted_display_name(&Message::new("hi", "u", "c")), None);
    }

    /// The reply id is the de-dupe key: a retry of the same turn must derive
    /// the same id rather than storing the reply twice.
    #[test]
    fn reply_id_is_derived_deterministically() {
        let derive = |id: &str| format!("{id}:reply");
        assert_eq!(derive("msg-1"), "msg-1:reply");
        assert_eq!(derive("msg-1"), derive("msg-1"));
        assert_ne!(derive("msg-1"), derive("msg-2"));
    }

    #[tokio::test]
    async fn reply_stage_skips_when_no_response() {
        let (mut ctx, url) = failing_ctx("hello");
        ctx.response = None;
        let stage = EpisodeReplyIngestStage::new(
            &url,
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        );
        // No response to ingest: returns early, before any network attempt.
        assert!(stage.process(&mut ctx).await.is_ok());

        ctx.response = Some(String::new());
        assert!(stage.process(&mut ctx).await.is_ok());
    }

    #[test]
    fn scope_defaults_to_all() {
        let s = EpisodeIngestStage::new(
            "https://x",
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        );
        assert_eq!(s.scope, IngestScope::All);
        // All is a pre-gate scope: recording everything requires seeing
        // everything, including messages that halt at the gate.
        assert!(!s.runs_after_gate());
    }

    /// Addressed cannot be enforced inside the stage — at Step 0 nothing has
    /// evaluated the gate. The caller enforces it by placement, so the stage
    /// must report that it needs the post-gate slot.
    #[test]
    fn addressed_requires_post_gate_placement() {
        let s = EpisodeIngestStage::new(
            "https://x",
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        )
        .with_scope(IngestScope::Addressed);
        assert!(s.runs_after_gate());
    }

    #[test]
    fn direct_only_is_enforced_in_the_stage() {
        let s = EpisodeIngestStage::new(
            "https://x",
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        )
        .with_scope(IngestScope::DirectOnly);
        // Enforced here, so no post-gate placement is needed.
        assert!(!s.runs_after_gate());

        let (group_ctx, _) = failing_ctx("hi");
        assert!(
            !s.should_ingest(&group_ctx),
            "group traffic is out of scope"
        );

        let mut direct = Message::new("hi", "user-1", "space-1");
        direct.channel_type = ChannelType::Direct;
        let direct_ctx = Context::new(Arc::new(direct), group_ctx.agent_config.clone());
        assert!(s.should_ingest(&direct_ctx), "direct traffic is in scope");
    }

    /// Control traffic is refused on EVERY scope, including the permissive one:
    /// being protocol is a property of the message, not a question of scope.
    ///
    /// Tested through the predicate rather than `process`, because ingest is
    /// best-effort — a skipped ingest and a failed one both return `Ok(())`, so
    /// asserting on the return value would pass with no filter at all.
    #[test]
    fn control_traffic_is_never_ingested() {
        for scope in [
            IngestScope::All,
            IngestScope::Addressed,
            IngestScope::DirectOnly,
        ] {
            let s = EpisodeIngestStage::new(
                "https://x",
                Arc::new(StaticAuth::new("t")),
                CredentialKind::EndUser,
            )
            .with_scope(scope);

            for message_type in [
                MessageType::ToolManifest,
                MessageType::ToolResult,
                MessageType::ToolCall,
            ] {
                let mut msg = Message::new("hi", "user-1", "space-1");
                msg.channel_type = ChannelType::Direct;
                msg.message_type = message_type.clone();
                let ctx = Context::new(Arc::new(msg), Arc::new(AgentConfig::default()));

                assert!(
                    !s.should_ingest(&ctx),
                    "{message_type:?} must not be ingested under {scope:?}"
                );
            }
        }
    }

    /// The counterpart: an ordinary turn on the same channel still ingests, so
    /// the filter above cannot be passing for an unrelated reason.
    #[test]
    fn an_ordinary_turn_is_still_ingested() {
        let s = EpisodeIngestStage::new(
            "https://x",
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        )
        .with_scope(IngestScope::DirectOnly);

        let mut msg = Message::new("hi", "user-1", "space-1");
        msg.channel_type = ChannelType::Direct;
        let ctx = Context::new(Arc::new(msg), Arc::new(AgentConfig::default()));

        assert!(s.should_ingest(&ctx));
    }

    /// A group message under DirectOnly must not reach the network at all.
    #[tokio::test]
    async fn out_of_scope_message_is_not_ingested() {
        let (mut ctx, url) = failing_ctx("hi");
        let s = EpisodeIngestStage::new(
            &url,
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        )
        .with_scope(IngestScope::DirectOnly);
        // The URL is unreachable, so an attempted send would still return Ok
        // (best-effort) — what this pins is the early return before that.
        assert!(s.process(&mut ctx).await.is_ok());
        assert!(!s.should_ingest(&ctx));
    }

    #[test]
    fn group_channel_maps_to_is_group() {
        let mut msg = Message::new("hi", "u", "c");
        msg.channel_type = ChannelType::Group;
        assert!(msg.channel_type == ChannelType::Group);
        msg.channel_type = ChannelType::Direct;
        assert!(msg.channel_type != ChannelType::Group);
    }

    #[test]
    fn service_user_route() {
        let u = client(CredentialKind::ServiceUser).process_url().unwrap();
        assert_eq!(u.path(), "/v1/episodes/process");
    }

    #[test]
    fn end_user_route() {
        let u = client(CredentialKind::EndUser).process_url().unwrap();
        assert_eq!(u.path(), "/v1/end-user/episodes/process");
    }

    fn req(agent_id: Option<&'static str>, skip_persona: bool) -> ProcessEpisodeRequest<'static> {
        ProcessEpisodeRequest {
            agent_id,
            magickspace_id: "ms",
            sender_id: "u",
            message: "hi",
            message_id: "m1",
            display_name: None,
            is_group: false,
            skip_persona,
            affect_shift: None,
        }
    }

    #[test]
    fn service_user_body_carries_agent_id() {
        let json = serde_json::to_value(req(Some("a-1"), false)).unwrap();
        assert_eq!(json["agent_id"], "a-1");
    }

    #[test]
    fn end_user_body_omits_agent_id() {
        let json = serde_json::to_value(req(None, false)).unwrap();
        assert!(json.get("agent_id").is_none());
    }

    #[test]
    fn skip_persona_omitted_when_false_present_when_true() {
        let off = serde_json::to_value(req(None, false)).unwrap();
        assert!(
            off.get("skip_persona").is_none(),
            "false must not serialize"
        );
        let on = serde_json::to_value(req(None, true)).unwrap();
        assert_eq!(on["skip_persona"], true);
    }

    #[test]
    fn process_response_decodes_runtime_state_envelope() {
        let response: RuntimeStateResponse = serde_json::from_str(
            r#"{
                "message_processed": true,
                "runtime_state": {
                    "affect": {
                        "pleasure": 0.8,
                        "arousal": 0.4,
                        "dominance": -0.2,
                        "baseline_pleasure": 0.0,
                        "baseline_arousal": 0.0,
                        "baseline_dominance": 0.0,
                        "pleasure_half_life_seconds": 600,
                        "arousal_half_life_seconds": 1200,
                        "dominance_half_life_seconds": 1800,
                        "updated_at": "2026-08-13T10:00:00Z"
                    },
                    "state_version": 9,
                    "computed_at": "2026-08-13T10:00:01Z",
                    "ttl_seconds": 60
                }
            }"#,
        )
        .unwrap();

        let state = response.runtime_state.unwrap();
        assert_eq!(state.state_version, 9);
        assert_eq!(state.affect.arousal_half_life_seconds, 1_200);
    }

    #[tokio::test]
    async fn runtime_cache_rejects_older_versions() {
        let cache = RuntimeStateCache::default();
        let now = Utc::now();
        let k = key("agent-1", Some("user-1"));
        let secs = chrono::Duration::seconds;

        assert!(matches!(
            cache.accept(k.clone(), runtime_state(2, now), now).await,
            AcceptOutcome::Accepted
        ));
        assert!(matches!(
            cache
                .accept(k.clone(), runtime_state(1, now + secs(1)), now)
                .await,
            AcceptOutcome::Stale
        ));
        assert!(matches!(
            cache
                .accept(k.clone(), runtime_state(2, now - secs(1)), now)
                .await,
            AcceptOutcome::Stale
        ));

        assert_eq!(cache.current(&k, now).await.unwrap().state_version, 2);
    }

    /// Per-user persona rows carry independent version counters, so one
    /// sender's higher version must not shut another sender's state out.
    #[tokio::test]
    async fn runtime_cache_keeps_senders_apart() {
        let cache = RuntimeStateCache::default();
        let now = Utc::now();
        let alice = key("agent-1", Some("alice"));
        let bob = key("agent-1", Some("bob"));

        let mut bobs = runtime_state(2, now);
        bobs.affect.pleasure = -0.8;
        cache
            .accept(alice.clone(), runtime_state(7, now), now)
            .await;
        assert!(matches!(
            cache.accept(bob.clone(), bobs, now).await,
            AcceptOutcome::Accepted
        ));

        let seen_by_alice = cache.current(&alice, now).await.unwrap();
        let seen_by_bob = cache.current(&bob, now).await.unwrap();
        assert_eq!(seen_by_alice.state_version, 7);
        assert_eq!(seen_by_bob.state_version, 2);
        assert!(seen_by_bob.pleasure < 0.0);
    }

    /// Mood is felt with one user; a sender with no state of their own gets
    /// none, never another conversation's.
    #[tokio::test]
    async fn a_sender_without_state_borrows_no_one_elses() {
        let cache = RuntimeStateCache::default();
        let now = Utc::now();
        cache
            .accept(key("agent-1", Some("alice")), runtime_state(9, now), now)
            .await;
        cache
            .accept(key("agent-1", None), runtime_state(5, now), now)
            .await;

        assert!(
            cache
                .current(&key("agent-1", Some("carol")), now)
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn runtime_cache_keeps_agents_apart() {
        let cache = RuntimeStateCache::default();
        let now = Utc::now();
        let theirs = key("agent-1", Some("user-1"));
        cache.accept(theirs, runtime_state(7, now), now).await;
        cache
            .accept(key("agent-1", None), runtime_state(7, now), now)
            .await;

        let other = key("agent-2", Some("user-1"));
        assert!(cache.current(&other, now).await.is_none());
        assert!(matches!(
            cache
                .accept(other.clone(), runtime_state(2, now), now)
                .await,
            AcceptOutcome::Accepted
        ));
    }

    #[tokio::test]
    async fn runtime_cache_stays_bounded() {
        let cache = RuntimeStateCache::default();
        let now = Utc::now();
        let senders: Vec<_> = (0..MAX_RUNTIME_STATES + 10)
            .map(|i| key("agent-1", Some(&format!("user-{i}"))))
            .collect();
        for sender in &senders {
            cache
                .accept(sender.clone(), runtime_state(1, now), now)
                .await;
        }
        assert_eq!(cache.states.read().await.len(), MAX_RUNTIME_STATES);
        assert!(
            cache.is_held(senders.last().unwrap()).await,
            "the newest arrival is kept"
        );
    }

    #[tokio::test]
    async fn runtime_cache_replaces_an_expired_state_regardless_of_version() {
        // A hostile or buggy version number must not pin the cache forever.
        let cache = RuntimeStateCache::default();
        let now = Utc::now();
        let k = key("agent-1", Some("user-1"));
        cache
            .accept(k.clone(), runtime_state(i64::MAX, now), now)
            .await;

        let later = now + chrono::Duration::seconds(120);
        let lapsed = cache.current(&k, later).await;
        assert!(lapsed.is_none(), "60 s ttl has lapsed");
        assert!(matches!(
            cache
                .accept(k.clone(), runtime_state(1, later), later)
                .await,
            AcceptOutcome::Accepted
        ));
        assert_eq!(cache.current(&k, later).await.unwrap().state_version, 1);
    }

    #[tokio::test]
    async fn apply_runtime_state_clears_a_snapshot_once_the_state_expires() {
        let (mut ctx, url) = failing_ctx("hello");
        let stage = EpisodeIngestStage::new(
            &url,
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        );
        let now = Utc::now();
        let then = now - chrono::Duration::seconds(3_600);
        assert!(matches!(
            stage
                .runtime_states
                .accept(RuntimeStateKey::of_turn(&ctx), runtime_state(1, then), then)
                .await,
            AcceptOutcome::Accepted
        ));
        ctx.set_ext(RuntimeAffectSnapshot {
            pleasure: 0.9,
            arousal: 0.0,
            dominance: 0.0,
            state_version: 1,
            ..Default::default()
        });

        stage.apply_runtime_state(&mut ctx).await;

        assert!(
            ctx.get_ext::<RuntimeAffectSnapshot>().is_none(),
            "an expired state must not leave yesterday's mood in the prompt"
        );
    }

    #[test]
    fn process_response_without_runtime_state_decodes_to_none() {
        for body in [
            r#"{"message_processed": true}"#,
            r#"{"runtime_state": null}"#,
        ] {
            let response: RuntimeStateResponse = serde_json::from_str(body).unwrap();
            assert!(response.runtime_state.is_none(), "{body}");
        }
    }

    /// Serve one response and hand back the request it answered, body included.
    async fn capture_once(response: Vec<u8>) -> (String, tokio::task::JoinHandle<String>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req = Vec::new();
            let mut buf = [0u8; 4096];
            let header_end = loop {
                let n = sock.read(&mut buf).await.unwrap();
                req.extend_from_slice(&buf[..n]);
                if let Some(at) = req.windows(4).position(|w| w == b"\r\n\r\n") {
                    break at + 4;
                }
                if n == 0 {
                    return String::from_utf8_lossy(&req).into_owned();
                }
            };
            let head = String::from_utf8_lossy(&req[..header_end]).to_ascii_lowercase();
            let length = head
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            while req.len() < header_end + length {
                let n = sock.read(&mut buf).await.unwrap();
                if n == 0 {
                    break;
                }
                req.extend_from_slice(&buf[..n]);
            }
            sock.write_all(&response).await.ok();
            sock.shutdown().await.ok();
            String::from_utf8_lossy(&req).into_owned()
        });
        (format!("http://{addr}"), server)
    }

    fn direct_ctx(reply: &str) -> Context {
        let mut msg = Message::new("hello", "user-1", "space-1");
        msg.id = "msg-1".into();
        let cfg = Arc::new(AgentConfig {
            agent_id: "agent-1".into(),
            name: "Agent One".into(),
            ..Default::default()
        });
        let mut ctx = Context::new(Arc::new(msg), cfg);
        ctx.response = Some(reply.into());
        ctx
    }

    #[test]
    fn the_body_carries_an_affect_shift_only_when_there_is_one() {
        let without = serde_json::to_value(req(None, false)).unwrap();
        assert!(without.get("affect_shift").is_none());

        let mut with = req(None, false);
        with.affect_shift = Some(AffectShift::new(0.2, -0.1, 0.0));
        let with = serde_json::to_value(with).unwrap();
        assert_eq!(
            with["affect_shift"],
            serde_json::json!({"pleasure": 0.2, "arousal": -0.1, "dominance": 0.0})
        );
    }

    #[tokio::test]
    async fn a_recorded_shift_travels_with_the_reply_and_its_mood_is_held_for_the_sender() {
        let (url, server) = capture_once(http_200(&envelope_body())).await;
        let auth: Arc<dyn Auth> = Arc::new(StaticAuth::new("t"));
        let inbound = EpisodeIngestStage::new(&url, auth.clone(), CredentialKind::EndUser)
            .with_allow_insecure(true);
        let reply = EpisodeReplyIngestStage::new(&url, auth, CredentialKind::EndUser)
            .with_allow_insecure(true)
            .sharing_mood_with(&inbound);

        let mut ctx = direct_ctx("a reply");
        let tc = ToolContext::default();
        ctx.set(tc.clone());
        AffectShift::new(0.2, 0.0, -0.1).record(&tc);
        reply.process(&mut ctx).await.unwrap();

        let request = server.await.unwrap();
        let body: serde_json::Value =
            serde_json::from_str(request.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(body["sender_id"], "agent-1");
        assert_eq!(body["message_id"], "msg-1:reply");
        assert_eq!(
            body["affect_shift"],
            serde_json::json!({"pleasure": 0.2, "arousal": 0.0, "dominance": -0.1})
        );
        let mood = inbound
            .mood_toward("agent-1", "user-1", false)
            .await
            .unwrap();
        assert_eq!(
            mood.state_version, 3,
            "the reply's mood is held for the inbound sender"
        );
    }

    #[tokio::test]
    async fn a_reply_without_a_shift_sends_none() {
        let (url, server) = capture_once(http_200(b"")).await;
        let reply = EpisodeReplyIngestStage::new(
            &url,
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        )
        .with_allow_insecure(true);
        reply.process(&mut direct_ctx("a reply")).await.unwrap();
        let request = server.await.unwrap();
        assert!(!request.contains("affect_shift"));
    }

    #[tokio::test]
    async fn the_mood_loaded_at_session_start_is_held_for_that_sender() {
        let (url, server) = capture_once(http_200(&envelope_body())).await;
        let stage = EpisodeIngestStage::new(
            &url,
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        )
        .with_allow_insecure(true);

        let mood = stage.load_mood("agent-1", "user-1", "space-1", false).await;
        assert_eq!(mood.map(|m| m.state_version), Some(3));
        assert!(
            stage
                .mood_toward("agent-1", "user-1", false)
                .await
                .is_some()
        );
        assert!(
            stage
                .mood_toward("agent-1", "user-2", false)
                .await
                .is_none(),
            "no one else's mood"
        );

        let request = server.await.unwrap();
        assert!(
            request.starts_with("GET /v1/end-user/mood?magickspace_id=space-1&is_group=false "),
            "{request}"
        );
    }

    #[tokio::test]
    async fn the_last_mood_outlives_its_ttl_and_keeps_fading() {
        let stage = EpisodeIngestStage::new(
            "https://x",
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        );
        assert!(
            stage
                .last_mood_toward("agent-1", "user-1", false)
                .await
                .is_none()
        );
        let then = Utc::now() - chrono::Duration::hours(1);
        let mut state = runtime_state(4, then);
        state.affect.pleasure = 0.8;
        state.affect.baseline_pleasure = 0.2;
        state.affect.pleasure_half_life_seconds = 3600;
        let key = RuntimeStateKey::new("agent-1", "user-1", false);
        stage.runtime_states.accept(key, state, then).await;

        assert!(
            stage
                .mood_toward("agent-1", "user-1", false)
                .await
                .is_none()
        );
        let last = stage
            .last_mood_toward("agent-1", "user-1", false)
            .await
            .unwrap();
        assert!((last.pleasure - 0.5).abs() < 0.01, "{last:?}");
    }

    #[tokio::test]
    async fn a_group_reply_leaves_the_senders_direct_mood_alone() {
        let (url, server) = capture_once(http_200(&envelope_body())).await;
        let auth: Arc<dyn Auth> = Arc::new(StaticAuth::new("t"));
        let inbound = EpisodeIngestStage::new(&url, auth.clone(), CredentialKind::EndUser);
        let reply = EpisodeReplyIngestStage::new(&url, auth, CredentialKind::EndUser)
            .with_allow_insecure(true)
            .sharing_mood_with(&inbound);

        let mut msg = Message::new("hello", "user-1", "group-1");
        msg.channel_type = ChannelType::Group;
        let mut ctx = Context::new(Arc::new(msg), direct_ctx("").agent_config.clone());
        ctx.response = Some("a reply".into());
        reply.process(&mut ctx).await.unwrap();
        server.await.unwrap();

        let version = |mood: Option<RuntimeAffectSnapshot>| mood.map(|m| m.state_version);
        assert_eq!(
            version(inbound.mood_toward("agent-1", "user-2", true).await),
            Some(3),
            "every group shares the agent's own mood"
        );
        assert_eq!(
            version(inbound.mood_toward("agent-1", "user-1", false).await),
            None
        );

        let now = Utc::now();
        let direct = RuntimeStateKey::new("agent-1", "user-1", false);
        assert!(matches!(
            inbound
                .runtime_states
                .accept(direct, runtime_state(1, now), now)
                .await,
            AcceptOutcome::Accepted
        ));
    }

    #[tokio::test]
    async fn a_server_without_the_mood_route_is_no_mood_and_no_error() {
        let (url, server) = capture_once(
            b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_vec(),
        )
        .await;
        let mut c = client(CredentialKind::EndUser);
        c.base_url = url;
        c.allow_insecure = true;
        assert!(c.mood("space-1", false).await.unwrap().is_none());
        assert!(c.mood_not_found_logged.load(Ordering::Relaxed));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn a_failed_mood_read_is_no_mood() {
        let stage = EpisodeIngestStage::new(
            "https://127.0.0.1:1",
            Arc::new(StaticAuth::new("t")),
            CredentialKind::EndUser,
        );
        assert!(
            stage
                .load_mood("agent-1", "user-1", "space-1", false)
                .await
                .is_none()
        );

        let service = EpisodeIngestStage::new(
            "https://127.0.0.1:1",
            Arc::new(StaticAuth::new("t")),
            CredentialKind::ServiceUser,
        );
        assert!(
            service
                .load_mood("agent-1", "user-1", "space-1", false)
                .await
                .is_none()
        );
    }
}
