//! An opt-in adaptor that tells the model the time.

use async_trait::async_trait;
use chrono::{DateTime, FixedOffset, Utc};

use super::magickmind::{MagickmindContext, PreparedContext};
use crate::core::clock::time_note;
use crate::models::Message;
use crate::pipeline::context::ContextProvider;
use crate::{LlmMessage, Result, Role};

/// Wraps a [`MagickmindContext`] and adds the time, and how long ago the last
/// message was sent, to what it fetches. Register it in place of the context it
/// wraps; the context alone says nothing about time.
///
/// ```ignore
/// let context = TimeAwareContext::new(MagickmindContext::new(client));
/// ```
///
/// A host that builds its own prompt can call [`time_note`] with
/// [`PreparedContext::last_message_at`] instead.
pub struct TimeAwareContext {
    inner: MagickmindContext,
    utc_offset: Option<FixedOffset>,
}

impl TimeAwareContext {
    #[must_use]
    pub fn new(inner: MagickmindContext) -> Self {
        Self {
            inner,
            utc_offset: None,
        }
    }

    /// The person's offset from UTC. Without it the time is given in UTC.
    #[must_use]
    pub fn with_utc_offset(mut self, offset: FixedOffset) -> Self {
        self.utc_offset = Some(offset);
        self
    }
}

#[async_trait]
impl ContextProvider for TimeAwareContext {
    fn name(&self) -> &str {
        "TimeAwareContext"
    }

    async fn fetch(&self, message: &Message) -> Result<Vec<LlmMessage>> {
        let prepared = self.inner.prepare(message).await?;
        Ok(told_the_time(prepared, Utc::now(), self.utc_offset))
    }
}

/// Joins the context's own system block when it has one: some backends read
/// only the first system message.
fn told_the_time(
    prepared: PreparedContext,
    now: DateTime<Utc>,
    offset: Option<FixedOffset>,
) -> Vec<LlmMessage> {
    let note = time_note(now, offset, prepared.last_message_at);
    let mut messages = prepared.messages;
    match messages.last_mut().filter(|m| m.role == Role::System) {
        Some(system) => system.append_text(&format!("\n\n{note}")),
        None => messages.push(LlmMessage::system(format!("Context:\n\n{note}"))),
    }
    messages
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_note_joins_the_context_block_or_becomes_one() {
        let now = "2026-12-25T09:00:00Z".parse().unwrap();
        for messages in [
            vec![LlmMessage::user("hi")],
            vec![
                LlmMessage::user("hi"),
                LlmMessage::system("Context:\n\ncorpora"),
            ],
        ] {
            let mut prepared = PreparedContext::new(messages, Vec::new());
            prepared.last_message_at = Some("2026-12-24T09:00:00Z".parse().unwrap());
            let told = told_the_time(prepared, now, None);
            assert_eq!(told.len(), 2, "one system block");
            assert!(told[1].text().starts_with("Context:\n\n"));
            assert!(told[1].text().contains("was 1 day ago"));
        }
    }
}
