//! A second model beside the live one: [`TurnWatchProvider`] hands each of the
//! person's turns to a [`TurnWatcher`] while the live model answers, so the
//! answer never waits on it.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use async_trait::async_trait;
use futures::{Stream, StreamExt};
use serde_json::Value;
use tokio::task::JoinSet;

use super::audio::wav::encode_pcm16;
use super::provider::OmniProvider;
use super::types::{AudioChunk, HistoryTurn, OmniConfig, OmniEvent, Role, TranscriptSource};
use crate::error::MindroidError;
use crate::tools::ToolImage;

/// What a [`TurnWatcher`] is handed when the person stops speaking.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct HeardTurn {
    /// The final transcripts of this turn so far, joined; empty when the
    /// provider has not transcribed the person yet.
    pub transcript: String,
    /// The person's latest audio as a PCM16 WAV, with [`Listen::Audio`].
    pub audio: Option<Vec<u8>>,
    /// The turns before this one, oldest first.
    pub recent: Vec<HistoryTurn>,
}

/// What starts a [`TurnWatcher`]'s judgement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Listen {
    /// Each final transcript of the person's speech.
    Transcript,
    /// The end of the person's speech ([`OmniEvent::UserSpeechEnded`]), with
    /// their audio. Needs a provider that reports it, such as OpenAI realtime.
    Audio,
}

/// How a [`TurnWatchProvider`] listens.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TurnWatch {
    pub listen: Listen,
    /// The most recent audio a [`HeardTurn`] carries.
    pub max_audio: Duration,
    /// How many earlier turns a [`HeardTurn`] carries.
    pub recent: usize,
}

impl TurnWatch {
    /// Judge on each final transcript.
    pub fn transcript() -> Self {
        Self {
            listen: Listen::Transcript,
            max_audio: Duration::from_secs(8),
            recent: 6,
        }
    }

    /// Judge on the person's audio when their speech ends.
    pub fn audio() -> Self {
        Self {
            listen: Listen::Audio,
            ..Self::transcript()
        }
    }

    pub fn with_max_audio(self, max_audio: Duration) -> Self {
        Self { max_audio, ..self }
    }

    pub fn with_recent(self, recent: usize) -> Self {
        Self { recent, ..self }
    }
}

/// Judges each of the person's turns and acts on it at most once per reply.
///
/// A pause mid-sentence cancels the pending [`judge`](Self::judge) and starts
/// another over everything said so far. The first verdict reached goes to
/// [`act`](Self::act); nothing more is judged until the live model has replied.
#[async_trait]
pub trait TurnWatcher: Send + Sync + 'static {
    type Verdict: Send + 'static;

    /// May be cancelled at any await point; `None` acts on nothing.
    async fn judge(&self, turn: HeardTurn) -> Option<Self::Verdict>;

    async fn act(&self, verdict: Self::Verdict);
}

/// An [`OmniProvider`] that passes everything through to `inner` and runs a
/// [`TurnWatcher`] beside it.
///
/// Judgements run on the event stream's [`JoinSet`]: dropping the stream from
/// [`events`](OmniProvider::events) cancels them.
pub struct TurnWatchProvider<P, W> {
    inner: P,
    watcher: Arc<W>,
    watch: TurnWatch,
    heard: Arc<Mutex<HeardAudio>>,
}

impl<P, W> TurnWatchProvider<P, W> {
    pub fn new(inner: P, watcher: Arc<W>, watch: TurnWatch) -> Self {
        Self {
            inner,
            watcher,
            watch,
            heard: Arc::default(),
        }
    }

    pub fn inner(&self) -> &P {
        &self.inner
    }
}

#[async_trait]
impl<P: OmniProvider, W: TurnWatcher> OmniProvider for TurnWatchProvider<P, W> {
    async fn connect(&mut self, config: &OmniConfig) -> Result<(), MindroidError> {
        self.inner.connect(config).await
    }

    async fn send_audio(&self, chunk: AudioChunk) -> Result<(), MindroidError> {
        if self.watch.listen == Listen::Audio {
            lock(&self.heard).push(&chunk, self.watch.max_audio);
        }
        self.inner.send_audio(chunk).await
    }

    async fn send_text(&self, text: &str) -> Result<(), MindroidError> {
        self.inner.send_text(text).await
    }

    async fn send_tool_result(&self, call_id: &str, result: Value) -> Result<(), MindroidError> {
        self.inner.send_tool_result(call_id, result).await
    }

    async fn send_tool_result_with_images(
        &self,
        call_id: &str,
        result: Value,
        images: Vec<ToolImage>,
    ) -> Result<(), MindroidError> {
        self.inner
            .send_tool_result_with_images(call_id, result, images)
            .await
    }

    async fn end_audio_stream(&self) -> Result<(), MindroidError> {
        self.inner.end_audio_stream().await
    }

    fn events(&mut self) -> Pin<Box<dyn Stream<Item = OmniEvent> + Send>> {
        lock(&self.heard).clear();
        let mut turns = Turns {
            watcher: Arc::clone(&self.watcher),
            watch: self.watch.clone(),
            heard: Arc::clone(&self.heard),
            judges: JoinSet::new(),
            acted: Arc::default(),
            said: Vec::new(),
            answered: Vec::new(),
            replied: false,
            recent: VecDeque::new(),
        };
        Box::pin(self.inner.events().map(move |event| {
            turns.observe(&event);
            event
        }))
    }

    async fn disconnect(&mut self) -> Result<(), MindroidError> {
        self.inner.disconnect().await
    }
}

struct Turns<W> {
    watcher: Arc<W>,
    watch: TurnWatch,
    heard: Arc<Mutex<HeardAudio>>,
    judges: JoinSet<()>,
    acted: Arc<AtomicBool>,
    said: Vec<String>,
    answered: Vec<String>,
    replied: bool,
    recent: VecDeque<HistoryTurn>,
}

impl<W: TurnWatcher> Turns<W> {
    fn observe(&mut self, event: &OmniEvent) {
        while self.judges.try_join_next().is_some() {}
        match event {
            OmniEvent::Transcript {
                text,
                is_final: true,
                source: TranscriptSource::Input,
            } => {
                self.said.push(text.trim().to_string());
                if self.watch.listen == Listen::Transcript {
                    self.judge(None);
                }
            }
            OmniEvent::Transcript {
                text,
                is_final,
                source: TranscriptSource::Output,
            } => {
                self.replied = true;
                if *is_final {
                    self.answered.push(text.trim().to_string());
                }
            }
            OmniEvent::UserSpeechEnded if self.watch.listen == Listen::Audio => {
                let audio = lock(&self.heard).wav();
                if audio.is_some() {
                    self.judge(audio);
                }
            }
            OmniEvent::AudioChunk(_) => self.replied = true,
            OmniEvent::TurnComplete if self.replied => self.next_reply(),
            _ => {}
        }
    }

    fn judge(&mut self, audio: Option<Vec<u8>>) {
        if self.acted.load(Ordering::SeqCst) {
            return;
        }
        self.judges.abort_all();
        let turn = HeardTurn {
            transcript: self.said.join(" "),
            audio,
            recent: self.recent.iter().cloned().collect(),
        };
        let (watcher, acted) = (Arc::clone(&self.watcher), Arc::clone(&self.acted));
        self.judges.spawn(async move {
            if let Some(verdict) = watcher.judge(turn).await
                && !acted.swap(true, Ordering::SeqCst)
            {
                watcher.act(verdict).await;
            }
        });
    }

    fn next_reply(&mut self) {
        self.replied = false;
        self.acted = Arc::default();
        lock(&self.heard).clear();
        let turns = [
            (Role::User, std::mem::take(&mut self.said)),
            (Role::Model, std::mem::take(&mut self.answered)),
        ];
        for (role, lines) in turns {
            let text = lines.join(" ");
            if !text.is_empty() {
                self.recent.push_back(HistoryTurn { role, text });
            }
        }
        let over = self.recent.len().saturating_sub(self.watch.recent);
        self.recent.drain(..over);
    }
}

#[derive(Default)]
struct HeardAudio {
    pcm: VecDeque<u8>,
    format: Option<(u32, u16)>,
}

impl HeardAudio {
    fn push(&mut self, chunk: &AudioChunk, max: Duration) {
        if chunk.bits_per_sample != 16 {
            return;
        }
        let format = (chunk.sample_rate, chunk.channels.max(1));
        if self.format != Some(format) {
            self.pcm.clear();
            self.format = Some(format);
        }
        self.pcm.extend(&chunk.data);
        let frame = usize::from(format.1) * 2;
        let held = (max.as_secs_f64() * f64::from(format.0)) as usize * frame;
        let over = self.pcm.len().saturating_sub(held);
        self.pcm.drain(..over - over % frame);
    }

    fn wav(&self) -> Option<Vec<u8>> {
        let (sample_rate, channels) = self.format?;
        let pcm: Vec<u8> = self.pcm.iter().copied().collect();
        (!pcm.is_empty()).then(|| encode_pcm16(&pcm, sample_rate, channels))
    }

    fn clear(&mut self) {
        self.pcm.clear();
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::omni::mock::MockOmniProvider;

    struct Recorder {
        delay: Duration,
        judged: Mutex<Vec<HeardTurn>>,
        acted: Mutex<Vec<String>>,
    }

    impl Recorder {
        fn new(delay: Duration) -> Arc<Self> {
            Arc::new(Self {
                delay,
                judged: Mutex::default(),
                acted: Mutex::default(),
            })
        }

        fn judged(&self) -> Vec<HeardTurn> {
            lock(&self.judged).clone()
        }

        fn acted(&self) -> Vec<String> {
            lock(&self.acted).clone()
        }
    }

    #[async_trait]
    impl TurnWatcher for Recorder {
        type Verdict = String;

        async fn judge(&self, turn: HeardTurn) -> Option<String> {
            lock(&self.judged).push(turn.clone());
            tokio::time::sleep(self.delay).await;
            Some(turn.transcript)
        }

        async fn act(&self, verdict: String) {
            lock(&self.acted).push(verdict);
        }
    }

    fn said(text: &str) -> OmniEvent {
        OmniEvent::Transcript {
            text: text.into(),
            is_final: true,
            source: TranscriptSource::Input,
        }
    }

    fn answered(text: &str) -> OmniEvent {
        OmniEvent::Transcript {
            text: text.into(),
            is_final: true,
            source: TranscriptSource::Output,
        }
    }

    fn chunk(samples: usize) -> AudioChunk {
        AudioChunk {
            data: vec![1; samples * 2],
            sample_rate: 1_000,
            channels: 1,
            bits_per_sample: 16,
        }
    }

    async fn run(
        watch: TurnWatch,
        watcher: Arc<Recorder>,
        before: Vec<AudioChunk>,
        script: Vec<OmniEvent>,
    ) {
        let (mock, tx) = MockOmniProvider::new();
        let mut provider = TurnWatchProvider::new(mock, watcher, watch);
        let mut events = provider.events();
        for chunk in before {
            provider.send_audio(chunk).await.unwrap();
        }
        for event in script {
            tx.send(event).await.unwrap();
            events.next().await.unwrap();
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }

    #[tokio::test(start_paused = true)]
    async fn a_pause_mid_sentence_restarts_the_judgement_over_everything_said() {
        let watcher = Recorder::new(Duration::from_millis(50));
        let script = vec![said("my grandma"), said("fell over")];
        run(
            TurnWatch::transcript(),
            Arc::clone(&watcher),
            vec![],
            script,
        )
        .await;

        let judged: Vec<String> = watcher.judged().into_iter().map(|t| t.transcript).collect();
        assert_eq!(judged, ["my grandma", "my grandma fell over"]);
        assert_eq!(watcher.acted(), ["my grandma fell over"]);
    }

    #[tokio::test(start_paused = true)]
    async fn once_it_has_acted_nothing_more_is_judged_until_the_model_replies() {
        let watcher = Recorder::new(Duration::from_millis(1));
        let script = vec![
            said("hello"),
            said("again"),
            OmniEvent::TurnComplete,
            said("still me"),
            answered("hi there"),
            OmniEvent::TurnComplete,
            said("thanks"),
        ];
        run(
            TurnWatch::transcript(),
            Arc::clone(&watcher),
            vec![],
            script,
        )
        .await;

        assert_eq!(watcher.acted(), ["hello", "thanks"]);
        let last = watcher.judged().pop().unwrap();
        assert_eq!(
            last.recent,
            [
                HistoryTurn {
                    role: Role::User,
                    text: "hello again still me".into()
                },
                HistoryTurn {
                    role: Role::Model,
                    text: "hi there".into()
                },
            ]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn audio_is_judged_when_speech_ends_and_holds_only_the_latest_seconds() {
        let watcher = Recorder::new(Duration::from_millis(1));
        let watch = TurnWatch::audio().with_max_audio(Duration::from_secs(2));
        let before = vec![chunk(1_500), chunk(1_500)];
        let script = vec![said("hi"), OmniEvent::UserSpeechEnded];
        run(watch, Arc::clone(&watcher), before, script).await;

        let judged = watcher.judged();
        assert_eq!(judged.len(), 1);
        let wav = judged[0].audio.as_ref().unwrap();
        assert_eq!(wav.len(), 44 + 2_000 * 2);
        assert_eq!(judged[0].transcript, "hi");
    }

    #[tokio::test(start_paused = true)]
    async fn a_watcher_that_listens_to_audio_ignores_transcripts_alone() {
        let watcher = Recorder::new(Duration::from_millis(1));
        run(
            TurnWatch::audio(),
            Arc::clone(&watcher),
            vec![],
            vec![said("hi")],
        )
        .await;
        assert!(watcher.judged().is_empty());
    }

    #[tokio::test]
    async fn everything_else_passes_through_to_the_inner_provider() {
        let (mock, _tx) = MockOmniProvider::new();
        let (audio, results) = (mock.received_audio(), mock.received_tool_results());
        let provider =
            TurnWatchProvider::new(mock, Recorder::new(Duration::ZERO), TurnWatch::audio());
        provider.send_audio(chunk(10)).await.unwrap();
        provider
            .send_tool_result("call-1", serde_json::json!({"ok": true}))
            .await
            .unwrap();
        assert_eq!(lock(&audio).len(), 1);
        assert_eq!(lock(&results).len(), 1);
    }
}
