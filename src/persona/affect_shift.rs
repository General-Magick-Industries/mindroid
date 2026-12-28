use serde::Serialize;
use tracing::debug;

use crate::core::context::Context;
use crate::tools::ToolContext;

/// Largest move one message may make on each PAD axis. The server refuses
/// anything beyond it, so a shift is clamped to it here.
pub const MAX_AFFECT_SHIFT: f64 = 0.3;

/// The agent's own mood shift for one reply, decided in the same model call as
/// the reply itself.
///
/// A tool records it with [`AffectShift::record`], or a host sets it on the
/// [`Context`]; [`EpisodeReplyIngestStage`](crate::episode::EpisodeReplyIngestStage)
/// sends the turn's total with the reply, and the server adds it to the agent's
/// mood toward the conversation's counterpart.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct AffectShift {
    pub pleasure: f64,
    pub arousal: f64,
    pub dominance: f64,
}

/// How far shifts move a mood, for [`RuntimeAffectSnapshot::after`](super::RuntimeAffectSnapshot::after).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffectLimits {
    /// Most one shift moves an axis, up to [`MAX_AFFECT_SHIFT`].
    pub max_shift: f64,
    /// How far repeated shifts the same way push an axis, as a fraction of the
    /// way from its baseline to its limit.
    pub reach: f64,
}

impl Default for AffectLimits {
    fn default() -> Self {
        Self {
            max_shift: MAX_AFFECT_SHIFT,
            reach: 0.8,
        }
    }
}

impl AffectLimits {
    /// `shift` on one axis, scaled by the room left that way. One back toward
    /// the baseline counts in full.
    pub(super) fn soften(&self, current: f64, baseline: f64, shift: f64) -> f64 {
        let offset = current - baseline;
        if shift == 0.0 || offset * shift < 0.0 {
            return shift;
        }
        let room = self.reach * (shift.signum() - baseline).abs();
        if room > 0.0 {
            shift * (1.0 - offset.abs() / room).max(0.0)
        } else {
            0.0
        }
    }
}

impl AffectShift {
    /// A shift clamped to ±[`MAX_AFFECT_SHIFT`] per axis; a non-finite axis is 0.
    pub fn new(pleasure: f64, arousal: f64, dominance: f64) -> Self {
        let bound = |v: f64| {
            if v.is_finite() {
                v.clamp(-MAX_AFFECT_SHIFT, MAX_AFFECT_SHIFT)
            } else {
                0.0
            }
        };
        Self {
            pleasure: bound(pleasure),
            arousal: bound(arousal),
            dominance: bound(dominance),
        }
    }

    /// This shift clamped to ±`max` per axis, for a host that wants smaller moves
    /// than [`MAX_AFFECT_SHIFT`]. A larger `max` changes nothing: the server
    /// refuses more.
    pub fn within(self, max: f64) -> Self {
        let max = if max.is_finite() {
            max.abs()
        } else {
            MAX_AFFECT_SHIFT
        };
        Self::new(
            self.pleasure.clamp(-max, max),
            self.arousal.clamp(-max, max),
            self.dominance.clamp(-max, max),
        )
    }

    pub fn is_zero(&self) -> bool {
        self.pleasure == 0.0 && self.arousal == 0.0 && self.dominance == 0.0
    }

    /// Add this shift to the turn's total kept in the tool context, clamped again.
    ///
    /// The total reaches the reply only when the host put that [`ToolContext`]
    /// in the turn's run scope. A model response that also calls a remote tool
    /// runs none of its local calls, so a shift made there is not recorded.
    pub fn record(self, ctx: &ToolContext) {
        let total = ctx.get::<Self>().unwrap_or_default();
        ctx.set(Self::new(
            total.pleasure + self.pleasure,
            total.arousal + self.arousal,
            total.dominance + self.dominance,
        ));
    }

    /// The turn's shift: one the host set on the context, else the total tools
    /// recorded. Clamped like [`AffectShift::new`], since the server refuses the
    /// whole reply over a shift out of bounds. `None` when nothing moved.
    pub fn of_turn(ctx: &Context) -> Option<Self> {
        ctx.get_run::<Self>()
            .copied()
            .or_else(|| {
                let tools = ctx.get_run::<ToolContext>();
                if tools.is_none() {
                    debug!("no ToolContext in run scope; a shift a tool recorded is not sent");
                }
                tools.and_then(ToolContext::get::<Self>)
            })
            .map(|shift| Self::new(shift.pleasure, shift.arousal, shift.dominance))
            .filter(|shift| !shift.is_zero())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AgentConfig;
    use crate::models::Message;
    use std::sync::Arc;

    #[test]
    fn new_clamps_each_axis_and_zeroes_what_is_not_a_number() {
        let shift = AffectShift::new(0.5, -0.9, f64::NAN);
        assert_eq!(shift, AffectShift::new(0.3, -0.3, 0.0));
        assert_eq!(AffectShift::new(f64::INFINITY, 0.1, 0.0).pleasure, 0.0);
    }

    #[test]
    fn a_host_can_lower_the_bound_but_not_raise_it() {
        let shift = AffectShift::new(0.3, -0.3, 0.05);
        assert_eq!(shift.within(0.1), AffectShift::new(0.1, -0.1, 0.05));
        assert_eq!(shift.within(5.0), shift);
        assert_eq!(shift.within(f64::NAN), shift);
    }

    #[test]
    fn recorded_shifts_add_up_within_the_bound() {
        let tc = ToolContext::default();
        AffectShift::new(0.2, 0.0, 0.1).record(&tc);
        AffectShift::new(0.2, -0.1, 0.0).record(&tc);
        assert_eq!(
            tc.get::<AffectShift>(),
            Some(AffectShift::new(0.3, -0.1, 0.1))
        );
    }

    #[test]
    fn the_turn_shift_comes_from_the_host_first_then_the_tools() {
        let mut ctx = Context::new(
            Arc::new(Message::new("hi", "user-1", "space-1")),
            Arc::new(AgentConfig::default()),
        );
        assert_eq!(AffectShift::of_turn(&ctx), None);

        let tc = ToolContext::default();
        ctx.set(tc.clone());
        AffectShift::new(0.1, 0.0, 0.0).record(&tc);
        assert_eq!(
            AffectShift::of_turn(&ctx),
            Some(AffectShift::new(0.1, 0.0, 0.0))
        );

        ctx.set(AffectShift::new(0.0, 0.2, 0.0));
        assert_eq!(
            AffectShift::of_turn(&ctx),
            Some(AffectShift::new(0.0, 0.2, 0.0))
        );

        ctx.set(AffectShift {
            pleasure: 2.0,
            arousal: f64::NAN,
            dominance: -0.1,
        });
        assert_eq!(
            AffectShift::of_turn(&ctx),
            Some(AffectShift::new(0.3, 0.0, -0.1)),
            "a shift built without `new` is bounded too"
        );

        ctx.set(AffectShift::default());
        assert_eq!(
            AffectShift::of_turn(&ctx),
            None,
            "a zero shift moves nothing"
        );
    }
}
