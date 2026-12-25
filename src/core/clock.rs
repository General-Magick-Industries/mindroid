//! What a model is told about the time.

use chrono::{DateTime, Duration, FixedOffset, Utc};

/// The time `now`, and how long ago the conversation's last message was sent, as
/// a line for a system prompt. A model has no clock: without this a chat picked
/// up a day later reads as if it never paused.
///
/// `offset` is the person's own; without one the time is given in UTC, and the
/// model is told that theirs may differ.
#[must_use]
pub fn time_note(
    now: DateTime<Utc>,
    offset: Option<FixedOffset>,
    last_message_at: Option<DateTime<Utc>>,
) -> String {
    const FORMAT: &str = "%A, %-d %B %Y, %H:%M";
    let time = match offset {
        Some(offset) => format!("It is {}.", now.with_timezone(&offset).format(FORMAT)),
        None => format!(
            "It is {} UTC; you do not know what time it is where they are.",
            now.format(FORMAT)
        ),
    };
    let Some(at) = last_message_at else {
        return time;
    };
    let gap = now.signed_duration_since(at);
    let ago = if gap < Duration::minutes(1) {
        "moments ago".to_string()
    } else {
        format!("{} ago", humanize_gap(gap))
    };
    format!(
        "{time} The last message before this was {ago}. Both are exact: answer from them when \
         asked the time or how long it has been, without searching your memory. Let the gap \
         shape your reply where it matters, and do not bring it up otherwise."
    )
}

/// A coarse, human-readable elapsed time.
pub(crate) fn humanize_gap(gap: Duration) -> String {
    let mins = gap.num_minutes();
    if mins < 60 {
        format!("{} minute{}", mins.max(1), if mins == 1 { "" } else { "s" })
    } else if mins < 60 * 24 {
        let h = mins / 60;
        format!("{h} hour{}", if h == 1 { "" } else { "s" })
    } else {
        let d = mins / (60 * 24);
        format!("{d} day{}", if d == 1 { "" } else { "s" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(time: &str) -> DateTime<Utc> {
        time.parse().unwrap()
    }

    #[test]
    fn a_note_gives_their_time_and_the_gap() {
        let now = at("2026-12-24T19:30:00Z");
        let bangkok = FixedOffset::east_opt(7 * 3600);
        let note = time_note(now, bangkok, Some(at("2026-12-24T00:29:00Z")));
        assert!(note.starts_with("It is Friday, 25 December 2026, 02:30. "));
        assert!(note.contains("was 19 hours ago"), "{note}");
    }

    #[test]
    fn a_note_says_when_their_time_is_unknown() {
        let note = time_note(at("2026-12-24T19:30:00Z"), None, None);
        assert!(note.starts_with("It is Thursday, 24 December 2026, 19:30 UTC;"));
        assert!(!note.contains("last message"), "{note}");
    }

    #[test]
    fn a_message_just_sent_or_ahead_of_our_clock_was_moments_ago() {
        let now = at("2026-12-24T19:30:00Z");
        for last in [now, at("2026-12-24T19:31:00Z")] {
            assert!(time_note(now, None, Some(last)).contains("was moments ago"));
        }
    }
}
