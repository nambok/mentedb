//! Something to do later: "when the release is out, remind me to rotate the
//! key".
//!
//! An intention is a memory with an [`Intention`] beside its text. The text
//! says what to do; the intention says when, and what has become of it. It
//! comes up when its time has come or when its moment does (the memory's
//! `situations`), and goes quiet once it is done, cancelled or expired.
//!
//! Being shown is not being done: a reminder that was shown stays open until
//! someone says what happened.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::types::Timestamp;

/// Tag the engine keeps on every memory with an intention.
pub const INTENTION_TAG: &str = "intention";
/// Tag the engine keeps on those that are still open.
pub const OPEN_INTENTION_TAG: &str = "intention:open";

/// How long after its time an intention that names no end still comes up.
pub const KEPT_AFTER_DUE: Timestamp = 30 * 86_400 * 1_000_000;

/// The hour a day given without a time stands for, in UTC.
const HOUR_OF_A_BARE_DAY: u64 = 9;

/// What has become of an intention.
///
/// Stored by its lowercase name. A state this build does not know reads as
/// [`IntentionState::Expired`], so it stays quiet instead of failing to load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IntentionState {
    /// Its time or moment has not been seen yet.
    Waiting,
    /// It came up. Nobody has said that it was done.
    Shown,
    /// It was given another time or moment, which has not been seen yet.
    Moved,
    /// Someone said that it was done.
    Done,
    /// Someone said that it is not wanted any more.
    Cancelled,
    /// Its end passed while it was open.
    #[serde(other)]
    Expired,
}

impl IntentionState {
    /// The stored name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Waiting => "waiting",
            Self::Shown => "shown",
            Self::Moved => "moved",
            Self::Done => "done",
            Self::Cancelled => "cancelled",
            Self::Expired => "expired",
        }
    }

    /// Parse a state name (case insensitive). None for one that does not exist.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_lowercase().as_str() {
            "waiting" => Self::Waiting,
            "shown" => Self::Shown,
            "moved" => Self::Moved,
            "done" => Self::Done,
            "cancelled" | "canceled" => Self::Cancelled,
            "expired" => Self::Expired,
            _ => return None,
        })
    }

    /// Whether it still has to be done.
    pub fn is_open(self) -> bool {
        matches!(self, Self::Waiting | Self::Shown | Self::Moved)
    }
}

impl fmt::Display for IntentionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// When something is to be done, and what has become of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Intention {
    /// The last state written. Use [`Intention::state_at`] to read it, which
    /// knows when the time for it has passed.
    pub state: IntentionState,
    /// The moment it is for, in words: "the release is out".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<String>,
    /// The time from which it comes up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub due: Option<Timestamp>,
    /// The time after which it no longer matters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires: Option<Timestamp>,
    /// How often it was shown.
    #[serde(default)]
    pub shown_count: u32,
    /// When it was last shown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_shown: Option<Timestamp>,
    /// When it was last marked done, cancelled, moved or open again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changed_at: Option<Timestamp>,
}

impl Default for Intention {
    fn default() -> Self {
        Self {
            state: IntentionState::Waiting,
            when: None,
            due: None,
            expires: None,
            shown_count: 0,
            last_shown: None,
            changed_at: None,
        }
    }
}

impl Intention {
    /// Something to do at a moment told in words.
    pub fn when(moment: impl Into<String>) -> Self {
        Self {
            when: Some(moment.into()),
            ..Self::default()
        }
    }

    /// Something to do from a time on.
    pub fn due(at: Timestamp) -> Self {
        Self {
            due: Some(at),
            ..Self::default()
        }
    }

    /// Something to do at a moment, from a time on, or whichever comes first.
    /// None when neither is given, which makes a memory an ordinary one.
    pub fn for_moment_or_time(
        when: Option<String>,
        due: Option<Timestamp>,
        expires: Option<Timestamp>,
    ) -> Option<Self> {
        let when = when.filter(|w| !w.trim().is_empty());
        (when.is_some() || due.is_some()).then(|| Self {
            when,
            due,
            expires,
            ..Self::default()
        })
    }

    /// The time after which it no longer matters: the one given, else
    /// [`KEPT_AFTER_DUE`] after it was due. None when it is for a moment only.
    pub fn ends(&self) -> Option<Timestamp> {
        self.expires
            .or_else(|| self.due.map(|d| d.saturating_add(KEPT_AFTER_DUE)))
    }

    /// Its state at `now`.
    pub fn state_at(&self, now: Timestamp) -> IntentionState {
        if self.state.is_open() && self.ends().is_some_and(|end| end <= now) {
            IntentionState::Expired
        } else {
            self.state
        }
    }

    /// Whether it still has to be done at `now`.
    pub fn is_open_at(&self, now: Timestamp) -> bool {
        self.state_at(now).is_open()
    }

    /// Whether it is open and its time has come.
    pub fn is_due_at(&self, now: Timestamp) -> bool {
        self.is_open_at(now) && self.due.is_some_and(|due| due <= now)
    }

    /// The same after `change`, made at `now`.
    pub fn after(&self, change: &IntentionChange, now: Timestamp) -> Self {
        let mut next = self.clone();
        next.changed_at = Some(now);
        match change {
            IntentionChange::Done => next.state = IntentionState::Done,
            IntentionChange::Cancelled => next.state = IntentionState::Cancelled,
            IntentionChange::Waiting => {
                next.state = IntentionState::Waiting;
                if next.ends().is_some_and(|end| end <= now) {
                    next.due = None;
                    next.expires = None;
                }
            }
            IntentionChange::Moved { when, due, .. } => {
                next.state = IntentionState::Moved;
                next.when = when.clone();
                next.due = *due;
                // An end set for the old time would cut the new one short.
                next.expires = None;
            }
        }
        next
    }
}

/// What someone said about an intention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntentionChange {
    /// It was done.
    Done,
    /// It is not wanted any more.
    Cancelled,
    /// It is open after all.
    Waiting,
    /// It is for another time or moment. This replaces both: what is not given
    /// here no longer holds.
    Moved {
        /// The new moment, in words.
        when: Option<String>,
        /// The new time.
        due: Option<Timestamp>,
        /// Messages someone might send at the new moment.
        situations: Vec<String>,
    },
}

impl IntentionChange {
    /// The change a caller names by a state: done, cancelled, waiting, or moved
    /// with a new moment or time.
    pub fn from_words(
        state: &str,
        when: Option<String>,
        due: Option<Timestamp>,
        situations: Vec<String>,
    ) -> Result<Self, &'static str> {
        let when = when.filter(|w| !w.trim().is_empty());
        match IntentionState::parse(state) {
            Some(IntentionState::Done) => Ok(Self::Done),
            Some(IntentionState::Cancelled) => Ok(Self::Cancelled),
            Some(IntentionState::Waiting) => Ok(Self::Waiting),
            Some(IntentionState::Moved) if when.is_none() && due.is_none() => {
                Err("moved needs the new 'when' or 'due'")
            }
            Some(IntentionState::Moved) => Ok(Self::Moved {
                when,
                due,
                situations,
            }),
            _ => Err("'state' must be done, cancelled, waiting or moved"),
        }
    }
}

/// A time as text, 2026-01-31T09:30:00Z.
pub fn time_text(at: Timestamp) -> String {
    let secs = at / 1_000_000;
    format!(
        "{}T{:02}:{:02}:{:02}Z",
        crate::memory::date_text(at),
        secs / 3_600 % 24,
        secs / 60 % 60,
        secs % 60
    )
}

/// Read a time: 2026-01-31T09:30:00Z, with an offset such as +02:00 in place
/// of Z, without seconds, or a bare day, which stands for 09:00 on it. UTC
/// unless an offset says otherwise.
pub fn parse_time(text: &str) -> Option<Timestamp> {
    let text = text.trim();
    let day = text.get(..10)?;
    let mut parts = day.split('-');
    let mut number = |len: usize| {
        parts
            .next()
            .filter(|p| p.len() == len && p.bytes().all(|b| b.is_ascii_digit()))?
            .parse::<i64>()
            .ok()
    };
    let (year, month, date) = (number(4)?, number(2)?, number(2)?);
    if parts.next().is_some() || year < 1970 || !(1..=12).contains(&month) || date < 1 {
        return None;
    }
    // A calendar date to days since the epoch (Howard Hinnant's algorithm).
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * ((month + 9) % 12) + 2) / 5 + date - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let midnight = days * 86_400;
    let at = |secs: i64| {
        u64::try_from(secs)
            .ok()
            .and_then(|s| s.checked_mul(1_000_000))
    };
    // The 31st of a month with 30 days would be read as another day.
    if at(midnight).map(crate::memory::date_text)? != day {
        return None;
    }

    let rest = &text[10..];
    if rest.is_empty() {
        return at(midnight + HOUR_OF_A_BARE_DAY as i64 * 3_600);
    }
    let rest = rest.strip_prefix(['T', 't', ' '])?;
    let split = rest.find(['Z', 'z', '+', '-']).unwrap_or(rest.len());
    let (clock, zone) = rest.split_at(split);
    let two = |s: Option<&str>, max: i64| {
        s.filter(|s| s.len() == 2)?
            .parse::<i64>()
            .ok()
            .filter(|n| (0..=max).contains(n))
    };
    let mut clock = clock.trim().split(':');
    let (hour, minute) = (two(clock.next(), 23)?, two(clock.next(), 59)?);
    let second = match clock.next() {
        None => 0,
        Some(s) => two(s.split('.').next(), 60)?,
    };
    if clock.next().is_some() {
        return None;
    }
    let offset = match zone.as_bytes().first() {
        None | Some(b'Z' | b'z') if zone.len() <= 1 => 0,
        Some(sign @ (b'+' | b'-')) => {
            let digits = zone[1..].replace(':', "");
            if !matches!(digits.len(), 2 | 4) {
                return None;
            }
            let hours = two(digits.get(..2), 14)?;
            let minutes = two(
                Some(digits.get(2..).filter(|m| !m.is_empty()).unwrap_or("00")),
                59,
            )?;
            (hours * 3_600 + minutes * 60) * if *sign == b'-' { -1 } else { 1 }
        }
        _ => return None,
    };
    at(midnight + hour * 3_600 + minute * 60 + second - offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: Timestamp = 86_400 * 1_000_000;

    #[test]
    fn an_open_intention_expires_by_itself_and_a_closed_one_stays_as_it_is() {
        let mut i = Intention::due(10 * DAY);
        assert!(!i.is_due_at(9 * DAY) && i.is_due_at(10 * DAY));
        assert_eq!(i.state_at(9 * DAY), IntentionState::Waiting);
        assert_eq!(i.state_at(41 * DAY), IntentionState::Expired);
        i.expires = Some(12 * DAY);
        assert!(i.is_due_at(11 * DAY) && !i.is_due_at(12 * DAY));
        i.state = IntentionState::Shown;
        assert!(i.is_due_at(11 * DAY), "shown is not done");
        for closed in [IntentionState::Done, IntentionState::Cancelled] {
            i.state = closed;
            assert!(!i.is_due_at(11 * DAY));
            assert_eq!(i.state_at(99 * DAY), closed);
        }
        assert_eq!(
            Intention::when("the release is out").state_at(9_999 * DAY),
            IntentionState::Waiting,
            "a moment has no end of its own"
        );
    }

    #[test]
    fn moving_replaces_both_the_time_and_the_moment() {
        let mut i = Intention::due(10 * DAY);
        i.when = Some("the release is out".into());
        i.expires = Some(11 * DAY);
        let moved = i.after(
            &IntentionChange::Moved {
                when: None,
                due: Some(20 * DAY),
                situations: Vec::new(),
            },
            9 * DAY,
        );
        assert_eq!(moved.state, IntentionState::Moved);
        assert_eq!((moved.when.as_deref(), moved.due), (None, Some(20 * DAY)));
        assert!(!moved.is_due_at(12 * DAY) && moved.is_due_at(21 * DAY));
        // Opened again long after its time, it does not expire at once.
        let again = moved.after(&IntentionChange::Waiting, 300 * DAY);
        assert_eq!(again.state_at(300 * DAY), IntentionState::Waiting);
    }

    #[test]
    fn an_unknown_state_loads_and_stays_quiet() {
        let i: Intention = serde_json::from_str(r#"{"state":"snoozed","due":1}"#).unwrap();
        assert_eq!(i.state, IntentionState::Expired);
        let json = serde_json::to_string(&Intention::when("x")).unwrap();
        assert_eq!(json, r#"{"state":"waiting","when":"x","shown_count":0}"#);
    }

    #[test]
    fn times_are_read_and_written() {
        for (text, back) in [
            ("2026-12-24T09:30:00Z", "2026-12-24T09:30:00Z"),
            ("2026-12-24T09:30", "2026-12-24T09:30:00Z"),
            ("2026-12-24 09:30:05.25Z", "2026-12-24T09:30:05Z"),
            ("2026-12-24T22:00:00-05:00", "2026-12-25T03:00:00Z"),
            ("2026-03-01T01:00:00+0530", "2026-02-28T19:30:00Z"),
            ("2028-02-29", "2028-02-29T09:00:00Z"),
        ] {
            assert_eq!(
                parse_time(text).map(time_text).as_deref(),
                Some(back),
                "{text}"
            );
        }
        for bad in [
            "",
            "tomorrow",
            "2026-13-01",
            "2026-02-30",
            "2026-1-1",
            "2026-12-24T25:00",
            "2026-12-24T09",
            "2026-12-24X09:00",
            "2026-12-24T09:00+9",
            "24/12/2026",
            "2026-12-é4",
            "2026-12-24T09:00:00Zulu",
        ] {
            assert_eq!(parse_time(bad), None, "{bad}");
        }
    }
}
