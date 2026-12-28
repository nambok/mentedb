//! Write time provenance: where a memory came from, recorded once when it is
//! first written and never changed afterwards.
//!
//! A [`Provenance`] names the session the memory was written in, the kind of
//! source it came from (a chat turn, a file, an API call, an MCP tool, an
//! import, or another memory), an optional reference into that source (a file
//! path, a URL, a message id), the agent that wrote it, when it was written,
//! and, for a derived memory, the memories it was derived from. It can also say
//! whose word the memory is and how it was meant (see [`Speaker`] and
//! [`Status`]).
//!
//! The engine stamps it on the first write of an id and keeps the stored one
//! on every later write of the same id, so no update path can change it.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::types::{AgentId, MemoryId, Timestamp};

/// The kind of source a memory came from.
///
/// Stored as a lowercase string. A kind this build does not know (written by
/// a newer release) reads back as [`SourceKind::Other`] with its name kept,
/// so the record still decodes and the name round trips unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub enum SourceKind {
    /// A conversation turn (`process_turn`, an ingested chat).
    Chat,
    /// A document or file (chunked document ingestion).
    File,
    /// A direct API write (REST or gRPC store).
    Api,
    /// A tool call made through the Model Context Protocol.
    Mcp,
    /// An import of previously exported memories.
    Import,
    /// Made by the engine from other memories (extraction, consolidation,
    /// entity and community nodes, the user profile).
    Derived,
    /// The writer did not say.
    Unspecified,
    /// Any other kind, by name.
    Other(String),
}

impl SourceKind {
    /// The stored name of this kind.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Chat => "chat",
            Self::File => "file",
            Self::Api => "api",
            Self::Mcp => "mcp",
            Self::Import => "import",
            Self::Derived => "derived",
            Self::Unspecified => "unspecified",
            Self::Other(s) => s,
        }
    }

    /// Parse a stored name. Case and surrounding space are ignored; an
    /// unknown name becomes [`SourceKind::Other`]. An empty name is
    /// [`SourceKind::Unspecified`].
    pub fn parse(s: &str) -> Self {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "chat" => Self::Chat,
            "file" => Self::File,
            "api" => Self::Api,
            "mcp" => Self::Mcp,
            "import" => Self::Import,
            "derived" => Self::Derived,
            "" | "unspecified" => Self::Unspecified,
            _ => Self::Other(lower),
        }
    }
}

impl From<String> for SourceKind {
    fn from(s: String) -> Self {
        Self::parse(&s)
    }
}

impl From<SourceKind> for String {
    fn from(k: SourceKind) -> Self {
        k.as_str().to_string()
    }
}

impl fmt::Display for SourceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for SourceKind {
    type Err = std::convert::Infallible;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self::parse(s))
    }
}

/// Whose word a memory is.
///
/// Stored as a lowercase string, like [`SourceKind`]: a name this build does
/// not know is kept and written back unchanged, and counts as not known.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub enum Speaker {
    /// The user said it, or clearly agreed to it.
    User,
    /// Only the assistant said it.
    Assistant,
    /// Someone else said, thinks or wants it, and it was passed on.
    Other,
    /// A name from a later release.
    Unknown(String),
}

/// How a memory was meant when it was said.
///
/// Stored as a lowercase string; an unknown name is kept, as for [`Speaker`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub enum Status {
    /// Said as true, or decided or agreed to.
    Stated,
    /// Meant for later, not done when it was said.
    Planned,
    /// Proposed, and not agreed to.
    Suggested,
    /// Someone else's words or view, passed on.
    Quoted,
    /// Proposed or considered, and turned down.
    Rejected,
    /// A name from a later release.
    Unknown(String),
}

/// The string forms of an enum whose last variant keeps unknown names.
macro_rules! by_name {
    ($t:ident: $($v:ident = $n:literal),+) => {
        impl $t {
            /// The stored name.
            pub fn as_str(&self) -> &str {
                match self {
                    $(Self::$v => $n,)+
                    Self::Unknown(s) => s,
                }
            }

            /// Read a name, ignoring case and surrounding space. None for a
            /// name that is empty or not known: an origin is never guessed.
            pub fn parse(s: &str) -> Option<Self> {
                match s.trim().to_ascii_lowercase().as_str() {
                    $($n => Some(Self::$v),)+
                    _ => None,
                }
            }
        }

        impl From<String> for $t {
            fn from(s: String) -> Self {
                Self::parse(&s).unwrap_or(Self::Unknown(s))
            }
        }

        impl From<$t> for String {
            fn from(v: $t) -> Self {
                v.as_str().to_string()
            }
        }
    };
}

pub(crate) use by_name;

by_name!(Speaker: User = "user", Assistant = "assistant", Other = "other");
by_name!(Status: Stated = "stated", Planned = "planned", Suggested = "suggested",
    Quoted = "quoted", Rejected = "rejected");

/// Where a memory came from, recorded when it is first written.
///
/// Optional fields are left out of the stored record when unset, so a record
/// carries only what its writer knew.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    /// The session the memory was written in, if the writer named one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// The kind of source it came from.
    pub source: SourceKind,
    /// A reference into the source: a file path, a URL, a message id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_ref: Option<String>,
    /// The agent that wrote it. Usually the owning agent; differs when one
    /// agent writes on behalf of another.
    pub written_by: AgentId,
    /// When it was first written, microseconds since the Unix epoch. Set by
    /// the writer's clock, independent of `created_at`, which a caller may
    /// backdate (an import keeps the original creation time).
    pub written_at: Timestamp,
    /// For a derived memory, the memories it was made from.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derived_from: Vec<MemoryId>,
    /// Place of a conversation turn within its session, counted from zero.
    /// Assigned by the engine when the writer leaves it unset. None outside a
    /// session, and for turns stored before positions existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<u64>,
    /// Whose word it is. None when the writer did not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub said_by: Option<Speaker>,
    /// How it was meant. None when the writer did not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<Status>,
}

fn now_micros() -> Timestamp {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

impl Provenance {
    /// A provenance for a memory written now by `written_by` from `source`.
    pub fn new(source: SourceKind, written_by: AgentId) -> Self {
        Self {
            session_id: None,
            source,
            source_ref: None,
            written_by,
            written_at: now_micros(),
            derived_from: Vec::new(),
            position: None,
            said_by: None,
            status: None,
        }
    }

    /// Say whose word the memory is and how it was meant (builder style).
    pub fn with_origin(mut self, said_by: Option<Speaker>, status: Option<Status>) -> Self {
        self.said_by = said_by;
        self.status = status;
        self
    }

    /// Whose word the memory is, for the model that reads it, when it is not
    /// the user's. None when the user said it, or nobody recorded who did.
    pub fn origin_note(&self) -> Option<&'static str> {
        match (&self.said_by, &self.status) {
            (Some(Speaker::Assistant), _) => Some("said by the assistant"),
            (Some(Speaker::Other), _) | (None, Some(Status::Quoted)) => {
                Some("said by someone else")
            }
            _ => None,
        }
    }

    /// Whether the memory counts as so: the user said it as true, or nothing
    /// recorded says otherwise. A plan, a suggestion, something turned down and
    /// anyone else's word are not.
    pub fn is_settled(&self) -> bool {
        !matches!(self.said_by, Some(Speaker::Assistant | Speaker::Other))
            && !matches!(
                self.status,
                Some(Status::Planned | Status::Suggested | Status::Quoted | Status::Rejected)
            )
    }

    /// The origin all of `sources` share, for a memory made from them: unset
    /// where they differ or one does not say.
    pub fn shared_origin<'a>(
        sources: impl IntoIterator<Item = Option<&'a Provenance>>,
    ) -> (Option<Speaker>, Option<Status>) {
        let mut origins = sources
            .into_iter()
            .map(|p| p.map_or((None, None), |p| (p.said_by.clone(), p.status.clone())));
        let Some(first) = origins.next() else {
            return (None, None);
        };
        origins.fold(first, |shared, o| {
            (
                shared.0.filter(|s| Some(s) == o.0.as_ref()),
                shared.1.filter(|s| Some(s) == o.1.as_ref()),
            )
        })
    }

    /// How much a memory settles: 2 for what was said as true, turned down, or
    /// of unknown status, 1 for a plan, 0 for a suggestion or someone else's
    /// view.
    pub(crate) fn firmness(&self) -> u8 {
        match (&self.said_by, &self.status) {
            (_, Some(Status::Rejected)) => 2,
            (Some(Speaker::Other), _) | (_, Some(Status::Quoted | Status::Suggested)) => 0,
            (_, Some(Status::Planned)) => 1,
            _ => 2,
        }
    }

    /// Set the session (builder style). An empty id leaves it unset.
    pub fn with_session(mut self, session_id: impl Into<String>) -> Self {
        let s = session_id.into();
        self.session_id = if s.is_empty() { None } else { Some(s) };
        self
    }

    /// Set the place within the session (builder style).
    pub fn with_position(mut self, position: u64) -> Self {
        self.position = Some(position);
        self
    }

    /// Set the source reference (builder style). An empty reference leaves
    /// it unset.
    pub fn with_source_ref(mut self, source_ref: impl Into<String>) -> Self {
        let s = source_ref.into();
        self.source_ref = if s.is_empty() { None } else { Some(s) };
        self
    }

    /// A provenance for a memory derived now by `written_by` from `origins`:
    /// source [`SourceKind::Derived`], the origin ids, and the session the
    /// origins share. `origin_sessions` holds each origin's session (None for
    /// an origin with no session or no provenance); the session is inherited
    /// only when every origin has the same one.
    pub fn derived<'a>(
        written_by: AgentId,
        origins: &[MemoryId],
        origin_sessions: impl IntoIterator<Item = Option<&'a str>>,
    ) -> Self {
        let mut p = Self::new(SourceKind::Derived, written_by);
        let mut ids: Vec<MemoryId> = Vec::with_capacity(origins.len());
        for id in origins {
            if !ids.contains(id) {
                ids.push(*id);
            }
        }
        p.derived_from = ids;
        p.session_id = shared_session(origin_sessions);
        p
    }

    /// True for a memory the engine derived from other memories.
    pub fn is_derived(&self) -> bool {
        self.source == SourceKind::Derived
    }
}

/// The session every item names, or None when any item has none, two items
/// differ, or there are no items.
fn shared_session<'a>(sessions: impl IntoIterator<Item = Option<&'a str>>) -> Option<String> {
    let mut shared: Option<&str> = None;
    let mut any = false;
    for s in sessions {
        any = true;
        let s = s?;
        match shared {
            None => shared = Some(s),
            Some(prev) if prev == s => {}
            Some(_) => return None,
        }
    }
    if any {
        shared.map(str::to_string)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_kind_round_trips_known_and_unknown_names() {
        for k in [
            SourceKind::Chat,
            SourceKind::File,
            SourceKind::Api,
            SourceKind::Mcp,
            SourceKind::Import,
            SourceKind::Derived,
            SourceKind::Unspecified,
        ] {
            let json = serde_json::to_string(&k).unwrap();
            assert_eq!(json, format!("\"{}\"", k.as_str()));
            assert_eq!(serde_json::from_str::<SourceKind>(&json).unwrap(), k);
        }
        // A kind from a newer release still decodes, and keeps its name.
        let k: SourceKind = serde_json::from_str("\"webhook\"").unwrap();
        assert_eq!(k, SourceKind::Other("webhook".into()));
        assert_eq!(serde_json::to_string(&k).unwrap(), "\"webhook\"");
        assert_eq!(SourceKind::parse(" Chat "), SourceKind::Chat);
        assert_eq!(SourceKind::parse(""), SourceKind::Unspecified);
    }

    #[test]
    fn origin_names_round_trip_and_unknown_ones_are_kept_but_never_guessed() {
        let p = Provenance::new(SourceKind::Chat, AgentId::nil())
            .with_origin(Speaker::parse(" Assistant "), Status::parse("suggested"));
        let v = serde_json::to_value(&p).unwrap();
        assert_eq!(v["said_by"], "assistant");
        assert_eq!(v["status"], "suggested");
        assert_eq!(serde_json::from_value::<Provenance>(v).unwrap(), p);

        assert_eq!(Speaker::parse("the team"), None);
        assert_eq!(Status::parse(""), None);
        let later = r#"{"source":"chat","written_by":"00000000-0000-0000-0000-000000000000",
            "written_at":1,"said_by":"tool","status":"measured"}"#;
        let p: Provenance = serde_json::from_str(later).unwrap();
        assert_eq!(p.origin_note(), None, "an unknown name warns of nothing");
        assert!(p.is_settled());
        assert_eq!(serde_json::to_value(&p).unwrap()["said_by"], "tool");
    }

    #[test]
    fn unset_fields_are_left_out_of_the_record() {
        let p = Provenance::new(SourceKind::Api, AgentId::nil());
        let v = serde_json::to_value(&p).unwrap();
        let obj = v.as_object().unwrap();
        assert!(!obj.contains_key("session_id"));
        assert!(!obj.contains_key("source_ref"));
        assert!(!obj.contains_key("derived_from"));
        assert!(!obj.contains_key("said_by"));
        assert!(!obj.contains_key("status"));
        let back: Provenance = serde_json::from_value(v).unwrap();
        assert_eq!(back, p);
    }

    #[test]
    fn derived_inherits_only_a_session_every_origin_shares() {
        let a = MemoryId::new();
        let b = MemoryId::new();
        let p = Provenance::derived(AgentId::nil(), &[a, b, a], [Some("s1"), Some("s1")]);
        assert_eq!(p.source, SourceKind::Derived);
        assert_eq!(p.derived_from, vec![a, b], "origins are deduplicated");
        assert_eq!(p.session_id.as_deref(), Some("s1"));

        let mixed = Provenance::derived(AgentId::nil(), &[a, b], [Some("s1"), Some("s2")]);
        assert_eq!(mixed.session_id, None);
        let partial = Provenance::derived(AgentId::nil(), &[a, b], [Some("s1"), None]);
        assert_eq!(partial.session_id, None);
        let none = Provenance::derived(AgentId::nil(), &[], std::iter::empty());
        assert_eq!(none.session_id, None);
    }
}
