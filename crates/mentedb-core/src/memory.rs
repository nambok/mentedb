//! MemoryNode: the fundamental unit of storage in MenteDB.

use serde::{Deserialize, Serialize};

use crate::change::Change;
use crate::error::{MenteError, MenteResult};
use crate::forgotten::Forgotten;
use crate::intention::Intention;
use crate::passages::Passages;
use crate::provenance::{Provenance, SourceKind, Speaker, Status};
use crate::types::*;
use crate::types::{AgentId, MemoryId, SpaceId, UserId};
use crate::use_links::UseLinks;

/// Default `user_id` for memories deserialized from data written before the
/// `user_id` axis existed: the nil (shared/global) user. This must be an
/// explicit function, not `#[serde(default)]`, because `UserId::default()`
/// mints a fresh random id, which would make old memories look owned by a
/// random user instead of shared.
fn default_user_id() -> UserId {
    UserId::nil()
}

/// The type classification of a memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryType {
    /// A specific event or interaction.
    Episodic,
    /// A general fact or concept.
    Semantic,
    /// A learned skill or procedure.
    Procedural,
    /// What NOT to do: learned from failures.
    AntiPattern,
    /// A pre-computed reasoning chain or decision template.
    Reasoning,
    /// A correction record: "was X, actually Y because Z".
    Correction,
}

/// A memory node: the atomic unit of knowledge in MenteDB.
///
/// Combines vector embeddings, graph connections, temporal properties,
/// and flexible attributes in a single primitive.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryNode {
    /// Unique identifier.
    pub id: MemoryId,
    /// The agent that owns this memory.
    pub agent_id: AgentId,
    /// The end user that owns this memory (orthogonal to `agent_id`).
    ///
    /// A memory belongs to both a user and an agent; a scoped query sees it
    /// only when it is visible on both axes. Defaults to the nil (shared)
    /// user, both for `new()` and for data written before this field existed.
    #[serde(default = "default_user_id")]
    pub user_id: UserId,
    /// Memory type classification.
    pub memory_type: MemoryType,
    /// Embedding vector for semantic similarity search.
    pub embedding: Embedding,
    /// Human-readable content.
    pub content: String,
    /// When this memory was created.
    pub created_at: Timestamp,
    /// When this memory was last accessed.
    pub accessed_at: Timestamp,
    /// How many times this memory has been accessed.
    pub access_count: u32,
    /// Current salience score (decays over time).
    pub salience: Salience,
    /// Confidence in this memory's accuracy.
    pub confidence: Confidence,
    /// The memory space this belongs to.
    pub space_id: SpaceId,
    /// Flexible key-value attributes.
    pub attributes: std::collections::HashMap<String, AttributeValue>,
    /// Tags for bitmap indexing.
    pub tags: Vec<String>,
    /// When this fact became true in the real world.
    /// None means valid since creation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<Timestamp>,
    /// When this fact stopped being true.
    /// None means still valid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<Timestamp>,
    /// Optional retrieval context, prepended to the content when the memory is
    /// indexed (BM25) and embedded, but NOT stored as part of the content the
    /// caller reads back. This is the contextual-retrieval hook: a short
    /// situating blurb the caller generates (for example "From a thread about the
    /// billing migration") that makes an otherwise-ambiguous memory findable by
    /// terms it never literally contains. None indexes the content as-is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    /// Where this memory came from, recorded when it was first written and
    /// kept unchanged by every later write of the same id (see
    /// [`Provenance`]). None for a memory written before provenance existed:
    /// those records decode as they are, and a later write does not invent
    /// an origin for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
    /// When what this memory describes happened or took effect, if that
    /// differs from when it was stored. Orders versions of a fact, so a late
    /// import of an old value never replaces a newer one. It does not hide
    /// the memory: only `valid_from` and `valid_until` do.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_time: Option<Timestamp>,
    /// Vectors of the parts of a long text. The engine makes and maintains
    /// them; leave None when building a memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passages: Option<Passages>,
    /// When this memory would matter, in a few short texts written by whoever
    /// stores it: best three to five messages someone might send at such a
    /// moment, like "we need a currency field on invoices this sprint". Each is embedded on its own, so a rule comes up in the situations
    /// it is for even when they share no words with it. They are never part of
    /// the content.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub situations: Vec<String>,
    /// Vectors of `situations`. The engine makes and maintains them; leave
    /// None when building a memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub situation_vectors: Option<Passages>,
    /// Which memories this one is used with. The engine learns it from replies
    /// (see [`UseLinks`]); leave None when building a memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_links: Option<UseLinks>,
    /// Set when this memory is something to do later: when, and what has
    /// become of it (see [`Intention`]). The content says what to do.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intention: Option<Intention>,
    /// What happened to this memory since it was stored, oldest first (see
    /// [`Change`]). The engine writes it; leave it empty when building a
    /// memory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changes: Vec<Change>,
    /// On a conversation turn: what is no longer to be taken from it, because
    /// its owner asked to have it forgotten (see [`Forgotten`]). The engine
    /// writes it; leave it empty when building a memory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forgotten: Vec<Forgotten>,
}

impl MemoryNode {
    /// Create a new memory node with the given content and embedding.
    pub fn new(
        agent_id: AgentId,
        memory_type: MemoryType,
        content: String,
        embedding: Embedding,
    ) -> Self {
        let now = now_micros();

        Self {
            id: MemoryId::new(),
            agent_id,
            user_id: UserId::nil(),
            memory_type,
            embedding,
            content,
            created_at: now,
            accessed_at: now,
            access_count: 0,
            salience: 1.0,
            confidence: 1.0,
            space_id: SpaceId::nil(),
            attributes: std::collections::HashMap::new(),
            tags: Vec::new(),
            valid_from: None,
            valid_until: None,
            context: None,
            provenance: None,
            event_time: None,
            passages: None,
            situations: Vec::new(),
            situation_vectors: None,
            use_links: None,
            intention: None,
            changes: Vec::new(),
            forgotten: Vec::new(),
        }
    }

    /// Say when this memory would matter (builder style). See
    /// [`MemoryNode::situations`].
    pub fn with_situations<S: Into<String>>(
        mut self,
        situations: impl IntoIterator<Item = S>,
    ) -> Self {
        self.situations = situations.into_iter().map(Into::into).collect();
        self
    }

    /// Make this something to do later (builder style). See
    /// [`MemoryNode::intention`].
    pub fn with_intention(mut self, intention: Intention) -> Self {
        self.intention = Some(intention);
        self
    }

    /// Whether this memory is a record of its own that the engine never merges
    /// with, replaces by or takes for another on its own: a conversation turn,
    /// or something to do later, which ends when someone says so.
    pub fn stands_alone(&self) -> bool {
        self.is_raw_turn() || self.intention.is_some()
    }

    /// Fingerprint of what a reader is told by this memory: its text, whose
    /// word it is, and for something to do later its state and time. It
    /// changes when any of these do, and stays the same across releases.
    pub fn version(&self, now: Timestamp) -> String {
        let mut text = format!(
            "{}\0{}",
            self.content,
            self.origin_note().unwrap_or_default()
        );
        if let Some(i) = &self.intention {
            let state = i.state_at(now);
            let state = if state.is_open() {
                "open"
            } else {
                state.as_str()
            };
            text += &format!(
                "\0{state}\0{}\0{}",
                i.when.as_deref().unwrap_or_default(),
                i.due.unwrap_or(0)
            );
        }
        format!("{:016x}", crate::passages::fingerprint(&text))
    }

    /// The situations as one text, which their vectors are kept for.
    pub fn situation_text(&self) -> String {
        self.situations.join("\n")
    }

    /// Set when what this memory describes happened (builder style). See
    /// [`MemoryNode::event_time`].
    pub fn with_event_time(mut self, event_time: Timestamp) -> Self {
        self.event_time = Some(event_time);
        self
    }

    /// The time that orders this memory among versions of the same fact: its
    /// event time, else the start of its validity, else its creation.
    pub fn effective_time(&self) -> Timestamp {
        self.event_time
            .or(self.valid_from)
            .unwrap_or(self.created_at)
    }

    /// The earliest time this memory says anything about: the start of its
    /// validity, else the earlier of its creation and its event time.
    pub fn start_time(&self) -> Timestamp {
        self.valid_from.unwrap_or_else(|| {
            self.event_time
                .map_or(self.created_at, |t| t.min(self.created_at))
        })
    }

    /// When this memory stopped being current because `newer` replaced it:
    /// `now`, unless either names an event time, in which case the time
    /// `newer` took effect, never before this memory's own start.
    pub fn replaced_at(&self, newer: &MemoryNode, now: Timestamp) -> Timestamp {
        if self.event_time.is_none() && newer.event_time.is_none() {
            return now;
        }
        newer.effective_time().max(self.start_time())
    }

    /// True for a conversation turn kept as it was said: an episodic memory
    /// from a chat, or one tagged as a turn before provenance existed. Turns
    /// are the source other memories are made from, so the engine never
    /// merges, supersedes or archives them on its own.
    pub fn is_raw_turn(&self) -> bool {
        self.memory_type == MemoryType::Episodic
            && (self
                .provenance
                .as_ref()
                .is_some_and(|p| p.source == SourceKind::Chat)
                || self
                    .tags
                    .iter()
                    .any(|t| t == "turn" || t == "conversation-turn"))
    }

    /// Set the owning end user, returning the node (builder style).
    ///
    /// Parallels the `agent_id` constructor argument on the orthogonal user
    /// axis. Leave unset (nil) for shared/global memories.
    pub fn with_user_id(mut self, user_id: UserId) -> Self {
        self.user_id = user_id;
        self
    }

    /// Attach the memory's provenance (builder style). Takes effect on the
    /// first write of this id only; see [`MemoryNode::provenance`].
    pub fn with_provenance(mut self, provenance: Provenance) -> Self {
        self.provenance = Some(provenance);
        self
    }

    /// Whose word this memory is, when it is not the user's (see
    /// [`Provenance::origin_note`]). None for a kept conversation turn, whose
    /// text already names the speaker.
    pub fn origin_note(&self) -> Option<&'static str> {
        if self.is_raw_turn() {
            return None;
        }
        self.provenance.as_ref()?.origin_note()
    }

    /// Whether this memory counts as so (see [`Provenance::is_settled`]).
    pub fn is_settled(&self) -> bool {
        self.provenance.as_ref().is_none_or(Provenance::is_settled)
    }

    /// Whether the two are the same kind of word: both settled, or said by the
    /// same speaker and meant the same way. Only then may one text stand for
    /// both.
    pub fn same_origin(&self, other: &MemoryNode) -> bool {
        self.has_origin_of(other.provenance.as_ref())
    }

    /// [`Self::same_origin`] for a memory that is not built yet.
    pub fn has_origin_of(&self, other: Option<&Provenance>) -> bool {
        let origin = |p: Option<&Provenance>| p.map(|p| (p.said_by.clone(), p.status.clone()));
        self.is_settled() && other.is_none_or(Provenance::is_settled)
            || origin(self.provenance.as_ref()) == origin(other)
    }

    /// Whether this memory may retire or absorb `older`. A suggestion or
    /// someone else's view never replaces what the user said or plans, and a
    /// plan never replaces what is so today. What the user turned down stays
    /// turned down until the user says otherwise, whatever the assistant says.
    pub fn may_replace(&self, older: &MemoryNode) -> bool {
        let from = |n: &MemoryNode| n.provenance.as_ref().and_then(|p| p.said_by.clone());
        let turned_down = older
            .provenance
            .as_ref()
            .is_some_and(|p| p.status == Some(Status::Rejected));
        let assistant = Some(Speaker::Assistant);
        if turned_down && from(self) == assistant && from(older) != assistant {
            return false;
        }
        let firmness = |n: &MemoryNode| n.provenance.as_ref().map_or(2, Provenance::firmness);
        firmness(self) >= firmness(older)
    }

    /// The date this memory speaks of, as 2026-01-31 (UTC). See
    /// [`MemoryNode::effective_time`].
    pub fn date(&self) -> String {
        date_text(self.effective_time())
    }

    /// The session this memory was written in, if its provenance names one.
    pub fn session_id(&self) -> Option<&str> {
        self.provenance.as_ref()?.session_id.as_deref()
    }

    /// Attach retrieval context (builder style). See [`MemoryNode::context`].
    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        let ctx = context.into();
        self.context = if ctx.is_empty() { None } else { Some(ctx) };
        self
    }

    /// The text to index and embed: the context (when present) prefixed to the
    /// content, and the moment something is to be done after it, so retrieval matches on all while the stored `content` stays
    /// exactly what the caller wrote.
    pub fn indexed_text(&self) -> std::borrow::Cow<'_, str> {
        let context = self.context.as_deref().filter(|c| !c.is_empty());
        let when = self.intention.as_ref().and_then(|i| i.when.as_deref());
        match (context, when) {
            (None, None) => std::borrow::Cow::Borrowed(&self.content),
            (context, when) => {
                let parts = [context, Some(self.content.as_str()), when];
                std::borrow::Cow::Owned(parts.into_iter().flatten().collect::<Vec<_>>().join("\n"))
            }
        }
    }
}

impl MemoryNode {
    /// Returns true if this memory is temporally valid at the given timestamp.
    pub fn is_valid_at(&self, at: Timestamp) -> bool {
        let from = self.valid_from.unwrap_or(0);
        match self.valid_until {
            Some(until) => at >= from && at < until,
            None => at >= from,
        }
    }

    /// Mark this memory as no longer valid.
    pub fn invalidate(&mut self, at: Timestamp) {
        self.valid_until = Some(at);
    }

    /// Whether this memory no longer holds: it was closed, or the time it was
    /// good for is over. One that ends later still holds, and can be replaced
    /// before that.
    pub fn is_invalidated(&self) -> bool {
        self.valid_until.is_some_and(|until| until <= now_micros())
    }

    /// Whether this one holds for a time and `other` for good. "No deploys
    /// today" does not undo "deploys go out on Friday": once it is over the
    /// other holds as before.
    pub fn only_pauses(&self, other: &MemoryNode) -> bool {
        self.has_an_end() && !other.has_an_end()
    }

    /// Whether this memory has an end, passed or to come. Merged into one
    /// without, it would hold forever, so such memories are left as they are.
    pub fn has_an_end(&self) -> bool {
        self.valid_until.is_some()
    }
}

fn now_micros() -> Timestamp {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

/// The UTC day of a timestamp, as 2026-01-31.
pub fn date_text(at: Timestamp) -> String {
    // Days since the epoch to a calendar date (Howard Hinnant's algorithm).
    let z = (at / 86_400_000_000) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// Refuse a vector that would poison every comparison made with it: one with
/// NaN or infinite values, or so large that its length is infinite.
pub fn check_vector(v: &[f32]) -> MenteResult<()> {
    if v.iter().map(|x| x * x).sum::<f32>().is_finite() {
        Ok(())
    } else {
        Err(MenteError::InvalidEmbedding)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AgentId, UserId};

    #[test]
    fn context_prefixes_indexed_text_but_not_content() {
        let n = MemoryNode::new(
            AgentId::new(),
            MemoryType::Semantic,
            "the migration plan".to_string(),
            vec![1.0],
        )
        .with_context("From a thread about billing");
        // The stored content the caller reads back is untouched.
        assert_eq!(n.content, "the migration plan");
        // What gets indexed/embedded carries the context prefix.
        assert_eq!(
            n.indexed_text(),
            "From a thread about billing\nthe migration plan"
        );

        // No context (and empty context) indexes the content as-is.
        let plain = MemoryNode::new(
            AgentId::new(),
            MemoryType::Semantic,
            "x".to_string(),
            vec![1.0],
        );
        assert_eq!(plain.indexed_text(), "x");
        assert_eq!(plain.context, None);
        assert_eq!(plain.with_context("").context, None);
    }

    fn said(by: &str, status: &str) -> MemoryNode {
        let p = Provenance::new(SourceKind::Derived, AgentId::nil())
            .with_origin(Speaker::parse(by), Status::parse(status));
        MemoryNode::new(AgentId::nil(), MemoryType::Semantic, "x".into(), vec![1.0])
            .with_provenance(p)
    }

    #[test]
    fn a_note_names_the_speaker_only_when_it_is_not_the_user() {
        for (by, status, note, settled) in [
            ("user", "stated", None, true),
            ("user", "", None, true),
            ("", "stated", None, true),
            ("", "", None, true),
            ("user", "planned", None, false),
            ("user", "rejected", None, false),
            (
                "assistant",
                "suggested",
                Some("said by the assistant"),
                false,
            ),
            ("assistant", "", Some("said by the assistant"), false),
            ("other", "quoted", Some("said by someone else"), false),
            ("", "quoted", Some("said by someone else"), false),
        ] {
            let n = said(by, status);
            assert_eq!(n.origin_note(), note, "{by} {status}");
            assert_eq!(n.is_settled(), settled, "{by} {status}");
        }
        let old = MemoryNode::new(AgentId::nil(), MemoryType::Semantic, "x".into(), vec![1.0]);
        assert_eq!(old.origin_note(), None, "unknown is never guessed");
        assert!(old.same_origin(&said("user", "stated")));
        assert!(!old.same_origin(&said("user", "planned")));
        assert!(said("user", "planned").same_origin(&said("user", "planned")));
        assert!(!said("other", "quoted").same_origin(&said("assistant", "suggested")));
    }

    #[test]
    fn a_suggestion_never_replaces_what_was_said() {
        let (user, plan) = (said("user", "stated"), said("user", "planned"));
        let (idea, quote) = (said("assistant", "suggested"), said("other", "quoted"));
        let unknown = said("", "");
        for weak in [&idea, &quote] {
            for firm in [&user, &plan, &unknown] {
                assert!(!weak.may_replace(firm));
                assert!(firm.may_replace(weak));
            }
        }
        assert!(!plan.may_replace(&user));
        assert!(user.may_replace(&plan) && plan.may_replace(&plan));
        assert!(unknown.may_replace(&user) && user.may_replace(&unknown));
        let no = said("user", "rejected");
        assert!(no.may_replace(&user));
        for assistant in [
            said("assistant", "stated"),
            said("assistant", "rejected"),
            said("assistant", ""),
        ] {
            assert!(!assistant.may_replace(&no), "the user's no holds");
            assert!(
                assistant.may_replace(&user),
                "work it did can change a fact"
            );
        }
        assert!(
            user.may_replace(&no) && plan.may_replace(&plan),
            "a change of mind"
        );
    }

    #[test]
    fn dates_are_calendar_days() {
        for (secs, day) in [
            (0u64, "1970-01-01"),
            (951_782_400, "2000-02-29"),
            (1_770_000_000, "2026-02-02"),
            (1_798_675_200, "2026-12-31"),
        ] {
            assert_eq!(date_text(secs * 1_000_000), day);
        }
    }

    #[test]
    fn new_memory_has_no_temporal_bounds() {
        let node = MemoryNode::new(
            AgentId::new(),
            MemoryType::Semantic,
            "test".to_string(),
            vec![1.0],
        );
        assert_eq!(node.valid_from, None);
        assert_eq!(node.valid_until, None);
        assert!(!node.is_invalidated());
    }

    #[test]
    fn invalidate_memory() {
        let mut node = MemoryNode::new(
            AgentId::new(),
            MemoryType::Semantic,
            "Alice works at Acme".to_string(),
            vec![1.0],
        );
        assert!(node.is_valid_at(node.created_at));

        node.created_at -= 2_000_000;
        node.invalidate(node.created_at + 1_000_000);
        assert!(node.is_invalidated());
        assert!(node.is_valid_at(node.created_at));
        assert!(!node.is_valid_at(node.created_at + 1_000_000));
        // One that ends in an hour has an end and still holds.
        node.invalidate(now_micros() + 3_600_000_000);
        assert!(!node.is_invalidated() && node.has_an_end());
    }

    #[test]
    fn serde_backward_compatible() {
        let json = r#"{"id":"00000000-0000-0000-0000-000000000001","agent_id":"00000000-0000-0000-0000-000000000002","memory_type":"Semantic","embedding":[1.0],"content":"test","created_at":1000,"accessed_at":1000,"access_count":0,"salience":1.0,"confidence":1.0,"space_id":"00000000-0000-0000-0000-000000000000","attributes":{},"tags":[]}"#;
        let node: MemoryNode = serde_json::from_str(json).unwrap();
        assert_eq!(node.valid_from, None);
        assert_eq!(node.valid_until, None);
        assert!(node.is_valid_at(5000));
        // Data written before the user_id axis existed must deserialize as the
        // nil (shared) user, never a random one. A random default would make
        // legacy memories look privately owned and vanish from every scoped
        // query.
        assert!(
            node.user_id.is_nil(),
            "legacy memory (no user_id) must default to the nil user"
        );
    }

    #[test]
    fn with_user_id_sets_owner() {
        let user = UserId::new();
        let node = MemoryNode::new(
            AgentId::new(),
            MemoryType::Semantic,
            "test".to_string(),
            vec![1.0],
        )
        .with_user_id(user);
        assert_eq!(node.user_id, user);
    }
}

/// Flexible attribute values for memory metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AttributeValue {
    /// A string value.
    String(String),
    /// An integer value.
    Integer(i64),
    /// A floating-point value.
    Float(f64),
    /// A boolean value.
    Boolean(bool),
    /// Raw bytes.
    Bytes(Vec<u8>),
}
