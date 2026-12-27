//! Names that changed. A thing remembered under one name and asked about under
//! another is not found by either: the two share no word and often no meaning.
//! A memory that says something goes by another name now carries both.

use serde::{Deserialize, Deserializer, Serialize};

use crate::memory::{AttributeValue, MemoryNode};

/// The tag of memories that carry a change of name.
pub const RENAMED_TAG: &str = "renamed";
const OLD: &str = "old_name";
const NEW: &str = "new_name";

/// Fewer letters than this say nothing about what is meant.
const SHORTEST: usize = 3;
/// More than this is a sentence, not a name.
const LONGEST: usize = 80;

/// One thing that went by `old` and goes by `new` now.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Renamed {
    /// What it was called.
    pub old: String,
    /// What it is called now.
    pub new: String,
}

/// Reads what a model wrote. Anything but two names counts as not given: one
/// odd field must not cost the memories it came with.
pub fn as_written<'de, D: Deserializer<'de>>(from: D) -> Result<Option<Renamed>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Written {
        Names(Renamed),
        Other(serde::de::IgnoredAny),
    }
    Ok(match Written::deserialize(from)? {
        Written::Names(renamed) => Some(renamed),
        Written::Other(_) => None,
    })
}

impl Renamed {
    /// Both names trimmed, when they are names and differ.
    pub fn checked(&self) -> Option<Self> {
        let (old, new) = (self.old.trim(), self.new.trim());
        let name = |s: &str| (SHORTEST..=LONGEST).contains(&s.chars().count());
        let differ = old.to_lowercase() != new.to_lowercase();
        (name(old) && name(new) && differ).then(|| Self {
            old: old.to_string(),
            new: new.to_string(),
        })
    }

    /// Record it on the memory that says so. Does nothing when these are not
    /// two names.
    pub fn note_on(&self, node: &mut MemoryNode) {
        let Some(Self { old, new }) = self.checked() else {
            return;
        };
        node.attributes
            .insert(OLD.to_string(), AttributeValue::String(old));
        node.attributes
            .insert(NEW.to_string(), AttributeValue::String(new));
        if !node.tags.iter().any(|t| t == RENAMED_TAG) {
            node.tags.push(RENAMED_TAG.to_string());
        }
    }

    /// The change of name a memory carries.
    pub fn on(node: &MemoryNode) -> Option<Self> {
        let get = |key: &str| match node.attributes.get(key) {
            Some(AttributeValue::String(s)) => Some(s.clone()),
            _ => None,
        };
        Self {
            old: get(OLD)?,
            new: get(NEW)?,
        }
        .checked()
    }
}
