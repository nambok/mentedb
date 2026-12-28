//! What must not come back.
//!
//! Facts are drawn from conversations, and the conversation outlives the
//! fact: read again, it gives the same fact again. So when somebody asks to
//! have a fact forgotten, the turn that told it keeps a note of what is no
//! longer to be taken from it.

use serde::{Deserialize, Serialize};

use crate::types::Timestamp;

/// Something the owner of a conversation turn asked to have forgotten.
///
/// It is kept on the turn that told it and nowhere else, so it says nothing
/// that is not in that turn anyway, and it goes when the turn is erased.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Forgotten {
    /// What the forgotten memory said.
    pub text: String,
    /// When it was forgotten, microseconds since the Unix epoch.
    pub at: Timestamp,
}
