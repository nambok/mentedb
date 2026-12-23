//! Which memories are used together, learned from replies that drew on them.

use serde::{Deserialize, Serialize};

use crate::types::{MemoryId, Timestamp};

/// Most partners one memory remembers.
pub const MAX_PARTNERS: usize = 8;
/// Once a memory has been used this often its counts are halved, so an old
/// habit gives way to a new one and no count grows without end.
const HALVE_AT: u32 = 64;

/// How often a memory was used, and with which others.
///
/// Kept in the memory's record. A release that knows nothing of it ignores it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UseLinks {
    /// Replies that drew on this memory.
    pub uses: u32,
    /// The memories the same replies drew on.
    pub partners: Vec<UsePartner>,
}

/// One memory used together with another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsePartner {
    /// The other memory.
    pub id: MemoryId,
    /// Replies that drew on both.
    pub together: u32,
    /// The last of them.
    pub last: Timestamp,
}

impl UseLinks {
    /// Record one reply that drew on this memory and on `others`.
    pub fn note(&mut self, others: &[MemoryId], at: Timestamp) {
        if self.uses >= HALVE_AT {
            self.uses /= 2;
            for p in &mut self.partners {
                p.together /= 2;
            }
            self.partners.retain(|p| p.together > 0);
        }
        self.uses += 1;
        for id in others {
            match self.partners.iter_mut().find(|p| p.id == *id) {
                Some(p) => {
                    p.together += 1;
                    p.last = at;
                }
                None => self.partners.push(UsePartner {
                    id: *id,
                    together: 1,
                    last: at,
                }),
            }
        }
        // The weakest leave, the longest unseen first.
        self.partners
            .sort_by_key(|p| std::cmp::Reverse((p.together, p.last)));
        self.partners.truncate(MAX_PARTNERS);
    }

    /// How closely two memories belong together, in `[0, 1]`: the replies that
    /// drew on both, as a share of those that drew on the one used more. A
    /// memory used with everything belongs to nothing in particular.
    pub fn share(&self, together: u32, other_uses: u32) -> f32 {
        let most = self.uses.max(other_uses).max(1);
        (together as f32 / most as f32).min(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_popular_memory_is_close_to_nothing_and_counts_stay_bounded() {
        let (a, hub) = (MemoryId::new(), MemoryId::new());
        let (mut of_a, mut of_hub) = (UseLinks::default(), UseLinks::default());
        for t in 0..4 {
            of_a.note(&[hub], t);
            of_hub.note(&[a], t);
        }
        assert_eq!(of_a.share(4, of_hub.uses), 1.0);
        for t in 4..40 {
            of_hub.note(&[MemoryId::new()], t);
        }
        assert!(of_a.share(4, of_hub.uses) < 0.2);
        assert_eq!(of_hub.partners.len(), MAX_PARTNERS);
        assert_eq!(of_hub.partners[0].id, a, "the strongest partner is kept");

        for t in 0..1000 {
            of_a.note(&[hub], t);
        }
        assert!(of_a.uses <= HALVE_AT);
        assert!(of_a.partners[0].together <= of_a.uses);
    }
}
