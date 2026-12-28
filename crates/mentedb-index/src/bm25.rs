//! BM25 full-text index for keyword-based memory retrieval.
//!
//! Provides term-frequency / inverse-document-frequency scoring to complement
//! vector similarity search. Particularly effective for exact entity names,
//! dates, numbers, and other terms that embedding models may conflate.

use std::collections::HashMap;

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

use mentedb_core::error::{MenteError, MenteResult};
use mentedb_core::types::MemoryId;

use crate::owners::{OwnerIndex, OwnerView, Scope};

/// BM25 tuning parameters.
const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;

/// Minimum token length to index (skip single chars, "a", "I", etc.)
const MIN_TOKEN_LEN: usize = 2;

/// Common English stop words to skip during tokenization.
const STOP_WORDS: &[&str] = &[
    "the", "be", "to", "of", "and", "in", "that", "have", "it", "for", "not", "on", "with", "he",
    "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up", "out",
    "if", "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time", "no",
    "just", "him", "know", "take", "people", "into", "year", "your", "good", "some", "could",
    "them", "see", "other", "than", "then", "now", "look", "only", "come", "its", "over", "think",
    "also", "back", "after", "use", "two", "how", "our", "work", "first", "well", "way", "even",
    "new", "want", "because", "any", "these", "give", "day", "most", "us", "is", "was", "are",
    "were", "been", "has", "had", "did", "am",
];

/// Inverted index entry: which documents contain a term and how many times.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PostingList {
    /// (memory_id, term_frequency) pairs
    entries: Vec<(MemoryId, u32)>,
}

/// How well one document matches a query by its words, see
/// [`Bm25Index::evidence`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeywordEvidence {
    /// Share of the query's total term weight (rare terms weigh more) the
    /// document holds, in `[0, 1]`.
    pub coverage: f32,
    /// Distinct query terms the document holds.
    pub matched_terms: usize,
    /// How many documents would be expected to match this well by chance.
    /// Grows with the number of documents, so it accounts for store size.
    pub expected_by_chance: f32,
}

/// The words of one query, weighed by the documents its caller sees (see
/// [`Bm25Index::weigh`]).
#[derive(Debug, Clone, Default)]
pub struct QueryTerms {
    terms: Vec<Term>,
    docs: usize,
    average_words: f32,
}

#[derive(Debug, Clone)]
struct Term {
    word: String,
    /// How often the query repeats it.
    times: u32,
    /// Documents seen that hold it.
    held_by: usize,
    idf: f32,
}

impl QueryTerms {
    /// The score of a document of average length holding every query term
    /// once. Terms no document contains count too, so a query that matches
    /// only on its least telling word scores well below this.
    pub fn ideal_score(&self) -> f32 {
        self.terms.iter().map(|t| t.idf * t.times as f32).sum()
    }

    /// The share of the weight of these words that `text` holds, in `[0, 1]`,
    /// and how many of them it holds.
    pub fn held_by(&self, text: &str) -> (f32, usize) {
        let words: std::collections::HashSet<String> =
            Bm25Index::tokenize(text).into_iter().collect();
        let held: Vec<f32> = self
            .terms
            .iter()
            .filter(|t| words.contains(&t.word))
            .map(|t| t.idf)
            .collect();
        let all: f32 = self.terms.iter().map(|t| t.idf).sum();
        (held.iter().sum::<f32>() / all.max(f32::EPSILON), held.len())
    }

    /// The distinct words of the query that count, in order.
    pub fn words(&self) -> impl Iterator<Item = &str> {
        self.terms.iter().map(|t| t.word.as_str())
    }

    /// How rare each of [`QueryTerms::words`] is, in the same order: 1 for a
    /// word no memory holds, near 0 for one that most of them hold.
    pub fn rarity(&self) -> impl Iterator<Item = f32> + '_ {
        let unheld = ((self.docs as f32 + 0.5) / 0.5 + 1.0).ln();
        self.terms.iter().map(move |t| t.idf / unheld)
    }

    /// How many memories hold each of [`QueryTerms::words`], in the same order.
    pub fn holders(&self) -> impl Iterator<Item = usize> + '_ {
        self.terms.iter().map(|t| t.held_by)
    }
}

/// BM25 full-text search index.
pub struct Bm25Index {
    inner: RwLock<Bm25Inner>,
}

struct Bm25Inner {
    /// term → posting list (which docs contain it and how often)
    inverted: HashMap<String, PostingList>,
    /// doc_id → document length in tokens
    doc_lengths: HashMap<MemoryId, u32>,
    /// doc_id → the distinct terms it contributes. Lets removal touch only this
    /// document's posting lists instead of scanning every term, and lets insert
    /// be a safe upsert (drop the prior version first) rather than double count.
    doc_terms: HashMap<MemoryId, Vec<String>>,
    /// total number of indexed documents
    doc_count: u32,
    /// sum of all document lengths (for computing avgdl)
    total_length: u64,
}

impl Bm25Inner {
    /// Remove a document's entire contribution from the index. Cheap: visits only
    /// the terms this document actually contains, via the forward index. A no-op
    /// if the document is not indexed.
    fn remove_doc(&mut self, id: MemoryId) {
        let Some(doc_len) = self.doc_lengths.remove(&id) else {
            return;
        };
        self.doc_count = self.doc_count.saturating_sub(1);
        self.total_length = self.total_length.saturating_sub(doc_len as u64);
        if let Some(terms) = self.doc_terms.remove(&id) {
            for term in terms {
                if let Some(posting) = self.inverted.get_mut(&term) {
                    posting.entries.retain(|(did, _)| *did != id);
                    if posting.entries.is_empty() {
                        self.inverted.remove(&term);
                    }
                }
            }
        }
    }
}

impl Bm25Index {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Bm25Inner {
                inverted: HashMap::new(),
                doc_lengths: HashMap::new(),
                doc_terms: HashMap::new(),
                doc_count: 0,
                total_length: 0,
            }),
        }
    }

    /// Tokenize text into lowercase terms, filtering stop words and short tokens.
    fn tokenize(text: &str) -> Vec<String> {
        text.split(|c: char| !c.is_alphanumeric() && c != '\'')
            .map(|w| w.trim_matches('\'').to_lowercase())
            .filter(|w| w.len() >= MIN_TOKEN_LEN && !STOP_WORDS.contains(&w.as_str()))
            .collect()
    }

    /// Index a document (memory content) for BM25 search. Idempotent per id: a
    /// second call for the same id replaces the prior version rather than adding
    /// to it, so re-indexing after an edit (which the engine does routinely, e.g.
    /// on un-pinning) cannot double count the document and corrupt IDF/avgdl.
    pub fn insert(&self, id: MemoryId, content: &str) {
        let tokens = Self::tokenize(content);

        // Count term frequencies
        let mut tf: HashMap<&str, u32> = HashMap::new();
        for token in &tokens {
            *tf.entry(token.as_str()).or_insert(0) += 1;
        }

        let doc_len = tokens.len() as u32;

        let mut inner = self.inner.write();

        // Upsert: drop any prior version of this document first. Without this,
        // a re-index pushes a second posting entry per term and increments
        // doc_count/total_length again, inflating N and avgdl for every query.
        inner.remove_doc(id);

        // Indexing empty (or all stop-word) content just removes the document.
        if tokens.is_empty() {
            return;
        }

        // Update doc metadata
        inner.doc_lengths.insert(id, doc_len);
        inner.doc_count += 1;
        inner.total_length += doc_len as u64;

        // Update the inverted index and record this document's terms so it can be
        // removed cheaply later.
        let mut terms: Vec<String> = Vec::with_capacity(tf.len());
        for (term, freq) in tf {
            let term = term.to_string();
            inner
                .inverted
                .entry(term.clone())
                .or_insert_with(|| PostingList {
                    entries: Vec::new(),
                })
                .entries
                .push((id, freq));
            terms.push(term);
        }
        inner.doc_terms.insert(id, terms);
    }

    /// Remove a document from the index.
    pub fn remove(&self, id: MemoryId) {
        self.inner.write().remove_doc(id);
    }

    /// Length in words of an indexed document.
    pub fn words(&self, id: MemoryId) -> Option<u32> {
        self.inner.read().doc_lengths.get(&id).copied()
    }

    /// Weigh the words of `query` by the documents `view` sees, so that what
    /// others stored changes neither how rare a word counts as nor how long an
    /// average document is.
    pub fn weigh(&self, query: &str, view: &OwnerView<'_>) -> QueryTerms {
        let mut terms: Vec<Term> = Vec::new();
        for word in Self::tokenize(query) {
            match terms.iter_mut().find(|t| t.word == word) {
                Some(t) => t.times += 1,
                None => terms.push(Term {
                    word,
                    times: 1,
                    held_by: 0,
                    idf: 0.0,
                }),
            }
        }
        let inner = self.inner.read();
        let (docs, words) = if view.is_open() {
            (inner.doc_count as usize, inner.total_length)
        } else {
            let totals = view.totals();
            (totals.texts, totals.words)
        };
        for t in &mut terms {
            let held = inner
                .inverted
                .get(&t.word)
                .map_or(&[][..], |p| &p.entries[..]);
            t.held_by = if view.is_open() {
                held.len()
            } else {
                held.iter().filter(|(id, _)| view.sees(*id)).count()
            };
            // log((N - df + 0.5) / (df + 0.5) + 1), highest for a word no
            // document holds.
            let (n, df) = (docs.max(t.held_by) as f32, t.held_by as f32);
            t.idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
        }
        QueryTerms {
            terms,
            docs,
            average_words: words as f32 / docs.max(1) as f32,
        }
    }

    /// Search for documents matching the query, returning top-k by BM25 score.
    pub fn search(&self, query: &str, k: usize) -> Vec<(MemoryId, f32)> {
        let owners = OwnerIndex::default();
        self.matches(
            &self.weigh(query, &owners.view(Scope::default())),
            k,
            |_| true,
        )
    }

    /// BM25 search restricted to a pre-filtered candidate set.
    pub fn search_filtered(
        &self,
        query: &str,
        k: usize,
        candidates: &std::collections::HashSet<MemoryId>,
    ) -> Vec<(MemoryId, f32)> {
        let owners = OwnerIndex::default();
        self.matches(
            &self.weigh(query, &owners.view(Scope::default())),
            k,
            |id| candidates.contains(&id),
        )
    }

    /// The `k` best matches of a weighed query among the documents `accept`
    /// admits.
    pub fn matches(
        &self,
        query: &QueryTerms,
        k: usize,
        accept: impl Fn(MemoryId) -> bool,
    ) -> Vec<(MemoryId, f32)> {
        if k == 0 {
            return Vec::new();
        }
        let inner = self.inner.read();
        let average = query.average_words.max(f32::EPSILON);
        let mut scores: HashMap<MemoryId, f32> = HashMap::new();
        for term in &query.terms {
            let Some(posting) = inner.inverted.get(&term.word) else {
                continue;
            };
            for &(doc_id, tf) in &posting.entries {
                if !accept(doc_id) {
                    continue;
                }
                let dl = inner.doc_lengths.get(&doc_id).copied().unwrap_or(1) as f32;
                let tf = tf as f32;
                let score = term.idf * tf * (BM25_K1 + 1.0)
                    / (tf + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / average));
                *scores.entry(doc_id).or_insert(0.0) += score * term.times as f32;
            }
        }
        let mut results: Vec<(MemoryId, f32)> = scores.into_iter().collect();
        results.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        results.truncate(k);
        results
    }

    /// How strongly each of `ids` matches a weighed query by its words alone.
    pub fn evidence(
        &self,
        query: &QueryTerms,
        ids: &[MemoryId],
    ) -> Vec<(MemoryId, KeywordEvidence)> {
        let terms = &query.terms;
        let total: f32 = terms.iter().map(|t| t.idf).sum();
        if total <= 0.0 {
            return Vec::new();
        }
        let docs = query.docs.max(1) as f64;
        let inner = self.inner.read();
        ids.iter()
            .filter_map(|id| {
                let held = inner.doc_terms.get(id)?;
                let matched: Vec<&Term> = terms.iter().filter(|t| held.contains(&t.word)).collect();
                if matched.is_empty() {
                    return None;
                }
                let covered: f32 = matched.iter().map(|t| t.idf).sum();
                // Documents expected to hold this many of the query's terms
                // if terms were spread independently.
                let mut expected = docs;
                for (i, t) in matched.iter().enumerate() {
                    expected *=
                        (t.held_by as f64 / docs) * (terms.len() - i) as f64 / (i + 1) as f64;
                }
                Some((
                    *id,
                    KeywordEvidence {
                        coverage: covered / total,
                        matched_terms: matched.len(),
                        expected_by_chance: expected as f32,
                    },
                ))
            })
            .collect()
    }

    /// Returns the number of indexed documents.
    pub fn len(&self) -> usize {
        self.inner.read().doc_count as usize
    }

    /// Returns true if no documents are indexed.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// --- Persistence ---

#[derive(Serialize, Deserialize)]
struct Bm25Snapshot {
    inverted: Vec<(String, Vec<(MemoryId, u32)>)>,
    doc_lengths: Vec<(MemoryId, u32)>,
    doc_count: u32,
    total_length: u64,
}

impl Bm25Index {
    pub fn save(&self, path: &std::path::Path) -> MenteResult<()> {
        let inner = self.inner.read();
        // The fields of `Bm25Snapshot`, borrowed: a copy of every posting
        // list would be as large as the index.
        let inverted: Vec<(&String, &Vec<(MemoryId, u32)>)> = inner
            .inverted
            .iter()
            .map(|(k, v)| (k, &v.entries))
            .collect();
        let doc_lengths: Vec<(MemoryId, u32)> =
            inner.doc_lengths.iter().map(|(&k, &v)| (k, v)).collect();
        let data =
            bincode::serialize(&(inverted, doc_lengths, inner.doc_count, inner.total_length))
                .map_err(|e| MenteError::Serialization(e.to_string()))?;
        drop(inner);
        crate::write_atomic(path, &data)?;
        Ok(())
    }

    pub fn load(path: &std::path::Path) -> MenteResult<Self> {
        let data = std::fs::read(path)?;
        let snapshot: Bm25Snapshot = bincode::deserialize(&data)
            .or_else(|_| serde_json::from_slice(&data))
            .map_err(|e| MenteError::Serialization(e.to_string()))?;

        // Rebuild the forward index (doc_id -> terms) from the posting lists, and
        // self-heal any duplicate posting entries left by indexes written before
        // upsert-safe insert existed. Duplicates are collapsed to the highest term
        // frequency, and the document counts are recomputed from the authoritative
        // doc_lengths so a previously inflated doc_count/avgdl is corrected on load.
        let mut inverted: HashMap<String, PostingList> = HashMap::new();
        let mut doc_terms: HashMap<MemoryId, Vec<String>> = HashMap::new();
        for (term, entries) in snapshot.inverted {
            let mut best: HashMap<MemoryId, u32> = HashMap::new();
            for (id, tf) in entries {
                let slot = best.entry(id).or_insert(0);
                *slot = (*slot).max(tf);
            }
            if best.is_empty() {
                continue;
            }
            for &id in best.keys() {
                doc_terms.entry(id).or_default().push(term.clone());
            }
            inverted.insert(
                term,
                PostingList {
                    entries: best.into_iter().collect(),
                },
            );
        }

        let doc_lengths: HashMap<MemoryId, u32> = snapshot.doc_lengths.into_iter().collect();
        let doc_count = doc_lengths.len() as u32;
        let total_length: u64 = doc_lengths.values().map(|&v| v as u64).sum();

        Ok(Self {
            inner: RwLock::new(Bm25Inner {
                inverted,
                doc_lengths,
                doc_terms,
                doc_count,
                total_length,
            }),
        })
    }
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_holds_the_fields_of_the_snapshot() {
        let index = Bm25Index::new();
        index.insert(MemoryId::new(), "a red door");
        index.insert(MemoryId::new(), "a red gate");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bm25.bin");
        index.save(&path).unwrap();
        let read: Bm25Snapshot = bincode::deserialize(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((read.doc_count, read.doc_lengths.len()), (2, 2));
        let red = read
            .inverted
            .iter()
            .find(|(term, _)| term == "red")
            .unwrap();
        assert_eq!(red.1.len(), 2);
        assert_eq!(read.total_length, index.inner.read().total_length);
    }

    #[test]
    fn test_basic_search() {
        let idx = Bm25Index::new();
        let a = MemoryId::new();
        let b = MemoryId::new();
        let c = MemoryId::new();

        idx.insert(
            a,
            "Sarah recommended an Italian restaurant in downtown Portland",
        );
        idx.insert(b, "The project uses PostgreSQL for the database backend");
        idx.insert(c, "We had dinner at the new Thai restaurant last Friday");

        let results = idx.search("restaurant Sarah", 10);
        assert!(!results.is_empty());
        // 'a' should be top result — matches both "restaurant" and "Sarah"
        assert_eq!(results[0].0, a);
    }

    #[test]
    fn test_exact_name_match() {
        let idx = Bm25Index::new();
        let a = MemoryId::new();
        let b = MemoryId::new();

        idx.insert(a, "Meeting with Dr. Chen about the quarterly review");
        idx.insert(
            b,
            "Scheduled a meeting about project planning for next quarter",
        );

        let results = idx.search("Dr. Chen", 10);
        assert!(!results.is_empty());
        assert_eq!(results[0].0, a);
    }

    #[test]
    fn test_remove() {
        let idx = Bm25Index::new();
        let a = MemoryId::new();
        idx.insert(a, "Important fact about PostgreSQL");

        assert_eq!(idx.len(), 1);
        idx.remove(a);
        assert_eq!(idx.len(), 0);

        let results = idx.search("PostgreSQL", 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_empty_query() {
        let idx = Bm25Index::new();
        let a = MemoryId::new();
        idx.insert(a, "Some content here");

        assert!(idx.search("", 10).is_empty());
        assert!(idx.search("the", 10).is_empty()); // stop word only
    }

    #[test]
    fn reindex_does_not_double_count() {
        // Re-indexing the same id (as happens after an edit) must replace, not
        // accumulate: the doc is counted once and its old terms disappear.
        let idx = Bm25Index::new();
        let a = MemoryId::new();
        idx.insert(a, "espresso machine grinder beans");
        idx.insert(a, "gardening tools soil trowel");
        idx.insert(a, "gardening tools soil trowel");

        assert_eq!(
            idx.len(),
            1,
            "same id must count once no matter how often re-indexed"
        );
        // Stale terms from the first version are gone.
        assert!(idx.search("espresso", 10).is_empty());
        // Current terms resolve, and to exactly one hit.
        let hits = idx.search("gardening trowel", 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, a);
    }

    #[test]
    fn reindex_keeps_scoring_uncorrupted() {
        // A neighbor doc's IDF/avgdl must not drift because another doc was
        // re-indexed several times: the winner for a shared term stays stable.
        let idx = Bm25Index::new();
        let a = MemoryId::new();
        let b = MemoryId::new();
        idx.insert(a, "the postgres database migration plan");
        idx.insert(b, "database backup schedule");
        for _ in 0..5 {
            idx.insert(a, "the postgres database migration plan");
        }
        assert_eq!(idx.len(), 2);
        let hits = idx.search("postgres migration", 10);
        assert_eq!(hits[0].0, a, "re-indexing a must not corrupt ranking");
    }

    #[test]
    fn load_self_heals_duplicate_postings() {
        // Simulate a pre-fix snapshot: duplicate posting entries for one id plus
        // an inflated doc_count/total_length. Load must collapse and recompute.
        let a = MemoryId::new();
        let legacy = Bm25Snapshot {
            inverted: vec![
                ("postgres".to_string(), vec![(a, 1), (a, 1)]),
                ("migration".to_string(), vec![(a, 1), (a, 1)]),
            ],
            doc_lengths: vec![(a, 2)],
            doc_count: 2,
            total_length: 4,
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.bin");
        std::fs::write(&path, bincode::serialize(&legacy).unwrap()).unwrap();

        let idx = Bm25Index::load(&path).unwrap();
        assert_eq!(idx.len(), 1, "doc_count recomputed from doc_lengths");
        let hits = idx.search("postgres", 10);
        assert_eq!(hits.len(), 1, "duplicate posting entries collapsed to one");
        assert_eq!(hits[0].0, a);
    }

    #[test]
    fn test_persistence() {
        let idx = Bm25Index::new();
        let a = MemoryId::new();
        let b = MemoryId::new();
        idx.insert(a, "User prefers dark mode for all applications");
        idx.insert(b, "The deployment uses Kubernetes on AWS");

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bm25.json");
        idx.save(&path).unwrap();

        let loaded = Bm25Index::load(&path).unwrap();
        let results = loaded.search("dark mode", 10);
        assert_eq!(results[0].0, a);
        assert_eq!(loaded.len(), 2);
    }
}
