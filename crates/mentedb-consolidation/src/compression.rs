use mentedb_core::MemoryNode;
use mentedb_core::types::MemoryId;
use serde::{Deserialize, Serialize};

use crate::consolidation::cosine_similarity;

/// A compressed representation of a memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressedMemory {
    pub original_id: MemoryId,
    pub compressed_content: String,
    pub compression_ratio: f32,
    pub key_facts: Vec<String>,
}

/// Compresses verbose memories into token-efficient forms.
pub struct MemoryCompressor;

impl MemoryCompressor {
    pub fn new() -> Self {
        Self
    }

    /// The sentences of a text, in order, each once.
    pub fn sentences(text: &str) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for line in text.lines() {
            for sentence in line.split_inclusive(". ") {
                let sentence = sentence.trim();
                if !sentence.is_empty() && !out.contains(&sentence) {
                    out.push(sentence);
                }
            }
        }
        out
    }

    /// Keep the sentences that carry what the memory as a whole says: those at
    /// least as close to its embedding as its sentences are on average.
    /// `vectors` are the embeddings of [`Self::sentences`]. Without them every
    /// sentence stays, since nothing tells which could go.
    pub fn compress(&self, memory: &MemoryNode, vectors: &[Vec<f32>]) -> CompressedMemory {
        let sentences = Self::sentences(&memory.content);
        let kept: Vec<String> = if vectors.len() == sentences.len()
            && !sentences.is_empty()
            && !memory.embedding.is_empty()
        {
            let close: Vec<f32> = vectors
                .iter()
                .map(|v| cosine_similarity(&memory.embedding, v))
                .collect();
            let average = close.iter().sum::<f32>() / close.len() as f32;
            sentences
                .iter()
                .zip(&close)
                .filter(|(_, c)| **c >= average - f32::EPSILON)
                .map(|(s, _)| s.to_string())
                .collect()
        } else {
            sentences.iter().map(|s| s.to_string()).collect()
        };
        let compressed_content = kept.join(" ");
        CompressedMemory {
            original_id: memory.id,
            compression_ratio: compressed_content.len() as f32 / memory.content.len().max(1) as f32,
            compressed_content,
            key_facts: kept,
        }
    }

    /// Estimate token count for text (word_count * 1.3).
    pub fn estimate_tokens(text: &str) -> usize {
        let word_count = text.split_whitespace().count();
        (word_count as f64 * 1.3).ceil() as usize
    }
}

impl Default for MemoryCompressor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::make_memory;

    #[test]
    fn keeps_the_sentences_closest_to_the_whole() {
        let m = make_memory(
            "Every invoice goes out on Friday. It rained. Every invoice goes out on Friday.",
            vec![1.0, 0.0],
        );
        let sentences = MemoryCompressor::sentences(&m.content);
        assert_eq!(sentences.len(), 2);
        let c = MemoryCompressor::new().compress(&m, &[vec![0.9, 0.1], vec![0.0, 1.0]]);
        assert_eq!(c.compressed_content, "Every invoice goes out on Friday.");
        assert!(c.compression_ratio < 0.5);
    }

    #[test]
    fn without_vectors_no_words_are_lost() {
        let m = make_memory(
            "Actually, every order ships. Version 3.5 is out.",
            vec![1.0],
        );
        let c = MemoryCompressor::new().compress(&m, &[]);
        assert_eq!(c.compressed_content, m.content);
    }

    #[test]
    fn test_estimate_tokens() {
        assert_eq!(MemoryCompressor::estimate_tokens("hello world"), 3); // 2 * 1.3 = 2.6 -> 3
        assert_eq!(MemoryCompressor::estimate_tokens(""), 0);
    }
}
