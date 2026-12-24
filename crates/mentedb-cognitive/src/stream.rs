use std::collections::VecDeque;

use mentedb_core::types::MemoryId;
use parking_lot::Mutex;

use crate::llm::{CognitiveLlmService, LlmJudge, LlmJudgeError};

#[derive(Debug, Clone)]
pub enum TokenEvent {
    Token(String),
    EndOfTurn,
    Correction(MemoryId, String),
    Flush,
}

#[derive(Debug, Clone)]
pub enum StreamAlert {
    Contradiction {
        memory_id: MemoryId,
        ai_said: String,
        stored: String,
    },
    Forgotten {
        memory_id: MemoryId,
        summary: String,
    },
    Correction {
        memory_id: MemoryId,
        old: String,
        new: String,
    },
    Reinforcement {
        memory_id: MemoryId,
    },
}

/// Configuration of a [`CognitionStream`].
#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// Maximum number of tokens held in the ring buffer (default: 1000).
    pub buffer_size: usize,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self { buffer_size: 1000 }
    }
}

struct StreamState {
    buffer: VecDeque<String>,
    accumulated: String,
    buffer_size: usize,
}

pub struct CognitionStream {
    state: Mutex<StreamState>,
}

impl CognitionStream {
    pub fn new(buffer_size: usize) -> Self {
        Self::with_config(StreamConfig { buffer_size })
    }

    pub fn with_config(config: StreamConfig) -> Self {
        Self {
            state: Mutex::new(StreamState {
                buffer: VecDeque::with_capacity(config.buffer_size),
                accumulated: String::new(),
                buffer_size: config.buffer_size,
            }),
        }
    }

    pub fn feed_token(&self, token: &str) {
        let mut state = self.state.lock();
        if state.buffer.len() >= state.buffer_size {
            // Drain oldest token into accumulated text before evicting
            if let Some(old) = state.buffer.pop_front() {
                state.accumulated.push_str(&old);
            }
        }
        state.buffer.push_back(token.to_string());
    }

    /// Ask `judge` which of the known facts the text fed so far contradicts
    /// and which it restates: one call for all facts, none when there is no
    /// text or no fact. The buffer is kept.
    ///
    /// A reply that cannot be read gives no alerts. An error of the provider
    /// is returned.
    pub async fn check_alerts<J: LlmJudge>(
        &self,
        known_facts: &[(MemoryId, String)],
        judge: J,
    ) -> Result<Vec<StreamAlert>, LlmJudgeError> {
        let text = {
            let state = self.state.lock();
            let mut text = state.accumulated.clone();
            text.extend(state.buffer.iter().map(String::as_str));
            text
        };
        if known_facts.is_empty() || text.trim().is_empty() {
            return Ok(Vec::new());
        }

        let facts: Vec<&str> = known_facts.iter().map(|(_, f)| f.as_str()).collect();
        let found = match CognitiveLlmService::new(judge)
            .check_facts(&text, &facts)
            .await
        {
            Ok(found) => found,
            Err(e @ LlmJudgeError::ProviderError(_)) => return Err(e),
            Err(_) => return Ok(Vec::new()),
        };

        Ok(known_facts
            .iter()
            .enumerate()
            .filter_map(|(i, (memory_id, fact))| {
                let number = i + 1;
                if found.contradicts.contains(&number) {
                    Some(StreamAlert::Contradiction {
                        memory_id: *memory_id,
                        ai_said: text.clone(),
                        stored: fact.clone(),
                    })
                } else if found.restates.contains(&number) {
                    Some(StreamAlert::Reinforcement {
                        memory_id: *memory_id,
                    })
                } else {
                    None
                }
            })
            .collect())
    }

    pub fn drain_buffer(&self) -> String {
        let mut state = self.state.lock();
        let mut result = std::mem::take(&mut state.accumulated);
        for t in state.buffer.drain(..) {
            result.push_str(&t);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{CapturingJudge, MockLlmJudge};
    use std::sync::Arc;

    #[test]
    fn test_feed_and_drain() {
        let stream = CognitionStream::new(100);
        stream.feed_token("hello ");
        stream.feed_token("world");
        assert_eq!(stream.drain_buffer(), "hello world");
        assert_eq!(stream.drain_buffer(), "");
    }

    #[test]
    fn test_ring_buffer_eviction() {
        let stream = CognitionStream::new(2);
        stream.feed_token("a");
        stream.feed_token("b");
        stream.feed_token("c");
        let result = stream.drain_buffer();
        assert_eq!(result, "abc");
    }

    fn facts(texts: &[&str]) -> Vec<(MemoryId, String)> {
        texts
            .iter()
            .map(|t| (MemoryId::new(), t.to_string()))
            .collect()
    }

    #[tokio::test]
    async fn alerts_follow_the_judge_in_one_call() {
        let stream = CognitionStream::new(2);
        for token in ["Your ", "store ", "runs ", "on MySQL"] {
            stream.feed_token(token);
        }
        let known = facts(&[
            "Orders are kept in PostgreSQL",
            "Ana likes tea",
            "MySQL it is",
        ]);
        let judge = Arc::new(CapturingJudge::new(
            r#"{"contradicts": [1, 9, 0], "restates": [3, 1]}"#,
        ));

        let alerts = stream.check_alerts(&known, judge.clone()).await.unwrap();

        assert_eq!(alerts.len(), 2, "{alerts:?}");
        assert!(matches!(
            &alerts[0],
            StreamAlert::Contradiction { memory_id, ai_said, stored }
                if *memory_id == known[0].0
                    && ai_said == "Your store runs on MySQL"
                    && *stored == known[0].1
        ));
        assert!(matches!(
            &alerts[1],
            StreamAlert::Reinforcement { memory_id } if *memory_id == known[2].0
        ));
        let calls = judge.calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].1.contains("2. Ana likes tea"));
        assert!(calls[0].1.contains("Your store runs on MySQL"));
        assert_eq!(stream.drain_buffer(), "Your store runs on MySQL");
    }

    #[tokio::test]
    async fn words_alone_raise_nothing() {
        let stream = CognitionStream::new(100);
        stream.feed_token("Actually the system does not use PostgreSQL, never did");
        let known = facts(&["The system does use PostgreSQL"]);
        let judge = MockLlmJudge::new(r#"{"contradicts": [], "restates": []}"#);
        assert!(stream.check_alerts(&known, judge).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn an_unreadable_reply_gives_no_alerts() {
        let stream = CognitionStream::new(100);
        stream.feed_token("text");
        for reply in ["", "none", "[1]", r#"{"contradicts": "1"}"#, "{}"] {
            let alerts = stream
                .check_alerts(&facts(&["a fact"]), MockLlmJudge::new(reply))
                .await
                .unwrap();
            assert!(alerts.is_empty(), "{reply}");
        }
    }

    #[tokio::test]
    async fn a_provider_error_is_returned() {
        struct Down;
        impl LlmJudge for Down {
            async fn complete(&self, _: &str, _: &str) -> Result<String, LlmJudgeError> {
                Err(LlmJudgeError::ProviderError("down".into()))
            }
        }
        let stream = CognitionStream::new(100);
        stream.feed_token("text");
        assert!(
            stream
                .check_alerts(&facts(&["a fact"]), Down)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn nothing_to_compare_asks_nobody() {
        let judge = Arc::new(CapturingJudge::new("{}"));
        let stream = CognitionStream::new(100);
        let known = facts(&["a fact"]);
        assert!(stream.check_alerts(&known, judge.clone()).await.is_ok());
        stream.feed_token("text");
        assert!(stream.check_alerts(&[], judge.clone()).await.is_ok());
        assert!(judge.calls().is_empty());
    }
}
