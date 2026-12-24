//! Reading a question with the LLM: what to search for before a search, and
//! what the found memories say after it.
//!
//! What a question is asking is decided here by the model alone, never by the
//! words in it. When the model cannot be reached or its reply cannot be read,
//! the caller gets an error and searches for the question as it stands.

use mentedb_cognitive::llm::parse_json_response;
use mentedb_core::types::Timestamp;
use serde::{Deserialize, Deserializer, de::DeserializeOwned};

use crate::error::ExtractionError;
use crate::provider::ExtractionProvider;

const DAY_US: u64 = 86_400_000_000;

const PLAN_SYSTEM: &str = r#"You prepare the search of a memory store that holds what a person said and did. You get a question and the day it was asked. Do not answer it. Say what to search for and what kind of question it is, as ONE JSON object:

- "queries": 2 or 3 short searches that would find the memories needed. When the question points at a day, write that date in one of them. When the answer should fit the person, search for what they like, dislike, own and have done that bears on it.
- "nouns": the 1 to 3 most important nouns of the question.
- "span": {"from": "YYYY-MM-DD", "to": "YYYY-MM-DD"} when the question is about something that happened on a day or in a period, worked out from the day it was asked. Leave some room on both sides when the time is only approximate. null when no time is given.
- "about_time": true when the answer is a date, a duration or a time since something.
- "ordering": true when events have to be put in order of time, or the earliest or latest picked.
- "current": true when only the present state of something that may have changed is wanted.
- "advice": true when a suggestion fitted to this person is wanted.
- "complete": true when every matching thing is needed: to count, list, add up or compare them.
- "items": only when "complete": the kinds or examples of the thing that would each be counted.
- "categories": only when "complete": wider terms that help find memories but are not counted themselves.

Reply with the JSON object only."#;

const MISSING_SYSTEM: &str = r#"You check whether a search of a memory store found everything a question needs. You get the question and the memories found so far. Name further things of the same kind that may be stored but are not among them, as short specific search terms. Leave the list empty when the memories look complete.

Reply with ONE JSON object only: {"missing": ["..."]}"#;

const ANSWER_SYSTEM: &str = r#"You answer a question from a person's stored memories, using nothing else. Each memory has a number and, when known, its date; they are in order of time.

- Cite the numbers of the memories you use, like [2].
- Quote numbers, prices and names exactly. Never invent anything.
- What somebody else did, or what was only planned or considered, is not something the person did or has.
- Work out relative times in a memory from the date of that memory.
- When the memories say nothing about the subject, say that there is no information about it. That is not the same as zero or no.

Reply with ONE JSON object only:
- "answer": the answer in plain text.
- "calculation": the arithmetic the question needs, which is done for you from the lists below: "between" (time between two events), "since" (time from one event to the day of the question), "order" (events in order of time), "sum" (a total of amounts) or "none". Do not state the result of that calculation in "answer".
- "events": for "between", "since" and "order": [{"what": "...", "date": "YYYY-MM-DD"}], each event once.
- "amounts": for "sum": [{"what": "...", "amount": 12.5}], each thing once even if several memories mention it.
- "unit": for "sum": what the amounts are in."#;

/// What a question asks for, as the LLM read it.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct QueryPlan {
    /// Searches that would find the needed memories.
    #[serde(deserialize_with = "lenient")]
    pub queries: Vec<String>,
    /// The most important nouns of the question.
    #[serde(deserialize_with = "lenient")]
    pub nouns: Vec<String>,
    /// The days the question is about.
    #[serde(deserialize_with = "lenient")]
    pub span: Option<TimeSpan>,
    /// The answer is a date, a duration or a time since something.
    #[serde(deserialize_with = "lenient")]
    pub about_time: bool,
    /// Events have to be put in order of time.
    #[serde(deserialize_with = "lenient")]
    pub ordering: bool,
    /// Only the present state of something is wanted.
    #[serde(deserialize_with = "lenient")]
    pub current: bool,
    /// A suggestion fitted to the person is wanted.
    #[serde(deserialize_with = "lenient")]
    pub advice: bool,
    /// Every matching thing is needed, to count, list, add up or compare.
    #[serde(deserialize_with = "lenient")]
    pub complete: bool,
    /// For `complete`: things that would each be counted.
    #[serde(deserialize_with = "lenient")]
    pub items: Vec<String>,
    /// For `complete`: wider terms that help find them.
    #[serde(deserialize_with = "lenient")]
    pub categories: Vec<String>,
}

/// A range of days, both included, as `YYYY-MM-DD`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TimeSpan {
    pub from: String,
    pub to: String,
}

impl TimeSpan {
    /// The span in microseconds, None when it is not a range of real dates.
    pub fn range(&self) -> Option<(Timestamp, Timestamp)> {
        let from = u64::try_from(days_of(&self.from)?).ok()?;
        let to = u64::try_from(days_of(&self.to)?).ok()?;
        (from <= to).then(|| (from * DAY_US, (to + 1) * DAY_US - 1))
    }
}

/// What the found memories say, with the arithmetic left to code.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Answer {
    #[serde(deserialize_with = "lenient")]
    answer: String,
    #[serde(deserialize_with = "lenient")]
    calculation: Calculation,
    #[serde(deserialize_with = "lenient")]
    events: Vec<Event>,
    #[serde(deserialize_with = "lenient")]
    amounts: Vec<Amount>,
    #[serde(deserialize_with = "lenient")]
    unit: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Calculation {
    #[default]
    None,
    Between,
    Since,
    Order,
    Sum,
}

#[derive(Debug, Deserialize)]
struct Event {
    what: String,
    date: String,
}

#[derive(Debug, Deserialize)]
struct Amount {
    what: String,
    amount: f64,
}

impl Answer {
    /// The answer with the calculated result first, None when it is empty.
    fn text(&self, asked_at: Timestamp) -> Option<String> {
        let parts: Vec<String> = [self.calculated(asked_at), Some(self.answer.clone())]
            .into_iter()
            .flatten()
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        (!parts.is_empty()).then(|| parts.join("\n"))
    }

    fn calculated(&self, asked_at: Timestamp) -> Option<String> {
        let mut dated: Vec<(i64, &Event)> = self
            .events
            .iter()
            .filter_map(|e| Some((days_of(&e.date)?, e)))
            .collect();
        match self.calculation {
            Calculation::None => None,
            Calculation::Between => {
                let [(a, first), (b, second), ..] = dated[..] else {
                    return None;
                };
                Some(format!(
                    "Calculated: {} between {} ({}) and {} ({}).",
                    duration(a.abs_diff(b)),
                    first.what,
                    first.date,
                    second.what,
                    second.date
                ))
            }
            Calculation::Since => {
                let (day, event) = dated.first()?;
                let asked = (asked_at / DAY_US) as i64;
                Some(format!(
                    "Calculated: {} from {} ({}) to {}.",
                    duration(asked.abs_diff(*day)),
                    event.what,
                    event.date,
                    iso_date(asked)
                ))
            }
            Calculation::Order => {
                if dated.len() < 2 {
                    return None;
                }
                dated.sort_by_key(|(day, _)| *day);
                let lines: Vec<String> = dated
                    .iter()
                    .enumerate()
                    .map(|(i, (_, e))| format!("{}. {} ({})", i + 1, e.what, e.date))
                    .collect();
                Some(format!("Earliest to latest:\n{}", lines.join("\n")))
            }
            Calculation::Sum => {
                if self.amounts.is_empty() {
                    return None;
                }
                let total: f64 = self.amounts.iter().map(|a| a.amount).sum();
                let parts: Vec<String> = self
                    .amounts
                    .iter()
                    .map(|a| format!("{} {}", a.what, amount(a.amount)))
                    .collect();
                Some(format!(
                    "Calculated: {} {} in total ({}).",
                    amount(total),
                    self.unit,
                    parts.join(", ")
                ))
            }
        }
    }
}

/// Ask the LLM what `query`, asked at `asked_at`, needs from the store. One
/// call. An unreadable reply, or one without searches, is an error.
pub async fn expand_query<P: ExtractionProvider>(
    provider: &P,
    query: &str,
    asked_at: Timestamp,
) -> Result<QueryPlan, ExtractionError> {
    let prompt = format!("Asked on {}.\nQuestion: {query}", day_of_question(asked_at));
    let reply = provider.extract(&prompt, PLAN_SYSTEM).await?;
    let mut plan: QueryPlan = parse(&reply)?;
    for list in [
        &mut plan.queries,
        &mut plan.nouns,
        &mut plan.items,
        &mut plan.categories,
    ] {
        list.retain(|s| !s.trim().is_empty());
    }
    if plan.queries.is_empty() {
        return Err(ExtractionError::ParseError(
            "the reply names nothing to search for".to_string(),
        ));
    }
    Ok(plan)
}

/// Ask the LLM what else to search for, given the memories `found` so far for
/// a question that needs all of them.
pub async fn missing_items<P: ExtractionProvider>(
    provider: &P,
    question: &str,
    found: &[String],
) -> Result<Vec<String>, ExtractionError> {
    #[derive(Deserialize)]
    struct Missing {
        missing: Vec<String>,
    }
    let prompt = format!("Question: {question}\n\nFound so far:\n{}", numbered(found));
    let reply = provider.extract(&prompt, MISSING_SYSTEM).await?;
    let mut missing = parse::<Missing>(&reply)?.missing;
    missing.retain(|s| !s.trim().is_empty());
    Ok(missing)
}

/// Answer `question` from `memories`, which are in order of time. The LLM
/// names the events and amounts; dates and totals are calculated from them.
pub async fn answer_from<P: ExtractionProvider>(
    provider: &P,
    question: &str,
    plan: &QueryPlan,
    memories: &[String],
    asked_at: Timestamp,
) -> Result<String, ExtractionError> {
    let mut notes = String::new();
    for (wanted, note) in [
        (
            plan.about_time || plan.ordering,
            "Take the date of every event the question names from the memories.",
        ),
        (
            plan.current,
            "Give the newest value, and what it replaced when that is known.",
        ),
        (
            plan.advice,
            "Make a concrete suggestion from what the memories say about the person's tastes, \
             habits and circumstances.",
        ),
        (
            plan.complete,
            "Go through every memory and list each matching thing once.",
        ),
    ] {
        if wanted {
            notes.push_str(note);
            notes.push('\n');
        }
    }
    let prompt = format!(
        "Asked on {}.\nQuestion: {question}\n{notes}\nMemories:\n{}",
        day_of_question(asked_at),
        numbered(memories)
    );
    let reply = provider.extract(&prompt, ANSWER_SYSTEM).await?;
    parse::<Answer>(&reply)?
        .text(asked_at)
        .ok_or_else(|| ExtractionError::ParseError("an empty answer".to_string()))
}

fn parse<T: DeserializeOwned>(reply: &str) -> Result<T, ExtractionError> {
    parse_json_response(reply).map_err(|e| ExtractionError::ParseError(e.to_string()))
}

/// A field of the wrong shape counts as left out.
fn lenient<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(d: D) -> Result<T, D::Error> {
    let value = serde_json::Value::deserialize(d)?;
    Ok(serde_json::from_value(value).unwrap_or_default())
}

fn numbered(lines: &[String]) -> String {
    let lines: Vec<String> = lines
        .iter()
        .enumerate()
        .map(|(i, line)| format!("[{}] {line}", i + 1))
        .collect();
    lines.join("\n")
}

/// The day of a question with its weekday, so "last Friday" can be resolved.
fn day_of_question(at: Timestamp) -> String {
    const WEEKDAYS: [&str; 7] = [
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
    ];
    let days = at / DAY_US;
    format!(
        "{}, {}",
        WEEKDAYS[(days % 7) as usize],
        iso_date(days as i64)
    )
}

fn duration(days: u64) -> String {
    if days < 7 {
        return format!("{days} {}", if days == 1 { "day" } else { "days" });
    }
    let weeks = days as f64 / 7.0;
    let months = days as f64 / 30.44;
    format!("{days} days ({weeks:.1} weeks, {months:.1} months)")
}

/// A number without needless decimals.
fn amount(n: f64) -> String {
    let cents = (n * 100.0).round() / 100.0;
    cents.to_string()
}

/// Days since 1970-01-01 of a `YYYY-MM-DD` date, None when it is not one.
fn days_of(date: &str) -> Option<i64> {
    let mut parts = date.trim().splitn(3, '-');
    let y: i64 = parts.next()?.parse().ok()?;
    let m: i64 = parts.next()?.parse().ok()?;
    let d: i64 = parts.next()?.parse().ok()?;
    if !(1..=9999).contains(&y) || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    // Years start in March, so a leap day is the last day of its year.
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let year_of_era = y.rem_euclid(400);
    let day_of_year = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    let days = era * 146_097 + day_of_era - 719_468;
    // Refuses dates such as the 30th of February.
    (iso_date(days) == format!("{:04}-{m:02}-{d:02}", if m <= 2 { y + 1 } else { y }))
        .then_some(days)
}

/// The `YYYY-MM-DD` date of a day counted from 1970-01-01.
pub fn iso_date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted = (5 * day_of_year + 2) / 153;
    let d = day_of_year - (153 * shifted + 2) / 5 + 1;
    let m = if shifted < 10 {
        shifted + 3
    } else {
        shifted - 9
    };
    let y = year_of_era + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::MockExtractionProvider;
    use std::sync::Mutex;

    /// Answers with one reply and keeps the prompts it was sent.
    struct Asked {
        reply: Result<String, ()>,
        prompts: Mutex<Vec<String>>,
    }

    impl Asked {
        fn new(reply: Result<&str, ()>) -> Self {
            Self {
                reply: reply.map(str::to_string),
                prompts: Mutex::new(Vec::new()),
            }
        }
    }

    impl ExtractionProvider for Asked {
        async fn extract(&self, prompt: &str, _system: &str) -> Result<String, ExtractionError> {
            self.prompts.lock().unwrap().push(prompt.to_string());
            self.reply
                .clone()
                .map_err(|()| ExtractionError::ProviderError("down".to_string()))
        }
    }

    fn at(date: &str) -> Timestamp {
        days_of(date).unwrap() as u64 * DAY_US + DAY_US / 2
    }

    #[tokio::test]
    async fn one_call_reads_the_whole_plan() {
        let llm = Asked::new(Ok(r#"{"queries": ["dentist visit 2026-03-06", " "],
                "nouns": ["dentist"], "span": {"from": "2026-03-05", "to": "2026-03-07"},
                "about_time": true, "complete": true, "items": ["checkup"],
                "categories": ["health"]}"#));
        let plan = expand_query(&llm, "did I go last Friday?", at("2026-03-11"))
            .await
            .unwrap();

        assert_eq!(plan.queries, ["dentist visit 2026-03-06"]);
        assert_eq!(plan.nouns, ["dentist"]);
        assert!(plan.about_time && plan.complete);
        assert!(!plan.ordering && !plan.current && !plan.advice);
        assert_eq!(plan.items, ["checkup"]);
        assert_eq!(plan.categories, ["health"]);
        let (from, to) = plan.span.unwrap().range().unwrap();
        assert!(from < at("2026-03-05") && at("2026-03-07") < to);
        assert_eq!(to - from + 1, 3 * DAY_US);

        let prompts = llm.prompts.lock().unwrap();
        assert_eq!(prompts.len(), 1);
        assert!(prompts[0].contains("Wednesday, 2026-03-11"));
    }

    #[tokio::test]
    async fn nothing_is_read_from_the_words_of_the_question() {
        // Every word that used to route a question, and a model that says it
        // is a plain one.
        let llm = MockExtractionProvider::new(r#"{"queries": ["q"]}"#);
        let question = "how many total days ago, what is my current latest order, recommend";
        let plan = expand_query(&llm, question, at("2026-03-11"))
            .await
            .unwrap();
        let plain = QueryPlan {
            queries: vec!["q".to_string()],
            ..QueryPlan::default()
        };
        assert_eq!(plan, plain);
    }

    #[tokio::test]
    async fn an_unusable_reply_is_an_error_not_a_guess() {
        for reply in ["COUNTING\nhow many", "{}", r#"{"queries": "x"}"#, "[1]"] {
            let llm = MockExtractionProvider::new(reply);
            assert!(expand_query(&llm, "q", 0).await.is_err(), "{reply}");
        }
        assert!(expand_query(&Asked::new(Err(())), "q", 0).await.is_err());
    }

    #[tokio::test]
    async fn one_field_of_the_wrong_shape_does_not_lose_the_rest() {
        let llm = MockExtractionProvider::new(
            r#"{"queries": ["q"], "span": "soon", "items": null, "current": true}"#,
        );
        let plan = expand_query(&llm, "q", 0).await.unwrap();
        assert!(plan.current && plan.span.is_none() && plan.items.is_empty());
    }

    #[test]
    fn a_span_must_be_real_dates_in_order() {
        let span = |from: &str, to: &str| TimeSpan {
            from: from.to_string(),
            to: to.to_string(),
        };
        assert!(span("2026-03-07", "2026-03-05").range().is_none());
        assert!(span("2026-02-30", "2026-03-05").range().is_none());
        assert!(span("last week", "today").range().is_none());
        assert!(span("2024-02-29", "2024-02-29").range().is_some());
    }

    #[test]
    fn dates_survive_the_round_trip() {
        assert_eq!(days_of("1970-01-01"), Some(0));
        assert_eq!(days_of("2000-03-01"), Some(11_017));
        for days in (-1000..40_000).step_by(17) {
            assert_eq!(days_of(&iso_date(days)), Some(days));
        }
    }

    async fn answer(reply: &str) -> Result<String, ExtractionError> {
        let llm = MockExtractionProvider::new(reply);
        let plan = QueryPlan::default();
        answer_from(&llm, "q", &plan, &["m".to_string()], at("2026-03-11")).await
    }

    #[tokio::test]
    async fn code_does_the_arithmetic_the_model_names() {
        let trips = r#""events": [{"what": "Oslo", "date": "2026-03-01"},
            {"what": "Rome", "date": "2026-02-01"}]"#;
        let ask =
            |kind: &str| format!(r#"{{"answer": "See [1].", "calculation": "{kind}", {trips}}}"#);

        let between = answer(&ask("between")).await.unwrap();
        assert!(between.starts_with("Calculated: 28 days (4.0 weeks, 0.9 months) between Oslo"));
        assert!(between.ends_with("See [1]."));
        let since = answer(&ask("since")).await.unwrap();
        assert!(since.contains("10 days"), "{since}");
        let order = answer(&ask("order")).await.unwrap();
        assert!(order.find("Rome").unwrap() < order.find("Oslo").unwrap());
        assert_eq!(answer(&ask("none")).await.unwrap(), "See [1].");
        // An unknown calculation leaves the answer as it is.
        assert_eq!(answer(&ask("guess")).await.unwrap(), "See [1].");

        let sum = answer(
            r#"{"answer": "", "calculation": "sum", "unit": "USD", "amounts":
                [{"what": "lamp", "amount": 19.9}, {"what": "desk", "amount": 80.2}]}"#,
        )
        .await
        .unwrap();
        assert!(sum.starts_with("Calculated: 100.1 USD in total"), "{sum}");
    }

    #[tokio::test]
    async fn an_empty_answer_is_an_error() {
        assert!(answer("{}").await.is_err());
        assert!(answer("no idea").await.is_err());
    }

    #[tokio::test]
    async fn the_plan_shapes_what_the_answer_is_asked_for() {
        let ask = |plan: QueryPlan| async move {
            let llm = Asked::new(Ok(r#"{"answer": "a"}"#));
            answer_from(&llm, "q", &plan, &["first".into(), "second".into()], 0)
                .await
                .unwrap();
            llm.prompts.into_inner().unwrap().remove(0)
        };
        let plain = ask(QueryPlan::default()).await;
        assert!(plain.contains("[1] first\n[2] second"));
        assert!(!plain.contains("newest value"));
        let current = ask(QueryPlan {
            current: true,
            ..QueryPlan::default()
        })
        .await;
        assert!(current.contains("newest value"));
    }

    #[tokio::test]
    async fn missing_items_come_from_the_model() {
        let llm = Asked::new(Ok(r#"{"missing": ["ferry", ""]}"#));
        let missing = missing_items(&llm, "which trips?", &["train to Rome".into()])
            .await
            .unwrap();
        assert_eq!(missing, ["ferry"]);
        assert!(llm.prompts.lock().unwrap()[0].contains("[1] train to Rome"));
    }
}
