//! Vectors of the parts of a long memory, kept in its record.

use serde::{Deserialize, Serialize};

/// One vector per passage of a long text, next to the memory's own vector.
///
/// Kept in the memory's record so the search index can be rebuilt without
/// embedding anything again. A release that knows nothing of passages ignores
/// them. Each vector is stored as one signed byte per dimension, which moves a
/// cosine by less than 0.01 and takes a quarter of the space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Passages {
    /// Fingerprint of the text these were made from.
    text: u64,
    /// Hex of the bytes of each vector.
    packed: Vec<String>,
}

impl Passages {
    /// Pack the passage vectors of `text`.
    pub fn new(text: &str, vectors: &[Vec<f32>]) -> Self {
        Self {
            text: fingerprint(text),
            packed: vectors.iter().map(|v| pack(v)).collect(),
        }
    }

    /// Whether these were made from exactly this text, so that an edited
    /// memory does not keep the vectors of what it used to say.
    pub fn are_of(&self, text: &str) -> bool {
        self.text == fingerprint(text)
    }

    /// The vectors, in text order. Their length carries no meaning, only
    /// their direction.
    pub fn vectors(&self) -> Vec<Vec<f32>> {
        self.packed.iter().map(|p| unpack(p)).collect()
    }

    /// The vectors as they are written in the record.
    pub fn packed(&self) -> &[String] {
        &self.packed
    }
}

fn pack(v: &[f32]) -> String {
    use std::fmt::Write;
    let largest = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let scale = if largest > 0.0 { 127.0 / largest } else { 0.0 };
    v.iter()
        .fold(String::with_capacity(v.len() * 2), |mut s, x| {
            let _ = write!(s, "{:02x}", (x * scale).round() as i8);
            s
        })
}

fn unpack(hex: &str) -> Vec<f32> {
    let digit = |b: u8| (b as char).to_digit(16).unwrap_or(0) as u8;
    let hex = hex.as_bytes();
    (0..hex.len() / 2)
        .map(|i| f32::from((digit(hex[2 * i]) << 4 | digit(hex[2 * i + 1])) as i8))
        .collect()
}

/// FNV-1a, fixed forever because it is stored.
pub(crate) fn fingerprint(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_keeps_the_direction_and_the_text_it_belongs_to() {
        let v: Vec<f32> = (0..384)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 700.0)
            .collect();
        let p = Passages::new("a long text", std::slice::from_ref(&v));
        let json = serde_json::to_string(&p).unwrap();
        let back: Passages = serde_json::from_str(&json).unwrap();
        assert_eq!(back, p);
        assert!(back.are_of("a long text"));
        assert!(!back.are_of("another text"));
        let u = &back.vectors()[0];
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        assert!(dot(u, &v) / (dot(u, u) * dot(&v, &v)).sqrt() > 0.999);
        assert_eq!(unpack(&pack(&[0.0, 0.0])), vec![0.0, 0.0]);
    }
}
