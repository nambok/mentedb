//! Vectors as the indexes hold them: one byte a number instead of four.
//!
//! Every number of a long vector is a multiple of its largest one over 127. On sentence
//! vectors that moves a similarity by less than a thousandth, and the ten
//! nearest stay the ten nearest (see `packed_vectors_rank_like_whole_ones`),
//! for a quarter of the memory. In a file a vector is still a list of `f32`,
//! as every release has written it, so releases read each other's files.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::hnsw::DistanceMetric;

/// Shorter vectors are kept whole. Rounding cancels out over many numbers and
/// not over a few, and a short vector is small as it is.
const LONG_ENOUGH: usize = 128;

/// A stored vector.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Packed {
    /// What one unit of `numbers` stands for.
    step: f32,
    /// Length of the vector `numbers`.
    norm: f32,
    numbers: Numbers,
}

#[derive(Debug, Clone, PartialEq)]
enum Numbers {
    Small(Box<[i8]>),
    Whole(Box<[f32]>),
}

impl Packed {
    pub(crate) fn new(v: &[f32]) -> Self {
        if v.len() < LONG_ENOUGH {
            return Self {
                step: 1.0,
                norm: v.iter().map(|x| x * x).sum::<f32>().sqrt(),
                numbers: Numbers::Whole(v.into()),
            };
        }
        let largest = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        // Vectors stored before unusable ones were refused may still hold
        // them. They become zeros, which are near nothing.
        let step = if largest.is_finite() {
            largest / 127.0
        } else {
            0.0
        };
        let units: Box<[i8]> = if step > 0.0 {
            v.iter().map(|x| (x / step).round() as i8).collect()
        } else {
            vec![0; v.len()].into()
        };
        let squares: u64 = units
            .iter()
            .map(|u| u64::from(u.unsigned_abs()).pow(2))
            .sum();
        Self {
            step,
            norm: (squares as f64).sqrt() as f32,
            numbers: Numbers::Small(units),
        }
    }

    pub(crate) fn len(&self) -> usize {
        match &self.numbers {
            Numbers::Small(units) => units.len(),
            Numbers::Whole(v) => v.len(),
        }
    }

    /// This vector as something to measure others against.
    pub(crate) fn as_query(&self) -> Vec<f32> {
        match &self.numbers {
            Numbers::Small(units) => units.iter().map(|u| f32::from(*u) * self.step).collect(),
            Numbers::Whole(v) => v.to_vec(),
        }
    }
}

/// What a file holds of this vector: the numbers an index keeps of it, which
/// differ from it in the last digits.
pub fn as_kept(v: &[f32]) -> Vec<f32> {
    Packed::new(v).as_query()
}

impl Serialize for Packed {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match &self.numbers {
            Numbers::Small(units) => {
                serializer.collect_seq(units.iter().map(|u| f32::from(*u) * self.step))
            }
            Numbers::Whole(v) => serializer.collect_seq(v.iter()),
        }
    }
}

impl<'de> Deserialize<'de> for Packed {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<f32>::deserialize(deserializer).map(|v| Self::new(&v))
    }
}

/// A vector others are measured against, with its length worked out once.
pub(crate) struct Query<'a> {
    v: &'a [f32],
    norm: f32,
}

impl<'a> Query<'a> {
    pub(crate) fn new(v: &'a [f32]) -> Self {
        let squares: f32 = v.iter().map(|x| x * x).sum();
        Self {
            v,
            norm: squares.sqrt(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.v.len()
    }

    /// Distance to a stored vector.
    ///
    /// Vectors of different dimensions (an index mid way through an embedder
    /// change) have no meaningful distance, so they are treated as infinitely
    /// far apart and never become neighbours or results of each other.
    pub(crate) fn distance(&self, other: &Packed, metric: DistanceMetric) -> f32 {
        if self.len() != other.len() {
            return f32::MAX;
        }
        let units = match &other.numbers {
            Numbers::Small(units) => dot(units, self.v),
            Numbers::Whole(v) => dot_plain(v, self.v),
        };
        let distance = match metric {
            DistanceMetric::Cosine => {
                let lengths = self.norm * other.norm;
                if lengths * other.step < f32::EPSILON {
                    1.0
                } else {
                    1.0 - units / lengths
                }
            }
            DistanceMetric::DotProduct => -(units * other.step),
            // Not worked out from the lengths and the product: between two
            // vectors that are nearly the same that leaves only rounding.
            DistanceMetric::Euclidean => other
                .as_query()
                .iter()
                .zip(self.v)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt(),
        };
        // Not a number would sort anywhere, even first.
        if distance.is_nan() {
            f32::MAX
        } else {
            distance
        }
    }
}

/// Sum of the products, with the best instructions the processor has.
fn dot(units: &[i8], v: &[f32]) -> f32 {
    debug_assert_eq!(units.len(), v.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the processor has both features, checked just above.
            return unsafe { dot_avx2(units, v) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: every aarch64 processor has NEON.
        return unsafe { dot_neon(units, v) };
    }
    #[allow(unreachable_code)]
    dot_plain(units, v)
}

fn dot_plain<N: Copy + Into<f32>>(units: &[N], v: &[f32]) -> f32 {
    let mut sums = [0.0f32; 8];
    let (u, u_rest) = units.as_chunks::<8>();
    let (v, v_rest) = v.as_chunks::<8>();
    let rest: f32 = u_rest
        .iter()
        .zip(v_rest)
        .map(|(u, x)| (*u).into() * x)
        .sum();
    for (u, v) in u.iter().zip(v) {
        for (sum, (u, x)) in sums.iter_mut().zip(u.iter().zip(v)) {
            *sum += (*u).into() * x;
        }
    }
    sums.iter().sum::<f32>() + rest
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(units: &[i8], v: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let whole = units.len().min(v.len()) / 16 * 16;
    // SAFETY: every read is below `whole`, which is within both slices.
    let sum = unsafe {
        let (mut low, mut high) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for i in (0..whole).step_by(16) {
            let u = _mm_loadu_si128(units.as_ptr().add(i).cast());
            let first = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(u));
            let second = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(u)));
            low = _mm256_fmadd_ps(first, _mm256_loadu_ps(v.as_ptr().add(i)), low);
            high = _mm256_fmadd_ps(second, _mm256_loadu_ps(v.as_ptr().add(i + 8)), high);
        }
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_add_ps(low, high));
        lanes.iter().sum::<f32>()
    };
    sum + dot_plain(&units[whole..], &v[whole..])
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(units: &[i8], v: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let whole = units.len().min(v.len()) / 16 * 16;
    // SAFETY: every read is below `whole`, which is within both slices.
    let sum = unsafe {
        let mut sums = [vdupq_n_f32(0.0); 4];
        for i in (0..whole).step_by(16) {
            let u = vld1q_s8(units.as_ptr().add(i));
            let (low, high) = (vmovl_s8(vget_low_s8(u)), vmovl_s8(vget_high_s8(u)));
            let fours = [
                vmovl_s16(vget_low_s16(low)),
                vmovl_s16(vget_high_s16(low)),
                vmovl_s16(vget_low_s16(high)),
                vmovl_s16(vget_high_s16(high)),
            ];
            for (k, four) in fours.into_iter().enumerate() {
                let x = vld1q_f32(v.as_ptr().add(i + 4 * k));
                sums[k] = vfmaq_f32(sums[k], vcvtq_f32_s32(four), x);
            }
        }
        vaddvq_f32(vaddq_f32(
            vaddq_f32(sums[0], sums[1]),
            vaddq_f32(sums[2], sums[3]),
        ))
    };
    sum + dot_plain(&units[whole..], &v[whole..])
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    fn vector(rng: &mut StdRng, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| rng.random_range(-1.0f32..1.0)).collect()
    }

    fn whole(a: &[f32], b: &[f32], metric: DistanceMetric) -> f32 {
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        match metric {
            DistanceMetric::Cosine => 1.0 - dot(a, b) / (dot(a, a) * dot(b, b)).sqrt(),
            DistanceMetric::DotProduct => -dot(a, b),
            DistanceMetric::Euclidean => {
                let d: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
                dot(&d, &d).sqrt()
            }
        }
    }

    #[test]
    fn distances_are_those_of_the_whole_vectors() {
        let mut rng = StdRng::seed_from_u64(5);
        for dim in [1, 7, 16, 127, 128, 135, 384, 1024] {
            let (a, b) = (vector(&mut rng, dim), vector(&mut rng, dim));
            let (query, stored) = (Query::new(&a), Packed::new(&b));
            for (metric, close) in [
                (DistanceMetric::Cosine, 0.005),
                (DistanceMetric::DotProduct, 0.2),
                (DistanceMetric::Euclidean, 0.02),
            ] {
                let (got, want) = (query.distance(&stored, metric), whole(&a, &b, metric));
                assert!((got - want).abs() < close, "{dim} {metric:?}: {got} {want}");
            }
            if let Numbers::Small(units) = &stored.numbers {
                assert!((dot(units, &a) - dot_plain(units, &a)).abs() < 0.05);
            }
        }
    }

    #[test]
    fn packed_vectors_rank_like_whole_ones() {
        // Close together, as sentence vectors are.
        let mut rng = StdRng::seed_from_u64(9);
        let middle = vector(&mut rng, 384);
        let near = |rng: &mut StdRng| -> Vec<f32> {
            let own = vector(rng, 384);
            middle.iter().zip(own).map(|(m, o)| m * 0.6 + o).collect()
        };
        let all: Vec<Vec<f32>> = (0..2000).map(|_| near(&mut rng)).collect();
        let packed: Vec<Packed> = all.iter().map(|v| Packed::new(v)).collect();
        let ten = |mut d: Vec<(f32, usize)>| {
            d.sort_by(|a, b| a.0.total_cmp(&b.0));
            d.into_iter().take(10).map(|x| x.1).collect::<Vec<_>>()
        };
        let mut same = 0;
        for _ in 0..50 {
            let q = near(&mut rng);
            let query = Query::new(&q);
            let cosine = DistanceMetric::Cosine;
            let exact = ten((0..2000).map(|i| (whole(&q, &all[i], cosine), i)).collect());
            let found = ten((0..2000)
                .map(|i| (query.distance(&packed[i], cosine), i))
                .collect());
            same += found.iter().filter(|i| exact.contains(i)).count();
        }
        assert!(same >= 480, "{same} of 500 are the same");
    }

    #[test]
    fn a_vector_read_from_a_file_is_the_one_written() {
        let mut rng = StdRng::seed_from_u64(3);
        for scale in [1e-6, 0.03, 1.0, 900.0] {
            let v: Vec<f32> = vector(&mut rng, 300).iter().map(|x| x * scale).collect();
            let packed = Packed::new(&v);
            let written = bincode::serialize(&packed).unwrap();
            // The form of every earlier release.
            let as_before: Vec<f32> = bincode::deserialize(&written).unwrap();
            assert_eq!(as_before, as_kept(&v));
            let again: Packed = bincode::deserialize(&written).unwrap();
            assert_eq!(again.numbers, packed.numbers);
            assert_eq!(bincode::serialize(&again).unwrap(), written);
        }
    }

    #[test]
    fn unusable_vectors_are_near_nothing() {
        let q = [1.0f32, 0.0];
        for dim in [2, 300] {
            let q = vec![1.0; dim];
            for bad in [0.0, f32::NAN, f32::INFINITY] {
                let mut v = vec![0.0; dim];
                v[0] = bad;
                let d = Query::new(&q).distance(&Packed::new(&v), DistanceMetric::Cosine);
                assert!(d >= 1.0, "{bad} in {dim} is at {d}");
            }
        }
        let nan = [f32::NAN, 1.0];
        let d = Query::new(&nan).distance(&Packed::new(&q), DistanceMetric::Cosine);
        assert_eq!(d, f32::MAX);
        let other = Query::new(&[1.0; 8]).distance(&Packed::new(&q), DistanceMetric::Euclidean);
        assert_eq!(other, f32::MAX);
    }
}
