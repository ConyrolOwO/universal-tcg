//! 可保存与重放的纯整数随机源。

use std::{fmt, ops::Range};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RngError {
    AllZeroState,
    EmptyRange,
    TapeExhausted { cursor: usize },
    InvalidCursor { cursor: usize, len: usize },
}

impl fmt::Display for RngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::AllZeroState => f.write_str("xoshiro256++ state cannot be all zero"),
            Self::EmptyRange => f.write_str("random range must contain at least one value"),
            Self::TapeExhausted { cursor } => {
                write!(f, "scripted random tape exhausted at word {cursor}")
            }
            Self::InvalidCursor { cursor, len } => {
                write!(
                    f,
                    "scripted random cursor {cursor} exceeds tape length {len}"
                )
            }
        }
    }
}

impl std::error::Error for RngError {}

/// 按确定顺序返回完整的 64 位字。有限脚本耗尽时返回错误。
pub trait RngSource {
    fn next_u64(&mut self) -> Result<u64, RngError>;
}

/// 32 字节对局随机状态，可用相同种子或快照重放。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub struct Xoshiro256PlusPlus([u64; 4]);

impl Xoshiro256PlusPlus {
    /// 用四个连续 SplitMix64 输出扩展种子。所有 u64 种子均有效。
    pub fn from_seed(mut seed: u64) -> Self {
        Self(std::array::from_fn(|_| split_mix_word(&mut seed)))
    }

    /// 按状态字顺序写出四个小端 u64。
    pub fn to_le_bytes(&self) -> [u8; 32] {
        let mut bytes = [0; 32];
        for (destination, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(self.0) {
            *destination = word.to_le_bytes();
        }
        bytes
    }

    /// 从小端格式恢复当前位置。拒绝 xoshiro 的全零吸收态。
    pub fn from_le_bytes(bytes: [u8; 32]) -> Result<Self, RngError> {
        let [a, b, c, d] = bytes.as_chunks::<8>().0 else {
            unreachable!()
        };
        let state = [*a, *b, *c, *d].map(u64::from_le_bytes);
        if state == [0; 4] {
            return Err(RngError::AllZeroState);
        }
        Ok(Self(state))
    }
}

impl RngSource for Xoshiro256PlusPlus {
    #[inline]
    fn next_u64(&mut self) -> Result<u64, RngError> {
        let [a, b, c, d] = self.0;
        let word = a.wrapping_add(d).rotate_left(23).wrapping_add(a);
        let mixed_d = d ^ b;
        self.0 = [
            a ^ mixed_d,
            b ^ c ^ a,
            c ^ a ^ (b << 17),
            mixed_d.rotate_left(45),
        ];
        Ok(word)
    }
}

fn split_mix_word(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut word = *seed;
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    word ^ (word >> 31)
}

/// 将只读脚本和当前位置分开，按原始随机字逐项重放。
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScriptedRng<'a> {
    tape: &'a [u64],
    cursor: usize,
}

impl<'a> ScriptedRng<'a> {
    pub const fn new(tape: &'a [u64]) -> Self {
        Self { tape, cursor: 0 }
    }

    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn set_cursor(&mut self, cursor: usize) -> Result<(), RngError> {
        if cursor > self.tape.len() {
            return Err(RngError::InvalidCursor {
                cursor,
                len: self.tape.len(),
            });
        }
        self.cursor = cursor;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
    }
}

impl RngSource for ScriptedRng<'_> {
    fn next_u64(&mut self) -> Result<u64, RngError> {
        let word = *self.tape.get(self.cursor).ok_or(RngError::TapeExhausted {
            cursor: self.cursor,
        })?;
        self.cursor += 1;
        Ok(word)
    }
}

/// 用 Lemire 的乘高位与拒绝法均匀选择 `[0, upper)`。
/// 区间非空时至少消耗一个 64 位随机字。
pub fn uniform_below(rng: &mut (impl RngSource + ?Sized), upper: u64) -> Result<u64, RngError> {
    if upper == 0 {
        return Err(RngError::EmptyRange);
    }
    let mut product = u128::from(rng.next_u64()?) * u128::from(upper);
    if (product as u64) < upper {
        let reject_below = upper.wrapping_neg() % upper;
        while (product as u64) < reject_below {
            product = u128::from(rng.next_u64()?) * u128::from(upper);
        }
    }
    Ok((product >> 64) as u64)
}

/// 在给定左闭右开区间内均匀选择。
pub fn uniform_range(
    rng: &mut (impl RngSource + ?Sized),
    range: Range<u64>,
) -> Result<u64, RngError> {
    let width = range
        .end
        .checked_sub(range.start)
        .ok_or(RngError::EmptyRange)?;
    Ok(range.start + uniform_below(rng, width)?)
}

/// 用从末端向前的 Fisher–Yates 原地洗牌。
/// 随机源出错时保留已完成的交换和已消耗的随机字。
pub fn shuffle<T>(values: &mut [T], rng: &mut (impl RngSource + ?Sized)) -> Result<(), RngError> {
    for end in (1..values.len()).rev() {
        let choice = uniform_below(rng, (end + 1) as u64)? as usize;
        values.swap(end, choice);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_state_and_words_match_reference_algorithms() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0);
        let expected_seed = [
            0xe220_a839_7b1d_cdaf_u64,
            0x6e78_9e6a_a1b9_65f4,
            0x06c4_5d18_8009_454f,
            0xf88b_b8a8_724c_81ec,
        ];
        let expected_seed: Vec<_> = expected_seed
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        assert_eq!(rng.to_le_bytes().as_slice(), expected_seed);
        for expected in [
            0x5317_5d61_490b_23df,
            0x61da_6f3d_c380_d507,
            0x5c0f_df91_ec9a_7bfc,
            0x02ee_bf8c_3bbe_5e1a,
            0x7eca_04eb_af4a_5eea,
            0x0543_c377_57f0_8d9a,
            0xdb74_90c7_5ab5_026e,
            0xd873_43e6_464b_c959,
        ] {
            assert_eq!(rng.next_u64(), Ok(expected));
        }
        let mut another = Xoshiro256PlusPlus::from_seed(1);
        assert_eq!(another.next_u64(), Ok(0xcfc5_d07f_6f03_c29b));
        assert_eq!(another.next_u64(), Ok(0xbf42_4132_963f_e08d));
    }

    #[test]
    fn snapshots_are_little_endian_and_resume_the_same_shuffle_and_words() {
        assert_eq!(size_of::<Xoshiro256PlusPlus>(), 32);
        assert_eq!(
            Xoshiro256PlusPlus::from_le_bytes([0; 32]),
            Err(RngError::AllZeroState)
        );
        let raw = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
            25, 26, 27, 28, 29, 30, 31, 32,
        ];
        let mut first = Xoshiro256PlusPlus::from_le_bytes(raw).unwrap();
        assert_eq!(first.0[0], 0x0807_0605_0403_0201);
        assert_eq!(first.0[3], 0x201f_1e1d_1c1b_1a19);
        assert_eq!(first.to_le_bytes(), raw);
        first.next_u64().unwrap();
        let mut second = Xoshiro256PlusPlus::from_le_bytes(first.to_le_bytes()).unwrap();
        let mut first_values = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut second_values = first_values;
        shuffle(&mut first_values, &mut first).unwrap();
        shuffle(&mut second_values, &mut second).unwrap();
        assert_eq!(first_values, second_values);
        for _ in 0..32 {
            assert_eq!(first.next_u64(), second.next_u64());
        }
        assert_eq!(first.to_le_bytes(), second.to_le_bytes());
    }

    #[test]
    fn scripted_cursor_replays_and_reports_exact_exhaustion() {
        let mut rng = ScriptedRng::new(&[0, 13]);
        assert_eq!(rng.next_u64(), Ok(0));
        let cursor = rng.cursor();
        assert_eq!(rng.next_u64(), Ok(13));
        assert_eq!(rng.next_u64(), Err(RngError::TapeExhausted { cursor: 2 }));
        assert_eq!(
            rng.set_cursor(3),
            Err(RngError::InvalidCursor { cursor: 3, len: 2 })
        );
        assert_eq!(rng.cursor(), 2);
        rng.set_cursor(cursor).unwrap();
        assert_eq!(rng.next_u64(), Ok(13));
        rng.reset();
        assert_eq!(rng.next_u64(), Ok(0));
    }

    #[test]
    fn lemire_rejects_below_threshold_and_accepts_the_exact_boundary() {
        let mut rng = ScriptedRng::new(&[2, u64::MAX, 0, u64::MAX]);
        assert_eq!(uniform_below(&mut rng, (1 << 63) + 1), Ok(1 << 63));
        assert_eq!(rng.cursor(), 2);
        assert_eq!(uniform_below(&mut rng, u64::MAX), Ok(u64::MAX - 1));
        assert_eq!(rng.cursor(), 4);
        assert_eq!(uniform_below(&mut rng, 0), Err(RngError::EmptyRange));
        assert_eq!(uniform_range(&mut rng, 2..2), Err(RngError::EmptyRange));
        let (start, end) = (3, 2);
        assert_eq!(
            uniform_range(&mut rng, start..end),
            Err(RngError::EmptyRange)
        );
        let mut rng = ScriptedRng::new(&[u64::MAX, 0]);
        assert_eq!(
            uniform_range(&mut rng, u64::MAX - 3..u64::MAX),
            Ok(u64::MAX - 1)
        );
        assert_eq!(uniform_below(&mut rng, 1), Ok(0));
        assert_eq!(rng.cursor(), 2);
    }

    #[test]
    fn shuffle_matches_a_fixed_permutation_and_exposes_tape_failure() {
        let mut values = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        shuffle(&mut values, &mut Xoshiro256PlusPlus::from_seed(123)).unwrap();
        assert_eq!(values, [8, 1, 2, 4, 9, 0, 3, 5, 7, 6]);

        let mut exhausted = ScriptedRng::new(&[1]);
        let mut values = [0, 1, 2];
        assert_eq!(
            shuffle(&mut values, &mut exhausted),
            Err(RngError::TapeExhausted { cursor: 1 })
        );
        assert_eq!(values, [2, 1, 0]);
        shuffle(&mut values[..0], &mut exhausted).unwrap();
        shuffle(&mut values[..1], &mut exhausted).unwrap();
        assert_eq!(exhausted.cursor(), 1);
    }
}
