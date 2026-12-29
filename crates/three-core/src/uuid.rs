//! Universally unique identifiers — 1:1 with Three.js `MathUtils.generateUuid`.
//!
//! Three.js identifies every object, geometry, material, texture and animation
//! clip by a UUID. The upstream implementation uses `Math.random()` (or
//! `crypto.getRandomValues` when available) and formats the result as the
//! canonical 8-4-4-4-12 lowercase hex string.
//!
//! This type lives in `three-core` (not `three-math` or `three-materials`)
//! because it is consumed by *every* resource-bearing crate — `three-materials`,
//! `three-geometries`, `three-lights`, `three-animation` — all of which depend
//! on `three-core`. Keeping it here avoids a dependency cycle.
//!
//! ```
//! use three_core::Uuid;
//! let a = Uuid::generate();
//! let b = Uuid::generate();
//! assert_ne!(a, b);
//! assert_eq!(a.to_string().len(), 36); // 8-4-4-4-12 + 4 dashes
//! ```

use std::fmt;

/// A 128-bit UUID, formatted as the canonical 8-4-4-4-12 lowercase hex string.
///
/// `#[repr(C)]` so it can be stored in `bytemuck::Pod` buffers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
#[repr(C)]
pub struct Uuid {
    bytes: [u8; 16],
}

impl Uuid {
    /// The nil UUID (`00000000-0000-0000-0000-000000000000`).
    pub const NIL: Uuid = Uuid { bytes: [0; 16] };

    /// Generate a new random UUID (RFC 4122 version 4 layout).
    ///
    /// Uses a non-cryptographic PRNG seeded from system time, process id and
    /// stack-address entropy — matching Three.js's `Math.random()` quality
    /// level. Do not use for security-sensitive purposes.
    pub fn generate() -> Self {
        let mut bytes = [0u8; 16];
        let mut state = seed_state();
        for chunk in bytes.chunks_mut(4) {
            state = xorshift32(state);
            let v = state.to_le_bytes();
            let n = chunk.len().min(4);
            chunk.copy_from_slice(&v[..n]);
        }
        // RFC 4122 version 4 / variant 1 bits.
        bytes[6] = (bytes[6] & 0x0f) | 0x40;
        bytes[8] = (bytes[8] & 0x3f) | 0x80;
        Uuid { bytes }
    }

    /// Construct from raw bytes.
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Uuid { bytes }
    }

    /// The raw 16 bytes.
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.bytes
    }

    /// Parse the canonical 8-4-4-4-12 hex string (dashes optional).
    pub fn parse(s: &str) -> Option<Self> {
        let hex: String = s.chars().filter(|c| *c != '-').collect();
        if hex.len() != 32 {
            return None;
        }
        let mut bytes = [0u8; 16];
        let digits = hex.as_bytes();
        for (i, byte) in bytes.iter_mut().enumerate() {
            let hi = hex_val(digits[2 * i])?;
            let lo = hex_val(digits[2 * i + 1])?;
            *byte = (hi << 4) | lo;
        }
        Some(Uuid { bytes })
    }

    /// `true` if this is [`Uuid::NIL`].
    pub fn is_nil(&self) -> bool {
        self.bytes == [0; 16]
    }
}

impl fmt::Display for Uuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let b = &self.bytes;
        write!(
            f,
            "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            b[0],
            b[1],
            b[2],
            b[3],
            b[4],
            b[5],
            b[6],
            b[7],
            b[8],
            b[9],
            b[10],
            b[11],
            b[12],
            b[13],
            b[14],
            b[15]
        )
    }
}

impl fmt::Debug for Uuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl AsRef<[u8]> for Uuid {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl std::str::FromStr for Uuid {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Uuid::parse(s).ok_or(())
    }
}

#[inline]
fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn xorshift32(mut x: u32) -> u32 {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    x
}

#[inline]
fn seed_state() -> u32 {
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    // `web_time` (not `std::time`) — `std::time::SystemTime::now()` panics on
    // wasm32 ("time not implemented on this platform"). UUID seeding runs during
    // scene construction, so it must work in the browser.
    let now = web_time::SystemTime::now()
        .duration_since(web_time::UNIX_EPOCH)
        .map_or(0x9e37_79b9, |d| d.as_nanos() as u64);
    // `std::process::id()` panics on wasm32 ("no pids on this platform").
    #[cfg(not(target_arch = "wasm32"))]
    let pid = u64::from(std::process::id());
    #[cfg(target_arch = "wasm32")]
    let pid = 0u64;
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut s = (now ^ (pid << 32) ^ counter.rotate_left(17) ^ 0x2545_f491) as u32;
    if s == 0 {
        s = 0x1234_5678;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn uuid_generate_unique() {
        let a = Uuid::generate();
        let b = Uuid::generate();
        assert_ne!(a, b);
    }

    #[test]
    fn uuid_format_is_canonical() {
        let u = Uuid::generate();
        let s = u.to_string();
        assert_eq!(s.len(), 36);
        assert_eq!(s.as_bytes()[8], b'-');
        assert_eq!(s.as_bytes()[13], b'-');
        assert_eq!(s.as_bytes()[18], b'-');
        assert_eq!(s.as_bytes()[23], b'-');
    }

    #[test]
    fn uuid_version_and_variant_bits() {
        let u = Uuid::generate();
        let b = u.as_bytes();
        assert_eq!(b[6] >> 4, 4); // version 4
        assert_eq!(b[8] >> 6, 2); // variant 10
    }

    #[test]
    fn uuid_parse_roundtrip() {
        let u = Uuid::generate();
        let s = u.to_string();
        assert_eq!(Uuid::parse(&s), Some(u));
        assert_eq!(Uuid::parse(&s.replace('-', "")), Some(u));
    }

    #[test]
    fn uuid_parse_invalid() {
        assert_eq!(Uuid::parse("not-a-uuid"), None);
        assert_eq!(Uuid::parse("00000000-0000-0000-0000-00000000000"), None);
        assert_eq!(Uuid::parse("zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz"), None);
    }

    #[test]
    fn uuid_nil() {
        assert!(Uuid::NIL.is_nil());
        assert!(!Uuid::generate().is_nil());
        assert_eq!(
            Uuid::NIL.to_string(),
            "00000000-0000-0000-0000-000000000000"
        );
    }

    #[test]
    fn uuid_repr_c_size() {
        assert_eq!(size_of::<Uuid>(), 16);
    }
}
