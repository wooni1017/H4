//! Monotonic hardware clock for zero-allocation L1 subframe telemetry.
//!
//! Uses `QueryPerformanceCounter` on Windows and `std::time::Instant` monotonic
//! anchor on Unix/macOS (backed by `CLOCK_MONOTONIC` / `mach_continuous_time`).

use std::time::Instant;

/// Monotonic clock source returning nanosecond timestamps.
pub trait MonotonicClockSource: Send + Sync {
    /// Returns a monotonically non-decreasing timestamp in nanoseconds.
    fn now_ns(&self) -> u64;
}

/// Hardware-backed monotonic clock with zero heap allocations.
#[derive(Debug, Clone)]
pub struct MonotonicClock {
    #[cfg(target_os = "windows")]
    qpc_freq_hz: u64,
    #[cfg(target_os = "windows")]
    qpc_origin: i64,
    #[cfg(not(target_os = "windows"))]
    anchor: Instant,
}

impl MonotonicClock {
    /// Creates a new monotonic clock anchored at construction time.
    pub fn new() -> Self {
        #[cfg(target_os = "windows")]
        {
            let mut freq: i64 = 0;
            let mut origin: i64 = 0;
            // SAFETY: Pointers are valid stack locals; kernel32 QPC/QPF never fail on WinXP+.
            unsafe {
                win32::QueryPerformanceFrequency(&mut freq);
                win32::QueryPerformanceCounter(&mut origin);
            }
            Self {
                qpc_freq_hz: if freq > 0 { freq as u64 } else { 1_000_000_000 },
                qpc_origin: origin,
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            Self {
                anchor: Instant::now(),
            }
        }
    }

    /// Reads the current monotonic timestamp in nanoseconds relative to clock creation.
    #[inline]
    pub fn now_ns(&self) -> u64 {
        #[cfg(target_os = "windows")]
        {
            let mut counter: i64 = 0;
            // SAFETY: `counter` is a valid stack local.
            unsafe {
                win32::QueryPerformanceCounter(&mut counter);
            }
            let delta_ticks = counter.saturating_sub(self.qpc_origin).max(0) as u128;
            ((delta_ticks * 1_000_000_000u128) / (self.qpc_freq_hz as u128)) as u64
        }
        #[cfg(not(target_os = "windows"))]
        {
            self.anchor.elapsed().as_nanos() as u64
        }
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MonotonicClockSource for MonotonicClock {
    #[inline]
    fn now_ns(&self) -> u64 {
        MonotonicClock::now_ns(self)
    }
}

/// Keeps `Instant` imported cleanly on Windows for any fallback/testing helpers.
#[allow(dead_code)]
#[inline]
pub fn instant_elapsed_ns(anchor: Instant) -> u64 {
    anchor.elapsed().as_nanos() as u64
}

#[cfg(target_os = "windows")]
mod win32 {
    #[link(name = "kernel32")]
    extern "system" {
        pub fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32;
        pub fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_clock_is_non_decreasing() {
        let clock = MonotonicClock::new();
        let t1 = clock.now_ns();
        let mut sum = 0u64;
        for i in 0..10_000u64 {
            sum = sum.wrapping_add(i);
        }
        let t2 = clock.now_ns();
        assert!(t2 >= t1, "monotonic clock went backwards: t1={t1}, t2={t2}, sum={sum}");
    }
}
