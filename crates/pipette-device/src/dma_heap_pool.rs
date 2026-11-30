//! Emptying the page pool of the kernel's DMA-BUF system heap, without root.
//! On the Galaxy S26 Ultra an NPU job leaves gigabytes there (`DmaHeapPool` in
//! `/proc/meminfo`); `MemAvailable` counts them, but the next model load swaps
//! before the kernel gives them back.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

use anyhow::Context;

use crate::memory_pressure::field;

const HEAP: &str = "/dev/dma_heap/system";

/// `struct dma_heap_allocation_data` of `linux/dma-heap.h`.
#[repr(C)]
struct Allocation {
    len: u64,
    fd: u32,
    fd_flags: u32,
    heap_flags: u64,
}

/// `DMA_HEAP_IOCTL_ALLOC` of `linux/dma-heap.h`.
const ALLOC: libc::Ioctl = libc::_IOWR::<Allocation>(b'H' as u32, 0);

/// A pool this small is left alone, and a larger one after the last request is
/// a failure. An emptied pool refills to 0.1-0.16 GiB by itself.
const LEFT_KIB: u64 = 256 << 10;
/// A driver that just exited is still returning buffers, so one request can
/// leave the pool half full; a second one a second later emptied it.
const REQUESTS: u32 = 2;
const PAUSE: Duration = Duration::from_secs(1);

/// When to cut a request off, measured on S26 Ultras: the pool reads
/// [`EMPTY_KIB`] or less, or `MemFree` is down to [`FREE_FLOOR_KIB`]. The heap
/// takes free 2 MiB blocks before the pool's 4 KiB pages, so a request has to
/// run on into free memory to reach those. At 300 MiB a request was cut off
/// before them with the page cache full; the kernel's low mark is 50 MiB.
const EMPTY_KIB: u64 = 64 << 10;
const FREE_FLOOR_KIB: u64 = 150 << 10;
const LONGEST: Duration = Duration::from_secs(3);
/// A request is the pool, `MemFree` and this, so it cannot be met and end by
/// itself.
const EXTRA_KIB: u64 = 1024 << 10;
/// The child ends its own request this long after its start, for a parent
/// that died before the kill.
const ALARM_SECS: libc::c_uint = 5;

/// Empties the pool when it holds more than [`LEFT_KIB`], with up to
/// [`REQUESTS`] requests [`PAUSE`] apart, and fails when it still holds more
/// afterwards. Needs no privilege. Logs the pool's size on either side.
pub fn empty_dma_heap_pool() -> anyhow::Result<()> {
    let before_kib = Memory::read()?.pool_kib()?;
    let after_kib = (0..REQUESTS).try_fold(before_kib, |pool_kib, request| {
        if pool_kib <= LEFT_KIB {
            return Ok::<_, anyhow::Error>(pool_kib);
        }
        if request > 0 {
            std::thread::sleep(PAUSE);
        }
        cut_off_request()
    })?;
    tracing::info!(
        dma_heap_pool_before_bytes = before_kib.saturating_mul(1024),
        dma_heap_pool_after_bytes = after_kib.saturating_mul(1024),
        "emptied the DMA-BUF heap's pool"
    );
    anyhow::ensure!(
        after_kib <= LEFT_KIB,
        "DmaHeapPool is still {} MiB after {REQUESTS} requests",
        after_kib / 1024
    );
    Ok(())
}

/// Asks the heap, from a child process, for one buffer larger than the pool
/// plus free memory, and kills the child once the pool is empty. The heap
/// takes the pool's pages first. The pages of a request that a fatal signal
/// cut off become free memory; a buffer freed normally goes back to the pool.
/// Returns the pool's size afterwards.
fn cut_off_request() -> anyhow::Result<u64> {
    let start = Memory::read()?;
    let heap = File::open(HEAP).with_context(|| format!("opening {HEAP}"))?;
    let mut request = Allocation {
        len: (start.pool_kib()? + start.free_kib + EXTRA_KIB) * 1024,
        fd: 0,
        fd_flags: (libc::O_RDWR | libc::O_CLOEXEC).cast_unsigned(),
        heap_flags: 0,
    };
    // SAFETY: the child calls only async-signal-safe functions, on values
    // made before the fork.
    let child = unsafe { libc::fork() };
    anyhow::ensure!(child >= 0, "fork: {}", std::io::Error::last_os_error());
    if child == 0 {
        // SAFETY: takes no pointer.
        unsafe { libc::alarm(ALARM_SECS) };
        // SAFETY: `heap` is open, and `request` is the struct this ioctl
        // reads and writes.
        unsafe { libc::ioctl(heap.as_raw_fd(), ALLOC, &raw mut request) };
        // SAFETY: ends the child without running the parent's exit handlers.
        unsafe { libc::_exit(0) };
    }
    let watched = kill_first_on_out_of_memory(child).and_then(|()| watch());
    // SAFETY: `child` is not reaped yet, so the pid is still its own.
    unsafe { libc::kill(child, libc::SIGKILL) };
    // SAFETY: a null status pointer is allowed.
    unsafe { libc::waitpid(child, std::ptr::null_mut(), 0) };
    watched?;
    Memory::read()?.pool_kib()
}

/// A request whose kill comes late takes free memory; the kernel then ends it
/// before any other process.
fn kill_first_on_out_of_memory(child: libc::pid_t) -> anyhow::Result<()> {
    std::fs::write(format!("/proc/{child}/oom_score_adj"), "1000")
        .context("raising the child's oom_score_adj")
}

/// Returns when the request is to be cut off, or after [`LONGEST`]. Reads
/// without a pause: a request moves 5 GiB in 0.1 s.
fn watch() -> anyhow::Result<()> {
    let started = Instant::now();
    let mut now = Memory::read()?;
    while !now.cuts_request_off() && started.elapsed() < LONGEST {
        now = Memory::read()?;
    }
    Ok(())
}

/// The `/proc/meminfo` fields a request moves.
#[derive(Debug, Clone, Copy)]
struct Memory {
    free_kib: u64,
    /// `None` on a kernel without the pool. The S26 Ultra's kernel also leaves
    /// the line out while a request runs and another process reads the file.
    pool_kib: Option<u64>,
}

impl Memory {
    fn read() -> anyhow::Result<Self> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").context("reading /proc/meminfo")?;
        Self::parse(&meminfo)
    }

    fn parse(meminfo: &str) -> anyhow::Result<Self> {
        Ok(Self {
            free_kib: field(meminfo, "MemFree").context("/proc/meminfo has no MemFree")?,
            pool_kib: field(meminfo, "DmaHeapPool"),
        })
    }

    fn pool_kib(self) -> anyhow::Result<u64> {
        self.pool_kib.context("/proc/meminfo has no DmaHeapPool")
    }

    /// A read without the pool's line cuts a request off only at the floor.
    fn cuts_request_off(self) -> bool {
        self.pool_kib.is_some_and(|kib| kib <= EMPTY_KIB) || self.free_kib <= FREE_FLOOR_KIB
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::pool_still_full(Some(5437), 6100, false)]
    #[case::pool_empty(Some(64), 6100, true)]
    #[case::taking_free_memory_before_small_pages(Some(1475), 1494, false)]
    #[case::free_memory_at_the_floor(Some(1170), 150, true)]
    #[case::no_pool_line_above_the_floor(None, 1494, false)]
    #[case::no_pool_line_at_the_floor(None, 150, true)]
    fn cuts_off_at_an_empty_pool_or_the_free_memory_floor(
        #[case] pool_mib: Option<u64>,
        #[case] free_mib: u64,
        #[case] cut_off: bool,
    ) {
        let now = Memory {
            free_kib: free_mib << 10,
            pool_kib: pool_mib.map(|mib| mib << 10),
        };
        assert_eq!(now.cuts_request_off(), cut_off);
    }

    #[test]
    fn a_read_without_the_pool_line_has_no_pool_size() -> anyhow::Result<()> {
        let memory = Memory::parse("MemFree: 1024 kB\n")?;
        assert_eq!(memory.free_kib, 1024);
        assert!(memory.pool_kib().is_err());
        Ok(())
    }

    #[test]
    fn reads_the_fields_a_request_moves() -> anyhow::Result<()> {
        let memory = Memory::parse("MemFree: 2048 kB\nDmaHeapPool: 4096 kB\n")?;
        assert_eq!((memory.free_kib, memory.pool_kib()?), (2048, 4096));
        Ok(())
    }
}
