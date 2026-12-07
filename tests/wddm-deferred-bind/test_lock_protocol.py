"""Exercise the production GSP try-lock with a concurrent teardown holder."""

import pathlib
import subprocess
import sys
import tempfile


source = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
start = source.index("pub(crate) struct GspLockGuard")
end = source.index("use crate::gsp_session", start)
lock_impl = source[start:end]

rust = r"""
use std::sync::{Arc, atomic::{AtomicU32, Ordering}};
use std::time::{Duration, Instant};

#[allow(non_snake_case)]
unsafe fn KeDelayExecutionThread(_: i32, _: i32, _: &i64) {}
mod nt {
    #[allow(non_snake_case)]
    pub unsafe fn KeStallExecutionProcessor(_: u32) {}
}

fn main() {
    let lock = Arc::new(AtomicU32::new(0));
    let teardown_guard = GspLockGuard::try_acquire(&lock).expect("first owner");
    let poller_lock = Arc::clone(&lock);
    let t = std::thread::spawn(move || {
        let start = Instant::now();
        assert!(GspLockGuard::try_acquire(&poller_lock).is_none());
        assert!(start.elapsed() < Duration::from_millis(100), "poller must not wait for teardown");
    });
    t.join().unwrap();
    drop(teardown_guard);
    assert!(GspLockGuard::try_acquire(&lock).is_some(), "guard must release lock");
}
"""

with tempfile.TemporaryDirectory(prefix="nvdriver-gsp-lock-") as scratch:
    src = pathlib.Path(scratch) / "test.rs"
    exe = pathlib.Path(scratch) / "test.exe"
    src.write_text(rust + lock_impl, encoding="utf-8")
    subprocess.run([sys.argv[2], "--edition=2024", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print("GSP try-lock skips contended teardown without blocking the poller")
