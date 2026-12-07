"""Exercise the production admin pointer lease during StopDevice rundown."""

import pathlib
import subprocess
import sys
import tempfile


source = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
start = source.index("pub fn set_active_adapter_ctx(")
end = source.index("fn admin_product_name(", start)
implementation = source[start:end]

rust = r"""
use std::sync::{Mutex, atomic::{AtomicPtr, AtomicU32, Ordering}};
use std::sync::mpsc;
use std::time::{Duration, Instant};

struct SpinLock(Mutex<()>);
impl SpinLock {
    const fn uninit() -> Self { Self(Mutex::new(())) }
    unsafe fn lock_raise_to_dpc(&self) -> std::sync::MutexGuard<'_, ()> { self.0.lock().unwrap() }
}
struct WddmAdapterContext { admin_users: AtomicU32 }
static ACTIVE_ADAPTER_LOCK: SpinLock = SpinLock::uninit();
static ACTIVE_ADAPTER_CTX: AtomicPtr<WddmAdapterContext> = AtomicPtr::new(std::ptr::null_mut());
mod klog { pub fn record(_: &[u8], _: u64, _: u64, _: u64, _: u64) {} }
#[allow(non_snake_case)]
unsafe fn KeQueryUnbiasedInterruptTime() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64 / 100
}
#[allow(non_snake_case)]
unsafe fn KeDelayExecutionThread(_: i32, _: i32, _: &i64) { std::thread::sleep(Duration::from_millis(1)); }

fn main() {
    let ctx = Box::into_raw(Box::new(WddmAdapterContext { admin_users: AtomicU32::new(0) }));
    set_active_adapter_ctx(ctx);
    let lease = ActiveAdapterLease::acquire().expect("first admin user");
    let (done_tx, done_rx) = mpsc::channel();
    let ctx_addr = ctx as usize;
    let stop = std::thread::spawn(move || {
        done_tx.send(begin_admin_stop(ctx_addr as *mut WddmAdapterContext)).unwrap();
    });
    let deadline = Instant::now() + Duration::from_secs(1);
    while !ACTIVE_ADAPTER_CTX.load(Ordering::Acquire).is_null() && Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert!(ACTIVE_ADAPTER_CTX.load(Ordering::Acquire).is_null());
    assert!(ActiveAdapterLease::acquire().is_none(), "new admin user after Stop");
    assert!(done_rx.try_recv().is_err(), "Stop must wait for old user");
    drop(lease);
    assert!(done_rx.recv_timeout(Duration::from_secs(1)).unwrap());
    stop.join().unwrap();
    unsafe { drop(Box::from_raw(ctx)); }
}
"""

with tempfile.TemporaryDirectory(prefix="nvdriver-admin-rundown-") as scratch:
    src = pathlib.Path(scratch) / "test.rs"
    exe = pathlib.Path(scratch) / "test.exe"
    src.write_text(rust + implementation, encoding="utf-8")
    subprocess.run([sys.argv[2], "--edition=2024", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print("Admin lease drains before Stop and prevents later pointer access")
