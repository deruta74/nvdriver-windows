"""A moved root can retire a channel only after its WDDM fence is reported."""

import pathlib
import subprocess
import sys
import tempfile


source = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
start = source.index("fn channel_rebind_idle(")
end = source.index("\n}", start) + 2
implementation = source[start:end]

rust = r"""
use std::sync::atomic::{AtomicU32, Ordering};

struct HwChannel {
    submitted_fence: AtomicU32,
    notified_fence: AtomicU32,
}

fn main() {
    let ch = HwChannel {
        submitted_fence: AtomicU32::new(9),
        notified_fence: AtomicU32::new(8),
    };
    assert!(!channel_rebind_idle(&ch), "in-flight work owns old channel DMA");
    ch.notified_fence.store(9, Ordering::Release);
    assert!(channel_rebind_idle(&ch), "reported work may be retired");
}
"""

with tempfile.TemporaryDirectory(prefix="nvdriver-rebind-idle-") as scratch:
    src = pathlib.Path(scratch) / "test.rs"
    exe = pathlib.Path(scratch) / "test.exe"
    src.write_text(rust + implementation, encoding="utf-8")
    subprocess.run([sys.argv[2], "--edition=2024", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print("Moved-root retire waits for reported WDDM fence")
