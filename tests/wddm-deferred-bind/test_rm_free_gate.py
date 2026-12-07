"""The production RM_FREE gate retains DMA ownership metadata on every failure."""

import pathlib
import subprocess
import sys
import tempfile


source = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
start = source.index("fn free_rm_object_live(")
end = source.index("\n}", start) + 2
implementation = source[start:end]

rust = r"""
#[derive(Clone, Copy, PartialEq, Eq)]
struct NvStatus(u32);
impl NvStatus { const OK: Self = Self(0); }
struct MappedBar0;
struct GspRuntimeSession { result: Result<NvStatus, NvStatus>, calls: usize }
impl GspRuntimeSession {
    fn forward_rm_free_live(&mut self, _: &mut MappedBar0, _: u32, _: u32, _: u32)
        -> Result<NvStatus, NvStatus> {
        self.calls += 1;
        self.result
    }
}
mod klog { pub fn record(_: &[u8], _: u64, _: u64, _: u64, _: u64) {} }

fn main() {
    let mut gsp = GspRuntimeSession { result: Err(NvStatus(7)), calls: 0 };
    let mut bar = MappedBar0;
    let mut handle = 42;
    assert!(!free_rm_object_live(&mut gsp, &mut bar, 1, 2, &mut handle));
    assert_eq!(handle, 42, "RPC error must retain handle and DMA owner");
    gsp.result = Ok(NvStatus(8));
    assert!(!free_rm_object_live(&mut gsp, &mut bar, 1, 2, &mut handle));
    assert_eq!(handle, 42, "non-OK RM status must retain handle");
    gsp.result = Ok(NvStatus::OK);
    assert!(free_rm_object_live(&mut gsp, &mut bar, 1, 2, &mut handle));
    assert_eq!(handle, 0);
    assert!(free_rm_object_live(&mut gsp, &mut bar, 1, 2, &mut handle));
    assert_eq!(gsp.calls, 3, "freed handle must not be sent twice");
}
"""

with tempfile.TemporaryDirectory(prefix="nvdriver-rm-free-") as scratch:
    src = pathlib.Path(scratch) / "test.rs"
    exe = pathlib.Path(scratch) / "test.exe"
    src.write_text(rust + implementation, encoding="utf-8")
    subprocess.run([sys.argv[2], "--edition=2024", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print("RM_FREE errors preserve handle; success clears it once")
