"""Run the production pending-bind task coalescer with a bounded table."""

import pathlib
import subprocess
import sys
import tempfile


source = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
start = source.rfind("#[derive(Clone, Copy)]", 0, source.index("struct PendingBind {"))
end = source.index("\n/// Validate the complete GPU-visible range", start)
implementation = source[start:end]

rust = r"""
fn main() {
    let mut tasks = [PendingBind::empty(); 2];
    assert!(upsert_bind_task(&mut tasks, 10, 0, 0x1000, 1));
    assert!(upsert_bind_task(&mut tasks, 10, 0, 0x2000, 1));
    assert_eq!(tasks.iter().filter(|t| t.active != 0).count(), 1,
               "root move must update one context task");
    assert_eq!(tasks[0].root_pd2_pa, 0x2000);
    assert!(upsert_bind_task(&mut tasks, 11, 1, 0x3000, 0));
    assert!(!upsert_bind_task(&mut tasks, 12, 2, 0x4000, 1),
            "full table must report exhaustion");
    clear_bind_task(&mut tasks, 10);
    assert!(upsert_bind_task(&mut tasks, 12, 2, 0x4000, 1));
}
"""

with tempfile.TemporaryDirectory(prefix="nvdriver-bind-tasks-") as scratch:
    src = pathlib.Path(scratch) / "test.rs"
    exe = pathlib.Path(scratch) / "test.exe"
    src.write_text(implementation + rust, encoding="utf-8")
    subprocess.run([sys.argv[2], "--edition=2024", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print("Pending root tasks coalesce by context and bound table exhaustion")
