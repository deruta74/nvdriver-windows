"""Exercise the SM value written to the production compute setup pushbuffer."""

import pathlib
import re
import subprocess
import sys
import tempfile


hw_source = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
dxgk_source = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")
rustc = sys.argv[3]

write = re.search(r"ptr::write_volatile\(\s*pb\.add\(3\)\s*,", hw_source)
assert write is not None, "compute setup no longer writes the SM word"
sm_expression = hw_source[write.end() : hw_source.index(");", write.end())].strip()
sm_expression = sm_expression.rstrip(",").strip()

rust = f"""
fn compute_setup_sm_word(pci_device_id: u16) -> u32 {{
    {sm_expression}
}}

fn main() {{
    assert_eq!(compute_setup_sm_word(0x2f04), 48, "RTX 5070 GB205 has 48 SMs");
    assert_eq!(compute_setup_sm_word(0x2b85), 170, "RTX 5090 GB202 keeps 170 SMs");
}}
"""

with tempfile.TemporaryDirectory(prefix="nvdriver-gb205-sm-") as scratch:
    source = pathlib.Path(scratch) / "sm.rs"
    exe = pathlib.Path(scratch) / "sm.exe"
    source.write_text(rust, encoding="utf-8")
    subprocess.run([rustc, "--edition=2024", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)

submit = dxgk_source[dxgk_source.index("hw.submit_d3d_async(") :]
submit = submit[: submit.index(")")]
assert "ctx.adapter.pci_device_id" in submit, "D3D submission must pass the adapter PCI ID"

print("RTX 5070 compute setup uses 48 SMs; RTX 5090 keeps 170")
