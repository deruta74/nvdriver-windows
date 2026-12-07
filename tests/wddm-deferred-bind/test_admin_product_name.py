"""Admin GPU name is selected from the current PCI device, including RTX 5070."""

import pathlib
import subprocess
import sys
import tempfile


source = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
start = source.index("fn admin_product_name(")
end = source.index("\n}", start) + 2
implementation = source[start:end]

rust = r"""
struct GpuAdapter { pci_device_id: u16 }
struct WddmAdapterContext { adapter: GpuAdapter }
mod nv_win_core {
    pub mod hardware {
        pub struct Product { pub name: &'static str }
        static RTX5070: Product = Product { name: "NVIDIA GeForce RTX 5070" };
        static RTX5090: Product = Product { name: "NVIDIA GeForce RTX 5090" };
        pub fn admit_pci_device(vendor: u16, device: u16) -> Option<&'static Product> {
            if vendor != 0x10de { return None; }
            match device { 0x2f04 => Some(&RTX5070), 0x2b85 => Some(&RTX5090), _ => None }
        }
    }
}

fn main() {
    let mut ctx = WddmAdapterContext { adapter: GpuAdapter { pci_device_id: 0x2f04 } };
    assert_eq!(admin_product_name(&mut ctx), b"NVIDIA GeForce RTX 5070");
    ctx.adapter.pci_device_id = 0x2b85;
    assert_eq!(admin_product_name(&mut ctx), b"NVIDIA GeForce RTX 5090");
    assert_eq!(admin_product_name(std::ptr::null_mut()), b"NVIDIA GPU");
}
"""

with tempfile.TemporaryDirectory(prefix="nvdriver-admin-name-") as scratch:
    src = pathlib.Path(scratch) / "test.rs"
    exe = pathlib.Path(scratch) / "test.exe"
    src.write_text(rust + implementation, encoding="utf-8")
    subprocess.run([sys.argv[2], "--edition=2024", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print("Admin GPU name follows RTX 5070 PCI identity")
