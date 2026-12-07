//! OS-agnostic GPU adapter lifecycle and MMIO probing boundary.
//! Mirrors `nvdriver/src/nvidia/src/gpu.rs` for Windows WDDM miniport states.

pub mod ada_tensor_unlock;
pub mod chip_arch;
pub mod display;
pub mod fan_cooler;
pub mod fsp;
pub mod ga10x_gsp;
pub mod gsp_boot;
pub mod gsp_image;
pub mod gsp_live;
pub mod gsp_pointer_controls;
pub mod gsp_rpc;
pub mod gsp_sequencer;
pub mod gsp_split_turing;
pub mod gsp_transport;
pub mod nvlink;
pub mod ofa_nvjpg;
pub mod pre_gsp;
pub mod rc_watchdog;
pub mod rtd3_pm;
pub mod sync_timeline;
pub mod video_falcon;

use crate::hardware;
use chip_arch::{ArchFamily, BootId, NV_PMC_BOOT_0, NV_PMC_BOOT_42};
use gsp_boot::{driver_store_gsp_filename, GspAbiVersion, DEFAULT_GSP_ABI};
use nv_win_abi::wddm::PciResourceBar;
use nv_win_abi::NvStatus;

/// BAR0 mirror of PCI Configuration Space offset `0x00` (Vendor ID [15:0], Device ID [31:16]).
pub const NV_PCFG_VENDOR_DEVICE: u32 = 0x0008_8000;
/// PCI configuration mirror on Hopper and Blackwell GB20x.
const NV_EP_PCFGM_BASE: u32 = 0x0009_2000;
/// BAR0 value returned when an MMIO read raises a PRI fault.
const PRI_FAULT_READ: u32 = 0xbadf_1100;
/// NVIDIA PCI Vendor ID (`0x10DE`).
pub const PCI_VENDOR_ID_NVIDIA: u16 = 0x10de;

/// Safe MMIO access trait implemented by `kernel-wddm` (over `MmMapIoSpaceEx`)
/// and by offline host unit tests.
pub trait MmioAccess {
    fn read32(&self, offset: u32) -> u32;
    fn write32(&mut self, offset: u32, value: u32);
}

/// Type 0 PCI header fields carried by the R620 GSP initialization message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciConfigIdentity {
    pub mirror_base: u32,
    pub vendor_device: u32,
    pub subsystem: u32,
    pub revision: u8,
}

impl PciConfigIdentity {
    pub fn read(mmio: &impl MmioAccess) -> Option<Self> {
        for mirror_base in [NV_EP_PCFGM_BASE, NV_PCFG_VENDOR_DEVICE] {
            let vendor_device = mmio.read32(mirror_base);
            if vendor_device as u16 != PCI_VENDOR_ID_NVIDIA
                || matches!(vendor_device >> 16, 0 | 0xffff)
            {
                continue;
            }

            let header = mmio.read32(mirror_base + 0x0c);
            if header == PRI_FAULT_READ || (header >> 16) & 0x7f != 0 {
                continue;
            }

            let class_revision = mmio.read32(mirror_base + 0x08);
            let subsystem = mmio.read32(mirror_base + 0x2c);
            if matches!(class_revision, 0 | u32::MAX | PRI_FAULT_READ)
                || matches!(subsystem, u32::MAX | PRI_FAULT_READ)
            {
                continue;
            }

            return Some(Self {
                mirror_base,
                vendor_device,
                subsystem,
                revision: class_revision as u8,
            });
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterLifecycle {
    Added,
    Started,
    Stopped,
    Removed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbedIdentity {
    pub boot0: u32,
    pub boot42: u32,
    pub boot_id: BootId,
    pub arch_family: ArchFamily,
    pub gsp_abi: GspAbiVersion,
    pub gsp_firmware: Option<&'static str>,
}

/// Core per-GPU adapter state owned by `kernel-wddm`'s WDDM miniport context.
#[derive(Clone, Copy, Debug)]
pub struct GpuAdapter {
    pub lifecycle: AdapterLifecycle,
    pub bar0: PciResourceBar,
    pub bar1: PciResourceBar,
    pub bar2: PciResourceBar,
    pub pci_device_id: u16,
    pub identity: Option<ProbedIdentity>,
}

impl GpuAdapter {
    pub const fn new_added() -> Self {
        Self {
            lifecycle: AdapterLifecycle::Added,
            bar0: PciResourceBar {
                bar_index: 0,
                flags: 0,
                physical_address: 0,
                size: 0,
            },
            bar1: PciResourceBar {
                bar_index: 1,
                flags: 0,
                physical_address: 0,
                size: 0,
            },
            bar2: PciResourceBar {
                bar_index: 2,
                flags: 0,
                physical_address: 0,
                size: 0,
            },
            pci_device_id: 0,
            identity: None,
        }
    }

    /// Probes `PMC_BOOT_0`, `PMC_BOOT_42`, and `NV_PCFG` over BAR0, verifying multi-gen PCI
    /// admission when a live NVIDIA PCI Device ID is present, and transitions `Added|Stopped -> Started`.
    pub fn start_with_bars_mmio(
        &mut self,
        bar0: PciResourceBar,
        bar1: PciResourceBar,
        bar2: PciResourceBar,
        mmio: &impl MmioAccess,
    ) -> Result<ProbedIdentity, NvStatus> {
        if !matches!(
            self.lifecycle,
            AdapterLifecycle::Added | AdapterLifecycle::Stopped
        ) {
            return Err(NvStatus::STATE_IN_USE);
        }
        if bar0.size < 0x1000 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }

        let boot0 = mmio.read32(NV_PMC_BOOT_0);
        let boot42 = mmio.read32(NV_PMC_BOOT_42);
        if boot0 == u32::MAX || boot42 == u32::MAX {
            return Err(NvStatus::INSUFFICIENT_RESOURCES);
        }

        // Verify PCI admission when BAR0 mirrors live NVIDIA PCI config space (`0x88000`).
        let pcfg_id = mmio.read32(NV_PCFG_VENDOR_DEVICE);
        let mut pci_dev_id = 0u16;
        if pcfg_id != 0 && pcfg_id != u32::MAX {
            let vendor = (pcfg_id & 0xffff) as u16;
            let device = (pcfg_id >> 16) as u16;
            if vendor == PCI_VENDOR_ID_NVIDIA && device != 0 {
                hardware::admit_pci_device(vendor, device).ok_or(NvStatus::NOT_SUPPORTED)?;
                pci_dev_id = device;
            }
        }

        let boot_id = BootId::decode(boot0, boot42);
        let arch_family = boot_id.arch_family().ok_or(NvStatus::NOT_SUPPORTED)?;
        let identity = ProbedIdentity {
            boot0,
            boot42,
            boot_id,
            arch_family,
            gsp_abi: DEFAULT_GSP_ABI,
            gsp_firmware: driver_store_gsp_filename(arch_family),
        };

        self.bar0 = bar0;
        self.bar1 = bar1;
        self.bar2 = bar2;
        self.pci_device_id = pci_dev_id;
        self.identity = Some(identity);
        self.lifecycle = AdapterLifecycle::Started;
        Ok(identity)
    }

    /// Convenience wrapper over [`Self::start_with_bars_mmio`] for BAR0 + BAR1 callers.
    pub fn start_with_mmio(
        &mut self,
        bar0: PciResourceBar,
        bar1: PciResourceBar,
        mmio: &impl MmioAccess,
    ) -> Result<ProbedIdentity, NvStatus> {
        self.start_with_bars_mmio(bar0, bar1, PciResourceBar::default(), mmio)
    }

    pub fn stop(&mut self) {
        if self.lifecycle == AdapterLifecycle::Started {
            self.lifecycle = AdapterLifecycle::Stopped;
        }
    }

    pub fn remove(&mut self) {
        self.lifecycle = AdapterLifecycle::Removed;
        self.identity = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockMmio<'a> {
        boot0: u32,
        boot42: u32,
        pci_registers: &'a [(u32, u32)],
    }

    impl MmioAccess for MockMmio<'_> {
        fn read32(&self, offset: u32) -> u32 {
            match offset {
                NV_PMC_BOOT_0 => self.boot0,
                NV_PMC_BOOT_42 => self.boot42,
                _ => self
                    .pci_registers
                    .iter()
                    .find(|(address, _)| *address == offset)
                    .map_or(0, |(_, value)| *value),
            }
        }
        fn write32(&mut self, _offset: u32, _value: u32) {}
    }

    #[test]
    fn reads_gsp_pci_identity_for_gb205_and_gb202() {
        for (vendor_device, subsystem) in [(0x2f04_10de, 0x89e6_1043), (0x2b85_10de, 0x1761_19da)] {
            let mmio = MockMmio {
                boot0: 0,
                boot42: 0,
                pci_registers: &[
                    (0x0009_2000, vendor_device),
                    (0x0009_2008, 0x0300_00a1),
                    (0x0009_200c, 0x0080_0000),
                    (0x0009_202c, subsystem),
                    (0x0008_8000, 0x2b85_10de),
                ],
            };
            assert_eq!(
                PciConfigIdentity::read(&mmio),
                Some(PciConfigIdentity {
                    mirror_base: 0x0009_2000,
                    vendor_device,
                    subsystem,
                    revision: 0xa1,
                })
            );
        }
    }

    #[test]
    fn rejects_missing_or_unreadable_gsp_pci_identity() {
        for registers in [
            &[(0x0009_2000, u32::MAX)][..],
            &[(0x0009_2000, 0x2f04_10de)],
            &[
                (0x0009_2000, 0x2f04_10de),
                (0x0009_2008, 0x0300_00a1),
                (0x0009_202c, 0xbadf_1100),
            ],
            &[
                (0x0009_2000, 0x2f04_10de),
                (0x0009_2008, 0x0300_00a1),
                (0x0009_200c, 0x0001_0000),
            ],
        ] {
            let mmio = MockMmio {
                boot0: 0,
                boot42: 0,
                pci_registers: registers,
            };
            assert_eq!(PciConfigIdentity::read(&mmio), None);
        }
    }

    #[test]
    fn reads_the_legacy_pci_mirror_when_the_new_window_is_unavailable() {
        let mmio = MockMmio {
            boot0: 0,
            boot42: 0,
            pci_registers: &[
                (0x0009_2000, u32::MAX),
                (0x0008_8000, 0x2b85_10de),
                (0x0008_8008, 0x0300_00a1),
                (0x0008_802c, 0x1761_19da),
            ],
        };
        let config = PciConfigIdentity::read(&mmio).unwrap();
        assert_eq!(config.mirror_base, 0x0008_8000);
        assert_eq!(config.subsystem, 0x1761_19da);
    }

    #[test]
    fn lifecycle_probes_gb202_and_rejects_bus_drop() {
        let bar0 = PciResourceBar {
            bar_index: 0,
            flags: 0,
            physical_address: 0xf600_0000,
            size: 0x0100_0000,
        };
        let bar1 = PciResourceBar {
            bar_index: 1,
            flags: 0,
            physical_address: 0x10_0000_0000,
            size: 0x08_0000_0000,
        };

        let mut adapter = GpuAdapter::new_added();
        let bad_mmio = MockMmio {
            boot0: u32::MAX,
            boot42: u32::MAX,
            pci_registers: &[],
        };
        assert_eq!(
            adapter.start_with_mmio(bar0, bar1, &bad_mmio),
            Err(NvStatus::INSUFFICIENT_RESOURCES)
        );
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Added);

        let gb202 = MockMmio {
            boot0: 0,
            boot42: (0x1b2 << 20) | (0xa << 16) | (0x1 << 12),
            pci_registers: &[],
        };
        let id = adapter.start_with_mmio(bar0, bar1, &gb202).unwrap();
        assert_eq!(id.arch_family, ArchFamily::Blackwell2);
        assert_eq!(id.gsp_firmware, Some("gsp_ga10x.bin"));
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Started);

        adapter.stop();
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Stopped);
        adapter.remove();
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Removed);
    }
}
