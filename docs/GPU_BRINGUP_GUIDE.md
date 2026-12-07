# Windows GPU Bring-Up & Hardware Testing Guide

This guide explains how contributors can safely test `nvdriver-windows` (`nvdriver_wddm.sys`) on physical NVIDIA GPUs (Maxwell through Blackwell and Rubin), attach WinDbg over KDNET, capture actionable bugcheck/bring-up reports, and follow the REA-first parity workflow.

> **Current Status:** Offline Waves 1–13 (`nvdriver_wddm.sys` pure-Rust WDDM 3.3 miniport, 56 wired DDIs, PE hygiene gate 6/6) and Wave 14 (live read-only RTX 5090 stock `621.01` wire verification) are complete; live test-signed bring-up (Wave 15) uses the disposable VFIO VM procedure below.

---

## 1. Bricking Risk & Hardware Safety

- **No permanent bricking risk:** `nvdriver-windows` **never** flashes VBIOS, InfoROM, SPI ROM, or fuses. All GPU register writes are volatile and cleared on a cold power cycle.
- **Worst-case failure mode:** On untested silicon or early WDDM code, a bug in `DxgkDdiStartDevice`, MMIO/DMA setup, or Pre-GSP/GSP-RM boot can cause a Windows bugcheck (BSOD), a `VIDEO_TDR_FAILURE` (`0x116`), or leave the GPU in a state that requires a full system power cycle before stock `nvlddmkm.sys` can re-initialize it.
- **Golden rules for safe testing:**
  1. **Always prefer a disposable VFIO Windows VM** (QEMU/KVM on a Linux host with `vfio-pci`, or Hyper-V Discrete Device Assignment) with **KDNET WinDbg** attached. A guest BSOD leaves your host untouched and gives you a live kernel stack trace in seconds.
  2. **Never force a PCI bus reset** on a GPU bound to stock `nvlddmkm.sys` (or Linux `nvidia.ko` on a VFIO host). Many boards cannot recover without a cold power cycle.
  3. **Keep an iGPU or secondary display adapter** for the Windows desktop when testing bare metal on a dedicated test machine so a display driver crash never locks you out of diagnostics.
  4. **Never enable `testsigning` or alter Secure Boot on a daily-driver host** — isolate test-signing inside a disposable test VM or dedicated lab machine.
  5. **Bound every test run with an explicit timeout** and treat any hang, TDR, or bugcheck as a stop signal: save the WinDbg trace and crash dump before retrying.

---

## 2. Recommended Test Harness: Disposable VFIO Windows VM + WinDbg (KDNET)

1. **Host setup (Linux KVM/VFIO or Hyper-V DDA):**
   - Pass a single isolated IOMMU-group NVIDIA GPU into a Windows 11 guest VM (UEFI/OVMF + Q35, ReBAR optional/explicitly noted).
   - Keep a virtual display (e.g., QXL / VirtIO-GPU / Hyper-V synthetic video) attached during Phase 2 compute/core bring-up so the guest stays reachable even if the GPU miniport fails to start.
2. **Guest test-signing & kernel debugging (inside the VM only):**
   ```powershell
   bcdedit /set testsigning on
   bcdedit /debug on
   bcdedit /dbgsettings net hostip:<HOST_IP> port:50000 key:1.2.3.4
   ```
   Also enable **Kernel Memory Dump** (`SystemPropertiesAdvanced` -> Startup and Recovery -> Kernel memory dump, `%SystemRoot%\MEMORY.DMP`).
3. **Attach WinDbg from the host/debugger machine:**
   - Connect over KDNET (`port 50000`, matching key) before installing or starting `nvdriver_wddm.sys`.
   - Enable driver verifier checks selectively during targeted debugging (`verifier /standard /driver nvdriver_wddm.sys` — expect strict IRQL/pool validation).

### 2.1 Common VM Setup Gotchas (Secure Boot, Double Reboot, WDK & Signing)

Contributors setting up a fresh Windows 11 VFIO VM frequently hit these four platform pitfalls:

1. **`bcdedit /set testsigning on` fails with `"The value is protected by Secure Boot policy and cannot be modified or deleted"` (and the 2-reboot sequence):**
   - Windows 11 KVM/QEMU (OVMF `secboot`) and Hyper-V Gen 2 VMs default to **UEFI Secure Boot enabled** (`Confirm-SecureBootUEFI` returns `True`). Windows refuses to set `testsigning` or `debug` in the BCD while Secure Boot is active.
   - **Avoid two reboots on new VMs:** Disable Secure Boot in your VM's UEFI/OVMF firmware *before* installing or first booting Windows (e.g., use non-secboot `OVMF_CODE.fd`, or press `Esc`/`F2` at the TianoCore splash -> **Device Manager** -> **Secure Boot Configuration** -> uncheck **Attempt Secure Boot** -> `F10` Save -> Reset).
   - **If Windows already booted with Secure Boot on:**
     1. Disable Secure Boot in OVMF/UEFI and reboot into Windows (verify `Confirm-SecureBootUEFI` is `False`).
     2. Run `bcdedit /set testsigning on` in an elevated PowerShell window.
     3. **Reboot once more.** Windows Code Integrity (`ci.dll`) only evaluates `testsigning` at kernel boot time — it cannot be activated live. Once the desktop shows the **Test Mode** watermark, you can install, swap, disable/re-enable, and roll back `nvdriver_wddm.sys` live without additional reboots.
2. **VBS / HVCI (Memory Integrity) blocks unsigned/test-signed kernel code:**
   - Verify `VirtualizationBasedSecurityStatus` is `0` (off) before loading `nvdriver_wddm.sys`, or disable Memory Integrity in Windows Security -> Device Security -> Core Isolation inside the disposable VM.
3. **Windows SDK (`signtool.exe`) alone is missing `Inf2Cat.exe`:**
   - Generating `nvdriver_wddm.cat` requires the **Windows Driver Kit (WDK)** (`Inf2Cat.exe`), not just the Windows SDK.
   - If `winget search Microsoft.WindowsWDK` fails in a minimal VM, download the official Microsoft-signed `wdksetup.exe` directly from [Download the Windows Driver Kit (Microsoft Learn)](https://learn.microsoft.com/en-us/windows-hardware/drivers/download-the-wdk) and install silently:
     ```powershell
     Start-Process -Wait -FilePath "$env:TEMP\wdksetup.exe" -ArgumentList '/quiet','/norestart','/ceip','off'
     ```
4. **Self-signed test certificate `Access denied (0x80090010 NTE_PERM)`:**
   - Creating a code-signing cert in `Cert:\CurrentUser\My` can fail with `NTE_PERM` in elevated/non-interactive PowerShell sessions.
   - Use [`tools/package_driver.ps1 -Sign`](../tools/package_driver.ps1), which creates the test certificate in `Cert:\LocalMachine\My` (`-KeyExportPolicy Exportable`), exports `target\package\nvdriver_wddm_test.cer`, and signs both `.sys` and `.cat` via `signtool sign /sm`, then trust the cert in the VM:
     ```powershell
     powershell -NoProfile -ExecutionPolicy Bypass -File tools\package_driver.ps1 -Sign
     Import-Certificate -FilePath target\package\nvdriver_wddm_test.cer -CertStoreLocation Cert:\LocalMachine\Root
     Import-Certificate -FilePath target\package\nvdriver_wddm_test.cer -CertStoreLocation Cert:\LocalMachine\TrustedPublisher
     ```

### 2.2 Pre-Flight Verification Checklist (Run Before Loading `nvdriver_wddm.sys`)

Run this read-only check in an elevated PowerShell inside your disposable VM:

```powershell
Write-Output "SecureBoot: $(Confirm-SecureBootUEFI)"                                      # Must be False
bcdedit /enum '{current}' | Select-String -Pattern 'testsigning|debug'                    # Must show testsigning Yes (and rebooted after setting it!)
Get-CimInstance Win32_DeviceGuard -Namespace root\Microsoft\Windows\DeviceGuard |
    Select-Object VirtualizationBasedSecurityStatus                                       # Should be 0
Get-PnpDevice -Class Display | Where-Object Status -eq 'OK' | Format-Table FriendlyName, InstanceId
Get-AuthenticodeSignature target\package\nvdriver_wddm.sys, target\package\nvdriver_wddm.cat |
    Format-Table Path, Status, StatusMessage                                              # Both must be Valid
```

Also note your stock NVIDIA OEM INF (e.g., `oem68.inf` via `Get-PnpDeviceProperty -KeyName DEVPKEY_Device_DriverInfPath`) so you can roll back cleanly if needed.

For Blackwell GSP bring-up, pass the exact local NVIDIA package directory to
[`tools/stage_gsp_firmware.py`](../tools/stage_gsp_firmware.py) with `--driver-store`.
The script stages `gsp_ga10x.bin`, the FMC and bootloader images, and the
secondary microcode archive `ucodes_ga10x.bin` when the package contains it.
Use a fresh `--out-dir` when collecting firmware from a different package.
Record the reported SHA-256 hashes alongside the stock driver version in your
bring-up notes. At runtime, `GspUcOk` confirms that the driver staged the
secondary archive for GSP initialization, and `GspUcNo` indicates that the
driver could not read it from the Windows `System32\drivers` directory.

---

## 3. Capturing Actionable Bring-Up Reports

Before filing a [Real-Silicon GPU Bring-up Report](../.github/ISSUE_TEMPLATE/gpu_bringup_report.yml), collect:

1. **Exact GPU identity:** PCI Vendor/Device/Subsystem ID, die family, VRAM size, and VBIOS version.
2. **Exact environment:** Windows build (`winver`), WDDM version (`dxdiag`), WDK/rustc version, VM vs. bare metal, and exact `nvdriver-windows` commit SHA (`git rev-parse --short HEAD`).
3. **WinDbg output:** `DbgPrint` bring-up trace from `DriverEntry` through `DxgkDdiStartDevice`, plus `!analyze -v` and `kp` stack trace if a bugcheck occurred.
4. **Stock driver comparison:** Confirm whether the same GPU works cleanly under stock `nvlddmkm.sys` inside the exact same VM configuration.

Update [HANDOFF.md](../HANDOFF.md) before each hardware/VM run so commit SHAs and hardware state are logged on disk before loading experimental driver code.
