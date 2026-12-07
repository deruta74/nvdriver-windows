# RTX 5070 Vulkan Bind Diagnostics Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Identify the first failing channel-bind condition during the RTX 5070 Vulkan enumeration regression without changing GPU scheduling behavior.

**Architecture:** Add reason-coded kernel journal entries at existing failure exits in `ensure_deferred_channel` and `ensure_channel_live`. Keep the existing 16 KiB journal and collect it more often in the disposable VM. A later PR will change behavior only after the first failing condition is observed.

**Tech Stack:** Pure Rust `no_std` WDDM miniport, Windows PowerShell 5.1 lab helpers, Hyper-V DDA Windows guest.

**Spec:** `HANDOFF.md` (RTX 5070 lab status and recovery contract). The failed `.165` run is preserved at `work/hyperv-lab/rtx5070-pr11-20261207-182516-gb205b` on the test host.

## Approaches

- Revert the PR11 deferred bind path: earlier builds enumerated Vulkan, but `.164` caused a `0x119/1` guest bugcheck. It would remove the newer fence safety work without locating the regression.
- Change channel retirement or allocation on a guess: the current 16 KiB journal loses the first failure, so there is no evidence selecting a specific algorithm change.
- **Chosen:** record the exact failed branch and inspect a new isolated child run. The user authorized autonomous diagnosis and fork PRs. This keeps the hardware behavior constant while locating the regression.

## Global Constraints

- No host reboot, BCD/Secure Boot changes, DDA reassignment, or bare-metal driver load.
- Do not copy proprietary NVIDIA binaries into the repository.
- Keep the miniport pure Rust `no_std`; leave return values, state transitions, locks and DMA ownership unchanged.
- Build on fork PR #14. Publish a separate draft PR in `deruta74/nvdriver-windows`; no official-repository PR or merge.
- Run `tools/validate_all.ps1` on a clean checkout before preparing a signed VM package.
- Update `HANDOFF.md` with exact source/package hashes and run ID before a hardware run.

## Review Focus

- Logging at an invalid-pointer exit must not dereference the invalid object.
- Logging must not retain `state_lock` or change the `gsp_lock` order.
- Each coherent DMA failure code must identify the allocation that failed.
- An existing, occupied channel must report ready, semaphore, VA index and token state so a later retry is diagnosable.
- The journal must remain bounded; no routine success-path paging log is added.

### Task 1: Record bind failure reasons

**Files:** Modify `kernel-wddm/src/dxgk.rs`, `kernel-wddm/src/hw_exec.rs`, and `packaging/inf/nvdriver_wddm.inf`.

**Interfaces:** Use existing `klog::record` four-field records. `BindWhy` codes cover invalid inputs, dead context, busy node, failed retirement, VA bind failure, channel creation failure and root mismatch. `ChWhy` codes cover invalid GSP/context/VA index, existing occupied channel, no free slot, zero VA handle, the seven DMA allocation failures and missing work token. Existing `HwTsg`, `HwCh`, `HwSch`, `HwSelf` retain their meanings.

- [ ] Add one `BindWhy` record at each silent `None` exit of `ensure_deferred_channel` without changing its return or lock lifetime.
- [ ] Add one `ChWhy` record at each silent early `None` exit of `ensure_channel_live`; include channel state on the occupied-slot path.
- [ ] Bump `DriverVer` from `0.5.7.165` to `0.5.7.166` so live evidence identifies the diagnostic package unambiguously.
- [ ] Run `cargo fmt --check` and inspect the diff to confirm only diagnostic output changes.

### Task 2: Verify and review the code

**Files:** No new production files.

- [ ] Run `powershell -NoProfile -ExecutionPolicy Bypass -File tools/validate_all.ps1` with the lab's portable Rust/WDK environment; record the 6/6 gate and unsigned SYS SHA-256.
- [ ] Have an independent agent review kernel lock/IRQL safety and the exact failure-code mapping.
- [ ] Commit as `deruta74` with GPG signing, push over SSH, and create a draft fork PR stacked on PR #14. Request Codex review on the latest head.

### Task 3: Run one isolated diagnostic attempt

**Files:** Update `HANDOFF.md` before testing; edit only local `work/hyperv-lab` helpers for probe capture rate and package signing.

- [ ] Test-sign the audited SYS with a disposable guest certificate, create INF/CAT, and verify all hashes and catalog membership.
- [ ] Reconfirm the stock guest and DDA device, then create a new differencing child from the untouched recovery VHDX.
- [ ] Install the candidate, reboot the guest, verify `nvdriver_wddm`/PCI `10DE:2F04`/PnP 0/SYS hash, and run bounded Vulkan enumeration while collecting live journal snapshots.
- [ ] On first failure, preserve the child, capture System/setupapi/KLOG and any dump, restore the stock baseline, then record the first observed bind failure for the next fix PR.
