# Builds `kernel-wddm` as a pure `#![no_std]` Rust PE32+ Windows kernel driver (`nvdriver_wddm.sys`).
param(
    [switch]$Release = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$KmdDir = Join-Path $RepoRoot "kernel-wddm"
$OutDir = Join-Path $RepoRoot "target\wddm"
$OutSys = Join-Path $OutDir "nvdriver_wddm.sys"
$TargetTriple = if ($env:NVDRIVER_WDDM_TARGET) {
    $env:NVDRIVER_WDDM_TARGET
} else {
    $env:CARGO_BUILD_TARGET
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Windows x64 kernel ABI requires .pdata unwind tables and baseline SSE2,
# while forbidding extended AVX/FMA state (which would require KeSaveExtendedProcessorState).
$env:RUSTFLAGS = "-C target-feature=-avx,-avx2,-fma -C link-arg=/DEBUG:NONE"

Push-Location $KmdDir
try {
    if ($TargetTriple) {
        cargo build --release --target $TargetTriple --manifest-path (Join-Path $KmdDir "Cargo.toml")
    } else {
        cargo build --release --manifest-path (Join-Path $KmdDir "Cargo.toml")
    }
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build for kernel-wddm failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

$TargetDir = if ($env:CARGO_TARGET_DIR) {
    if ([System.IO.Path]::IsPathRooted($env:CARGO_TARGET_DIR)) {
        $env:CARGO_TARGET_DIR
    } else {
        Join-Path $KmdDir $env:CARGO_TARGET_DIR
    }
} else {
    Join-Path $KmdDir "target"
}
$ReleaseDir = if ($TargetTriple) {
    Join-Path (Join-Path $TargetDir $TargetTriple) "release"
} else {
    Join-Path $TargetDir "release"
}
$BuiltDll = Join-Path $ReleaseDir "nvdriver_wddm.dll"
if (-not (Test-Path $BuiltDll)) {
    throw "Expected compiled cdylib not found at $BuiltDll"
}

Copy-Item -Force $BuiltDll $OutSys
$Info = Get-Item $OutSys
$Hash = (Get-FileHash -Algorithm SHA256 $OutSys).Hash.ToLowerInvariant()
Write-Output "Built $OutSys ($($Info.Length) bytes, SHA-256: $Hash)"
