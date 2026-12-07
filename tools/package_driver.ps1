<#
.SYNOPSIS
    Stages a clean-room Windows driver package (nvdriver_wddm.sys + nvdriver_wddm.inf)
    and optionally generates the catalog (.cat) and test-signs it when WDK inf2cat.exe
    and signtool.exe are installed.

.DESCRIPTION
    NEVER modifies host bcdedit, NEVER installs or loads the driver onto the host OS.
    Intended for preparing a disposable test-signed VFIO VM package (Wave 15).
#>
[CmdletBinding()]
param(
    [string]$OutDir = "",
    [switch]$Sign,
    [switch]$StageHostUmdData,
    [string]$CertSubject = "CN=nvdriver-windows Test Signing"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot "target\package"
}

$SysPath = Join-Path $RepoRoot "target\wddm\nvdriver_wddm.sys"
$InfPath = Join-Path $RepoRoot "packaging\inf\nvdriver_wddm.inf"

if (-not (Test-Path $SysPath)) {
    throw "Missing $SysPath. Run tools\validate_all.ps1 first."
}
if (-not (Test-Path $InfPath)) {
    throw "Missing $InfPath."
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Copy-Item -Force $SysPath (Join-Path $OutDir "nvdriver_wddm.sys")
Copy-Item -Force $InfPath (Join-Path $OutDir "nvdriver_wddm.inf")

if ($StageHostUmdData) {
    $hostCubins = Get-ChildItem "C:\Windows\System32\DriverStore\FileRepository\nv_dispi.inf_*\nvcubins.bin" -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
    if ($hostCubins) {
        $hostUmdDir = Split-Path -Parent $hostCubins
        Copy-Item -Force $hostCubins (Join-Path $OutDir "nvcubins.bin")
        $stagedInf = Join-Path $OutDir "nvdriver_wddm.inf"
        $txt = Get-Content $stagedInf -Raw
        $txt = $txt -replace "nvdriver_wddm\.sys = 1", "nvdriver_wddm.sys = 1`r`nnvcubins.bin = 1"
        $txt = $txt -replace "(?m)^nvdriver_wddm\.sys\r?$", "nvdriver_wddm.sys`r`nnvcubins.bin"
        $nvldumdx = Join-Path $hostUmdDir "nvldumdx.dll"
        $nvd3d12scx = Join-Path $hostUmdDir "nvd3d12scx.dll"
        $nvoglv64 = Join-Path $hostUmdDir "nvoglv64.dll"
        if (Test-Path $nvldumdx) {
            $txt = $txt -replace '"nvwgf2umx\.dll","nvwgf2umx\.dll","nvwgf2umx\.dll","nvwgf2umx\.dll"', "`"$nvldumdx`",`"$nvldumdx`",`"$nvldumdx`",`"$nvldumdx`""
            $txt = $txt -replace '"nvwgf2umx","nvwgf2umx","nvwgf2umx","nvwgf2umx"', "`"$nvldumdx`",`"$nvldumdx`",`"$nvldumdx`",`"$nvldumdx`""
        }
        if (Test-Path $nvoglv64) {
            $txt = $txt -replace '"nvoglv64\.dll"', "`"$nvoglv64`""
        }
        if (Test-Path $nvd3d12scx) {
            $txt = $txt -replace '(HKR,, OpenGLVersion,.*)', "`$1`r`nHKR,, UserModeDriverCompiler,            0x00000000, `"$nvd3d12scx`""
        }
        [System.IO.File]::WriteAllText($stagedInf, $txt)
        Write-Host "Staged host UMD companion data & DriverStore loader paths from $hostUmdDir (gitignored target/package only)"
    }
} else {
    $stale = Join-Path $OutDir "nvcubins.bin"
    if (Test-Path $stale) { Remove-Item -Force $stale }
}

Write-Host "Staged clean-room package in $OutDir"

$Inf2Cat = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin" -Recurse -Filter "inf2cat.exe" -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty FullName
$SignTool = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin" -Recurse -Filter "signtool.exe" -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match "x64" } |
    Select-Object -First 1 -ExpandProperty FullName

if ($Sign) {
    if (-not $SignTool) {
        throw "signtool.exe not found under Windows Kits."
    }
    if (-not $Inf2Cat) {
        throw "inf2cat.exe not found; a signed driver package needs a catalog."
    }
    $StorePath = "Cert:\LocalMachine\My"
    $SignStoreArg = "/sm"
    $Cert = Get-ChildItem $StorePath -ErrorAction SilentlyContinue | Where-Object { $_.Subject -eq $CertSubject } | Select-Object -First 1
    if (-not $Cert) {
        Write-Host "Creating self-signed test certificate ($CertSubject) in $StorePath"
        $Cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject $CertSubject -CertStoreLocation $StorePath -KeyExportPolicy Exportable
    }
    $CerPath = Join-Path $OutDir "nvdriver_wddm_test.cer"
    Export-Certificate -Cert $Cert -FilePath $CerPath -Force | Out-Null
    # Inf2Cat hashes the final SYS bytes, including its embedded signature.
    Write-Host "Test-signing $OutDir\nvdriver_wddm.sys"
    & $SignTool sign /v /fd SHA256 $SignStoreArg /s My /sha1 $Cert.Thumbprint (Join-Path $OutDir "nvdriver_wddm.sys")
    if ($LASTEXITCODE -ne 0) { throw "signtool failed on nvdriver_wddm.sys ($LASTEXITCODE)" }
}

if ($Inf2Cat) {
    Write-Host "Running inf2cat: $Inf2Cat"
    & $Inf2Cat /driver:$OutDir /os:10_VB_X64 /verbose
    if ($LASTEXITCODE -ne 0) { throw "inf2cat failed ($LASTEXITCODE)" }
} else {
    Write-Warning "WDK inf2cat.exe not found (install WDK 10.0.26100.0 to generate nvdriver_wddm.cat)."
}

if ($Sign) {
    $CatPath = Join-Path $OutDir "nvdriver_wddm.cat"
    if (-not (Test-Path $CatPath)) { throw "inf2cat did not create $CatPath" }
    Write-Host "Test-signing $CatPath"
    & $SignTool sign /v /fd SHA256 $SignStoreArg /s My /sha1 $Cert.Thumbprint $CatPath
    if ($LASTEXITCODE -ne 0) { throw "signtool failed on $CatPath ($LASTEXITCODE)" }
}

Get-FileHash (Join-Path $OutDir "nvdriver_wddm.sys") -Algorithm SHA256 | Format-List
