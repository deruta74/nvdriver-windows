<#
.SYNOPSIS
    Checks the current RTX 5070 driver binding and the GSP state recorded at StartDevice.
.PARAMETER AttemptStartedAt
    Timestamp recorded before the installation or enable attempt, with a time-zone offset.
.DESCRIPTION
    Reads the driver's on-disk journal. Its timestamp bounds the snapshot write. Events after
    that snapshot, including a later reset that has not been flushed to disk, are not covered.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [DateTimeOffset]$AttemptStartedAt
)

$ErrorActionPreference = 'Stop'

function Get-Rtx5070GspEvidence {
    param([Parameter(Mandatory = $true)][string]$Text)

    $starts = [regex]::Matches($Text, '(?m)^StartBAR0 ')
    if ($starts.Count -eq 0) {
        throw 'The journal lacks a complete StartDevice attempt.'
    }
    $attempt = $Text.Substring($starts[$starts.Count - 1].Index)
    if ($attempt -match '(?m)^(StopDevice|RemoveDevice|Unload|TdrRst) ') {
        throw 'The latest start attempt was followed by a stop, unload, or TDR.'
    }

    $identities = [regex]::Matches($attempt, '(?m)^GspPcfg a=0x([0-9a-f]{8}) ')
    if ($identities.Count -eq 0 -or $identities[$identities.Count - 1].Groups[1].Value -ne '2f0410de') {
        throw 'The latest start attempt does not show an RTX 5070 PCI identity.'
    }
    $attempt = $attempt.Substring($identities[$identities.Count - 1].Index)
    if ($attempt -match '(?m)^(GspFlr|GspNoRst|GspInitTo|GspBadCfg|GspDmaBusy) ') {
        throw 'The latest RTX 5070 GSP initialization did not finish cleanly.'
    }

    $reply = [regex]::Match($attempt, '(?m)^GspGmcRx a=0x01010001 b=0x00000000 c=0x(?!00000000)([0-9a-f]{8}) ')
    $config = [regex]::Match($attempt, '(?m)^GspStat0 x=0x(?!0000000000000000)([0-9a-f]{16}) ')
    $ready = [regex]::Match(
        $attempt,
        '(?m)^GspReady a=0x[0-9a-f]{8} b=0x(?!00000000)[0-9a-f]{8} c=0x(?!00000000)[0-9a-f]{8} d=0x(?!00000000)[0-9a-f]{8}\r?$'
    )
    $completions = [regex]::Matches($attempt, '(?m)^GspDone a=0x([0-9a-f]{8}) b=0x([0-9a-f]{8}) c=0x([0-9a-f]{8}) ')
    if ($completions.Count -eq 0) {
        throw 'The journal lacks a GSP completion record.'
    }
    $done = $completions[$completions.Count - 1]
    if ($done.Groups[1].Value -ne '00000001' -or $done.Groups[2].Value -ne '00000000' -or
        -not ($reply.Success -and $config.Success -and $ready.Success) -or
        -not ($reply.Index -lt $config.Index -and $config.Index -lt $ready.Index -and $ready.Index -lt $done.Index)) {
        throw 'The journal does not contain an ordered successful R620 reply, static configuration, and ready state.'
    }

    [pscustomobject]@{
        ReplyBytes = [Convert]::ToUInt32($reply.Groups[1].Value, 16)
        VramBytes = [Convert]::ToUInt64($config.Groups[1].Value, 16)
        PciBus = [Convert]::ToUInt32($done.Groups[3].Value, 16)
    }
}

if ($AttemptStartedAt -gt [DateTimeOffset]::UtcNow) {
    throw 'The supplied start time is in the future.'
}

$adapters = @(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'" -OperationTimeoutSec 5 |
    Where-Object { $_.Present })
$gpu = @($adapters | Where-Object { $_.PNPDeviceID -match '^PCI\\VEN_10DE&DEV_2F04(?:&|\\)' })
if ($gpu.Count -ne 1) {
    throw 'Windows must enumerate exactly one physical RTX 5070 for this check.'
}
$gpu = $gpu[0]
if ($gpu.Service -ne 'nvdriver_wddm') {
    throw "Windows bound the RTX 5070 to '$($gpu.Service)' instead of nvdriver_wddm."
}
if ($gpu.ConfigManagerErrorCode -ne 0) {
    throw "Windows reports PnP problem code $($gpu.ConfigManagerErrorCode) for the RTX 5070."
}
if (@($adapters | Where-Object Service -eq 'nvdriver_wddm').Count -ne 1) {
    throw 'The driver journal cannot be attributed to a single display adapter.'
}
$driver = Get-CimInstance Win32_SystemDriver -Filter "Name='nvdriver_wddm'" -OperationTimeoutSec 5
if (-not $driver.Started -or $driver.State -ne 'Running') {
    throw 'The nvdriver_wddm kernel service is not running.'
}

$bootTime = (Get-CimInstance Win32_OperatingSystem -OperationTimeoutSec 5).LastBootUpTime.ToUniversalTime()
$log = Get-Item -LiteralPath (Join-Path $env:SystemRoot 'Temp\nvwin_klog.txt')
$logTime = $log.LastWriteTimeUtc
if ($logTime -lt $bootTime -or $logTime -lt $AttemptStartedAt.UtcDateTime) {
    throw 'The driver journal predates the current boot or the requested start attempt.'
}
if ($log.Length -ge 16384) {
    throw 'The on-disk driver journal may have wrapped. Use a fresh StartDevice snapshot.'
}
$logText = Get-Content -LiteralPath $log.FullName -Encoding ASCII -Raw
if ((Get-Item -LiteralPath $log.FullName).LastWriteTimeUtc -ne $logTime) {
    throw 'The driver updated the journal while it was being read. Retry this check.'
}
$start = Get-Rtx5070GspEvidence -Text $logText
[pscustomobject]@{
    Device = $gpu.Name
    Service = $gpu.Service
    PnpProblemCode = $gpu.ConfigManagerErrorCode
    JournalWrittenAtUtc = $logTime.ToString('o')
    GspInitReplyBytes = $start.ReplyBytes
    GspVramBytes = $start.VramBytes
    PciBus = $start.PciBus
    GspReadyAtSnapshot = $true
} | ConvertTo-Json
