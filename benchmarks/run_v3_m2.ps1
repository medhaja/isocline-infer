param(
    [Parameter(Mandatory=$true)][string]$OutputDir
)

$ErrorActionPreference = "Stop"
$python = (Get-Command python.exe -ErrorAction Stop).Source
$ncu = (Get-Command ncu -ErrorAction Stop).Source
if (Test-Path $OutputDir) { throw "Output directory already exists." }
$folder = (New-Item -ItemType Directory -Path $OutputDir).FullName
$module = "benchmarks.benchmark_v3_m2_projections"

& $python -m unittest discover -s tests -p test_v3_m2_projections.py -v
if ($LASTEXITCODE -ne 0) { throw "M2 host tests failed." }

# Never profile a timed benchmark. Complete unprofiled timings first.
& $python -u -m $module --mode timing --output "$folder\timing.json"
if ($LASTEXITCODE -ne 0) { throw "M2 projection timing failed." }

$list = & $python -m $module --mode list-captures
if ($LASTEXITCODE -ne 0) { throw "Cannot enumerate M2 cases." }
$captures = $list | ConvertFrom-Json
$results = @()
foreach ($c in $captures) {
    $base = Join-Path $folder $c.id
    Write-Host "=== Capturing $($c.id) ===" -ForegroundColor Cyan
    # Allow native profiler stderr in Windows PowerShell while retaining logs.
    $ErrorActionPreference = "Continue"
    & $ncu --nvtx --nvtx-include "isocline_m2_projection/" `
        --clock-control none `
        --section SpeedOfLight --section Occupancy `
        --section MemoryWorkloadAnalysis --section LaunchStats --section ComputeWorkloadAnalysis `
        --export $base $python -u -m $module --mode capture `
        --shape $c.shape --rows $c.rows --backend $c.backend `
        --output "$base.json" 2>&1 | Tee-Object "$base.log"
    $captureCode = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    $csvCode = $null
    if (($captureCode -eq 0) -and (Test-Path "$base.ncu-rep") -and (Test-Path "$base.json")) {
        $ErrorActionPreference = "Continue"
        & $ncu --import "$base.ncu-rep" --page raw --csv |
            Set-Content "$base.csv" -Encoding UTF8
        $csvCode = $LASTEXITCODE
        $ErrorActionPreference = "Stop"
    }
    $ok = ($captureCode -eq 0) -and ($csvCode -eq 0) -and
        (Test-Path "$base.csv") -and ((Get-Item "$base.csv").Length -gt 20)
    $results += [pscustomobject]@{
        id = $c.id
        capture_exit = $captureCode
        export_exit = $csvCode
        report_generated = (Test-Path "$base.ncu-rep")
        metadata_generated = (Test-Path "$base.json")
        artifacts_generated = $ok
    }
    $results | ConvertTo-Json -Depth 4 | Set-Content "$folder\capture_status.json" -Encoding UTF8
}

# Keep full binary reports locally. A compact archive is enough for analysis.
$files = Get-ChildItem $folder -File | Where-Object Extension -in ".json", ".csv", ".log"
$zip = "$folder.zip"
Compress-Archive -LiteralPath $files.FullName -DestinationPath $zip -ErrorAction Stop
$results | Format-Table
Write-Host "Upload $zip" -ForegroundColor Green
if (@($results | Where-Object { -not $_.artifacts_generated }).Count -gt 0) {
    throw "One or more profiler captures failed; preserve and share the archive."
}
