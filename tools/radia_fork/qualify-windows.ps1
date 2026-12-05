$ErrorActionPreference='Stop'
$checkout=$env:GITHUB_WORKSPACE
$job=$env:JOB_ROOT
$out=Join-Path $job 'evidence'
$netgen=Join-Path $checkout 'external_dependencies/netgen'
$env:CUDAFLAGS='-cudadevrt=none -cudart=shared'
& "$PSScriptRoot/build_wheels.ps1" -Netgen $netgen -NGSolve $checkout -Job "$job/build" -Out $out -Cuda -Cores 16
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& "$PSScriptRoot/validate-windows.ps1" -Checkout $checkout -Job $job
if ($LASTEXITCODE) { exit $LASTEXITCODE }
