param(
  [Parameter(Mandatory)][string] $Checkout,
  [Parameter(Mandatory)][string] $Job
)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$out=Join-Path $Job 'evidence'
$ngs=$Checkout
$job=$Job
$nsys='C:/Program Files/NVIDIA Corporation/Nsight Systems 2024.6.2/target-windows-x64/nsys.exe'
Start-Transcript "$out/validation.log"
function Step([string]$name,[scriptblock]$command) {
  & $command
  if ($LASTEXITCODE) { throw "$name failed with exit code $LASTEXITCODE" }
}
try {
  foreach ($file in (Get-Content "$out/receipt.json" -Raw | ConvertFrom-Json).wheels) {
    if ((Get-FileHash "$out/wheelhouse/$($file.name)").Hash -ne $file.sha256) {
      throw "Wheel receipt hash mismatch for $($file.name)"
    }
  }
  $base='C:/Program Files/Python312/python.exe'
  $venv="$job/validate"
  Step 'fresh runtime' { & $base -m venv $venv }
  $py="$venv/Scripts/python.exe"
  $env:Path="$venv/Scripts;$env:Path"
  $wheels=@(Get-ChildItem "$out/wheelhouse/*.whl" | Select-Object -ExpandProperty FullName)
  Step 'wheel install' { & $py -m pip install @wheels pytest pytest-check scipy }
  Step 'dependency metadata' { & $py -m pip check }
  Step 'runtime freeze' { & $py -m pip freeze }
  $deadline=(Get-Date).AddHours(2)
  do {
    $gpu=@(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
    if ($LASTEXITCODE) { throw 'GPU availability query failed' }
    if (!$gpu) { break }
    if ((Get-Date) -ge $deadline) { throw 'GPU remained busy for two hours' }
    Start-Sleep -Seconds 30
  } while ($true)
  Step 'device inventory' { & nvidia-smi -L }
  Step 'device values and pattern' { & $py -I -B "$ngs/tools/radia_fork/device-fem-probe.py" --witness --report "$out/witness.json" }
  Step 'device solve and trace' { & $nsys profile --trace=cuda --sample=none "--output=$out/device-trace" $py -I -B "$ngs/tools/radia_fork/device-fem-probe.py" --full --report "$out/solvers.json" }
  Step 'trace export' { & $nsys export --type=sqlite "--output=$out/device-trace.sqlite" "$out/device-trace.nsys-rep" }
  Step 'residency' { & $py -I -B "$ngs/tools/radia_fork/check-residency.py" "$out/device-trace.sqlite" "$out/solvers.json" "$out/residency.json" }
  Step 'qualification criteria' { & $py -I -B "$root/check-criteria.py" "$out/solvers.json" "$out/witness.json" "$out/residency.json" }
  Push-Location "$ngs/tests/pytest"
  try {
    Step 'NGSolve suite' { & $py -B -m pytest -q --runslow -p no:cacheprovider "--junitxml=$out/ngsolve.xml" }
  } finally { Pop-Location }
} finally { Stop-Transcript }
