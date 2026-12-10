# Find the fastest llama.cpp thread count for a model on this PC.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\bench_threads.ps1 [-Model <path.gguf>]
# Stop the model in HIVI first so the benchmark has the RAM and GPU to itself.
param([string]$Model = "")
$root = Split-Path -Parent $PSScriptRoot
$bench = Join-Path $root "data\P1_1\runtime\llama.cpp\bin\llama-bench.exe"
if (-not (Test-Path $bench)) {
  $bench = (Get-ChildItem $root -Recurse -Filter llama-bench.exe -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
}
if (-not $bench) { Write-Error "llama-bench.exe not found under $root"; exit 1 }
if (-not $Model) {
  $Model = (Get-ChildItem "$root\Models" -Recurse -Filter *HauhauCS*.gguf -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
}
if (-not $Model) { Write-Error "Pass -Model <path to .gguf>"; exit 1 }
Write-Host "Model: $Model"
$cores = (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
if (-not $cores) { $cores = [Environment]::ProcessorCount }
$counts = @(8, 12, 16, ($cores - 4), ($cores - 2), $cores) | Where-Object { $_ -ge 4 -and $_ -le $cores } | Sort-Object -Unique
Write-Host "Testing prompt reading (pp512) and generation (tg128) at $($counts -join ', ') threads. Takes several minutes."
# llama-bench has no --fit (that is a llama-server flag; passing it only printed the help).
# Experts stay in RAM (-ncmoe 99) as in HIVI's MoE setup, which is where threads matter.
& $bench -m $Model -t ($counts -join ",") -p 512 -n 128 -r 3 -ngl 99 -ncmoe 99 -fa on -ctk q8_0 -ctv q8_0
Write-Host ""
Write-Host "HIVI's default is physical cores - 2 ($($cores - 2) here)."
Write-Host "If another -t has clearly higher tg128 t/s, make it permanent:"
Write-Host '  [Environment]::SetEnvironmentVariable("HIVI_THREADS","8","User")   # use your best number'
Write-Host "and restart HIVI."
