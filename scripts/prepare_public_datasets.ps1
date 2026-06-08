param(
  [string]$Root = (Get-Location).Path
)

$ErrorActionPreference = "Stop"

$dirs = @(
  "data",
  "data\ReplicaMultiagent",
  "data\AriaMultiagent",
  "data\MAC-Ego3D",
  "data\Replica",
  "data\MP3D",
  "data\INS",
  "third_party",
  "third_party\MAGiC-SLAM",
  "third_party\MAC-Ego3D",
  "third_party\ActiveGAMER",
  "outputs",
  "outputs\fixed_trajectory_fusion",
  "outputs\active_exploration",
  "outputs\semantic_twin",
  "outputs\bandwidth"
)

foreach ($dir in $dirs) {
  New-Item -ItemType Directory -Force -Path (Join-Path $Root $dir) | Out-Null
}

Write-Host "Created experiment folders under $Root"
Write-Host ""
Write-Host "Manual/public dataset access notes:"
Write-Host "1. ReplicaMultiagent: https://huggingface.co/datasets/voviktyl/ReplicaMultiagent"
Write-Host "2. AriaMultiagent: https://huggingface.co/datasets/voviktyl/AriaMultiagent"
Write-Host "3. INS: https://ins-dataset.github.io/ins/"
Write-Host "4. ActiveGAMER data instructions: https://github.com/oppo-us-research/ActiveGAMER"
Write-Host "5. MP3D requires following its license/access procedure."
Write-Host ""
Write-Host "After downloading, run scripts/check_public_dataset_layout.ps1 to verify local paths."
