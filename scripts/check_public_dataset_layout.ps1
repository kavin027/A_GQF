param(
  [string]$Root = (Get-Location).Path
)

$expected = @(
  "data\ReplicaMultiagent",
  "data\AriaMultiagent",
  "data\MAC-Ego3D",
  "data\Replica",
  "data\MP3D",
  "data\INS",
  "third_party\MAGiC-SLAM",
  "third_party\MAC-Ego3D",
  "third_party\ActiveGAMER",
  "outputs\fixed_trajectory_fusion",
  "outputs\active_exploration",
  "outputs\semantic_twin",
  "outputs\bandwidth"
)

foreach ($path in $expected) {
  $full = Join-Path $Root $path
  if (Test-Path $full) {
    $count = (Get-ChildItem -Force $full -ErrorAction SilentlyContinue | Measure-Object).Count
    Write-Host "[OK]      $path ($count items)"
  } else {
    Write-Host "[MISSING] $path"
  }
}
