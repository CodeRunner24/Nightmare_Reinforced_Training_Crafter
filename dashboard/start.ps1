param([switch]$Training)

$ErrorActionPreference = 'Stop'
if ($Training) {
    wsl.exe -d Ubuntu --cd $PSScriptRoot --exec env NIGHTMARE_ALLOW_RUNS=1 bash ./start.sh
} else {
    wsl.exe -d Ubuntu --cd $PSScriptRoot --exec bash ./start.sh
}
exit $LASTEXITCODE
