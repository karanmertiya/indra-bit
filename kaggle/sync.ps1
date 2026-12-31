param(
    [ValidateSet('push', 'run', 'status', 'logs', 'output')]
    [string]$Action = 'status'
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path $PSScriptRoot -Parent
$cli = Join-Path $HOME '.venv-kaggle\Scripts\kaggle.exe'
if (!(Test-Path $cli)) {
    $cli = (Get-Command kaggle -ErrorAction Stop).Source
}
$kernel = 'karanmertiya/indra-bit-comparison'

switch ($Action) {
    { $_ -in 'push', 'run' } {
        $stage = Join-Path $repoRoot '.kaggle-upload'
        New-Item -ItemType Directory -Path $stage -Force | Out-Null
        Copy-Item (Join-Path $PSScriptRoot 'kernel-metadata.json') $stage -Force
        Copy-Item (Join-Path $repoRoot 'notebooks\indra-bit-comparison-kaggle.ipynb') $stage -Force
        if ($Action -eq 'run') {
            & $cli kernels push -p $stage --accelerator NvidiaTeslaT4
        } else {
            & $cli kernels push -p $stage --no-run
        }
    }
    'status' { & $cli kernels status $kernel }
    'logs' { & $cli kernels logs $kernel }
    'output' {
        $results = Join-Path $repoRoot '.kaggle-results'
        New-Item -ItemType Directory -Path $results -Force | Out-Null
        & $cli kernels output $kernel -p $results --file-pattern 'comparison\.(json|md)$'
    }
}
exit $LASTEXITCODE
