# ADAPT-10 — Riprodurre l’estensione e il confronto finale

Usare una directory di lavoro nuova, fuori dal checkout, e l’ambiente
registrato nel [manifest dell’estensione](estensione/RECONCILIATION_MANIFEST.json).
Dalla radice del checkout, indicare il log originale della 35-1,
gli input TON, lo ZIP 06E e la directory locale del checkpoint
con le tracce già verificate di TON seed 42 e della 48-1.
[Inventario e fonti](INVENTARIO.md) · [Comandi del checkpoint](COMANDI.md)

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptArchive = 'C:\percorso\adapt06e_verify50_full_6ee5eb3.zip'
$adaptTonData = 'C:\percorso\data'
$adaptIot35Log = 'C:\percorso\iot23-35-1.log'
$adaptCheckpoint = 'C:\percorso\checkpoint\reconciliation'
$adaptWork = Join-Path ([System.IO.Path]::GetTempPath()) ('adapt10-extension-' + [guid]::NewGuid().ToString('N'))

$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
Expand-Archive -LiteralPath $adaptArchive -DestinationPath (Join-Path $adaptWork 'source') -ErrorAction Stop
& $adaptPython adattamento-drift/adapt10_error_correctability/reconcile.py --extension `
    --ton-archive $adaptArchive `
    --ton-reports (Join-Path $adaptWork 'source/evidence/reports') `
    --ton-data $adaptTonData `
    --models adattamento-drift/review_extension/models `
    --iot-log $adaptIot35Log `
    --out (Join-Path $adaptWork 'reconciliation')
if ($LASTEXITCODE -ne 0) { throw 'Riconciliazione ADAPT-10 fallita' }

& $adaptPython adattamento-drift/adapt10_error_correctability/diagnose_checkpoint.py `
    --reconciliation (Join-Path $adaptWork 'reconciliation') `
    --checkpoint $adaptCheckpoint `
    --ton-data $adaptTonData `
    --out (Join-Path $adaptWork 'diagnostic')
if ($LASTEXITCODE -ne 0) { throw 'Diagnosi ADAPT-10 fallita' }

& $adaptPython adattamento-drift/adapt10_error_correctability/compare_extension.py `
    --diagnostic (Join-Path $adaptWork 'diagnostic') `
    --out (Join-Path $adaptWork 'comparison')
if ($LASTEXITCODE -ne 0) { throw 'Confronto finale fallito' }
```

Il primo comando scrive le tracce locali e il manifest di ammissione
per i cinque nuovi casi. Il secondo verifica il manifest e le tracce
dei sette casi. Il terzo verifica i prodotti della diagnosi e genera
due tabelle distinte, con denominatori per flusso e per chiave.

I manifest in `estensione/` riportano i commit dei programmi eseguiti
e gli SHA-256 dei rispettivi prodotti. La riproduzione confronta i
CSV elencati dai manifest. Le tracce con ID e decisioni per riga
rimangono nella directory di lavoro locale.
[Diagnosi](estensione/DIAGNOSTIC_MANIFEST.json) ·
[Confronto finale](estensione/COMPARISON_MANIFEST.json)

## Figure temporali

Per riprodurre le tre figure bastano i CSV e i manifest versionati.
Usare Python con Matplotlib 3.9.2, la versione usata per generare
le immagini consegnate. Il comando verifica gli SHA-256 degli
input, riconcilia i supporti, le confusioni e i conteggi delle
serie con il confronto pubblicato e crea una nuova cartella
con i tre PNG.

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptFigureOut = Join-Path ([System.IO.Path]::GetTempPath()) ('adapt10-figure-' + [guid]::NewGuid().ToString('N'))
& $adaptPython adattamento-drift/adapt10_error_correctability/plot_timeline.py --out $adaptFigureOut
if ($LASTEXITCODE -ne 0) { throw 'Riproduzione delle figure ADAPT-10 fallita' }
```

[Figure e lettura dei risultati](CONFRONTO_FINALE.md#andamento-temporale)
