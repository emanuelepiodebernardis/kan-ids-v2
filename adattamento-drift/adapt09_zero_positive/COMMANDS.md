# ADAPT-09 — riprodurre il confronto sulla 52-1

[Prima tabella e interpretazione](delivery/NOTE.md)

La verifica strutturale successiva sulla 43-1 è documentata a parte.
[Esito della 43-1](confirmation_43_1/delivery/NOTE.md) ·
[Comando del preflight](confirmation_43_1/COMMANDS.md)

Eseguire dalla radice del clone al commit `execution_commit` del manifest.
Usare il log ufficiale `iot23-52-1.log` nella cartella locale degli input.
Il runner verifica lo SHA-256 del log, il preflight e i prodotti salvati
nel merge ADAPT-08, compresi `AB.npz` e `QUARTILES.json`. I parametri
vengono ripristinati direttamente per il replay. [Log 52-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-52-1/bro/conn.log.labeled)

## PowerShell

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptLogs = 'C:\percorso\iot23'
$adaptOutput = Join-Path ([System.IO.Path]::GetTempPath()) ('adapt09-' + [guid]::NewGuid().ToString('N'))
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
& $adaptPython adattamento-drift/adapt09_zero_positive/run_zero_positive.py --root $adaptLogs --out $adaptOutput
if ($LASTEXITCODE -ne 0) { throw 'Esecuzione ADAPT-09 fallita' }
```

## Bash

```bash
set -eu
adapt_python='/percorso/ambiente/bin/python'
adapt_logs='/percorso/iot23'
adapt_work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$adapt_python" adattamento-drift/adapt09_zero_positive/run_zero_positive.py --root "$adapt_logs" --out "$adapt_work/pilot"
```

`RESULTS.csv` contiene confusioni, denominatori e tassi. `PAIRS.csv`
riporta le transizioni della nuova memoria aggiornata rispetto ai tre
controlli. `ATTRIBUTION.csv` misura quanti recuperi e FP originari
restano sugli stessi flussi e quanti cambi si verificano altrove.
`BLOCKS.csv` conserva lo stesso dettaglio per blocco, con indici da zero.
Il manifest lega hash dei prodotti, ambiente e commit alle verifiche
dei due riferimenti, del calendario di richieste e delle istantanee FIT.

## Verificare la consegna senza la cattura

Dal checkout della consegna, eseguire dalla radice del clone:

```text
python -m pytest -q adattamento-drift/adapt09_zero_positive/test_delivery.py
```

I tre test verificano i file del manifest, riconciliano le confusioni
con i 772 blocchi e i riferimenti ADAPT-08, e controllano le somme
dei confronti appaiati e l’attribuzione sugli stessi flussi.

## Confrontare una rigenerazione

Per una rigenerazione, confrontare i quattro CSV e il digest del calendario.
I tempi registrati si riferiscono alla singola esecuzione.
