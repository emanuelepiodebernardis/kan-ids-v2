# ADAPT-09 — riprodurre la verifica della 43-1

I comandi partono dalla radice del clone. Salvare il log ufficiale
`labeled/conn.log.labeled` come `iot23-43-1.log` nella cartella degli
input. L’input completo va verificato rispetto a dimensione e SHA-256 nel
rendiconto. [Fonte IoT-23](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-43-1/labeled/)

## Preflight

Usare il commit `preflight_commit` registrato in `delivery/PREFLIGHT.json`.
Il comando scrive il rendiconto e la tabella dei supporti in una directory
nuova. Codice di uscita 0 indica idoneità, 2 indica esclusione strutturale.
Un errore di accesso o integrità va risolto prima di decidere sull’idoneità.

### PowerShell

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptLogs = 'C:\percorso\iot23'
$adaptOutput = Join-Path ([System.IO.Path]::GetTempPath()) ('adapt09-43-preflight-' + [guid]::NewGuid().ToString('N'))
& $adaptPython adattamento-drift/adapt09_zero_positive/confirmation_43_1/preflight_43_1.py --root $adaptLogs --out $adaptOutput
$adaptExit = $LASTEXITCODE
if ($adaptExit -notin 0, 2) { throw 'Preflight ADAPT-09 non completato' }
```

### Bash

```bash
set -eu
adapt_python='/percorso/ambiente/bin/python'
adapt_logs='/percorso/iot23'
adapt_work=$(mktemp -d)
adapt_exit=0
"$adapt_python" adattamento-drift/adapt09_zero_positive/confirmation_43_1/preflight_43_1.py --root "$adapt_logs" --out "$adapt_work/preflight" || adapt_exit=$?
case "$adapt_exit" in
    0|2) ;;
    *) exit "$adapt_exit" ;;
esac
```

Il confronto fra due preflight riguarda `SUPPORT.csv`, il record della
cattura e l’esito in `PREFLIGHT.json`. Il rendiconto registra anche il
tempo e l’ambiente della singola esecuzione.
