# ADAPT-08 — riprodurre lo screening dell’emendamento

Usare il commit `execution_commit` del rendiconto, dalla radice del clone.
Conservare i log ufficiali IoT-23 v1.0.0 fuori da Git con i nomi sotto.
Si acquisisce un log alla volta, nell’ordine fissato dall’emendamento.

1. `iot23-7-1.log` ([fonte 7-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-7-1/bro/conn.log.labeled))
2. `iot23-52-1.log` ([fonte 52-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-52-1/bro/conn.log.labeled))
3. `iot23-43-1.log` ([fonte 43-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-43-1/labeled/conn.log.labeled))

## PowerShell

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptLogs = 'C:\percorso\iot23'
$adaptScript = 'adattamento-drift/adapt08_capture_screening/screen_captures.py'
$adaptRun = Join-Path ([System.IO.Path]::GetTempPath()) ('adapt08-screen-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $adaptRun -ErrorAction Stop | Out-Null
$adaptReport = Join-Path $adaptRun 'PREFLIGHT.json'
& $adaptPython $adaptScript --root $adaptLogs --out $adaptReport
$adaptStatus = $LASTEXITCODE
if ($adaptStatus -notin 0, 2, 3) { throw "Errore di esecuzione ($adaptStatus)" }
Get-Content -Raw $adaptReport | ConvertFrom-Json | Select-Object status, selected, next_candidate
```

Il codice 0 indica la prima cattura idonea. Il codice 2 indica che tutte
e tre sono state escluse. Il codice 3 indica che manca il log della
successiva cattura nell’ordine. Dopo averlo acquisito, ripetere il comando
con una nuova destinazione. Ogni esecuzione ricalcola l’idoneità dai log
partendo dalla prima cattura preregistrata. Un log incompleto interrompe
l’esecuzione come errore di input.

Per riprodurre la consegna bastano i log della 7-1 e della 52-1. Il comando
si arresta al PASS della 52-1 con codice 0.

Per il confronto fra rendiconti verificare l’ordine, l’esito, la cattura
selezionata e, per ogni log esaminato, SHA-256, supporti e ragioni. I tempi
in `screening_seconds` dipendono dalla singola esecuzione.
