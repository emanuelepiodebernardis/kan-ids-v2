# ADAPT-08 — esecuzione del pilot sulla 52-1

[Risultati e nota del pilot](delivery_52_1/NOTE.md)

Salvare il log ufficiale come `iot23-52-1.log` nella cartella locale degli
input. [Log 52-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-52-1/bro/conn.log.labeled)
Il [preflight approvato](../adapt08_capture_screening/delivery/PREFLIGHT.json)
appartiene alla consegna `bb5c8856f3ee145e78e33b9dcc70c1752f72700c`.
Il runner verifica l’ordine preregistrato e il primo PASS, lo SHA-256 del
rendiconto e quello del log selezionato. Usare il JSON approvato, perché
un nuovo screening può produrre tempi diversi e quindi un digest diverso.

Il comando si esegue dalla radice del clone, al commit indicato da
`execution_commit` nel manifest. Il preflight storico su 60-1 e 9-1 si
riproduce con i relativi [comandi](COMMANDS.md).

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptLogs = 'C:\percorso\iot23'
$adaptOutput = Join-Path ([System.IO.Path]::GetTempPath()) ('adapt08-52-1-' + [guid]::NewGuid().ToString('N'))
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
& $adaptPython adattamento-drift/adapt08_quartile_memory/run_pilot.py pilot --root $adaptLogs --preflight adattamento-drift/adapt08_capture_screening/delivery/PREFLIGHT.json --out $adaptOutput
if ($LASTEXITCODE -ne 0) { throw 'Esecuzione ADAPT-08 fallita' }
```

```bash
set -eu
adapt_python='/percorso/ambiente/bin/python'
adapt_logs='/percorso/iot23'
adapt_work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$adapt_python" adattamento-drift/adapt08_quartile_memory/run_pilot.py pilot --root "$adapt_logs" --preflight adattamento-drift/adapt08_capture_screening/delivery/PREFLIGHT.json --out "$adapt_work/pilot"
```

I significati delle colonne di `RESULTS.csv`, `PAIRS.csv`, `BLOCKS.csv`
e `FEEDBACK.csv` sono nel [dizionario dei CSV](COMMANDS.md#lettura-dei-csv).
Le differenze appaiate usano sempre fasce aggiornate meno controllo.
Il confronto principale usa come controllo le fasce fissate a inizio
blocco 20. Il manifest registra gli hash, le versioni e i tempi.

Per verificare la consegna, confrontare con il manifest gli SHA-256 dei
sei prodotti elencati in `files`. Per confrontare una rigenerazione,
verificare separatamente il digest `requested_id_role_sequence_sha256`,
le istantanee FIT per blocco e i conteggi in `RESULTS.csv` e `PAIRS.csv`.
I tempi e il picco di memoria descrivono la singola esecuzione.
