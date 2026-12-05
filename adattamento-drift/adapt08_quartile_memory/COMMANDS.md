# Riprodurre il pilot ADAPT-08

Usare un checkout che contiene il [protocollo](PROTOCOL.md) e il commit
`preflight_commit` indicato nel [rendiconto](delivery/PREFLIGHT.json).
Eseguire dalla radice del clone. Salvare
il log Zeek originale 60-1 come `iot23-60-1.log` in una cartella esterna
a Git. Per riprodurre il [preflight consegnato](delivery/PREFLIGHT.json)
salvare nella stessa cartella anche `iot23-9-1.log`. Il programma esamina
la riserva dopo l’esito strutturale negativo della primaria.
[Log 60-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-60-1/bro/conn.log.labeled) ·
[Log 9-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-9-1/bro/conn.log.labeled)

## PowerShell

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptLogs = 'C:\percorso\iot23'
$adaptWork = Join-Path ([System.IO.Path]::GetTempPath()) ('adapt08-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $adaptWork -ErrorAction Stop | Out-Null
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$adaptScript = 'adattamento-drift/adapt08_quartile_memory/run_pilot.py'
$adaptPreflight = Join-Path $adaptWork 'PREFLIGHT.json'
& $adaptPython $adaptScript preflight --root $adaptLogs --out $adaptPreflight
$adaptExit = $LASTEXITCODE
if ($adaptExit -notin 0, 2) { throw "Errore di esecuzione del preflight ($adaptExit)" }
Get-Content -Raw $adaptPreflight | ConvertFrom-Json | Select-Object status, selected
```

## Bash

```bash
set -eu
adapt_python='/percorso/ambiente/bin/python'
adapt_logs='/percorso/iot23'
adapt_work=$(mktemp -d)
adapt_script='adattamento-drift/adapt08_quartile_memory/run_pilot.py'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
adapt_status=0
"$adapt_python" "$adapt_script" preflight --root "$adapt_logs" --out "$adapt_work/PREFLIGHT.json" || adapt_status=$?
case "$adapt_status" in
  0|2) cat "$adapt_work/PREFLIGHT.json" ;;
  *) exit "$adapt_status" ;;
esac
```

Il preflight salva il JSON anche in caso di `BLOCKED` e in quel caso esce
con codice 2. Per i log di questa consegna l’esito atteso è `BLOCKED` per
entrambe le catture e `selected: null`. Confrontare `protocol_commit`,
`status`, `selected` e l’intera sezione `captures` con il JSON consegnato.
Il commit di esecuzione, gli hash del codice e l’ambiente identificano
la singola rigenerazione.

## Comando del pilot dopo un PASS

La forma del comando è la seguente. Impostare i quattro limiti ai thread
come sopra e passare un preflight con `status: PASS` e una cattura selezionata.

```text
python adattamento-drift/adapt08_quartile_memory/run_pilot.py pilot --root <cartella-log> --preflight <PREFLIGHT.json> --out <nuova-cartella>
```

Per un pilot ammesso, con l’ambiente del manifest confrontare `RESULTS.csv`,
`PAIRS.csv`, `BLOCKS.csv`, `FEEDBACK.csv` e `QUARTILES.json`. Il manifest
registra i tempi locali. `AB.npz` conserva trasformazione, pesi e soglia.
Un fit rifatto in un ambiente diverso può produrre differenze numeriche.

## Lettura dei CSV

- `RESULTS.csv` contiene i quattro metodi e i denominatori comuni.
  `coverage` è la quota di flussi valutati con una chiave ammissibile,
  anche se la decisione rimane uguale a Frozen/B. I conteggi relativi alla
  memoria di Frozen/B sono vuoti.
- `PAIRS.csv` usa sempre fasce aggiornate come candidato. I conteggi
  distinguono correzioni e danni sui medesimi flussi. `favorable` richiede
  più attacchi rilevati e nessun falso allarme aggiuntivo nei totali.
- `BLOCKS.csv` contiene le confusioni e i confronti a partire dal blocco
  20, con indici da zero. `conflict_keys_in_memory` conta le chiavi miste
  del dizionario disponibile. Le colonne `conflict_rows` e `conflict_keys`
  contano invece i flussi e le chiavi effettivamente incontrati. Nei totali
  le chiavi distinte si ottengono per unione fra i blocchi.
- `FEEDBACK.csv` contiene il bilancio comune delle richieste e le istantanee
  FIT anche durante il warm-up. Gli SHA delle istantanee usano gli ID
  residenti ordinati, rappresentati come interi little-endian a 64 bit.
