# ADAPT-09 — riprodurre la verifica della 43-1

I comandi partono dalla radice del clone. Salvare il log ufficiale
`labeled/conn.log.labeled` come `iot23-43-1.log` nella cartella degli
input. L’input completo va verificato rispetto a dimensione e SHA-256 nel
rendiconto. I comandi verificano questi due valori prima della scansione
completa. [Fonte IoT-23](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-43-1/labeled/)

## Preflight

Usare il commit `preflight_commit` registrato in `delivery/PREFLIGHT.json`.
Il comando scrive il rendiconto e la tabella dei supporti in una directory
nuova. Codice di uscita 0 indica idoneità, 2 indica esclusione strutturale.
Un errore di accesso o integrità va risolto prima di decidere sull’idoneità.

### PowerShell

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptLogs = 'C:\percorso\iot23'
$adaptLog = Join-Path $adaptLogs 'iot23-43-1.log'
$adaptSha = 'b2b485367edf1319a78914da346cc12fc54f4d178822efccd4e86b016599c5e7'
if ((Get-Item -LiteralPath $adaptLog -ErrorAction Stop).Length -ne 9363261631 -or
    (Get-FileHash -LiteralPath $adaptLog -Algorithm SHA256 -ErrorAction Stop).Hash -ne $adaptSha) {
    throw 'Dimensione o SHA-256 del log 43-1 diverso dalla consegna'
}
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
adapt_log="$adapt_logs/iot23-43-1.log"
adapt_sha='b2b485367edf1319a78914da346cc12fc54f4d178822efccd4e86b016599c5e7'
test "$(wc -c < "$adapt_log")" -eq 9363261631
printf '%s  %s\n' "$adapt_sha" "$adapt_log" | sha256sum --check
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

## Verificare i file consegnati

Dal checkout della consegna eseguire il comando seguente. I due test
controllano gli hash, le frontiere cronologiche, la conservazione dei
conteggi e il motivo dello stop senza leggere il log originale.

```text
python -m pytest -q adattamento-drift/adapt09_zero_positive/confirmation_43_1/test_delivery_43_1.py
```
