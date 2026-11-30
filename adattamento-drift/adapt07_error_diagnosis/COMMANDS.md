# ADAPT-07 — riproduzione della diagnosi degli errori

## Verifiche

1. Identificare le catture 35-1 e 48-1 e gli stati A/B della PR #26.
2. Riconciliare richieste, istantanee FIT e confusioni per blocco e gruppo.
3. Ricostruire l’evidenza disponibile prima di ciascuno dei 954 errori.
   Contare separatamente disponibilità storica, presenza in FIT192,
   supporto e conferme della decisione errata.
4. Generare tabella e nota per cattura e gruppo. Verificare i conteggi
   rispetto al confronto primario e conservare le impronte dei prodotti.

Servono i due [log originali e l’ambiente del confronto primario](../adapt07_independent_captures/PRIMARY_COMMANDS.md).
Usare un checkout che contiene il codice della diagnosi e gli stati
`AB_*.npz` della [consegna approvata](../adapt07_independent_captures/primary).
Il programma verifica gli SHA-256 degli input e dei prodotti primari usati.
Carica i parametri e le soglie salvati e ricalcola le predizioni Frozen/B
senza fit o calibrazione. Il calendario delle richieste viene ricostruito e
verificato contro il digest archivio, insieme alle istantanee FIT di ogni blocco.
Eseguire i comandi dalla radice del clone.

## PowerShell

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptLogs = 'C:\percorso\iot23'
$adaptOutput = Join-Path ([System.IO.Path]::GetTempPath()) ('adapt07-errors-' + [guid]::NewGuid().ToString('N'))
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
& $adaptPython adattamento-drift/adapt07_error_diagnosis/diagnose.py --root $adaptLogs --out $adaptOutput
if ($LASTEXITCODE -ne 0) { throw 'Diagnosi fallita' }
```

## Bash

```bash
set -eu
adapt_python='/percorso/ambiente/bin/python'
adapt_logs='/percorso/iot23'
adapt_work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$adapt_python" adattamento-drift/adapt07_error_diagnosis/diagnose.py --root "$adapt_logs" --out "$adapt_work/errors"
```

Confrontare gli SHA-256 di `ERRORS_BY_GROUP.csv` e `NOTE.md` con quelli del
manifest consegnato. Il manifest della nuova esecuzione registra il suo
commit e le versioni locali. La directory di output deve essere nuova.

## Lettura della tabella

- Ogni riga riporta un gruppo con almeno un errore dopo il riscaldamento.
  `group` combina la classe binaria e l’etichetta di dettaglio dei log.
  `error` indica FN (attacco mancato) o FP (falso allarme). `group_support`
  conta gli attacchi del gruppo per FN e i flussi benigni del gruppo per FP.
  Ogni riga del flusso è contata una volta, anche quando la sua chiave ricorre
  in più righe.
- `fit_arrived` indica almeno un’etichetta FIT per la stessa chiave già
  utilizzabile al momento della predizione. `fit_resident` richiede almeno
  un’osservazione di quella chiave ancora in FIT192 a inizio blocco.
- Da `no_fit_arrived` a `live_corrects` ogni errore occupa una sola categoria.
  Se le etichette residenti sono discordi, `resident_conflict` ha precedenza
  sull’insufficienza di supporto.
- `fit_support_met` riguarda il numero di ID e blocchi. `fit_eligible` verifica
  anche l’unanimità. `fit_correct_arrived` e `fit_correct_resident` indicano
  almeno un’etichetta coerente con la classe effettiva dell’errore, anche quando
  il supporto è insufficiente. Le colonne da `fit_arrived` a `fixed_corrects`
  possono sovrapporsi.
- `live_confirms` e `fixed_confirms` richiedono una chiave ammissibile la cui
  classe coincide con la decisione errata. Un fallback conserva la decisione
  di base per mancanza di evidenza utilizzabile.
- `distinct_error_keys`, `errors_most_frequent_key` e `blocks_with_errors`
  misurano la concentrazione degli errori nel gruppo. Una chiave può comparire
  in gruppi diversi. Il conteggio delle chiavi distinte vale per il gruppo.
