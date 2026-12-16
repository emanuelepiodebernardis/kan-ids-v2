# ADAPT-10 — Riprodurre il primo checkpoint

I comandi partono dalla radice del checkout PowerShell, con l’ambiente
registrato nel [manifest della riconciliazione](risultati/RECONCILIATION_MANIFEST.json).
Servono il pacchetto originale ADAPT-06E, gli NPZ TON verificati, gli
stati GAM, il log Zeek 48-1 e i riferimenti descritti nell’inventario.
[Percorsi, hash e fonti](INVENTARIO.md)

La riconciliazione è stata eseguita al commit
`b5de9df04ae50ac09db1e13adf5c476f1815361a`. La diagnosi è stata
eseguita al commit `9cd0842beb5b404a976131c0a35d826b8c7a8914`.
Il checkout della consegna contiene entrambi i programmi.

## 1. Riconciliare i riferimenti e salvare la traccia locale

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptArchive = 'C:\percorso\adapt06e_verify50_full_6ee5eb3.zip'
$adaptTonData = 'C:\percorso\data'
$adaptIotLog = 'C:\percorso\iot23-48-1.log'
$adaptWork = Join-Path ([System.IO.Path]::GetTempPath()) ('adapt10-' + [guid]::NewGuid().ToString('N'))

$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
Expand-Archive -LiteralPath $adaptArchive -DestinationPath (Join-Path $adaptWork 'source') -ErrorAction Stop
& $adaptPython adattamento-drift/adapt10_error_correctability/reconcile.py `
    --ton-archive $adaptArchive `
    --ton-reports (Join-Path $adaptWork 'source/evidence/reports') `
    --ton-data $adaptTonData `
    --models adattamento-drift/review_extension/models `
    --iot-log $adaptIotLog `
    --out (Join-Path $adaptWork 'reconciliation')
if ($LASTEXITCODE -ne 0) { throw 'Riconciliazione ADAPT-10 fallita' }
```

`$adaptTonData` contiene la sottocartella `ton` con i quattro split
e i relativi JSON. La traccia locale `TRACE.npy` conserva chiave,
ID, classe, famiglia, blocco, score e decisioni. Gli ID di riga
ricollegano ciascuna predizione ai timestamp degli input verificati.
Per IoT-23 l’ID è il numero di riga nel log Zeek originale. Soglia e
stato di riferimento sono nel manifest. `FIT_START.npz` indicizza per
blocco gli ID residenti all’inizio della predizione. Per Fixed e Live,
il valore `-1` indica una riga di warm-up. La directory della traccia
rimane esterna a Git.

## 2. Attribuire gli ostacoli sulle sole tracce riconciliate

```powershell
& $adaptPython adattamento-drift/adapt10_error_correctability/diagnose_checkpoint.py `
    --reconciliation (Join-Path $adaptWork 'reconciliation') `
    --ton-data $adaptTonData `
    --out (Join-Path $adaptWork 'diagnostic')
if ($LASTEXITCODE -ne 0) { throw 'Diagnosi ADAPT-10 fallita' }
```

Il secondo comando verifica tabella e tracce prima della diagnosi.
Controlla la soglia stretta di Frozen/B, la frontiera del warm-up,
l’ultimo blocco parziale e il ritardo delle richieste per ogni
istantanea FIT, anche nei blocchi senza errori.
`OSTACOLI_PER_BLOCCO.csv` riporta gli strati con almeno un errore
Frozen/B. Le colonne `cause_*` formano una partizione.
`opportunity_cause_*` applica la stessa partizione agli errori
con supporto storico sufficiente. Le colonne `historical_*`
riproducono le categorie 07 e quelle `factor_*` contano condizioni
che possono coesistere. Il denominatore completo
di ogni famiglia si ricava da `METRICHE_PER_FAMIGLIA.csv`, che include
anche i blocchi senza errori.

`CONFLITTI_GLOBALI.csv` usa le righe valutate e
`CONFLITTI_PER_BLOCCO.csv` annota anche il prefisso disponibile fino
a k−2. `TON_FINESTRE.csv` conserva i conteggi esplorativi.
`TON_STRATI_CHIAVI.csv` registra i tassi sia per riga sia con peso
uniforme per chiave, separatamente per strato e classe. Le celle vuote
indicano una quantità priva di denominatore o una predizione fuori dal
segmento valutato.

Confrontare `RECONCILIATION.csv` con il riferimento consegnato.
Verificare gli SHA-256 dei sei prodotti diagnostici contro il
[manifest della diagnosi](risultati/DIAGNOSTIC_MANIFEST.json). Gli
SHA dei commit e l’ambiente identificano la singola esecuzione.
