# Riprodurre la consegna ADAPT-11A

Ambiente della corsa su Windows con Python 3.12.7 e NumPy 1.26.4.
Per la figura è stato usato Matplotlib 3.9.2. I due percorsi di
riconciliazione provengono da ADAPT-10. Il comando ammette solo
le tracce che coincidono con i manifest versionati. Il terzo
input è lo ZIP originale ADAPT-06E con SHA-256
`91c2cf5c3fae62b1b6009714ed4a33560e5077e8cad647d87ad1c1cb9fb30eef`.

Dalla radice del checkout usare PowerShell e indicare i percorsi
locali. La destinazione deve essere nuova.

```powershell
$adaptPython = 'C:\percorso\ambiente\Scripts\python.exe'
$adaptCheckpoint = 'C:\percorso\checkpoint\reconciliation'
$adaptExtension = 'C:\percorso\estensione\reconciliation'
$adaptArchive = 'C:\percorso\adapt06e_verify50_full_6ee5eb3.zip'
$adaptRoot = 'adattamento-drift/adapt11a_frozen_threshold'
$adaptOut = Join-Path ([System.IO.Path]::GetTempPath()) ('adapt11a-' + [guid]::NewGuid().ToString('N'))
& $adaptPython "$adaptRoot/run.py" --checkpoint $adaptCheckpoint --extension $adaptExtension --archive $adaptArchive --out $adaptOut
if ($LASTEXITCODE -ne 0) { throw 'Riconciliazione o valutazione ADAPT-11A fallita' }
& $adaptPython "$adaptRoot/plot.py" --results $adaptOut --out (Join-Path $adaptOut 'ROC_OPERATIVA.png')
if ($LASTEXITCODE -ne 0) { throw 'Figura ADAPT-11A fallita' }
& $adaptPython "$adaptRoot/family_recall.py" --checkpoint $adaptCheckpoint --extension $adaptExtension --results $adaptOut --out (Join-Path $adaptOut 'RECALL_PER_FAMIGLIA.csv')
if ($LASTEXITCODE -ne 0) { throw 'Riepilogo per famiglia ADAPT-11A fallito' }
```

Per riprodurre solo la figura usare `--results "$adaptRoot/risultati"` e
indicare un nuovo file di uscita. Il manifest registra gli hash dei CSV e del
file ROC compresso. In un ambiente con compressione diversa confrontare
anche il CSV della ROC dopo la decompressione. I tempi e lo SHA di esecuzione
variano se si rilancia da un altro commit. L'immagine va confrontata a
livello di pixel quando ambiente o compressione PNG differiscono.

## Riscontro finale

1. **Score e riferimenti.** Verificati 355 blocchi e il calendario per
   ciascuno dei cinque seed. Per tutti i 335 blocchi valutati per seed
   coincidono Frozen/B, Fixed e Live con le matrici originali.
2. **ROC.** Quattro tetti e cinque segmenti per seed, con 100 ottimi esatti
   verificati in un ricalcolo separato. Inclusi i casi di FPR nullo,
   cap intero e gruppi indivisibili.
3. **Causalità.** Verificati in un secondo calcolo tutti i 1.775 stati
   per blocco, inclusi ritardo, scadenza, fallback e predizioni. Il CSV
   conserva i conteggi anche durante il warm-up, escluso dalle tabelle.
4. **Consegna.** Duecento righe comparative, frontiere ROC, figura e
   interpretazione. Verifiche di riproduzione e leggibilità del grafico.
   L'appendice per famiglia controlla che TP, FN e supporti si
   sommino ai corrispondenti valori della tabella, per 125 confronti.
   Per le famiglie assenti il supporto è zero e il recall resta vuoto.
5. **Perimetro.** Usati gli score e le richieste storiche. La stima del
   seguito è condizionale e non usa Kyoto o nuovi fit.

[Risultati](REPORT.md) · [Manifest](risultati/MANIFEST.json) ·
[Log della verifica](risultati/VERIFICHE.txt)
