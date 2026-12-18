# ADAPT-10 — Estensione autorizzata dopo il checkpoint

Il checkpoint al commit `6c67dadce9599cbce946e05cea7b1ca8dc46aea6`
è il riferimento approvato. L’estensione comprende TON con i seed
43, 44, 45 e 46 e la cattura IoT-23 35-1 con seed 42. Riutilizzare
le tracce riconciliate di TON seed 42 e IoT-23 48-1 per il confronto
finale. [Protocollo e criteri di attribuzione](PROTOCOLLO.md)

## Consegna prevista

1. Riconciliare i cinque casi aggiuntivi con le matrici 06I e 07.
   Verificare hash degli input, stato e soglia Frozen/B del singolo
   caso, calendario, istantanee FIT, confusioni e transizioni
   appaiate per blocco. Per 35-1 verificare anche la diagnosi 07
   per famiglia. Una discrepanza interrompe il lavoro e viene
   riportata per il riesame.
2. Sulle tracce riconciliate applicare gli stessi criteri del
   checkpoint, compresi il blocco 20 e il requisito dei tre ID
   distinti in almeno due blocchi entro k−2. Distinguere il primo
   ostacolo, i fattori sovrapposti, il conflitto, i casi
   indeterminati e le correzioni effettivamente osservate.
3. Riportare i risultati per caso. Per TON descrivere la stabilità
   tra seed della stessa cattura. Per 35-1 e 48-1 affiancare i
   conteggi con i rispettivi denominatori. Le finestre TON
   conservano gli estremi inclusivi e il carattere esplorativo
   del checkpoint.
4. Presentare separatamente tassi per flusso e medie a peso
   uniforme per chiave, per classe e politica. Per la media per
   chiave, calcolare prima il tasso sui flussi della classe per
   ciascuna chiave e poi fare la media tra le chiavi. Una classe
   assente ha un tasso indeterminato. Conservare anche gli
   strati TON visto/nuovo in A/B/C.
5. Allegare tabelle, comandi e manifest. Usare soltanto modelli,
   soglie e richieste archiviati. Le tracce con predizioni per
   riga restano locali.
