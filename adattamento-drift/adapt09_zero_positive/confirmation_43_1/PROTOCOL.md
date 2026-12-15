# ADAPT-09 — verifica sulla cattura 43-1

Preregistrazione dell’8 dicembre 2026 per la sola cattura IoT-23
`CTU-IoT-Malware-Capture-43-1`, seed 42. Riferimento per la regola e i
quattro confronti: [protocollo del pilot 52-1](../PROTOCOL.md), consegna
`e0a66c378e55ccafdcccb5063589ad15614409a2`. La 43-1 era rimasta
inesaminata al termine dello screening ADAPT-08.
[Scheda ADAPT-09](https://trello.com/c/H92pWuCT) ·
[Fonte del log](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-43-1/labeled/)

## 1. Preflight strutturale e decisione di ammissione

- Identificare `labeled/conn.log.labeled` con dimensione e SHA-256,
  verificando la completezza del trasferimento e il marcatore di chiusura.
- Applicare i controlli ADAPT-08 su schema, etichette, UID, timestamp,
  otto feature grezze complete e periodo di acquisizione. Confrontare
  il periodo con quelli delle catture già esaminate in ADAPT-07 e
  ADAPT-08, compresi 7-1 e 52-1.
- Ordinare per tempo di completamento stimato (`ts + duration` a
  microsecondi), con spareggio per riga originale. Usare i tagli
  cronologici 40/20/40% per A/B/D, spostando le frontiere dopo i pari.
- Riportare righe, benigni e attacchi in A, B, D e D dopo il warm-up.
  Il warm-up resta di 20 blocchi da 10.000 righe in D. Servono più di
  200.000 flussi completi in D e entrambe le classi in A, B e D valutato.
- Registrare l’esito prima dell’eventuale fit. Una violazione strutturale
  determina lo stop, con conteggi e motivazione. Un difetto di trasporto
  richiede il recupero del log completo, distinto dall’inidoneità.

## 2. Un solo replay, subordinato al PASS

Fissare lo SHA del codice prima dell’esecuzione. Sul PASS inizializzare la
GAM con le otto feature originali e il fit ADAPT-08 su A al seed 42.
Calibrare una volta la soglia Frozen/B su B alla massima balanced accuracy,
con lo spareggio ADAPT-08. Pesi, trasformazione e soglia base sono comuni
e congelati in D. Un allarme base richiede `score > soglia`.

Stimare Q25, Q50 e Q75 separatamente sulle otto feature ammissibili di
A con `numpy.quantile(..., method="linear")`. Deduplicare i confini in
float64. Le fasce originali applicano `searchsorted(..., side="right")`
su tutte le colonne. Per le nuove fasce, se Q25 = Q50 = Q75 = 0 su A,
codificare zero come fascia 0 e ogni positivo come fascia 1. Le
altre colonne mantengono i confini originali, compreso l’uso della
fascia superiore sui confini e delle fasce estreme fuori intervallo.
La condizione si applica ai quartili di A della 43-1.

Da inizio blocco 20 confrontare sugli stessi flussi, fino al blocco
finale eventualmente parziale:

1. Frozen/B.
2. Fasce originali aggiornate, con consultazione della FIT192 corrente.
3. Nuove fasce fissate, con dizionario acquisito a inizio blocco 20.
4. Nuove fasce aggiornate, con dizionario ricostruito a inizio blocco.

Le politiche condividono il calendario ADAPT-08, PCG64 con
`SeedSequence([42, 43, blocco, 20261127])`. Per blocco di `n` flussi
si richiedono `floor(n/100)` etichette senza reinserimento. Il primo
quarto intero è CONTROL, il resto RANDOM_FIT, conservando l’ordine.
La FIT192 a quote 96/96, con FIFO per classe e prestito, parte vuota.
Esclude CONTROL. Le etichette del blocco k entrano dopo le predizioni
di k+1, con primo effetto in k+2. Si interviene solo con almeno tre ID
distinti da almeno due blocchi e con etichette unanimi. Chiave assente,
supporto insufficiente o conflitto ricadono su Frozen/B. I due nuovi
dizionari devono produrre le stesse decisioni nel blocco 20.

## 3. Consegna e verifica

Pubblicare conteggi e denominatori per il preflight, anche in caso di
stop. In caso di replay, riportare TP, FP, FN, TN, denominatori, recall
e FPR per tutte le politiche. Distinguere il contributo della nuova
codifica (nuove fasce fissate contro Frozen/B) da quello del feedback
successivo (nuove fasce aggiornate contro nuove fasce fissate).
Riportare anche aggiornate contro Frozen/B e contro fasce originali
aggiornate. Per ogni confronto usare attacchi recuperati e persi, FP
aggiunti e corretti, `ΔTP` e `ΔFP`, a parità di flussi. Il criterio
preregistrato rimane `ΔTP > 0` e `ΔFP ≤ 0`; un cambiamento soltanto
degli FP va riportato con il suo conteggio.

Conservare comando, SHA del protocollo e del codice eseguito, hash
degli input e dei prodotti, rendiconto del preflight ed eventuali
conteggi per blocco. Verificare che gli output della 52-1 siano
inalterati. Consegnare il riferimento al commit e alla tabella con
una breve interpretazione limitata alla 43-1 e al seed 42.
