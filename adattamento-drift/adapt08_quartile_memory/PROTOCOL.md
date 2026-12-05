# ADAPT-08 — memoria a fasce su una cattura nuova

Preregistrazione del 30 novembre 2026, dalla base ADAPT-07
`7ec22ac801bc7b880c9a9b6f9911f2d9585f2cfa`.

## Cattura e preflight

La cattura primaria è **CTU-IoT-Malware-Capture-60-1** (IoT-23 v1.0.0),
una sessione di 24 ore del laboratorio Stratosphere, CTU Praga, nel settembre
2019. La sola riserva è **CTU-IoT-Malware-Capture-9-1**, sessione dello stesso
laboratorio nel luglio 2018. Il preflight ricava dal log gli estremi effettivi.
Si usano i log Zeek completi `bro/conn.log.labeled`, con le etichette binarie
e di dettaglio del publisher e la mappa delle otto feature di ADAPT-07.
La scelta usa il catalogo, le timeline e la dimensione dei log (circa 446 e
947 MiB). Entrambe le sessioni hanno nel catalogo supporto per le due classi
e volume potenzialmente sufficiente per i 20 blocchi di riscaldamento.

La ricerca nella cronologia Git locale e nei materiali ADAPT-07 non ha
trovato un uso precedente di queste due sessioni nel progetto. I log delle
candidate e i relativi esiti sperimentali non sono stati consultati per
scegliere la cattura o la regola. Le sessioni 1-1, 35-1 e 48-1 sono escluse.

[Catalogo IoT-23](https://www.stratosphereips.org/datasets-iot23) ·
[Release CC BY 4.0](https://doi.org/10.5281/zenodo.4743746) ·
[Scheda 60-1](https://www.stratosphereips.org/blog/2020/3/9/iot-23-in-depth-ctu-iot-malware-capture-60-1) ·
[Timeline 9-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-9-1/README.md) ·
[Mappa delle feature](../adapt07_independent_captures/INVENTORY.md#caratteristiche-e-identità)

Applicare gli stessi controlli ADAPT-07 su schema, UID univoci, etichette,
timestamp, marcatore di chiusura e supporti. Le righe senza un vettore
completo di otto valori finiti, non negativi e rappresentabili in float32
sono rendicontate ed escluse. Ordinare per `ts + duration` a microsecondi,
con spareggio per riga del log. Tagliare A/B/D al 40/20/40% delle righe
ammissibili, spostando ogni frontiera oltre i pari. A, B e D dopo il warm-up
devono contenere entrambe le classi. D deve avere più di 200.000 righe
ammissibili. Il periodo dal primo inizio all’ultimo completamento stimato
deve essere separato dalle acquisizioni già esaminate. Si registrano dimensione,
SHA-256, supporti e motivo dell’eventuale esclusione.

Si usa la 9-1 soltanto dopo un esito strutturale documentato di inidoneità
della 60-1, con gli stessi criteri. Un problema di download o un input
incompleto si risolve prima di decidere sull’idoneità. Copertura, conflitti,
metriche e difficoltà di rilevamento non attivano la riserva. Si esegue il
pilot su una sola cattura. Se entrambe risultano inidonee, ci si ferma.

## Regola unica per la memoria a fasce

Sulle otto colonne grezze float32 ammissibili di **A** si stimano separatamente
Q25, Q50 e Q75 con `numpy.quantile(..., method="linear")`. I confini sono
registrati in float64. Per ciascuna colonna si mantengono i confini distinti in
ordine crescente, anche se coincidono con minimo o massimo di A. La fascia
è il numero di confini minori o uguali al valore (`searchsorted`, `side="right"`).
Un valore sul confine entra quindi nella fascia superiore. Le fasce estreme
si estendono oltre l’intervallo di A. La chiave è la tupla ordinata degli otto
indici. Timestamp, indirizzi, porte, ID ed etichette non entrano nella chiave.
Confini e regola restano fissi per tutto il pilot.

La GAM additiva di ADAPT-07 usa le otto caratteristiche originali.
Si stima una sola volta su A con la trasformazione, il fit e il seed 42 di
ADAPT-07. Si calibra la soglia su B con la stessa balanced accuracy e lo
stesso spareggio del confronto primario. Le predizioni base usano `score > soglia`.
Pesi, trasformazione e soglia sono comuni e congelati in D.

## Quattro decisioni sugli stessi flussi

| Politica | Consultazione |
|---|---|
| Frozen/B | Decisione di base |
| FIT192 esatta aggiornata | `vector_digest` di ADAPT-07 sulla memoria corrente |
| FIT192 a fasce fissata | Dizionario memorizzato a inizio blocco 20 |
| FIT192 a fasce aggiornata | Dizionario ricostruito a inizio di ogni blocco valutato |

Si usa lo stesso calendario ADAPT-07 con PCG64 e
`SeedSequence([42, scenario, blocco, 20261127])` (scenario 60 o 9).
Si richiedono `floor(n/100)` etichette senza reinserimento in ogni blocco
di `n` record. Il primo quarto intero è CONTROL, il resto è RANDOM_FIT.
La memoria FIT192 è una sola traiettoria appaiata, parte da vuota e usa FIFO
per classe con quote 96/96 e prestito. CONTROL resta fuori. Le etichette
del blocco `k` entrano dopo le predizioni di `k+1`, con primo effetto in `k+2`.

Per entrambe le chiavi serve supporto di almeno tre osservazioni distinte
provenienti da almeno due blocchi, con etichetta unanime. Un gruppo con
etichette discordi è in conflitto anche se il supporto numerico è scarso.
In caso di chiave assente, conflitto o supporto insufficiente si usa Frozen/B.
La versione fissata conserva il dizionario e il relativo stato di supporto
a inizio blocco 20. Le due politiche a fasce coincidono a quella frontiera.
I 20 blocchi iniziali sono warm-up, ciascuno con 10.000 record. Si valuta
dal blocco 20 fino all’ultima riga, anche nel blocco finale parziale.

## Lettura e consegna

Il confronto principale è **fasce aggiornata meno fasce fissata**. Si
riportano separatamente anche i confronti con Frozen/B e chiave esatta.
Per ciascuno, sui totali appaiati, è favorevole `ΔTP > 0` e `ΔFP ≤ 0`.
Si riportano TP, FP, FN, TN, denominatori, recall, FPR, attacchi recuperati
e persi, falsi allarmi corretti e aggiunti, cambi effettivi, copertura delle
chiavi ammissibili, conflitti in memoria e flussi con chiave in conflitto.
La copertura è sui flussi valutati. I conteggi di chiavi a livello di blocco
descrivono istantanee, mentre i totali distinti si ottengono per unione.
Un risultato nullo o sfavorevole resta in consegna. Le conclusioni riguardano
una sola cattura e un solo seed.

Dopo il commit del protocollo, si esegue il preflight strutturale, si
verificano la regola e l’appaiamento con test sintetici, e si congela il commit
di esecuzione prima del pilot. La consegna contiene tabella per le quattro
politiche, confronti appaiati, nota, comandi, manifest di input e prodotti e
contabilità per blocco. Il log originale resta esterno a Git.
