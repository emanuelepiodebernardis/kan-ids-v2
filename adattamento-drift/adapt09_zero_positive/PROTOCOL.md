# ADAPT-09 — separare zero e valori positivi

Preregistrazione del 5 dicembre 2026, dal merge ADAPT-08
`6eb0c92423f218a518e183f620dd24cc96d13d14`. Un solo replay di sviluppo
sulla cattura IoT-23 52-1, seed 42. La 43-1 resta disponibile per una
verifica indipendente. [Scheda ADAPT-09](https://trello.com/c/H92pWuCT)

## Fonte e frontiere temporali

Si riusano il log identificato dallo SHA-256 nel manifest ADAPT-08, i
supporti e i tagli del preflight approvato, lo stato `AB.npz`, la soglia
Frozen/B e i quartili salvati. L’ordine resta `ts + duration` a
microsecondi, con spareggio per riga originale. Pesi, trasformazione e
soglia sono congelati per tutta la valutazione. Nell’ordine già verificato
D ha 7.912.550 flussi. Si valuta dopo i primi 200.000 flussi di D
(20 blocchi da 10.000), ultimo blocco parziale incluso.

Il calendario è quello di ADAPT-08, con PCG64 e
`SeedSequence([42, 52, blocco, 20261127])`. Si richiedono `floor(n/100)`
etichette senza reinserimento in ciascun blocco di `n` flussi. Il primo
quarto intero è CONTROL e il resto RANDOM_FIT, conservando l’ordine.
Una sola traiettoria FIT192, FIFO per classe con quote 96/96 e prestito,
è condivisa dalle politiche con memoria. Le etichette RANDOM_FIT richieste
nel blocco `k` entrano dopo le predizioni di `k+1`, con primo effetto in
`k+2`. CONTROL resta fuori dalla memoria.

## Codifica e politiche

I quartili salvati in A determinano quali colonne cambiano. Quando Q25,
Q50 e Q75 coincidono a zero (lista dei confini distinti `[0]`), si assegna
fascia 0 al valore zero e fascia 1 a ogni valore positivo. Le colonne sono
`orig_bytes`, `resp_bytes`, `missed_bytes`, `resp_pkts` e `resp_ip_bytes`.
Nelle altre tre colonne valgono i confini salvati e la regola di ADAPT-08
`searchsorted(..., side="right")`. L’ingresso resta quello ammissibile
di ADAPT-08, con otto valori grezzi, finiti, non negativi e float32.
Nella GAM le otto caratteristiche conservano l’uso originale.

1. **Frozen/B** usa il modello salvato con `score > soglia`.
2. **Fasce originali aggiornate** usano le chiavi ADAPT-08 in FIT corrente.
3. **Nuove fasce fissate** usano il dizionario zero/positivo a inizio
   blocco 20, fissato per tutto il segmento valutato.
4. **Nuove fasce aggiornate** ricostruiscono il dizionario zero/positivo
   a inizio di ciascun blocco valutato.

Ogni chiave ammissibile richiede almeno tre ID distinti da almeno due
blocchi di osservazione e label unanimi. Chiave assente, supporto
insufficiente e conflitto ricadono su Frozen/B. I due nuovi dizionari
devono coincidere al blocco 20. Si riconciliano Frozen/B e fasce originali
con i conteggi pubblicati per blocco e nei totali, compresi i cambi
originali rispetto a Frozen/B. Il calendario deve riprodurre sia il
digest di ID e ruoli sia le istantanee FIT di ADAPT-08.

## Conteggi appaiati e criterio

Si riportano TP, FP, FN, TN, attacchi, benigni, recall e FPR per politica.
La candidata è sempre la nuova memoria aggiornata. Contro ciascuno dei
tre controlli si riportano attacchi recuperati e persi, falsi allarmi
aggiunti e corretti, con ΔTP e ΔFP. Il criterio principale contro Frozen/B
è **ΔTP > 0 e ΔFP ≤ 0** nei totali. Le nuove fasce fissate misurano il
contributo dell’aggiornamento. I conteggi per flusso usano gli stessi ID.

Sono “originari” i flussi attacco mancati da Frozen/B e rilevati dalle
fasce originali (196) e i benigni segnalati soltanto dalle fasce
originali (165). Per ciascuno dei due gruppi si contano i flussi ancora
segnalati dalle nuove fasce aggiornate e quelli tornati alla decisione
Frozen/B. Sugli altri flussi si contano separatamente nuovi recuperi,
attacchi persi, nuovi FP e FP corretti, sempre rispetto a Frozen/B.
Questi quattro conteggi sommano tutti i cambi di decisione delle nuove
fasce rispetto alle originali fuori dai due gruppi originari.

La consegna include tabella, conteggi per blocco, nota, manifest e comando.
L’interpretazione resta circoscritta a una cattura e un seed. Anche un
risultato sfavorevole conclude il replay preregistrato.
