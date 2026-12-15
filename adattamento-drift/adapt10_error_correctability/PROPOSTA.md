# ADAPT-10 — Quali errori si potevano correggere in tempo?

**Proposta per la revisione del protocollo.** Emanuele Pio De Bernardis

## Interpretazione e ipotesi

Mi aspetto che la maggioranza dei falsi negativi sulla 48-1 avvenga prima
che esistano abbastanza precedenti della stessa chiave, anche considerando
tutte le osservazioni già disponibili. Nella diagnosi 07, 942 errori su
954 nelle due catture non avevano alcuna FIT già arrivata per quella
chiave. Negli altri 12 la chiave era già uscita da FIT192. Sulla 48-1 i
gruppi Attack e C&C-HeartBeat-Attack contano 443 FN su 841 e 421 FN su 788.
I soli conteggi FIT lasciano aperto se mancassero i precedenti o se le
richieste avessero selezionato altri flussi. Come criterio da concordare,
l’ipotesi sarebbe smentita se almeno metà degli FN della 48-1 avesse tre
ID precedenti distinti in almeno due blocchi entro `k−2`.

Su TON mi aspetto che alcune chiavi già ricorrenti perdano evidenza tra
selezione, arrivo e permanenza. Nei cinque seed della stessa cattura 06I,
Live guadagna TP e riduce FP contro entrambi i riferimenti in quattro
seed. Tra gli errori con precedenti sufficienti, mi aspetto che
selezione, arrivo e permanenza spieghino più casi del conflitto e della
decisione con evidenza utilizzabile. Un risultato inverso nei singoli
seed indebolirebbe l’ipotesi. Sulla 52-1 le nuove fasce
Fixed recuperano già tutti i 45 attacchi aggiuntivi rispetto a Frozen/B.
Live corregge un ulteriore FP. La terrei come controllo della codifica.
[Inventario e riferimenti](INVENTARIO.md)

## Verifica minima proposta

Dopo approvazione, verificare prima TON al seed 42 e la 48-1.
Ricostruire all’occorrenza punteggio pre-soglia, soglia, versione del
modello, predizioni e stato da blocco 0, con gli stati A/B e il
calendario originali. Valutare dal blocco 20. Fermarsi
alla prima discrepanza in identità degli input e delle richieste,
istantanee FIT, confusioni per blocco o transizioni appaiate. Confrontare
Live, Fixed e Frozen/B sugli stessi ID e riconciliare tutti i FN e FP
per blocco, famiglia e seed. Estendere agli altri seed e alla 35-1
solo dopo la riconciliazione dei riferimenti iniziali. Nessun nuovo
fit o taratura.

Per ogni errore, verificare prima le opportunità in tutta la storia
osservabile fino a `k−2`, poi le richieste FIT, l’arrivo, la permanenza,
il consenso e la decisione. Conservare le sei categorie storiche,
aggiungere una prima causa documentabile con l’opzione indeterminata e
tenere separati i fattori sovrapposti. Usare le etichette complete
solo offline. Misurare il conflitto nell’intero periodo, entro blocco
e nella storia causale. Il rapporto `Σₓ min(n₀(x), n₁(x)) / N` misura
il minimo empirico d’errore di una regola binaria fissa per chiave,
con conteggi e denominatore riferiti allo stesso insieme.

Su TON userei D intero, 57–269, 62–269 e la transizione al ritorno
dei normali come letture esplorative, verificando XSS prima e durante
62–272. Distinguerei novità della famiglia, prevalenza e ricorrenza
del vettore. Affiancherei il peso per riga a quello uniforme per
chiave e stratificato per presenza in A/B/C. Il confronto sui dati
invariati viene prima di qualunque sensibilità sui duplicati.

## Consegna e decisione

L’inventario e la proposta sono pronti per il riesame. Se occorre
ricostruire e verificare la traccia per riga, propongo una stima di
**dieci giorni lavorativi dall’approvazione del protocollo** per la
diagnosi. L’esito atteso è una separazione delle cause supportata da
conteggi e denominatori, con tabella e figura temporale per famiglia.
Gli errori che persistono con tutta l’informazione passata motiverebbero
una discussione su ADAPT-11. Il passaggio andrebbe deciso insieme.
