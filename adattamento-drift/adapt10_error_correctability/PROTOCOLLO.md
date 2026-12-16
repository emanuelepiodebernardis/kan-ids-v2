# ADAPT-10 — Prima verifica su TON e 48-1

L’approvazione del 16 dicembre 2026 riguarda la proposta al commit
`109fd29a0dd47deea31348bba305dd6b30a9734c` e la stima di dieci
giorni lavorativi. Il primo checkpoint usa TON, seed 42, e IoT-23
48-1, seed 42. Riconciliare i riferimenti prima della diagnosi e
presentare la tabella al professore prima di estendere il perimetro.

## Riconciliazione

1. Verificare hash e semantica degli input, stato A/B, soglia e
   calendario archiviato. Ripartire da blocco 0 con FIT192 vuota.
   Le richieste del blocco k entrano dopo le decisioni di k+1 e
   possono influire per la prima volta in k+2.
2. Registrare su disco locale score pre-soglia, decisioni Frozen/B,
   Fixed e Live sugli stessi ID, chiave e istantanee FIT. La soglia
   e l’identità dello stato Frozen/B sono registrate una volta per
   cattura. L’ID di riga rimanda agli orari nel log sorgente.
3. Riconciliare conteggi, confusioni e transizioni appaiate per
   blocco, richieste e istantanee FIT. Sulla 48-1 verificare anche
   le confusioni per famiglia e la diagnosi 07 dei gruppi con errori.
   Fermarsi alla prima discrepanza. Usare esclusivamente gli stati
   e le soglie già salvati.

## Opportunità, ostacoli e correzioni osservate

Il riferimento per l’ipotesi sulla 48-1 è costituito dagli FN di
Frozen/B dal blocco 20, inclusi i due gruppi Attack e
C&C-HeartBeat-Attack. Su TON, gli FN e i FP dal blocco 20 sono
rendicontati separatamente. L’opportunità richiede tre ID distinti,
in almeno due blocchi di D entro k−2, con la stessa chiave.
Per misurare l’opportunità si contano tutte le osservazioni
disponibili, a prescindere dalle richieste. Le etichette complete
entrano solo nella diagnosi offline.

Per ciascun errore conservare fattori che possono coesistere. In
particolare, registrare il conflitto separatamente per il passato
osservabile, le etichette FIT arrivate e quelle residenti. Conservare
anche le sei categorie storiche 07. Per contare gli errori una volta
sola usare la prima condizione applicabile nell’ordine seguente.

1. Prima comparsa fra i blocchi di D già osservati.
2. Ritardo, se le richieste FIT di k−1 colmerebbero il requisito
   numerico e di provenienza per blocco, congiunte a quelle arrivate.
3. Tempo insufficiente, se l’intera storia entro k−2 è sotto requisito.
4. Selezione, se la storia offre supporto ma le richieste FIT arrivate
   sono sotto requisito.
5. Permanenza, se il supporto FIT arrivato raggiunge il requisito
   ma quello residente è insufficiente.
6. Conflitto, se il requisito residente è raggiunto con etichette
   discordanti.
7. Decisione, se l’evidenza residente è concorde e la regola Live
   mantiene l’errore. Se Live corregge l’errore, registrare la
   correzione osservata.

Riservare una voce ai casi indeterminati. Quando l’evidenza necessaria
alla riconciliazione è incompleta, interrompere la misura. Una categoria
diagnostica indica un ostacolo osservato. La correzione effettiva nella
traiettoria si misura dalla predizione appaiata di Live o Fixed.

Per ogni gruppo riportare conteggi e denominatori per FN e FP. Per
il conflitto globale e quello entro blocco usare
`Σₓ min(n₀(x), n₁(x))` sull’insieme di riferimento. Per la storia
causale registrare i conteggi cumulativi e le righe con chiave in
conflitto prima della decisione di ciascun blocco. Gli ultimi valori
descrivono il passato disponibile.

## TON e consegna

Dall’intero flusso descrivere i supporti. La valutazione appaiata parte
dal blocco 20. Le finestre 57–269, 62–269, 62–272 e 270–275 sono
esplorative, con estremi inclusi. L’ultima finestra serve a leggere
la transizione e comprende i blocchi di eleggibilità citati nella scheda.
Riportare la prevalenza e i conteggi XSS prima e durante 62–272.
L’uguaglianza della chiave con A/B/C si verifica sugli otto ingressi
canonicalizzati. Il peso uniforme per chiave usa, per ogni classe e
strato, il tasso sulla chiave prima della media tra chiavi.

Consegnare riconciliazione breve, aggregati e provenienza
riproducibile. Conservare localmente le decisioni per riga. La
43-1 rimane esclusa dal preflight. La 52-1 rimane un controllo
storico della rappresentazione.
