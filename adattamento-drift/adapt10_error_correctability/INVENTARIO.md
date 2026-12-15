# ADAPT-10 — Inventario per la diagnosi degli errori nel tempo

Prima consegna per la revisione del protocollo. Sono stati letti gli
artefatti esistenti e verificati hash, schemi e copertura di 77 file e
membri di archivio. La consegna comprende l’[inventario per file](ARTEFATTI.csv) e la
[proposta scientifica](PROPOSTA.md).

## Richiesta e perimetro

1. Identificare dati, modelli, predizioni e log riutilizzabili, con
   percorso, SHA-256, campi, copertura e costo delle eventuali lacune.
2. Proporre circa una pagina con interpretazione, ipotesi, risultati
   attesi, osservazioni che le smentirebbero, controlli, stop e tempi.
3. Concordare avvio e protocollo prima di ricostruire decisioni o stato,
   misurare le nuove cause, produrre figure o valutare un esperimento
   successivo. Questa prima consegna si ferma alla ricognizione.

Nel CSV, `REPO/` indica il checkout di riferimento
`paper2-dtrap-final-integration` al commit
`b7ca7580f0ae2fff0d212381da929f0f8698d67e`. `WORK/` indica la
cartella locale `work` accanto a quel checkout. `ZIP06E/` e `ZIP06/`
indicano membri dei due archivi elencati nella tabella. Gli hash sono SHA-256 dei byte dei
file o dei membri decompressi. I costi con sigla rimandano alle stime sotto.
I materiali ADAPT-08 e ADAPT-09 si trovano nei commit referenziati e
sono consultabili dai link anche se il ramo di questa proposta parte da
`main`.

## TON — input e riferimento storico

| Segmento | Righe | Normali | Attacchi |
|---|---:|---:|---:|
| A | 3.956.308 | 223.199 | 3.733.109 |
| B | 5.681.198 | 89.323 | 5.591.875 |
| C | 9.150.673 | 173.316 | 8.977.357 |
| D | 3.549.973 | 309.673 | 3.240.300 |

Gli NPZ locali di A/B/C/D e i JSON di accompagnamento sono disponibili.
Sono stati confrontati tutti e otto gli array di ciascuno split con il
registro. Il contenitore NPZ locale può avere un hash diverso da quello
del registro pur avendo gli stessi array. In D, `X` conserva gli otto
ingressi grezzi, `y` la classe binaria e `tipo` gli indici nel
vocabolario `tipi`. Il vocabolario D comprende normal, password, xss,
ransomware, backdoor e mitm. `row_id` identifica la riga, mentre
`frt`, `t_start` e `t_end` conservano tempo di disponibilità,
inizio e fine. Ogni split conserva il proprio vocabolario. L’ordine
archiviato usa `frt` con spareggio per `row_id`. D ha blocchi 0–354
da 10.000 righe, con 9.973 righe
nell’ultimo. La parte valutata in 06I ha 335 blocchi (20–354) e
3.349.973 righe per seed. [Dati e ricostruzione ADAPT-05](https://github.com/emanuelepiodebernardis/kan-ids-v2/blob/b7ca7580f0ae2fff0d212381da929f0f8698d67e/adattamento-drift/adapt05_occurrence/REPRODUCTION.md#dati)

L’archivio 06E contiene i cinque JSON TON dei seed 42–46. In ciascuno
sono presenti 355 record per blocco, con `query_audit` delle richieste
(ID, ruolo, osservazione, arrivo, primo effetto), gli ID dei buffer
FIT/CAL, i conteggi di confusione, i parametri e le soglie in uso. Il
punteggio di selezione nel `query_audit` riguarda le richieste registrate.
La ricerca tra gli artefatti mirati non ha trovato una traccia persistente
con punteggio Frozen/B e tre decisioni per ogni flusso. I cinque
`spline_<seed>/model.pkl` e `ready.json` corrispondono agli hash
usati da 06I. Si possono ripristinare trasformazione e GAM iniziale A,
nonché la soglia calibrata in B, nell’ambiente registrato. Usare le
richieste 06E per ricostruire la FIT192 di 06I e i risultati 06I per la
riconciliazione. Gli stati di 06E documentano la propria traiettoria.
[Archivio 06E](https://drive.google.com/file/d/1OCTJSaD9blogZM2zcQ4aXeGaZPWJgjCt/view?usp=drive_link) ·
[Comandi 06I](https://github.com/emanuelepiodebernardis/kan-ids-v2/blob/b7ca7580f0ae2fff0d212381da929f0f8698d67e/adattamento-drift/adapt06i_recurring_feedback/COMMANDS.md)

## IoT-23 — diagnosi 07 e controllo della rappresentazione

| Cattura | UID grezzi | A | B | D | D dopo warm-up | Blocchi D / valutati |
|---|---:|---:|---:|---:|---:|---:|
| 35-1 | 10.447.787 | 2.406.068 | 1.203.035 | 2.406.069 | 2.206.069 | 241 / 221 |
| 48-1 | 3.394.338 | 1.357.734 | 678.868 | 1.357.735 | 1.157.735 | 136 / 116 |
| 52-1 | 19.781.378 | 7.912.549 | 3.956.275 | 7.912.550 | 7.712.550 | 792 / 772 |

I tre file Zeek sono presenti e gli hash coincidono con i riferimenti.
I supporti A/B/D contano le righe con tutte le otto feature ammissibili.
I parser storici conservano label, famiglia e ID di riga e ricostruiscono
l’ordine cronologico per completamento. Sono disponibili gli stati
`AB_35-1.npz` e `AB_48-1.npz`, i log `FEEDBACK.csv` con
contabilità e digest FIT, i conteggi per blocco e gruppo e il codice che
ripristina le predizioni senza fit. La diagnosi 07 salva risultati
aggregati. Nelle cartelle esaminate manca una traccia con score e stato
per tutte le righe. [Comandi e schema della diagnosi 07](https://github.com/emanuelepiodebernardis/kan-ids-v2/blob/b7ca7580f0ae2fff0d212381da929f0f8698d67e/adattamento-drift/adapt07_error_diagnosis/COMMANDS.md)

Il riferimento per la futura riconciliazione è **954 errori** (952 FN,
2 FP). I 942 casi senza FIT già arrivata e i 12 casi con chiave già
uscita dalla memoria esauriscono il totale. Uno dei 12 aveva ricevuto
un’etichetta della classe effettiva. Per i due gruppi della 48-1:

| Gruppo | Attacchi | TP | FN |
|---|---:|---:|---:|
| Attack | 841 | 398 | 443 |
| C&C-HeartBeat-Attack | 788 | 367 | 421 |

Le due frazioni citate nella scheda sono quindi tassi di rilevamento.
Il tasso di attacchi mancati usa come numeratore i FN e come
denominatore gli attacchi della stessa famiglia.
[Diagnosi 07 e tabella per gruppo](https://github.com/emanuelepiodebernardis/kan-ids-v2/tree/b7ca7580f0ae2fff0d212381da929f0f8698d67e/adattamento-drift/adapt07_error_diagnosis/delivery)

Per la 52-1 sono disponibili `AB.npz`, `QUARTILES.json`, il
registro del feedback con 792 istantanee FIT e gli aggregati 08/09.
Frozen/B conta 7.710.892 TP e 41 FP. Le nuove fasce Fixed contano
7.710.937 TP e 41 FP, Live 7.710.937 TP e 40 FP, su 7.711.820
attacchi e 730 benigni. Il confronto appaiato conferma che i 45 attacchi
aggiuntivi sono gli stessi in Fixed e Live e che Live corregge un FP.
La 52-1 è un controllo della codifica, subordinato alla necessità di
estendere la diagnosi. La 43-1 rimane esclusa. D ha 28.338 flussi completi
e zero dopo il warm-up.
[Nota 52-1](https://github.com/emanuelepiodebernardis/kan-ids-v2/blob/b7ca7580f0ae2fff0d212381da929f0f8698d67e/adattamento-drift/adapt09_zero_positive/delivery/NOTE.md) ·
[Preflight 43-1](https://github.com/emanuelepiodebernardis/kan-ids-v2/tree/b7ca7580f0ae2fff0d212381da929f0f8698d67e/adattamento-drift/adapt09_zero_positive/confirmation_43_1/delivery)

## Ricostruzione da sottoporre a revisione

La traccia, se necessaria, deve identificare cattura, seed, blocco e
`row_id`, con chiave, classe, famiglia e orari. Deve registrare score
continuo pre-soglia, soglia e versione dello stato Frozen/B, decisioni
Frozen/B/Fixed/Live e evidenza FIT alla frontiera della predizione. Per
ogni fonte si riparte da blocco zero e si calcolano gli esiti dal blocco 20
con gli stessi ID, richieste e capacità FIT192. Le etichette richieste in
`k` arrivano dopo le predizioni di `k+1` e possono influire da `k+2`. Si
riconciliano hash, digest degli ID e ruoli, istantanee FIT, confusioni e
transizioni appaiate. Una discrepanza ferma la diagnosi e viene documentata.

La futura attribuzione deve distinguere:

- **Opportunità.** Prima comparsa o evidenza insufficiente nella storia
  di D fino a `k−2` per raggiungere tre ID distinti da due blocchi. Le
  occorrenze osservate in `k−1` si annotano separatamente. La presenza
  in A/B/C entra nello strato visto/nuovo.
- **Selezione e ritardo.** Evidenza potenzialmente disponibile che non
  entra nelle richieste FIT ed evidenza effettivamente richiesta e ancora
  pendente. Il solo fatto che un flusso sia ricorrente non implica che la
  sua etichetta sia stata selezionata o sia arrivata.
- **Permanenza, conflitto e decisione.** Evidenza arrivata ma in parte o
  tutta uscita da FIT192, supporto residente insufficiente o discordante,
  oppure decisione con evidenza utilizzabile. Distinguere conferma attiva
  dell’errore da fallback alla base.

Le sei categorie storiche 07 restano leggibili separatamente. La nuova
prima causa deve essere esclusiva e verificabile, con precedenze fissate
in revisione, una voce indeterminata e indicatori distinti per
sovrapposizioni. I totali delle cause devono chiudere sui FN e FP di
ciascun blocco, famiglia e seed. Per le quote delle cause usare come
denominatore gli errori della classe nello stesso strato. Per i tassi
d’errore usare i flussi della classe nello strato e indicare quando il
denominatore è zero. Calcolare separatamente i conflitti
globali, nel blocco e nel prefisso causale. Il minimo empirico
`Σₓ min(n₀(x), n₁(x))` vale per una decisione binaria fissa per
chiave sullo stesso insieme. Il denominatore è il numero di flussi
ammissibili di quell’insieme. Le regole con tempo o contesto richiedono
un confronto separato. Gli esiti reali possono essere usati solo come
etichette offline della diagnosi.

### Controlli specifici di TON

- **Tempo e famiglie.** Riferire D intero, 57–269, 62–269 e transizione
  con il ritorno dei normali. Verificare XSS prima e durante 62–272,
  tenendo separate prima comparsa della famiglia, prevalenza nel blocco
  e ricorrenza della chiave. Fissare estremi e inclusività in revisione.
  Le finestre sono esplorative. D intero comprende il warm-up per
  descrivere la popolazione. I confronti delle politiche partono a 20.
- **Calibrazione.** La scheda riporta per 06 una mediana di 17,745
  normali CONTROL attesi in 162 finestre di 50 blocchi entro 62–272,
  a fronte del minimo di 100, e 70,98 nell’ipotesi dell’intero 1%
  casuale. Il calcolo indicato è la somma, per finestra, di richieste
  per quota normale del blocco. Riporta prima eleggibilità CAL della
  GAM ACTIVE a 274–275 e, per 06E in 57–269, mediane da 16 a 22
  normali CAL secondo seed, con massimo 45. Sono riferimenti della
  scheda da riconciliare in una fase successiva con i log di 06 e
  06E. Sono disponibili e verificati i cinque report TON GAM ACTIVE
  di 06 con budget, richieste CONTROL, log CAL e aggiornamenti della
  sola soglia. La memoria 06I ha un criterio distinto, senza CAL.
  [Archivio della matrice 06](https://drive.google.com/file/d/1iPwQjJ1j3mpqS9rysdlLUGo2Y2lJmqos/view?usp=drive_link)
- **Ricorrenza e copie.** Il 37,23% riguarda impronte degli ingressi di
  D già viste in A/B/C (1.321.537 righe su 3.549.973). È un controllo
  storico di uguaglianza della rappresentazione. L’identità di un
  evento richiede evidenza di origine separata. Il test di Samuele
  citato nella scheda usa 32 colonne e un test fisso. Qui gli ingressi
  sono otto. Sugli stessi ID, affiancare i contributi per riga e a
  peso uniforme per chiave, con denominatori e strati visto/nuovo
  rispetto ad A/B/C. Per assegnare gli strati, usare la stessa
  normalizzazione e lo stesso ordine delle otto feature in tutti
  gli split. Un digest storico con dominio diverso resta un termine
  di confronto aggregato. Una sensibilità sui duplicati richiederebbe
  definizione di copia di origine, regola causale, orologio, budget e
  controllo a numerosità comparabile, senza filtrare il passato in
  base al test futuro.
  [Audit storico delle impronte](https://github.com/emanuelepiodebernardis/kan-ids-v2/blob/b7ca7580f0ae2fff0d212381da929f0f8698d67e/adattamento-drift/ton_temporal/sovrapposizioni_abcd.txt)

## Stime condizionate alla revisione

| Rif. CSV | Ricostruzione eventuale | Ordine di grandezza operativo |
|---|---|---|
| TON-TRACE | Ripristino GAM, soglia e stato sui cinque seed e scrittura della traccia con il calendario 06E | 20–45 min complessivi, incluso margine per I/O. I tempi storici dei quattro replay aggiunti in 06I sono circa 1–5 min per seed, con verifica input e senza traccia completa. |
| IOT-35-1 | Lettura Zeek, ripristino AB e ricostruzione della policy 07 | 5–15 min. Riferimento primario circa 221 s di caricamento e 32 s di replay. |
| IOT-48-1 | Lettura Zeek, ripristino AB e ricostruzione della policy 07 | 5–15 min. Riferimento primario circa 108 s di caricamento e 69 s di replay. |
| IOT-52 | Controllo opzionale Fixed/Live e delle due codifiche | 10–25 min se richiesto. Riferimento 09 circa 352 s di caricamento e 94 s di replay. |

Le stime operative derivano dai tempi storici sui file locali.
L’inventario e la proposta sono pronti. Se occorre la ricostruzione per
riga, la stima complessiva è di **dieci giorni lavorativi
dall’approvazione del protocollo**, inclusi implementazione della
traccia, riconciliazione, analisi e revisione.

La scheda prevede che dopo il riesame si consegnino codice, comando,
manifest, tabella delle cause con denominatori, figura per blocco e
famiglia e decisione motivata per ADAPT-11. La traccia per riga resta
locale. Su GitHub vanno soltanto materiali riproducibili e aggregati
consentiti.
