# ADAPT-11A — Quanto recupera la sola soglia su TON?

## Provenienza e perimetro

Gli score originali prima della soglia erano disponibili nelle cinque tracce
ADAPT-10. Ho verificato SHA-256, ordine degli ID, calendario, ruoli e budget.
La soglia B archiviata riproduce le predizioni Frozen/B e le confusioni 06E
su tutti i 355 blocchi di ogni seed. Le confusioni di Frozen/B, Fixed e Live
coincidono con 06I in tutti i 335 blocchi valutati per seed. L'ultimo blocco
contiene 9.973 flussi. Sono state riutilizzate 35.499 richieste per seed, di
cui 8.874 CONTROL. Il confronto parte dal blocco 20. I seed descrivono
variazione sulla stessa cattura.

[Protocollo](PROTOCOLLO.md) · [Riconciliazione](risultati/RICONCILIAZIONE.csv)
· [Manifest](risultati/MANIFEST.json)

## Periodo completo

Ogni seed comprende 3.046.366 attacchi e 303.607 flussi benigni nei blocchi
20–354. Gli intervalli nella tabella sono il minimo e il massimo sui cinque
seed. Il CSV riporta per ogni seed, segmento e metodo TP, FP, FN, TN,
denominatori, FPR effettivo, FP per 10.000 normali e differenze rispetto ai
tre controlli.

| Metodo | Recall % | FPR effettivo % |
|---|---:|---:|
| Frozen/B | 20,77–21,75 | 12,69–13,05 |
| Fixed | 21,13–22,21 | 13,05–13,60 |
| Live | 21,23–22,27 | 9,44–11,80 |
| Soglia causale | 20,54–21,53 | 4,66–5,12 |
| ROC, tetto 0,1% | 0,04–1,57 | 0,090–0,100 |
| ROC, tetto 0,5% | 1,62–1,63 | 0,487–0,500 |
| ROC, tetto 1% | 1,64–18,32 | 0,995–1,000 |
| ROC, tetto 5% | 20,47–21,50 | 2,24–2,40 |

I limiti si verificano sui conteggi interi prima dell'arrotondamento.
All'1% il massimo consentito sul periodo completo è 3.036 FP. La ROC
sceglie il massimo TP tra le soglie che rispettano quel vincolo e,
a parità di TP, il minimo FP. Le soglie esaminate mantengono indivisi
i gruppi con lo stesso score.
La soglia causale riduce i falsi allarmi in tutti i seed rispetto a ogni
controllo, con meno TP. Rispetto a Frozen/B riduce i FP di 23.635–24.374
e perde 6.748–6.772 TP. Resta sopra l'1% in tutti e cinque i seed.
Con una sola soglia retrospettiva all'1%, i seed 42 e 43 rilevano
49.956 e 50.315 attacchi. Nei seed 44–46 i TP sono 557.354–558.089.
La differenza è concentrata nella famiglia backdoor. Dei 508.116
attacchi di questa famiglia, la soglia retrospettiva all'1% ne rileva
zero nei seed 42 e 43 e 507.500–507.544 nei seed 44–46.
Nella stessa analisi i TP XSS sono 2.017–2.738 su 2.108.944.
Questa scomposizione descrittiva usa la soglia globale già scelta
per ciascun seed e segmento. Per famiglia si riporta il recall
con il suo denominatore. FPR e FP si riferiscono ai benigni del
segmento e sono riportati come contesto comune.

[Tabella comparativa completa](risultati/CONFRONTI.csv) ·
[Recall per famiglia](risultati/RECALL_PER_FAMIGLIA.csv) ·
[Figura e confronto operativo](risultati/ROC_OPERATIVA.png) ·
[Punti esatti della ROC fino al 5%](risultati/ROC_BASSO_FPR.csv.gz)

## Intervalli esplorativi

Gli estremi sono inclusivi. Gli intervalli si sovrappongono e i loro totali
non si sommano. Le soglie retrospettive sono ricalcolate su ciascun segmento.
Le predizioni della soglia causale provengono da una sola traiettoria per
seed e sono ritagliate sugli stessi segmenti. Le scale verticali della figura
sono specifiche dei pannelli, così rimangono visibili anche i valori prossimi
allo zero. La linea tratteggiata indica l'1%. I gradini mostrano il recall
massimo entro il tetto sull'asse orizzontale. Il CSV riporta anche
l'FPR effettivo della soglia scelta.

| Blocchi | Attacchi / benigni per seed | ROC al tetto dell'1%, recall % | ROC, FPR effettivo % | Causale, recall % | Causale, FPR effettivo % |
|---|---:|---:|---:|---:|---:|
| 57–269 | 2.098.442 / 31.558 | 3,76–17,14 | 0,998 | 2,08–3,51 | 0,64–0,70 |
| 62–272 | 2.056.788 / 53.212 | 1,88–3,37 | 0,318–0,357 | 1,99–3,41 | 6,61–6,64 |
| 270–275 | 6.850 / 53.150 | 0,38–1,75 | 0–0,0038 | 0,38–1,75 | 15,19–15,45 |
| 273–354 | 581.939 / 238.034 | 0,0014–0,0015 | 0,057–0,941 | 87,29 | 4,45–5,02 |

Nei blocchi 62–272 ho confermato i 465.089 FN con opportunità temporale
per seed, nessuna correzione di Live e i 451.188–453.083 casi con selezione
come primo ostacolo. In quel segmento il massimo ROC all'1% perde solo
136–4.309 TP rispetto a Frozen/B e riduce i FP di 3.341–3.346. Il massimo
è uguale allo 0,5%, all'1% e al 5% in ogni seed. Per esempio, nel seed
42 il primo score escluso in tutti e tre i casi è condiviso da 3.341
flussi benigni e 111 attacchi. Con la regola stretta, aggiungere quel
gruppo porterebbe da 175 a 3.516 FP, oltre il tetto anche al 5%.

Nei blocchi 270–275 la soglia retrospettiva mantiene tutti i TP di
Frozen/B con 0–2 FP per seed. La regola causale resta alla soglia B
fino al 275. Il blocco 276 è il primo con supporto CONTROL sufficiente
ed è anche il primo dal 270 con FPR per blocco ≤1% nei cinque seed,
sei blocchi dopo l'inizio della transizione.
Il rientro non è permanente. Dal 270 al 354 rispettano il tetto 75
blocchi su 85 nei seed 42–45 e 76 su 85 nel seed 46. Nel segmento
273–354 il limite retrospettivo all'1% conserva solo 8–9 TP per seed.
Il compromesso al 5% è molto diverso e resta un'analisi di sensibilità.

[Registro per blocco e supporti CONTROL](risultati/SOGLIA_PER_BLOCCO.csv) ·
[Diagnosi ADAPT-10 per famiglia](../adapt10_error_correctability/estensione/OSTACOLI_PER_BLOCCO.csv)

## Interpretazione e seguito

Vedo due limiti distinti. Intorno al ritorno dei normali, Frozen/B
avrebbe permesso di tenere quasi gli stessi TP con molti meno FP.
La finestra causale non ha ancora abbastanza normali CONTROL quando
servirebbero. Su 335 blocchi valutati per seed, 41–42 sono calibrabili.
La soglia B rimane per 256 blocchi consecutivi e, dopo la prima
calibrazione, in 37–38 blocchi si riusa l'ultima soglia disponibile.
In questa configurazione si osservano uno o due cambi effettivi per
seed. Il minimo di 100 normali CONTROL dà la risoluzione di un FP
all'1%. Il tetto è empirico sulla finestra storica, senza garanzia
statistica per il blocco successivo.

Nei blocchi 273–354 il recall ottenibile con un unico cut globale
all'1% è invece quasi nullo, anche usando retrospettivamente le etichette
del segmento. La misura riguarda una sola soglia globale applicata
agli score archiviati. Resta aperto quanto migliorerebbe una sequenza
di soglie causali. Verificherei per primo se un controllo di
calibrazione regge il ritorno dei normali a parità di budget, quindi
userei quel riferimento prima di confrontare una nuova testa. Questa
lettura lascia da misurare il contributo di nuovi pesi. I margini
sul guadagno della testa e gli intervalli di incertezza della scheda
restano criteri da fissare per quel confronto. Qui gli intervalli
riportano la variabilità descrittiva tra seed della stessa cattura.

Con le tracce disponibili, riconciliazione e calcolo hanno richiesto
circa un minuto sul PC, esclusi grafico e riesame. Per il seguito
propongo di riservare **fino a dieci giorni lavorativi dalla prossima
approvazione**, escludendo festività e giorni non lavorativi. Una prima
verifica di portabilità e costo richiede indicativamente 2–3 giorni
lavorativi entro quella finestra. Per la sola testa serve prima un
confronto appaiato con gli stessi CONTROL, budget e ritardo. Per un
modello completo servono anche il costo del fit e la gestione dello
stato tra blocchi. Per Kyoto la stima resta condizionata alla verifica
di versione, licenza, campi, etichette, orologio e split temporale sui
log originali. Se l'ordine non è verificabile, occorre fermare il
porting. L'11A ha usato solo score e log esistenti.

[Comandi di riproduzione e verifiche](COMANDI.md)
