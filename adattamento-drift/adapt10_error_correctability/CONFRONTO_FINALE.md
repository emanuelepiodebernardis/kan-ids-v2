# ADAPT-10 — Confronto finale sui sette casi

Sono stati riconciliati i quattro seed TON aggiuntivi e la 35-1
con i riferimenti 06I e 07. Il confronto include anche le tracce
già riconciliate di TON seed 42 e della 48-1.

| Casi | Blocchi valutati | Istantanee FIT | Esito |
|---|---:|---:|---|
| TON seed 43–46 | 1.340 | 1.420 | Coincidono |
| IoT-23 35-1, seed 42 | 221 | 241 | Coincidono |
| Checkpoint TON seed 42 e IoT-23 48-1 | 451 | 491 | Riferimenti confermati |
| Totale | 2.012 | 2.152 | Tutti i casi riconciliati |

La verifica copre le richieste, le istantanee FIT, le confusioni
e le transizioni appaiate per blocco. Per IoT-23 coincidono
anche i conteggi della diagnosi 07 per famiglia. Gli stati A/B
e le soglie sono quelli archiviati per ogni caso.
[Riconciliazione delle 21 matrici di confusione](estensione/RICONCILIAZIONE_COMPLETA.csv)

## Valutazione per flusso

Il segmento valutato parte dal blocco 20 incluso (indici da zero).
Frozen/B usa il modello archiviato addestrato su A e la soglia
archiviata calibrata su B. Fixed usa la memoria a chiave esatta
fissata all’inizio del blocco 20. Live usa la stessa regola con
memoria aggiornata causalmente.

Il requisito temporale è di tre ID distinti della stessa chiave in
almeno due blocchi entro k−2. La colonna «Selezione» conta gli FN
con opportunità per i quali le richieste FIT già arrivate non
raggiungono quel requisito, applicando l’ordine di attribuzione
del protocollo. Le ultime due colonne riportano i saldi appaiati
di Live sui medesimi flussi.

| Caso | FN Frozen/B | FP Frozen/B | FN con opportunità | Selezione tra questi FN | ΔTP / ΔFP vs Frozen/B | ΔTP / ΔFP vs Fixed |
|---|---:|---:|---:|---:|---:|---:|
| TON 42 | 2.383.650 | 38.848 | 579.673 | 500.427 | +15.695 / −6.930 | +1.919 / −9.047 |
| TON 43 | 2.402.737 | 39.631 | 579.673 | 500.452 | +17.584 / −5.941 | +17.584 / −5.941 |
| TON 44 | 2.403.985 | 39.180 | 579.673 | 500.143 | +14.441 / −10.104 | +665 / −12.221 |
| TON 45 | 2.411.801 | 38.680 | 579.673 | 504.035 | +12.083 / −2.854 | −1.693 / −4.971 |
| TON 46 | 2.413.745 | 38.526 | 579.673 | 499.800 | +15.182 / −9.858 | +1.406 / −11.975 |
| IoT-23 35-1 | 88 | 0 | 49 | 49 | 0 / 0 | 0 / 0 |
| IoT-23 48-1 | 864 | 2 | 6 | 6 | 0 / 0 | 0 / 0 |

Tutti i seed TON condividono la stessa cattura con 3.046.366 attacchi
e 303.607 flussi benigni valutati per seed. In **5 seed su 5**,
Live guadagna TP e riduce FP rispetto a Frozen/B. Rispetto a Fixed,
il guadagno congiunto si osserva in **4 su 5**. Il seed 45 perde
1.693 TP e riduce i FP di 4.971.

Su TON, la selezione è il primo ostacolo per una quota tra
**l’86,22% e l’86,95%** degli FN con opportunità. Per i FP con
opportunità, il conflitto è il primo ostacolo più frequente in tutti
e cinque i seed. I conteggi per causa, i conflitti e i fattori che
possono coesistere sono registrati in colonne distinte.
[Confronto per flusso](estensione/CONFRONTO_PER_FLUSSO.csv) ·
[Diagnosi per blocco](estensione/OSTACOLI_PER_BLOCCO.csv)

Sulla **35-1**, 49 FN su 88 soddisfano il requisito temporale
(55,68%), tutti nel gruppo DDoS. Sulla **48-1** lo soddisfano
6 FN su 864 (0,69%), tutti nel gruppo C&C-HeartBeat-Attack.
In entrambi i casi il primo ostacolo è la selezione per gli FN
con opportunità. I tre metodi producono le stesse decisioni sulle
due catture. Si osservano quindi zero correzioni effettive degli
FN di Frozen/B. Il supporto storico descrive un’opportunità
temporale. Le correzioni si contano sulle predizioni appaiate
effettive.
[Supporti per famiglia](estensione/METRICHE_PER_FAMIGLIA.csv)

## Andamento temporale

Le figure mostrano i conteggi dal blocco 20 incluso, per ciascuno
dei sette casi. Le curve contano gli errori di Frozen/B, quelli
con opportunità temporale e quelli effettivamente corretti da
Fixed o Live rispetto a Frozen/B. Opportunità e correzioni sono
conteggi separati sugli stessi errori. Possono sovrapporsi e
le correzioni non sottraggono gli eventuali nuovi errori.

- [Errori e correzioni per blocco](figure/ERRORI_PER_BLOCCO.png) mostra
  separatamente gli attacchi mancati e i falsi allarmi. La vista
  dei falsi allarmi usa i flussi benigni.
- [Falsi negativi per famiglia su TON](figure/FN_PER_FAMIGLIA_TON.png)
  mostra tutte le famiglie d’attacco con supporto nel segmento
  valutato, affiancando i cinque seed sulla stessa scala per famiglia.
- [Falsi negativi per famiglia su IoT-23](figure/FN_PER_FAMIGLIA_IOT23.png)
  raggruppa i pannelli per cattura, 35-1 e 48-1 al seed 42. Su
  entrambe, le correzioni osservate restano a zero.

Le ordinate usano una scala simlogaritmica con tratto lineare
attorno allo zero. I pannelli IoT-23 possono avere scale diverse
fra catture e classi. Uno spazio vuoto indica che il blocco non
contiene esempi della classe o famiglia rappresentata. Una traccia
sullo zero indica conteggi nulli in presenza di esempi.
[Comando di riproduzione delle figure](COMANDI_ESTENSIONE.md#figure-temporali)

Nel seed 42 di TON, i blocchi 56–270 dell’XSS contano 468.919 FN con
opportunità temporale e 913 FN corretti da Live. Sono due conteggi
distinti che mostrano quanto il supporto storico possa superare
le correzioni osservate in una famiglia. Sulla 35-1 le opportunità
si concentrano nei blocchi DDoS 164–183. Sulla 48-1 si distribuiscono
su sei blocchi della famiglia C&C-HeartBeat-Attack, dal 37 al 132.
Queste letture temporali sono descrittive.
[Diagnosi per blocco e famiglia](estensione/OSTACOLI_PER_BLOCCO.csv)

## Valutazione a peso uniforme per chiave

Ogni chiave pesa allo stesso modo entro ciascuna classe. I valori
in tabella sono variazioni di Live, in punti percentuali, della
media dei tassi per chiave. Un segno negativo indica meno errori.

| Caso | Δ tasso FN vs Frozen/B | Δ tasso FP vs Frozen/B | Δ tasso FN vs Fixed | Δ tasso FP vs Fixed |
|---|---:|---:|---:|---:|
| TON 42 | −0,000187 | +0,003941 | −0,000131 | +0,002748 |
| TON 43 | −0,000195 | +0,003316 | −0,000195 | +0,003316 |
| TON 44 | −0,000198 | +0,004786 | −0,000142 | +0,003594 |
| TON 45 | −0,000088 | +0,001222 | −0,000032 | +0,000030 |
| TON 46 | −0,000197 | +0,003924 | −0,000141 | +0,002731 |
| IoT-23 35-1 | 0 | 0 | 0 | 0 |
| IoT-23 48-1 | 0 | 0 | 0 | 0 |

I denominatori per TON sono 1.794.206 chiavi presenti fra gli
attacchi e 83.832 fra i flussi benigni per seed. Sulla 35-1 sono
1.009.123 e 39.875, rispettivamente. Sulla 48-1 sono 32.011 e 242.
Una chiave presente in entrambe le classi entra in entrambe le
medie con il tasso calcolato nella classe corrispondente.
Con questo peso, su TON il tasso FN di Live cala leggermente e il
tasso FP aumenta leggermente in tutti i seed rispetto a entrambi
i controlli.
La riduzione dei falsi allarmi per flusso è quindi sensibile
alla frequenza delle chiavi. Le tabelle riportano anche gli
strati TON visto e nuovo in A/B/C. [Confronto per chiave](estensione/CONFRONTO_PER_CHIAVE.csv)

## Portata della stabilità osservata

La stabilità tra seed descrive la ripetizione del risultato su
un’unica cattura TON con i rispettivi stati A/B e calendari.
La quota di FN con opportunità varia tra le due catture IoT-23,
entrambe al seed 42. Le finestre TON rimangono descrittive ed
esplorative. [Finestre TON](estensione/TON_FINESTRE.csv) ·
[Conflitti globali](estensione/CONFLITTI_GLOBALI.csv) ·
[Comandi e manifest](COMANDI_ESTENSIONE.md)

## Interpretazione e ipotesi per il prossimo esperimento

Su TON, vedo nella selezione delle richieste il primo punto su cui
intervenire. In tutti i seed il supporto FIT già arrivato è
insufficiente per circa l’86% degli FN che avevano già abbastanza
precedenti. Questo localizza una perdita di informazione lungo il
processo di selezione. Il beneficio di recuperare quegli esempi
resta da misurare, perché le etichette possono essere discordanti
o lasciare la memoria prima del nuovo errore. Sulla 48-1 il limite
arriva prima, dato che soltanto 6 FN su 864 avevano abbastanza
precedenti della stessa chiave. Sulla 35-1 la quota è più alta,
49 su 88, ma neppure lì osserviamo correzioni.

Verificherei per prima una sola ipotesi. A budget invariato,
privilegiare tra le richieste FIT le chiavi già ricorrenti ma
ancora sotto il requisito di supporto può rendere utilizzabile
più feedback in tempo e ridurre gli FN. L’ordine delle richieste
userebbe soltanto la storia disponibile al momento della scelta.
Confronterei la selezione mirata e quella originale sugli stessi
blocchi, mantenendo modello, soglia, budget, ritardo e FIT192.
Cercherei prima un aumento delle chiavi che ricevono in tempo
supporto FIT sufficiente e concorde, poi più attacchi rilevati
senza un aumento dei falsi positivi. Riporterei separatamente
l’esito per flusso e per chiave, dato che su TON i due pesi
cambiano il segno del confronto sui falsi allarmi. Un aumento
del supporto senza un miglioramento appaiato indebolirebbe
l’ipotesi. Il confronto resta una proposta da concordare.
