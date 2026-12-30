# Parte di originalità — EC-MBR

Questa cartella contiene la mia proposta per la parte di **originalità** chiesta dal tutor (sfruttare direttamente l'idea del task, senza usare mai le risposte gold).

## L'idea in parole povere

Il task chiede di **togliere solo l'idioma** da una frase lasciando uguale tutto il resto.
Finora nelle nostre catene ("waterfall") prendevamo semplicemente la risposta del primo modello che non conteneva la parola trovata dall'identificatore, senza guardare se la frase aveva senso e senza accorgerci se l'identificatore aveva sbagliato idioma.

Io ho provato a risolvere questi due problemi con **EC-MBR** in modo automatico (funziona anche su inglese e italiano dove non abbiamo training):

1. **Trovare l'idioma guardando cosa cambiano i modelli (Edit-Consensus)**: se faccio parafrasare la stessa frase a 4-6 modelli diversi, le parole normali quasi nessuno le tocca, mentre le parole dell'idioma vengono cambiate da quasi tutti. Quindi basta guardare quali parole spariscono nella maggior parte dei modelli per capire qual è l'idioma, anche senza un identificatore esplicito.
2. **Scartare chi lascia l'idioma**: se un modello lascia intatte proprio le parole che tutti gli altri hanno cambiato, probabilmente ha mancato l'idioma e lo scarto.
3. **Scegliere la frase migliore per significato (MBR)**: tra le parafrasi rimaste, invece di andare in ordine fisso, uso `mBERT` per scegliere quella che va più d'accordo con le altre come significato e che modifica meno il resto della frase (così evito modelli che sparano parafrasi strane).

## I risultati (13 lingue, 1.601 frasi)

### 1. Funziona davvero il trucco di guardare cosa cambiano i modelli?
Sì: sulle 1.601 frasi i modelli modificano le parole dell'idioma **2,68 volte più spesso** rispetto al resto della frase (`72,4%` contro `27,0%`).
Sui 4 modelli piccoli locali (`<=14B`) questo metodo da solo becca l'idioma nell'**86,2%** dei casi, facendo meglio degli identificatori espliciti (`77,8%`) e recuperando **241 frasi** (50 solo in ebraico).

### 2. Dove funziona bene (modelli locali `<=14B` di Diana)

| Metodo | BERTScore medio | Zeri (su 1601) |
|---|---:|---:|
| Catena classica (`waterfall`) | 74,99 | 243 |
| Solo gate Edit-Consensus | 75,54 | 231 |
| Solo MBR semantico | 75,43 | 227 |
| Solo Edit-Consensus senza identificatori/lessico | 74,60 | 234 |
| **EC-MBR completo (`full`)** | **76,90 (+1,91)** | **175 (-68 zeri)** |

Sui modelli locali di pari livello funziona molto bene: guadagna quasi 2 punti pieni sulla catena normale, taglia gli zeri del 28% (con picchi di **+7,71** in ebraico e **+7,45** in francese) e con soli 4 modelli batte anche la catena a 6 modelli (76,53).

### 3. Dove NON funziona (failure case per il report)

| Pool | Catena classica | EC-MBR completo |
|---|---:|---:|
| `31B + lessico` + 4 modelli 12B/14B | **83,17** (113 zeri) | 80,61 (149 zeri) |
| `gpt-oss-120b` + 31B + 12B/14B | **83,94** (81 zeri) | 83,58 (91 zeri) |

Se nel gruppo c'è un modello molto più forte degli altri (tipo il 31B col lessico o il 120B) e gli metto vicino 4 modelli piccoli che votano allo stesso modo, i modelli piccoli si mettono d'accordo tra loro negli errori e "mettono in minoranza" il modello grande. Ho provato anche una versione che protegge il modello grande (`anchor_ec_mbr.py`, risale a `82,19`), ma resta comunque sotto la catena classica.

**Conclusione pratica**:
- **EC-MBR** conviene quando combini modelli di livello simile (es. modelli piccoli locali, oppure su EN/IT senza lessico).
- Quando hai un modello nettamente più forte degli altri, conviene tenere quello come base e riparare solo gli errori (`hybrid_dual_v2_120b` a **84,04** oppure catena ibrida a **83,94** con soli 81 zeri).

## File principali e comandi

- `ec_mbr.py` — codice del metodo.
- `analyze_implicit_mwe.py` — verifica quanto i modelli cambiano l'idioma rispetto al contesto.
- `run_ablations.py` — lancia tutte le prove sulle 13 lingue e salva i CSV in `results/`.
- `anchor_ec_mbr.py` — prova con protezione del modello grande.
- `qualitative_analysis.py` — estrae esempi di frasi migliorate/peggiorate (`results/qualitative_analysis.json`).

Per rilanciare:
```bash
python3 analyze_implicit_mwe.py
python3 ec_mbr.py --pool local_small --mode full --output results/local_small__full
python3 run_ablations.py
```
