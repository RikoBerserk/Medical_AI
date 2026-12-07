# Medical_AI — Generazione di MRI cerebrali 3D sintetiche

**Progetto sperimentale di tesi di laurea in Informatica — Università degli Studi di Bari Aldo Moro (2025–2026).**

Questo progetto raccoglie gli script e le procedure sperimentali utilizzati per studiare la **generazione di immagini sintetiche tridimensionali di risonanza magnetica cerebrale (MRI T1-weighted)** e confrontare due approcci generativi:

- **FlowLet**, basato su *Rectified Flow Matching* nello spazio delle trasformate wavelet 3D;
- **NVIDIA MAISI-v2 / NV-Generate-CTMR**, basato su *Rectified Flow* in uno spazio latente ottenuto mediante un variational autoencoder (VAE).

L'analisi considera la preparazione dei dataset, l'addestramento di FlowLet, il fine-tuning di MAISI-v2, la generazione dei volumi e la valutazione quantitativa e computazionale dei risultati.

> **Uso esclusivamente sperimentale e di ricerca.** Le immagini sintetiche non sono destinate alla diagnosi, alla pianificazione clinica o all'impiego diretto sui pazienti.

## Obiettivi della tesi

1. Predisporre pipeline per elaborare volumi MRI cerebrali in formato NIfTI (`.nii`/`.nii.gz`).
2. Configurare e confrontare **FlowLet** e **MAISI-v2**, includendo la versione NVIDIA preaddestrata e quella sottoposta a fine-tuning.
3. Generare campioni sintetici a diversi numeri di passi di inferenza, mantenendo un insieme reale di riferimento comune.
4. Quantificare le differenze con **MMD²** (*Maximum Mean Discrepancy* al quadrato), **MS-SSIM** e una **FID 2.5D** calcolata sui tre orientamenti anatomici.
5. Confrontare tempi di generazione e memoria GPU, evidenziando i compromessi tra qualità ed efficienza computazionale.

## Approccio sperimentale

Il dataset di riferimento utilizzato nella tesi contiene **1.007 MRI T1 cerebrali**, suddivise in **805 immagini di addestramento** e **202 immagini di validazione** (split 80/20, seed 42). I volumi reali di riferimento hanno dimensioni `181 × 217 × 181` voxel e spacing `1 × 1 × 1 mm`.

Sono state considerate le seguenti configurazioni di inferenza:

| Modello | Passi di inferenza |
| --- | --- |
| FlowLet | 10, 30, 100 |
| MAISI-v2 preaddestrato | 30 |
| MAISI-v2 fine-tuned | 10, 30, 50 |

Le immagini sintetiche sono state standardizzate geometricamente per il confronto con il validation set. Per il calcolo della MMD², i volumi sono normalizzati nell'intervallo `[0, 1]` e ridimensionati a `32 × 32 × 32` voxel. Il parametro di larghezza `λ` del kernel RBF viene stimato mediante *median heuristic*. Poiché valori di `λ` diversi possono influenzare la comparabilità, i risultati vanno interpretati tenendo conto di questa limitazione.

**Nota sui dati:** il dataset clinico e i checkpoint addestrati non sono necessariamente distribuiti con il codice. Il loro utilizzo è soggetto alle rispettive autorizzazioni e licenze. La suddivisione del dataset principale è stata effettuata a livello di acquisizione, poiché non erano disponibili identificativi dei pazienti; non è stato utilizzato un test set indipendente.

## Tecnologie utilizzate

| Categoria | Strumenti |
| --- | --- |
| Linguaggio | **Python 3.11**; shell Bash per l'esecuzione degli esperimenti |
| Deep learning | **PyTorch**, **MONAI**, torchvision, xFormers |
| MRI e analisi numerica | **NiBabel**, NumPy, SciPy, pandas |
| Metriche | **pytorch-msssim**, MONAI (FID), PyTorch (MMD² con kernel RBF) |
| Trasformate wavelet | **PyWavelets** |
| Preprocessing preliminare | **ANTs**, **FSL** (su dataset selezionati) |
| Ambienti e modello | **uv**, Hugging Face Hub |
| Hardware sperimentale | GPU **NVIDIA H100 80 GB**; elaborazioni su una o quattro GPU |

Le versioni effettive delle dipendenze devono essere compatibili con gli script presenti nei repository dei modelli. Sono stati utilizzati ambienti virtuali separati per FlowLet e NVIDIA.

## Struttura del progetto

La struttura di lavoro adottata negli esperimenti comprende le seguenti directory (alcune possono essere locali e non presenti nel repository GitHub):

```text
Medical_AI/
├── external/
│   ├── FlowLet/                 # Codice upstream FlowLet
│   └── NV-Generate-CTMR/       # Codice upstream NVIDIA
├── scripts/                    # Script di valutazione e utilità del progetto
├── results/                    # Output, MRI standardizzate, metriche e log (locali)
├── outputs/                    # Output di generazione (se utilizzati)
├── .venv-flowlet/              # Ambiente Python locale (non versionare)
└── .venv-nv-generate-ctmr/     # Ambiente Python locale (non versionare)
```

La presenza dei repository sotto `external/` dipende da come è stato clonato il progetto: se queste cartelle non sono incluse nel download, aggiungerle separatamente seguendo le istruzioni qui sotto.

## Installazione

### 1. Clonare il progetto

```bash
git clone https://github.com/RikoBerserk/Medical_AI.git
cd Medical_AI
```

### 2. Ottenere i modelli upstream

Se non sono già disponibili in `external/`:

```bash
mkdir -p external

git clone https://github.com/sisinflab/FlowLet.git external/FlowLet
git clone https://github.com/NVIDIA-Medtech/NV-Generate-CTMR.git external/NV-Generate-CTMR
```

> Prima del clone, verificare che le cartelle non siano già presenti, per evitare conflitti. I modelli mantengono le rispettive licenze e condizioni d'uso.

### 3. Creare gli ambienti Python

Esempio con `uv` e Python 3.11, da eseguire nella radice di `Medical_AI`:

```bash
uv venv .venv-flowlet --python 3.11
uv venv .venv-nv-generate-ctmr --python 3.11

uv pip install --python .venv-flowlet/bin/python \
  -r external/FlowLet/requirements.txt

uv pip install --python .venv-nv-generate-ctmr/bin/python \
  -r external/NV-Generate-CTMR/requirements.txt
```

**Attenzione:** controllare il nome e la posizione effettivi dei file `requirements.txt` nella revisione upstream scaricata. Per PyTorch/CUDA e MONAI potrebbe essere necessario seguire le istruzioni specifiche dei due progetti; non si garantisce che una singola installazione sia compatibile con tutte le versioni.

## Esecuzione del codice

I comandi seguenti sono esempi riproducibili della pipeline, **da adattare ai percorsi locali e ai checkpoint disponibili**. Non sono inclusi i dati medici né tutti i checkpoint nelle istruzioni.

### A. Preparazione del dataset

Organizzare le MRI reali in formato `.nii.gz` e creare un CSV con almeno una colonna `FilePath` contenente i percorsi dei volumi per il calcolo delle metriche:

```csv
FilePath
/path/to/validation/mri_0001.nii.gz
/path/to/validation/mri_0002.nii.gz
```

Per l'addestramento di FlowLet, usare un catalogo e le condizioni previste dalla configurazione scelta. Nella tesi è stata impiegata una configurazione adattata a dati privi di metadati demografici.

### B. Addestramento di FlowLet

Il codice upstream espone come punto d'ingresso `scripts/train.py`. La configurazione sperimentale della tesi è stata denominata `FlowLet-RFM-182-base`, con *Rectified Flow Matching*, AdamW, 200 epoche, learning rate iniziale `5e-5` e batch locale 4, con esecuzione distribuita e accumulo del gradiente.

Per visualizzare gli argomenti supportati dalla **versione locale**:

```bash
source .venv-flowlet/bin/activate
cd external/FlowLet
python scripts/train.py --help
```

Configurare il percorso del CSV, le dimensioni, il tipo di flow, il checkpoint e gli eventuali parametri DDP utilizzando i file di configurazione o il launcher della versione installata. Non utilizzare direttamente configurazioni di altri esperimenti senza verificarne le dimensioni e le opzioni.

### C. Modello NVIDIA: checkpoint e inferenza

La variante utilizzata è `rflow-mr-brain`. Dal repository NVIDIA:

```bash
source .venv-nv-generate-ctmr/bin/activate
cd external/NV-Generate-CTMR

python -m scripts.download_model_data \
  --version rflow-mr-brain \
  --root_dir ./ \
  --model_only
```

Il modello preaddestrato utilizza il checkpoint `diff_unet_3d_rflow-mr-brain_v1.pt`; il fine-tuning sperimentale impiega invece un checkpoint distinto ottenuto sul training set. Per avviare le generazioni utilizzare gli script di inferenza e i file di configurazione della **revisione NVIDIA installata**, impostando la modalità MRI T1 skull-stripped, i passi e il seed desiderati. Sono necessari anche i pesi del VAE compatibile.

Se sono presenti gli script sperimentali `scripts/generate_maisi_pretrained_202_lowmem.py` e le relative dipendenze nella checkout locale, un esempio di prova a **30 passi** è:

```bash
# Eseguire dalla directory external/NV-Generate-CTMR
CUDA_VISIBLE_DEVICES=0 python -m scripts.generate_maisi_pretrained_202_lowmem \
  --checkpoint models/diff_unet_3d_rflow-mr-brain_v1.pt \
  --output ../../results/maisi_pretrained_steps30_raw \
  --start 0 --end 1 \
  --vae-splits 8 --roi 48 48 24
```

Questo script aggiuntivo **non è garantito come parte del repository pubblico**: il comando funziona soltanto se il file è stato incluso nella directory `external/NV-Generate-CTMR/scripts/`. Le impostazioni di ricostruzione VAE a memoria ridotta possono introdurre differenze rispetto alla pipeline originale.

### D. Calcolo della MMD² e della MS-SSIM

Nella root `Medical_AI`, dopo aver standardizzato le MRI sintetiche alla geometria del set reale e preparato il CSV di validazione:

```bash
source .venv-flowlet/bin/activate

CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_mri_quality_lambda.py \
  --real_csv results/quality_metrics/lambda/real_validation_202.csv \
  --synthetic_dir results/eval_standardized_181x217x181/maisi_pretrained_steps30 \
  --num_pairs 1000 \
  --seed 42
```

Questo comando richiede lo script `scripts/evaluate_mri_quality_lambda.py` e i percorsi indicati: verificare che esistano nella propria checkout. `--num_pairs` controlla il campionamento delle coppie per la MS-SSIM e **non cambia il calcolo di MMD² o λ**. Per replicare i valori MS-SSIM della tesi è necessario mantenere anche lo stesso schema di campionamento e lo stesso seed dell'esperimento originale.

### E. FID 2.5D

La FID è stata valutata su sezioni lungo i tre orientamenti `XY`, `YZ` e `ZX`, utilizzando una ResNet50 preaddestrata su RadImageNet e gli strumenti di MONAI. Il risultato aggregato è la media aritmetica dei valori sui tre orientamenti. Per riprodurre le misure occorrono lo stesso estrattore di feature, lo stesso preprocessing e i medesimi parametri di selezione delle sezioni.

## Risultati principali

Nel confronto a 30 passi di inferenza, **FlowLet** ha ottenuto valori più bassi di FID media e un gap di MS-SSIM più vicino al riferimento reale rispetto alle configurazioni NVIDIA considerate. **MAISI-v2** ha mostrato tempi di generazione inferiori. Il fine-tuning NVIDIA ha migliorato le metriche rispetto al checkpoint preaddestrato.

Questi risultati si riferiscono alle **specifiche condizioni sperimentali della tesi**, non dimostrano una superiorità universale di un'architettura e non sostituiscono una valutazione anatomica da parte di specialisti. Il confronto MMD² richiede cautela perché la *median heuristic* ha prodotto larghezze del kernel RBF differenti tra le configurazioni.

## Riferimenti e crediti

- **FlowLet:** [sisinflab/FlowLet](https://github.com/sisinflab/FlowLet) — Danese et al., *FlowLet: Conditional 3D Brain MRI Synthesis Using Wavelet Flow Matching*, Medical Image Analysis (2026).
- **NVIDIA MAISI-v2 / NV-Generate-CTMR:** [NVIDIA-Medtech/NV-Generate-CTMR](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR).
- **MONAI:** [Project MONAI](https://monai.io/).

Il codice originale e i modelli di terze parti appartengono ai rispettivi autori. Prima di redistribuire checkpoint, immagini mediche o dataset, verificare licenze e autorizzazioni.
