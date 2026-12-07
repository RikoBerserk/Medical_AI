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
4. Quantificare le differenze con **MMD**, **MS-SSIM** e una **FID 2.5D** calcolata sui tre orientamenti anatomici.
5. Confrontare tempi di generazione e memoria GPU, evidenziando i compromessi tra qualità ed efficienza computazionale.

## Approccio sperimentale

Il dataset di riferimento utilizzato nella tesi contiene **1.007 MRI T1 cerebrali**, suddivise in **805 immagini di addestramento** e **202 immagini di validazione** (split 80/20, seed 42). I volumi reali di riferimento hanno dimensioni `181 × 217 × 181` voxel e spacing `1 × 1 × 1 mm`.

Sono state considerate le seguenti configurazioni di inferenza:

| Modello | Passi di inferenza |
| --- | --- |
| FlowLet | 10, 30, 100 |
| MAISI-v2 preaddestrato | 30 |
| MAISI-v2 fine-tuned | 10, 30, 50 |

Le immagini sintetiche sono state standardizzate geometricamente per il confronto con il validation set. Per il calcolo della MMD, i volumi sono normalizzati nell'intervallo `[0, 1]` e ridimensionati a `32 × 32 × 32` voxel. Il parametro di larghezza `λ` del kernel RBF viene stimato mediante *median heuristic*. Poiché valori di `λ` diversi possono influenzare la comparabilità, i risultati vanno interpretati tenendo conto di questa limitazione.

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

La struttura di lavoro adottata negli esperimenti comprende le seguenti directory:

```text
Medical_AI/
├── external/
│   ├── FlowLet/                 # Codice upstream FlowLet
│   └── NV-Generate-CTMR/       # Codice upstream NVIDIA
├── scripts/                    # Script di valutazione e utilità del progetto
├── results/                    # Output, MRI standardizzate, metriche e log (locali)
├── outputs/                    # Output di generazione (se utilizzati)
├── .venv-flowlet/              # Ambiente Python locale 
└── .venv-nv-generate-ctmr/     # Ambiente Python locale 
```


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

> Prima del clone, verificare che le cartelle non siano già presenti, per evitare conflitti. 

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

**Attenzione:** controllare il nome e la posizione effettivi dei file `requirements.txt` nella revisione upstream scaricata. 
## Esecuzione del codice

I comandi seguenti sono esempi riproducibili della pipeline, **da adattare ai percorsi locali e ai checkpoint disponibili**. Non sono inclusi i dati medici né tutti i checkpoint nelle istruzioni.

### A. Preparazione del dataset

Organizzare le MRI reali in formato `.nii.gz` e creare un CSV con almeno una colonna `FilePath` contenente i percorsi dei volumi per il calcolo delle metriche:

```csv
FilePath
/path/to/validation/mri_0001.nii.gz
/path/to/validation/mri_0002.nii.gz
```

Per l'addestramento di FlowLet, usare un catalogo e le condizioni previste dalla configurazione scelta. 

### B. Addestramento di FlowLet

Il codice upstream espone come punto d'ingresso `scripts/train.py`. La configurazione sperimentale della tesi è stata denominata `FlowLet-RFM-182-base`, con *Rectified Flow Matching*, AdamW, 200 epoche, learning rate iniziale `5e-5` e batch locale 4, con esecuzione distribuita e accumulo del gradiente.

Per visualizzare gli argomenti supportati dalla **versione locale**:

```bash
source .venv-flowlet/bin/activate
cd external/FlowLet
python scripts/train.py --help
```

Configurare il percorso del CSV, le dimensioni, il tipo di flow, il checkpoint e gli eventuali parametri DDP utilizzando i file di configurazione o il launcher della versione installata. Non utilizzare direttamente configurazioni di altri esperimenti senza verificarne le dimensioni e le opzioni.

### C. Fine-tuning di MAISI-v2 / NV-Generate-CTMR

Nella tesi è stata adattata la **diffusion U-Net** della variante `rflow-mr-brain` al training set di **805 MRI T1 skull-stripped** (200 epoche, learning rate `1e-5`, batch locale 32 su quattro H100). Il **VAE preaddestrato non è stato riaddestrato**: è stato impiegato per creare gli embedding latenti necessari al fine-tuning.

**1. Scaricare i checkpoint NVIDIA**, se non già presenti. Dalla radice di `Medical_AI`:

```bash
source .venv-nv-generate-ctmr/bin/activate
cd external/NV-Generate-CTMR

python -m scripts.download_model_data \
  --version rflow-mr-brain \
  --root_dir ./ \
  --model_only
```

**2. Preparare il dataset e la configurazione.** La procedura utilizza un JSON con una voce `training` per le 805 immagini; ciascun elemento deve contenere il campo `image` e la modalità, ad esempio:

```json
{
  "training": [
    {
      "image": "mni_brain_0001.nii.gz",
      "modality": "mri_t1_skull_stripped"
    }
  ]
}
```

Nella checkout NVIDIA configurare, preferibilmente **in copie dedicate** dei file JSON, i seguenti elementi:

- `configs/environment_maisi_diff_model_rflow-mr-brain.json`: `data_base_dir`, `json_data_list`, `embedding_base_dir`, `model_dir`, `existing_ckpt_filepath` (checkpoint originale), `trained_autoencoder_path` (`models/autoencoder_v1.pt`) e gli altri percorsi richiesti;
- `configs/config_maisi_diff_model_rflow-mr-brain.json`: `diffusion_unet_train.n_epochs = 200`, `diffusion_unet_train.lr = 1e-5` e batch locale compatibile con le GPU; nel lavoro sperimentale è stato utilizzato `batch_size = 32`;
- `configs/config_network_rflow.json`: definizione dell'architettura coerente con i pesi caricati.

**3. Precalcolare gli embedding latenti** con il VAE preaddestrato:

```bash
# Eseguire da external/NV-Generate-CTMR
python -m scripts.diff_model_create_training_data \
  -e configs/environment_maisi_diff_model_rflow-mr-brain.json \
  -c configs/config_maisi_diff_model_rflow-mr-brain.json \
  -t configs/config_network_rflow.json
```

Prima di avviare il training, **verificare la presenza dei file sidecar JSON** associati a ciascun `*_emb.nii.gz`, contenenti almeno `spacing` e `modality` nel formato atteso da NVIDIA. La loro preparazione è illustrata in `train_diff_unet_tutorial.ipynb`: lo script di training li legge esplicitamente e non basta disporre dei soli embedding NIfTI.

**4. Avviare il fine-tuning sulle quattro GPU**:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m scripts.diff_model_train \
  -e configs/environment_maisi_diff_model_rflow-mr-brain.json \
  -c configs/config_maisi_diff_model_rflow-mr-brain.json \
  -t configs/config_network_rflow.json \
  -g 4
```

### D. Generazione di 202 MRI con FlowLet a 30 passi

Per la configurazione **condizionata sull'età**, un esempio di generazione di **202 MRI con 30 passi** è il seguente, dalla radice di `Medical_AI`:

```bash
source .venv-flowlet/bin/activate
cd external/FlowLet

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python ../../scripts/benchmark_flowlet_100.py \
  --checkpoint_path ../../results/flowlet/fmw_best.pth \
  --config_path ../../results/flowlet/config.json \
  --condition_ranges_path ../../results/flowlet/condition_ranges.json \
  --output_dir ../../results/flowlet_steps30 \
  --num_samples 202 \
  --num_flow_steps 30 \
  --age 78 \
  --base_seed 1234
```

Per parallelizzare un modello condizionato su quattro H100, è possibile eseguire quattro istanze dello stesso script con **checkpoint e configurazione identici**, ciascuna con una sottosequenza di seed e una cartella di output distinta:

| GPU | `--num_samples` | `--base_seed` | Campioni |
| --- | ---: | ---: | --- |
| 0 | 51 | 1234 | seed 1234–1284 |
| 1 | 51 | 1285 | seed 1285–1335 |
| 2 | 50 | 1336 | seed 1336–1385 |
| 3 | 50 | 1386 | seed 1386–1435 |


### E. Generazione di 202 MRI con MAISI-v2 a 30 passi

```bash
# Eseguire dalla directory external/NV-Generate-CTMR
CUDA_VISIBLE_DEVICES=0 python -m scripts.diff_model_infer \
    -t ./configs/config_network_${network}.json \
    -e ./configs/environment_maisi_diff_model_${generate_version}.json \
    -c ./configs/config_maisi_diff_model_${generate_version}.json \
    --version ${generate_version}
```

Per distribuire i 202 campioni su quattro GPU, avviare **quattro processi indipendenti** con `CUDA_VISIBLE_DEVICES=0`, `1`, `2`, `3` .


### F. Standardizzazione dei volumi prima delle metriche

I volumi reali di riferimento sono `181 × 217 × 181`, mentre FlowLet e MAISI-v2 possono generare volumi con dimensioni e spacing diversi. Prima del confronto, applicare **la stessa pipeline di standardizzazione geometrica usata durante gli esperimenti** (orientamento RAS, resampling dove necessario e crop/padding alla geometria di riferimento). Tra gli script conservati nel progetto è presente `scripts/standardize_mri_evaluation.py`; verificarne i parametri e i percorsi previsti prima dell'esecuzione.

### G. Calcolo della MMD e della MS-SSIM

Nella root `Medical_AI`, dopo aver standardizzato le MRI sintetiche alla geometria del set reale e preparato il CSV di validazione:

```bash
source .venv-flowlet/bin/activate

CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_mri_quality_lambda.py \
  --real_csv results/quality_metrics/lambda/real_validation_202.csv \
  --synthetic_dir results/eval_standardized_181x217x181/maisi_pretrained_steps30 \
  --num_pairs 1000 \
  --seed 87
```

Questo comando richiede lo script `scripts/evaluate_mri_quality_lambda.py` e i percorsi indicati.
`--num_pairs` controlla il campionamento delle coppie per la MS-SSIM e **non cambia il calcolo di MMD**.

### H. FID 2.5D

La FID è stata valutata su sezioni lungo i tre orientamenti `XY`, `YZ` e `ZX`, utilizzando una ResNet50 preaddestrata su RadImageNet e gli strumenti di MONAI. Il risultato aggregato è la media aritmetica dei valori sui tre orientamenti. Per riprodurre le misure occorrono lo stesso estrattore di feature, lo stesso preprocessing e i medesimi parametri di selezione delle sezioni.

## Risultati principali

Nel confronto a 30 passi di inferenza, **FlowLet** ha ottenuto valori più bassi di FID media e un gap di MS-SSIM più vicino al riferimento reale rispetto alle configurazioni NVIDIA considerate. **MAISI-v2** ha mostrato tempi di generazione inferiori. Il fine-tuning NVIDIA ha migliorato le metriche rispetto al checkpoint preaddestrato.

Questi risultati si riferiscono alle **specifiche condizioni sperimentali della tesi**, non dimostrano una superiorità universale di un'architettura e non sostituiscono una valutazione anatomica da parte di specialisti.

## Riferimenti e crediti

- **FlowLet:** [sisinflab/FlowLet](https://github.com/sisinflab/FlowLet) — Danese et al., *FlowLet: Conditional 3D Brain MRI Synthesis Using Wavelet Flow Matching*, Medical Image Analysis (2026).
- **NVIDIA MAISI-v2 / NV-Generate-CTMR:** [NVIDIA-Medtech/NV-Generate-CTMR](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR).
- **MONAI:** [Project MONAI](https://monai.io/).

