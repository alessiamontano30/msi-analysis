# MSI-PCA — pipeline di analisi statistica per dati di imaging di massa (MALDI-MSI)

Pipeline Python per confrontare regioni/cluster spaziali in dati di MALDI mass spectrometry
imaging (esportati da SCiLS Lab): PCA, t-SNE, UMAP, test statistici per-analita con
correzione FDR, selezione di analiti caratterizzanti per regione e curve ROC — con
un'interfaccia grafica opzionale (`pipeline_app.py`) che lancia tutta la pipeline senza dover
usare la riga di comando.

## Cosa fa

A partire da file CSV di export SCiLS (un file per regione/cluster con l'intensità di molte
colonne m/z "fini" per pixel, più un file "average" con i picchi nominali reali), la pipeline:

1. Raggruppa le colonne fini nei picchi nominali reali e costruisce una matrice pixel × m/z,
   con normalizzazione log2 + auto-scaling.
2. Esegue PCA con statistica di separazione tra regioni (ANOVA, Tukey HSD, MANOVA).
3. Offre embedding non lineari complementari (t-SNE, UMAP) con statistiche di qualità
   dell'embedding (trustworthiness, silhouette) e di separazione tra regioni.
4. Genera heatmap aggregate e per-pixel (con clustering gerarchico esatto scalabile via
   `fastcluster` per centinaia di migliaia di pixel).
5. Testa quali analiti (m/z) differiscono significativamente tra regioni, con correzione FDR
   (Benjamini-Hochberg) — sia sui pixel grezzi sia su pseudo-repliche (per evitare la
   pseudo-replicazione dovuta all'autocorrelazione spaziale dei pixel).
6. Seleziona gli analiti "caratterizzanti" per ciascuna regione (criterio statistico + criterio
   di entità dell'effetto) e li visualizza in un dot plot, con curve ROC/AUC di supporto.

## Requisiti

- [conda](https://docs.conda.io/) (Miniconda o Anaconda)
- I file di export SCiLS del proprio campione (non inclusi in questo repository — vedi
  "Preparare i dati" sotto)

## Installazione

```bash
conda env create -f environment.yml
conda activate msi-pca
```

In alternativa, con un ambiente Python già esistente:

```bash
pip install -r requirements.txt
```

## Preparare i dati

1. Copia `msi_config.example.json`, rinominalo (es. `msi_config.json`), e mettilo nella
   cartella principale del progetto (la stessa di questo README, non dentro `script/`).
2. Nello stesso posto, copia i CSV di regione esportati da SCiLS e il file "average".
3. Modifica `msi_config.json`:
   - `region_files`: mappa etichetta di regione (es. `"R1_nome"`) → nome del file CSV di quella
     regione.
   - `average_file`: nome del file average.
   - `mz_gap_da` / `mz_match_tol_da` / `pseudocount`: opzionali, default già ragionevoli.

I file dati non vanno mai messi dentro `script/` e non vanno versionati in git (vedi
`.gitignore`) — restano locali a ciascun utente/campione.

## Uso — interfaccia grafica (consigliato)

```bash
streamlit run pipeline_app.py
```

Si apre una pagina nel browser: seleziona il file di configurazione nella barra laterale,
spunta gli output che ti servono (le dipendenze tra step vengono risolte in automatico) e premi
"Esegui". Log in tempo reale, tabelle e grafici scaricabili a fine esecuzione.

## Uso — riga di comando

Gli script sono in `script/` e vanno lanciati con `--config` che punta al proprio file di
configurazione. Ordine consigliato (i primi 4 producono gli output di base; gli altri sono
analisi complementari, in gran parte indipendenti tra loro):

```bash
cd script
python3 pca_msi_analysis.py --basedir .. --config ../msi_config.json
python3 pca_heatmap.py --basedir .. --config ../msi_config.json
python3 pca_heatmap_replicates.py --basedir .. --config ../msi_config.json
python3 pca_heatmap_replicates_clustered.py --basedir .. --config ../msi_config.json
python3 pca_msi_tsne.py --basedir .. --config ../msi_config.json
python3 pca_msi_umap.py --basedir .. --config ../msi_config.json
python3 pca_msi_fdr.py --basedir .. --config ../msi_config.json
python3 pca_msi_fdr_pseudobulk.py --basedir .. --config ../msi_config.json
python3 pca_msi_region_markers.py --basedir .. --config ../msi_config.json
python3 pca_msi_characterizing_analytes.py --basedir .. --config ../msi_config.json --stepwise
python3 pca_msi_characterizing_analytes_roc.py --basedir .. --config ../msi_config.json
```

`pca_msi_characterizing_analytes.py` e `pca_msi_characterizing_analytes_roc.py` dipendono
dagli output di `pca_msi_fdr_pseudobulk.py` e `pca_msi_region_markers.py` (letti da CSV, non
ricalcolati) — vanno rilanciati dopo se cambi i parametri a monte. Ogni script accetta
`--help` per l'elenco completo delle opzioni.

Output: tabelle in `pca_output/tables/`, figure in `pca_output/figures/`.

## Struttura del repository

```
script/                                    # gli 11 script della pipeline
pipeline_app.py                            # interfaccia grafica (Streamlit)
msi_config.example.json                    # template di configurazione da copiare
environment.yml / requirements.txt         # dipendenze
```

## Licenza

MIT — vedi [LICENSE](LICENSE).
