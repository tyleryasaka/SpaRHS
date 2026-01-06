# Spatially Resolved Histomolecular Subtyping (SpaRHS) whole-slide image (WSI) pipeline

![SpaRHS HCC Subtyping Illustration](img/SpaRHS_overview.png "SpaRHS Overview")

This pipeline consists of 3 components:
1. Embedding generator
2. Tile predictor
3. SpaRHS Viewer

The first to components must be run locally using python scripts. The last step is an R script which provides text output and visualizations of SpaRHS using files generated in the first 2 steps.

## Setup
Before running the python code below, you will need to install the required software.

First, request access to the [GigaPath foundation model on huggingface](https://huggingface.co/prov-gigapath/prov-gigapath). You will need to wait for approval, after which you can obtain your huggingface access token.

In the meantime, install OpenSlide following the instructions for your operating system on the [OpenSlide website](https://openslide.org/).

Finally, install required python packages:

```bash
pip install -r requirements.txt
```

## Embedding generator
The embedding generator takes as input 1 or more WSIs (in SVS format) and produces an embedding database for each WSI. These are stored in a separate output folder for each slide, along with a couple of associated metadata files. These files will serve as inputs for the next step.

Note that text file specified in the first argument must be a newline-separated list of full file paths, one path for each svs file.

```bash
export HF_TOKEN=<huggingface read-only token>
python3 generate_embeddings.py /path/to/newline_separated/svs_files_list.txt /path/to/output_directory/
```

## Tile predictor
The tile predictor takes the output from the embedding generator and applies the Histologic S1, S2, and S3 models to each tile, producing a single output file (in the format *.parquet) for each sample which will be used in the final step.

```bash
python3 predict_tiles.py /path/to/output_directory/
```

## SpaRHS Viewer
The .parquet files from the preceding step can simply be uploaded to the SpaRHS Viewer: [tyleryasaka.shinyapps.io/SpaRHS](https://tyleryasaka.shinyapps.io/SpaRHS/)

![SpaRHS Viewer Screenshot](img/viewer.png "SpaRHS Viewer")
