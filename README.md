# Spatially Resolved Histomolecular Subtyping (SpaRHS) whole-slide image (WSI) pipeline

![SpaRHS HCC Subtyping Illustration](img/SpaRHS_overview.png "SpaRHS Overview")

This pipeline consists of 3 components:
1. Embedding generator
2. Tile predictor
3. SpaRHS integration tool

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
The tile predictor takes the output from the embedding generator and applies the Histologic S1, S2, and S3 models to each tile, producing a single output file (in the format *.sparhs) which will be used in the final step.

```bash
python3 predict_tiles.py /path/to/output_directory/
```

## SpaRHS integration tool
This R tool will integrate tile-level predictions to assign SpaRHS subtypes. In addition, a PCA plot for th entire cohort and individual slide heatmaps for Histologic S1, S2, and S3 scores will be generated.

First install required packages:
```R
required_packages = c("ggplot2", "dplyr", "mgcv", "paletteer", "tools")
new_packages = required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if (length(new_packages) > 0) {
  install.packages(new_packages)
}
```

Then create a `.env` file in this directory, with one line in it specifying the `output_directory` *used in the above steps* (SOURCE_DIR):
```.env
SOURCE_DIR=/path/to/output_directory/
```
Then, simply run the `get_SpaRHS.R` script in this repository. It will create the following files:
- `SpaRHS.csv`: Output file with SpaRHS assignments
- `SpaRHS_PCA.pdf`: PCA plot for entire cohort
- `my-sample-name` (There will be a subfolder for each of your samples)
  - `my-sample-name_S1_heat.pdf`: S1 heatmap
  - `my-sample-name_S2_heat.pdf`: S2 heatmap
  - `my-sample-name_S3_heat.pdf`: S3 heatmap
