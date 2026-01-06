import torch
import pandas as pd
from torch.utils.data import DataLoader
from functools import reduce
from Classifier import tile_transform, CNNClassifier, TileDataset, get_probs
import sys
import os
import pyarrow as pa
import pyarrow.parquet as pq
import json

source_dir = sys.argv[1]
samples = [f.name for f in os.scandir(source_dir) if f.is_dir()]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_S1 = CNNClassifier()
model_S1.setup()
model_S1 = model_S1.to(device)
model_S1.load_state_dict(torch.load(f'models/S1.pt'))

model_S2 = CNNClassifier()
model_S2.setup()
model_S2 = model_S2.to(device)
model_S2.load_state_dict(torch.load(f'models/S2.pt'))

model_S3 = CNNClassifier()
model_S3.setup()
model_S3 = model_S3.to(device)
model_S3.load_state_dict(torch.load(f'models/S3.pt'))

models = {'S1': model_S1, 'S2': model_S2, 'S3': model_S3}

for sample in samples:
    print(f'Sample: {sample}')

    sample_data_i = TileDataset(os.path.join(source_dir, sample), transform=tile_transform, db_file='embeddings_db.pt')
    sample_loader_i = DataLoader(sample_data_i, batch_size=32, shuffle=False)

    coordinates_df = pd.read_csv(os.path.join(source_dir, sample, 'coords.csv'), usecols=[0, 1, 2], names=['tile_name', 'x', 'y'])
    meta_df = pd.read_csv(os.path.join(source_dir, sample, 'meta.csv'), usecols=[0, 1, 2, 3, 4, 5], names=['mpp_x', 'mpp_y', 'slide_width', 'slide_height', 'thumb_width', 'thumb_height'])
    meta_dict = meta_df.iloc[1].to_dict()

    preds_by_model = []
    for current_model in ['S1', 'S2', 'S3']:
        model = models[current_model]
        print(f'Model: {current_model}')

        predictions_df = get_probs(sample_loader_i, model, device)
        preds_by_model.append(predictions_df)

    preds_by_model = [
        preds.reset_index()[['tile_name', 'value']].rename(columns={'value': model_name})
        for preds, model_name in zip(preds_by_model, ['S1', 'S2', 'S3'])
    ]
    out_df = reduce(lambda left, right: pd.merge(left, right, on='tile_name'), preds_by_model)
    out_df = pd.merge(out_df, coordinates_df, on='tile_name', how='left')
    out_df = out_df[['S1', 'S2', 'S3', 'x', 'y']]
    table = pa.Table.from_pandas(out_df, preserve_index=False)
    custom_metadata = table.schema.metadata or {}
    custom_metadata[b'sparhs_meta'] = json.dumps(meta_dict).encode('utf-8')
    table = table.replace_schema_metadata(custom_metadata)

    out_pq_path = os.path.join(source_dir, f'{sample}.parquet')
    pq.write_table(table, out_pq_path)

    sys.stdout.flush()
    print(f'Predictions complete for {sample}')
