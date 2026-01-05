import sys
import os
import numpy as np
from PIL import Image, PngImagePlugin
import csv
from tqdm import tqdm
import torch
import openslide
from StainNet.models import ResnetGenerator
import timm
from torchvision import transforms
from torch.utils.data import DataLoader, TensorDataset
import gc

PngImagePlugin.MAX_TEXT_CHUNK = 1048576 * 100

model_GAN = ResnetGenerator(3, 3, ngf=64, norm_layer=torch.nn.InstanceNorm2d, n_blocks=9)
model_GAN.load_state_dict(torch.load('StainNet/checkpoints/camelyon16_dataset/latest_net_G_A.pth', map_location=torch.device('cpu')))
model_GAN.eval()

tile_encoder = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)

transform = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def get_microns_per_pixel(slide):
    mpp_x = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_X, '0'))
    mpp_y = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_Y, '0'))
    return mpp_x, mpp_y

def get_id(filename):
    suffix = '.svs'
    if filename.endswith(suffix):
        return filename[:-len(suffix)]
    return None

def is_blank(image):
    data = np.asarray(image)
    data = data.reshape(-1, 1)
    std_dev = np.std(data)
    return std_dev < 10

def norm(image):
    image = np.array(image).astype(np.float32)
    image = image.transpose((2, 0, 1))
    image = ((image / 255.0) - 0.5) / 0.5
    image = image[np.newaxis, ...]
    image = torch.from_numpy(image)
    return image

def un_norm(image):
    image = image.detach().numpy()
    image = image.squeeze(0)
    image = image * 0.5 + 0.5
    image = (image * 255).astype(np.uint8)
    image = image.transpose((1, 2, 0))
    image = Image.fromarray(image)
    return image

def normalizeStain(image_raw):
    image_tensor = norm(image_raw)
    with torch.no_grad():
        image_gan_tensor = model_GAN(image_tensor)
    image_gan_pil = un_norm(image_gan_tensor)
    return image_gan_pil

def process_svs_file(svs_file, output_dir):
    print(f'Processing file: {os.path.basename(svs_file)}')

    slide_id = get_id(os.path.basename(svs_file))
    output_subdir = os.path.join(output_dir, slide_id)
    os.makedirs(output_subdir, exist_ok=True)
    db_path = os.path.join(output_subdir, 'embeddings_db.pt')
    if os.path.exists(db_path):
        print(f'Embeddings db already exists: {db_path}')
        return

    embeddings = {}
    coords = []
    all_patches = []
    all_patch_ids = []

    slide = openslide.OpenSlide(svs_file)
    mpp_x, mpp_y = get_microns_per_pixel(slide)
    if ((mpp_x == 0) or (mpp_y == 0)):
        print(f"Missing MPP for {svs_file}, skipping.")
        return

    patch_size_microns = 95
    patch_size_pixels_x = int(patch_size_microns / mpp_x)
    patch_size_pixels_y = int(patch_size_microns / mpp_y)

    thumbnail = slide.get_thumbnail((2000, 2000))
    thumbnail_path = os.path.join(output_subdir, f"{slide_id}_thumbnail.png")
    thumbnail.save(thumbnail_path)

    thumb_width, thumb_height = thumbnail.size
    slide_width, slide_height = slide.dimensions
    patch_counter = 0

    total_patches = ((slide_width // patch_size_pixels_x) * (slide_height // patch_size_pixels_y))
    pbar = tqdm(total=total_patches, desc="Preparing patches", unit="patch")
    for x in range(0, slide_width, patch_size_pixels_x):
        if x + patch_size_pixels_x > slide_width:
            continue
        for y in range(0, slide_height, patch_size_pixels_y):
            if y + patch_size_pixels_y > slide_height:
                continue
            pbar.update(1)
            patch = slide.read_region((x, y), 0, (patch_size_pixels_x, patch_size_pixels_y))
            patch = patch.convert("RGB")
            if is_blank(patch):
                continue
            patch = patch.resize((50, 50))
            patch = normalizeStain(patch)
            patch = transform(patch).unsqueeze(0)
            center_x = x + patch_size_pixels_x // 2
            center_y = y + patch_size_pixels_y // 2
            thumb_center_x = int(center_x * thumb_width / slide_width)
            thumb_center_y = int(center_y * thumb_height / slide_height)
            patch_id = f"{slide_id}_{patch_counter}"
            coords.append([patch_id, thumb_center_x, thumb_center_y])
            all_patches.append(patch)
            all_patch_ids.append(patch_id)
            patch_counter += 1
    pbar.close()
    patch_tensor = torch.cat(all_patches, dim=0)
    dataset = TensorDataset(patch_tensor)
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    tile_encoder.eval()
    with torch.no_grad():
        for i, (batch,) in enumerate(tqdm(loader, desc="Batch embedding")):
            batch_embeddings = tile_encoder(batch)
            for j, embedding in enumerate(batch_embeddings):
                patch_id = all_patch_ids[i * loader.batch_size + j]
                embeddings[patch_id] = embedding
    torch.save({'embeddings': embeddings}, db_path)

    coords_csv_path = os.path.join(output_subdir, 'coords.csv')
    with open(coords_csv_path, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        for coord in coords:
            csv_writer.writerow(coord)

    meta_csv_path = os.path.join(output_subdir, "meta.csv")
    with open(meta_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['mpp_x', 'mpp_y', 'slide_width', 'slide_height', 'thumb_width', 'thumb_height'])
        writer.writerow([mpp_x, mpp_y, slide_width, slide_height, thumb_width, thumb_height])

    print(f"Processed {slide_id}: {patch_counter} non-blank patches, embeddings saved to {db_path}")
    sys.stdout.flush()

svs_files_list = sys.argv[1]
output_dir = sys.argv[2]
with open(svs_files_list, 'r') as file:
    svs_files = file.read().splitlines()
for svs_file in svs_files:
    process_svs_file(svs_file, output_dir)
    torch.cuda.empty_cache()
    gc.collect()
