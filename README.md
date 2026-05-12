# Taiwan Street Image Pipeline (Mapillary + Google Street View + Training)

This project can:
- Download street images from Mapillary
- Download street images from Google Street View
- Train a geolocation model from downloaded image metadata

## 1) Install

```bash
pip install -r requirements.txt
```

## 2) API keys

### Mapillary
1. Go to [Mapillary Developers](https://www.mapillary.com/developer).
2. Create an access token.
3. Set env var:

```powershell
$env:MAPILLARY_TOKEN="YOUR_TOKEN_HERE"
```

### Google Street View
1. Create a Google Maps API key with Street View Static API enabled.
2. Set env var:

```powershell
$env:GOOGLE_MAPS_API_KEY="YOUR_GOOGLE_KEY_HERE"
```

## 3) Download images

### Mapillary

```bash
python download_taiwan_mapillary.py --bbox "120.298,22.610,120.303,22.613" --max-images 5000 --output-dir data/mapillary_tw
```

### Google Street View

```bash
python download_google_street_view.py --bbox "120.298,22.610,120.303,22.613" --max-images 5000 --output-dir data/google_tw
```

Common Google options:
- `--step-meters 80` grid sampling interval
- `--heading-step 120` capture heading angle interval
- `--radius 50` nearby pano search radius
- `--size 640x640` output image size

## 4) Train geolocation model

Use the metadata from either crawler:

```bash
python train_geolocation_model.py --metadata data/google_tw/metadata.jsonl --epochs 10 --batch-size 32 --output-model models/geolocation_model.pt
```

## 5) Docker usage

Build:

```bash
docker build -t pigeon-tw-app .
```

Run Mapillary download:

```bash
docker run -it --rm -v "<YOUR_LOCAL_OUTPUT>:/app/downloads" -e MAPILLARY_TOKEN="<TOKEN>" pigeon-tw-app python download_taiwan_mapillary.py --bbox "120.298,22.610,120.303,22.613" --output-dir /app/downloads --max-images 2000
```

Run Google Street View download:

```bash
docker run -it --rm -v "<YOUR_LOCAL_OUTPUT>:/app/downloads" -e GOOGLE_MAPS_API_KEY="<KEY>" pigeon-tw-app python download_google_street_view.py --bbox "120.298,22.610,120.303,22.613" --output-dir /app/downloads --max-images 2000
```

Train model in Docker:

```bash
docker run -it --rm -v "<YOUR_LOCAL_DATA>:/app/data" -v "<YOUR_LOCAL_MODELS>:/app/models" pigeon-tw-app python train_geolocation_model.py --metadata /app/data/metadata.jsonl --epochs 10 --output-model /app/models/geolocation_model.pt
```

## Metadata format

Each metadata line:

```json
{"id":"...","image_path":"...","latitude":23.6,"longitude":120.9,"captured_at":"...","source":"mapillary_or_google"}
```
