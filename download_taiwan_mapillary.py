#!/usr/bin/env python3
"""
Download Mapillary images from Taiwan for geolocation model training.

Usage example:
    python download_taiwan_mapillary.py --max-images 2000 --output-dir data/taiwan_images
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import requests

TAIWAN_BBOX=(120.63,24.12,120.71,24.19)
MAPILLARY_GRAPH_API = "https://graph.mapillary.com/images"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Mapillary images inside Taiwan bounding box."
    )
    parser.add_argument(
        "--token",
        default=os.getenv("MAPILLARY_TOKEN", ""),
        help="Mapillary access token. Defaults to MAPILLARY_TOKEN env var.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/taiwan_images",
        help="Directory where images and metadata will be saved.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=5000,
        help="Maximum number of images to download.",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=200,
        help="Mapillary API page size (max 200).",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.2,
        help="Sleep time between API/download requests.",
    )
    parser.add_argument(
        "--bbox",
        default="120.63,24.12,120.71,24.19", # 設定一個預設值
        help="Bounding box: west,south,east,north",
    )
    return parser.parse_args()


def ensure_token(token: str) -> str:
    token = token.strip()
    if not token:
        raise ValueError(
            "Missing Mapillary token. Set MAPILLARY_TOKEN or pass --token."
        )
    return token


def build_initial_params(page_size: int,bbox_str: str) -> Dict[str, str]:
    west, south, east, north = TAIWAN_BBOX
    fields = ",".join(
        [
            "id",
            "captured_at",
            "geometry",
            "computed_geometry",
            "thumb_1024_url",
            "thumb_2048_url",
        ]
    )
    return {
        "bbox": bbox_str,
        "fields": fields,
        "limit": str(max(1, min(200, page_size))),
    }


def iter_images(
    session: requests.Session,
    token: str,
    page_size: int,
    bbox_str:str,
    sleep_seconds: float,
) -> Iterable[Dict]:
    params: Optional[Dict[str, str]] = build_initial_params(page_size,bbox_str)
    next_url: Optional[str] = MAPILLARY_GRAPH_API
    headers = {"Authorization": f"OAuth {token}"}

    while next_url:
        try: 
            response = session.get(next_url, params=params, headers=headers, timeout=30)
            response.raise_for_status()
            payload = response.json()
            for item in payload.get("data", []):
                yield item

            paging = payload.get("paging", {})
            next_url = paging.get("next")
            params = None
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
        except requests.exceptions.HTTPError as e:
            print(f"❌ HTTP 錯誤: {e}")
            break


def extract_coordinates(image_obj: Dict) -> Optional[Tuple[float, float]]:
    for key in ("computed_geometry", "geometry"):
        geom = image_obj.get(key, {})
        if geom.get("type") == "Point":
            coords = geom.get("coordinates", [])
            if len(coords) >= 2:
                lon, lat = coords[0], coords[1]
                return lat, lon
    return None


def choose_image_url(image_obj: Dict) -> Optional[str]:
    return image_obj.get("thumb_2048_url") or image_obj.get("thumb_1024_url")


def download_image(
    session: requests.Session, image_url: str, output_path: Path, sleep_seconds: float
) -> None:
    resp = session.get(image_url, timeout=60)
    resp.raise_for_status()
    output_path.write_bytes(resp.content)
    if sleep_seconds > 0:
        time.sleep(sleep_seconds)


def main() -> None:
    args = parse_args()
    token = ensure_token(args.token)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.jsonl"

    downloaded = 0
    skipped = 0

    with requests.Session() as session, metadata_path.open(
        "a", encoding="utf-8"
    ) as meta_file:
        for image_obj in iter_images(
            session=session,
            token=token,
            page_size=args.page_size,
            sleep_seconds=args.sleep_seconds,
            bbox_str=args.bbox,
        ):
            if downloaded >= args.max_images:
                break

            image_id = image_obj.get("id")
            if not image_id:
                skipped += 1
                continue

            image_url = choose_image_url(image_obj)
            coordinates = extract_coordinates(image_obj)
            if not image_url or not coordinates:
                skipped += 1
                continue

            image_path = output_dir / f"{image_id}.jpg"
            if image_path.exists():
                skipped += 1
                continue

            try:
                download_image(
                    session=session,
                    image_url=image_url,
                    output_path=image_path,
                    sleep_seconds=args.sleep_seconds,
                )
            except requests.RequestException:
                skipped += 1
                continue

            lat, lon = coordinates
            record = {
                "id": image_id,
                "image_path": str(image_path.as_posix()),
                "latitude": lat,
                "longitude": lon,
                "captured_at": image_obj.get("captured_at"),
                "source": "mapillary",
            }
            meta_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            downloaded += 1

            if downloaded % 100 == 0:
                print(f"Downloaded {downloaded} images...")

    print(
        f"Done. Downloaded={downloaded}, Skipped={skipped}, Metadata={metadata_path.as_posix()}"
    )


if __name__ == "__main__":
    main()
