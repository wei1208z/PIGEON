#!/usr/bin/env python3
"""
Download Google Street View images in a bounding box for training.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import requests

STREET_VIEW_URL = "https://maps.googleapis.com/maps/api/streetview"
STREET_VIEW_METADATA_URL = "https://maps.googleapis.com/maps/api/streetview/metadata"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Google Street View images in a bbox."
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("GOOGLE_MAPS_API_KEY", ""),
        help="Google Maps API key. Defaults to GOOGLE_MAPS_API_KEY.",
    )
    parser.add_argument(
        "--bbox",
        required=True,
        help="Bounding box: west,south,east,north",
    )
    parser.add_argument(
        "--output-dir",
        default="data/google_street_view",
        help="Directory where images and metadata will be saved.",
    )
    parser.add_argument(
        "--step-meters",
        type=float,
        default=80.0,
        help="Sampling step in meters between points.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=5000,
        help="Maximum number of images to download.",
    )
    parser.add_argument(
        "--size",
        default="640x640",
        help="Street View image size (max usually 640x640 without premium plan).",
    )
    parser.add_argument(
        "--fov",
        type=int,
        default=90,
        help="Camera field of view.",
    )
    parser.add_argument(
        "--pitch",
        type=int,
        default=0,
        help="Camera pitch.",
    )
    parser.add_argument(
        "--heading-step",
        type=int,
        default=120,
        help="Capture heading interval (e.g., 120 -> 0,120,240).",
    )
    parser.add_argument(
        "--radius",
        type=int,
        default=50,
        help="Street View search radius in meters.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.2,
        help="Sleep between requests.",
    )
    return parser.parse_args()


def parse_bbox(bbox: str) -> Tuple[float, float, float, float]:
    parts = [x.strip() for x in bbox.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be west,south,east,north")
    west, south, east, north = map(float, parts)
    if west >= east or south >= north:
        raise ValueError("Invalid bbox, expected west<east and south<north")
    return west, south, east, north


def meters_to_lat_delta(meters: float) -> float:
    return meters / 111_320.0


def meters_to_lon_delta(meters: float, latitude: float) -> float:
    return meters / (111_320.0 * max(0.01, math.cos(math.radians(latitude))))


def generate_grid_points(
    west: float, south: float, east: float, north: float, step_meters: float
) -> Iterable[Tuple[float, float]]:
    lat = south
    lat_step = meters_to_lat_delta(step_meters)
    while lat <= north:
        lon = west
        lon_step = meters_to_lon_delta(step_meters, lat)
        while lon <= east:
            yield lat, lon
            lon += lon_step
        lat += lat_step


def available_headings(step: int) -> Sequence[int]:
    safe_step = max(1, min(360, step))
    return list(range(0, 360, safe_step))


def ensure_api_key(api_key: str) -> str:
    value = api_key.strip()
    if not value:
        raise ValueError("Missing Google API key. Set GOOGLE_MAPS_API_KEY or --api-key.")
    return value


def query_street_view_metadata(
    session: requests.Session, api_key: str, lat: float, lon: float, radius: int
) -> dict:
    response = session.get(
        STREET_VIEW_METADATA_URL,
        params={
            "location": f"{lat:.7f},{lon:.7f}",
            "radius": radius,
            "key": api_key,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def download_street_view_image(
    session: requests.Session,
    api_key: str,
    pano_id: str,
    heading: int,
    size: str,
    fov: int,
    pitch: int,
    output_path: Path,
) -> None:
    response = session.get(
        STREET_VIEW_URL,
        params={
            "pano": pano_id,
            "size": size,
            "heading": heading,
            "fov": fov,
            "pitch": pitch,
            "key": api_key,
        },
        timeout=60,
    )
    response.raise_for_status()
    output_path.write_bytes(response.content)


def main() -> None:
    args = parse_args()
    api_key = ensure_api_key(args.api_key)
    west, south, east, north = parse_bbox(args.bbox)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.jsonl"

    headings = available_headings(args.heading_step)
    seen_panos = set()
    downloaded = 0
    skipped = 0
    total_points = 0

    with requests.Session() as session, metadata_path.open("a", encoding="utf-8") as meta:
        for lat, lon in generate_grid_points(
            west=west,
            south=south,
            east=east,
            north=north,
            step_meters=max(5.0, args.step_meters),
        ):
            total_points += 1
            if downloaded >= args.max_images:
                break

            try:
                metadata = query_street_view_metadata(
                    session=session,
                    api_key=api_key,
                    lat=lat,
                    lon=lon,
                    radius=max(1, args.radius),
                )
            except requests.RequestException:
                skipped += 1
                continue

            if metadata.get("status") != "OK":
                skipped += 1
                continue

            pano_id = metadata.get("pano_id", "")
            location = metadata.get("location", {})
            pano_lat = location.get("lat")
            pano_lon = location.get("lng")
            if not pano_id or pano_lat is None or pano_lon is None:
                skipped += 1
                continue

            if pano_id in seen_panos:
                continue
            seen_panos.add(pano_id)

            for heading in headings:
                if downloaded >= args.max_images:
                    break

                filename = f"{pano_id}_{heading}.jpg"
                image_path = output_dir / filename
                if image_path.exists():
                    skipped += 1
                    continue

                try:
                    download_street_view_image(
                        session=session,
                        api_key=api_key,
                        pano_id=pano_id,
                        heading=heading,
                        size=args.size,
                        fov=args.fov,
                        pitch=args.pitch,
                        output_path=image_path,
                    )
                except requests.RequestException:
                    skipped += 1
                    continue

                record = {
                    "id": f"{pano_id}_{heading}",
                    "pano_id": pano_id,
                    "image_path": str(image_path.as_posix()),
                    "latitude": float(pano_lat),
                    "longitude": float(pano_lon),
                    "captured_at": metadata.get("date"),
                    "source": "google_street_view",
                    "heading": heading,
                }
                meta.write(json.dumps(record, ensure_ascii=False) + "\n")
                downloaded += 1

                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)

                if downloaded % 100 == 0:
                    print(f"Downloaded {downloaded} images...")

    print(
        "Done. "
        f"SamplePoints={total_points}, Downloaded={downloaded}, Skipped={skipped}, "
        f"Metadata={metadata_path.as_posix()}"
    )


if __name__ == "__main__":
    main()
