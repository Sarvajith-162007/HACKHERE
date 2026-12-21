"""Offline unit tests for Phase 2 metadata discovery, catalog generation, and selection preview.

All tests run completely offline using mocked HTTP responses or tmp_path fixtures.
Live network smoke tests are explicitly marked ``@pytest.mark.network`` and
excluded from default ``pytest`` runs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
import requests

from src.dataset.dataset_discovery import (
    DISCOVERY_CATALOG_HEADERS,
    DatasetDiscoveryResult,
    DiscoveredSpeciesEntry,
    MetadataClient,
    classify_geography,
    detect_cross_dataset_overlaps,
    discover_gbif,
    discover_inaturalist_2021,
    discover_plantnet300k_v2,
    write_discovery_reports,
    write_species_catalog,
)
from src.dataset.dataset_inspector import MetadataRecord
from src.dataset.dataset_selector import SpeciesRequest, preview_selection


class _FakeResponse:
    def __init__(
        self,
        json_data: Any = None,
        content: bytes = b"",
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        url: str = "https://example.invalid/mock",
    ) -> None:
        self._json = json_data
        self.content = content if content else (json.dumps(json_data).encode("utf-8") if json_data is not None else b"")
        self.status_code = status_code
        self.headers = headers or {}
        self.url = url

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self  # type: ignore[assignment]
            raise err

    def json(self) -> Any:
        return self._json

    def iter_content(self, chunk_size: int = 65536):
        if self.content:
            yield self.content

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeSession:
    def __init__(self, handler) -> None:
        self._handler = handler

    def get(self, url: str, params=None, headers=None, timeout=None, stream=False):
        return self._handler(url, params=params)

    def head(self, url: str, headers=None, timeout=None, allow_redirects=True):
        return self._handler(url, params=None)


def test_classify_geography_tags_strictly_from_metadata() -> None:
    assert classify_geography("IN", 11.41, 76.69) == {"western_ghats", "india", "global"}
    assert classify_geography("IN", 28.61, 77.20) == {"india", "global"}
    assert classify_geography("US", 34.15, -118.14) == {"global"}
    assert classify_geography("", None, None) == {"unknown"}


def test_discover_gbif_extracts_species_licences_and_missing_urls(tmp_path: Path) -> None:
    payload = {
        "count": 2,
        "results": [
            {
                "key": 1001,
                "kingdom": "Animalia",
                "class": "Aves",
                "species": "Pavo cristatus",
                "scientificName": "Pavo cristatus Linnaeus, 1758",
                "vernacularName": "Indian Peafowl",
                "speciesKey": 2474880,
                "countryCode": "IN",
                "decimalLatitude": 11.41,
                "decimalLongitude": 76.69,
                "license": "CC_BY_4_0",
                "media": [{"type": "StillImage", "identifier": "https://example.invalid/peafowl.jpg"}],
            },
            {
                "key": 1002,
                "kingdom": "Animalia",
                "class": "Aves",
                "species": "",
                "scientificName": "Corvus sp.",
                "countryCode": "IN",
                "license": "CC_BY_NC_4_0",
                "media": [{"type": "StillImage", "identifier": ""}],
            },
        ],
    }

    client = MetadataClient(
        cache_dir=tmp_path / "cache",
        min_delay_seconds=0.0,
        session=_FakeSession(lambda url, params=None: _FakeResponse(json_data=payload)),  # type: ignore[arg-type]
    )
    result = discover_gbif(
        client,
        sample_limit=10,
        region_queries=[{"name": "wg_test", "country": "IN", "kingdomKey": 1}],
    )
    assert result.discovery_status == "inspected"
    assert result.total_species_identified == 1
    assert result.total_image_records_identified == 2
    assert result.missing_scientific_name_records == 1
    assert result.image_counts_by_species == {"Pavo cristatus": 1}
    entry = result.species_entries[0]
    assert entry.image_url_available == "yes"
    assert "western_ghats" in entry.geographical_coverage
    assert "CC_BY_4_0:1" in entry.licence_summary


def test_discover_plantnet_streams_csv_and_counts_licences(tmp_path: Path) -> None:
    record_json = {
        "files": [
            {"key": "species_metadata.csv", "size": 100, "links": {"self": "https://mock/sp.csv"}},
            {"key": "plantnet300K_metadata.csv", "size": 200, "links": {"self": "https://mock/meta.csv"}},
            {"key": "plantnet_300K.zip", "size": 30_000_000_000, "links": {"self": "https://mock/huge.zip"}},
        ]
    }
    sp_csv = b"species_id,species,full_species\n0,Hibiscus rosa-sinensis,Hibiscus rosa-sinensis L.\n1,,Unknown\n"
    meta_csv = (
        b"species_id,PN_observation_id,organ,author,license,split,PN_hash\n"
        b"0,obs1,flower,A,cc-by-sa,train,h1\n"
        b"0,obs2,leaf,B,cc-by-nc,train,h2\n"
        b"1,obs3,leaf,C,cc-by-sa,train,h3\n"
    )

    def handler(url: str, params=None):
        if "records/10419064" in url:
            return _FakeResponse(json_data=record_json)
        if url.endswith("sp.csv"):
            return _FakeResponse(content=sp_csv)
        if url.endswith("meta.csv"):
            return _FakeResponse(content=meta_csv)
        raise AssertionError(f"Must never download huge archive or unexpected URL: {url}")

    client = MetadataClient(
        cache_dir=tmp_path / "cache",
        min_delay_seconds=0.0,
        session=_FakeSession(handler),  # type: ignore[arg-type]
    )
    res = discover_plantnet300k_v2(client)
    assert res.discovery_status == "inspected"
    assert res.total_species_identified == 2
    assert res.total_image_records_identified == 3
    assert res.missing_scientific_name_records == 1
    assert res.image_counts_by_species["Hibiscus rosa-sinensis"] == 2
    assert res.licence_summary == {"cc-by-sa": 2, "cc-by-nc": 1}


def test_discover_handles_unavailable_or_restricted_source(tmp_path: Path) -> None:
    client = MetadataClient(
        cache_dir=tmp_path / "cache",
        min_delay_seconds=0.0,
        session=_FakeSession(lambda url, params=None: _FakeResponse(status_code=403)),  # type: ignore[arg-type]
    )
    res = discover_inaturalist_2021(client)
    assert res.discovery_status == "access_restricted"
    assert res.total_species_identified == 0
    assert res.total_image_records_identified == 0
    assert res.errors_and_limitations


def test_cross_dataset_overlap_catalog_and_reports(tmp_path: Path) -> None:
    r1 = DatasetDiscoveryResult(
        dataset_name="GBIF",
        provider="GBIF",
        metadata_source="mock",
        discovery_status="inspected",
        total_species_identified=1,
        total_image_records_identified=5,
        image_counts_by_species={"Hibiscus rosa-sinensis": 5},
        species_entries=[
            DiscoveredSpeciesEntry(
                species_id="hibiscus_rosa_sinensis",
                kingdom="plants",
                biological_category="other_plants",
                common_name="Chinese Hibiscus",
                scientific_name="Hibiscus rosa-sinensis",
                dataset_source="GBIF",
                available_image_count=5,
                downloadable_image_count=5,
                metadata_status="valid_scientific_name",
                licence_summary="CC_BY_4_0:5",
                image_url_available="yes",
                geographical_coverage="western_ghats;india;global",
                source_metadata_id="3152559",
            )
        ],
    )
    r2 = DatasetDiscoveryResult(
        dataset_name="PlantNet_300K_v2",
        provider="Pl@ntNet",
        metadata_source="mock",
        discovery_status="inspected",
        total_species_identified=1,
        total_image_records_identified=12,
        image_counts_by_species={"Hibiscus rosa-sinensis": 12},
        species_entries=[
            DiscoveredSpeciesEntry(
                species_id="hibiscus_rosa_sinensis",
                kingdom="plants",
                biological_category="other_plants",
                common_name="",
                scientific_name="Hibiscus rosa-sinensis",
                dataset_source="PlantNet_300K_v2",
                available_image_count=12,
                downloadable_image_count=0,
                metadata_status="valid_scientific_name",
                licence_summary="cc-by-sa:12",
                image_url_available="archive_only",
                geographical_coverage="unknown",
                source_metadata_id="42",
            )
        ],
    )

    overlaps = detect_cross_dataset_overlaps([r1, r2])
    assert overlaps["overlapping_species_count"] == 1
    assert overlaps["overlapping_species"]["Hibiscus rosa-sinensis"]["sources"] == ["GBIF", "PlantNet_300K_v2"]

    catalog_path = tmp_path / "species_catalog.csv"
    write_species_catalog([r1, r2], catalog_path)
    with catalog_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == DISCOVERY_CATALOG_HEADERS
        rows = list(reader)
    assert len(rows) == 2

    json_path = tmp_path / "report.json"
    md_path = tmp_path / "report.md"
    payload = write_discovery_reports([r1, r2], json_path, md_path)
    assert json_path.exists()
    assert md_path.exists()
    assert payload["cross_dataset_overlaps"]["overlapping_species_count"] == 1


def test_selection_preview_filters_source_licence_and_resolution() -> None:
    records = [
        MetadataRecord("GBIF", "1", "animals", "birds", "Pavo cristatus", "Indian Peafowl", "https://ex/1.jpg", licence="CC-BY", width=1024, height=768),
        MetadataRecord("GBIF", "2", "animals", "birds", "Pavo cristatus", "Indian Peafowl", "https://ex/2.jpg", licence="CC-BY", width=200, height=150),
        MetadataRecord("GBIF", "3", "animals", "birds", "Pavo cristatus", "Indian Peafowl", "https://ex/3.jpg", licence="CC-BY-NC", width=1024, height=768),
        MetadataRecord("Other", "4", "animals", "birds", "Pavo cristatus", "Indian Peafowl", "https://ex/4.jpg", licence="CC-BY", width=1024, height=768),
    ]
    preview = preview_selection(
        records=records,
        species_requests=[SpeciesRequest("Pavo cristatus", max_images=10)],
        allowed_sources=["GBIF"],
        require_licence_in=["CC-BY"],
        min_width=640,
        min_height=480,
    )
    assert preview.total_selected == 1
    assert preview.skipped_source_filtered == 1
    assert preview.skipped_licence_filtered == 1
    assert preview.skipped_resolution_filtered == 1


@pytest.mark.network
def test_live_gbif_endpoint_reachable() -> None:
    resp = requests.get(
        "https://api.gbif.org/v1/occurrence/search",
        params={"mediaType": "StillImage", "country": "IN", "limit": 1},
        timeout=15,
    )
    assert resp.status_code == 200
