"""Offline unit tests for Phase 3C audio discovery safeguards."""

from __future__ import annotations

from pathlib import Path

from src.dataset.dataset_discovery import MetadataClient
from src.dataset.phase3c_audio_discovery import (
    discover_audioblast_non_xc,
    verify_tsa_detail_page_licence,
)


class _Resp:
    def __init__(self, *, json_data=None, text: str = "", status_code: int = 200) -> None:
        self._json = json_data
        self.text = text
        self.content = text.encode("utf-8")
        self.status_code = status_code
        self.url = "https://example.invalid"

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json


def test_audioblast_rejects_fuzzy_taxa_and_excludes_xeno_canto(tmp_path: Path) -> None:
    payload = {
        "data": [
            # Fuzzy mismatch — must be rejected!
            {"source": "TSA", "id": "1", "taxon": "Strepera versicolor versicolor", "filename": "https://x/1.wav", "license": "https://creativecommons.org/licenses/by-sa/", "author": "A"},
            # Xeno-canto — must be excluded!
            {"source": "xeno-canto", "id": "2", "taxon": "Calotes versicolor", "filename": "https://xeno-canto.org/2/download", "license": "https://creativecommons.org/licenses/by-sa/", "author": "B"},
            # Exact TSA match — accepted!
            {"source": "TSA", "id": "3", "taxon": "Calotes versicolor", "filename": "https://suche.tierstimmenarchiv.de/download.wav?unique_identifier=3", "license": "https://creativecommons.org/licenses/by-sa/", "author": "C", "info_url": "https://suche.tierstimmenarchiv.de/details/3"},
        ]
    }

    class _Sess:
        def get(self, url, params=None, headers=None, timeout=None):
            if "audioblast" in url:
                return _Resp(json_data=payload)
            return _Resp(text='<a href="https://creativecommons.org/licenses/by-sa/3.0/de/legalcode">CC BY-SA</a>')

    client = MetadataClient(cache_dir=tmp_path, min_delay_seconds=0.0, session=_Sess())  # type: ignore[arg-type]
    rows = discover_audioblast_non_xc(
        client,
        {"kingdom": "animals", "category": "reptiles", "scientific_name": "Calotes versicolor", "common_name": "Oriental Garden Lizard"},
        verify_tsa_pages=True,
    )
    assert len(rows) == 1
    assert rows[0]["recording_or_obs_id"] == "3"
    assert rows[0]["licence_normalized"] == "CC-BY-SA"


def test_normalize_audio_url_key_preserves_tsa_unique_identifier() -> None:
    from src.dataset.phase3c_audio_discovery import _normalize_audio_url_key

    u1 = "https://suche.tierstimmenarchiv.de/download.wav?unique_identifier=TSA%3ARec_1"
    u2 = "https://suche.tierstimmenarchiv.de/download.wav?unique_identifier=TSA%3ARec_2"
    assert _normalize_audio_url_key(u1) != _normalize_audio_url_key(u2)

    i1 = "https://static.inaturalist.org/sounds/555.mp3?token=aaa"
    i2 = "https://static.inaturalist.org/sounds/555.mp3?token=bbb"
    assert _normalize_audio_url_key(i1) == _normalize_audio_url_key(i2)


def test_verify_tsa_detail_page_fails_safe_on_nc_licence(tmp_path: Path) -> None:
    class _Sess:
        def get(self, url, params=None, headers=None, timeout=None):
            return _Resp(
                text=(
                    '<a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA</a> '
                    '<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA</a>'
                )
            )

    client = MetadataClient(cache_dir=tmp_path, min_delay_seconds=0.0, session=_Sess())  # type: ignore[arg-type]
    lic, _ = verify_tsa_detail_page_licence(client, "https://suche.tierstimmenarchiv.de/details/99", "TSA:99")
    assert "by-nc-sa" in lic.lower()
