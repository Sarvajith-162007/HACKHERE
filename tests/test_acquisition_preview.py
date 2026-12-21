"""Offline unit tests for Phase 3 – Step 1 acquisition preview module."""

from __future__ import annotations

from src.dataset.acquisition_preview import (
    DEFAULT_SHORTLIST,
    CandidateImage,
    compute_reconciliation,
    deduplicate_candidates,
    evaluate_attribution_policy,
    is_valid_image_url,
    normalize_licence,
    recover_gbif_attribution,
    resolve_inat_image_url,
    select_preview_candidates,
)
from src.dataset.taxonomy_mapper import validate_taxonomy


def test_normalize_licence_strictly_enforces_approved_policy() -> None:
    approved_cases = [
        "cc0",
        "http://creativecommons.org/publicdomain/zero/1.0/legalcode",
        "CC_BY_4_0",
        "http://creativecommons.org/licenses/by/4.0/",
        "cc-by-sa",
        "http://creativecommons.org/licenses/by-sa/4.0/legalcode",
    ]
    for raw in approved_cases:
        norm, status = normalize_licence(raw)
        assert status == "approved", f"Expected approved for {raw!r}, got {norm}/{status}"

    disallowed_cases = [
        "cc-by-nc",
        "http://creativecommons.org/licenses/by-nc/4.0/legalcode",
        "cc-by-nc-sa",
        "cc-by-nc-nd",
        "http://creativecommons.org/licenses/by-nd/4.0/",
        "CC_BY_NC_4_0",
        "proprietary",
    ]
    for raw in disallowed_cases:
        norm, status = normalize_licence(raw)
        assert status == "disallowed", f"Expected disallowed for {raw!r}, got {norm}/{status}"

    for missing in ("", None, "unknown", "missing"):
        norm, status = normalize_licence(missing)
        assert status == "missing"


def test_is_valid_image_url_rejects_non_image_and_invalid_schemes() -> None:
    assert is_valid_image_url("https://example.org/photo.jpg")[0] is True
    assert is_valid_image_url("ftp://example.org/photo.jpg")[0] is False
    assert is_valid_image_url("https://example.org/sound.wav")[0] is False
    assert is_valid_image_url("https://example.org/clip.mp4")[0] is False
    assert is_valid_image_url("https://example.org/report.pdf")[0] is False
    assert is_valid_image_url("")[0] is False


def test_deduplicate_candidates_flags_url_and_cross_source_obs() -> None:
    c_inat = CandidateImage(
        candidate_id="inat_123_1",
        species_id="pavo_cristatus",
        kingdom="animals",
        biological_category="birds",
        scientific_name="Pavo cristatus",
        common_name="Indian Peafowl",
        dataset_source="iNaturalist_API",
        occurrence_or_observation_id="123",
        external_inat_obs_id="123",
        basis_of_record="HUMAN_OBSERVATION",
        image_url="https://static.inaturalist.org/photos/1/medium.jpg",
        licence_raw="cc-by",
        licence_normalized="CC-BY",
        licence_status="approved",
        attribution="A",
    )
    c_gbif_syndicated = CandidateImage(
        candidate_id="gbif_999_0",
        species_id="pavo_cristatus",
        kingdom="animals",
        biological_category="birds",
        scientific_name="Pavo cristatus",
        common_name="Indian Peafowl",
        dataset_source="GBIF",
        occurrence_or_observation_id="999",
        external_inat_obs_id="123",
        basis_of_record="HUMAN_OBSERVATION",
        image_url="https://other.mirror.org/photos/different_path.jpg",
        licence_raw="CC_BY_4_0",
        licence_normalized="CC-BY",
        licence_status="approved",
        attribution="A",
    )
    c_dup_url = CandidateImage(
        candidate_id="gbif_888_0",
        species_id="pavo_cristatus",
        kingdom="animals",
        biological_category="birds",
        scientific_name="Pavo cristatus",
        common_name="Indian Peafowl",
        dataset_source="GBIF",
        occurrence_or_observation_id="888",
        external_inat_obs_id="",
        basis_of_record="HUMAN_OBSERVATION",
        image_url="https://static.inaturalist.org/photos/1/medium.jpg?token=xyz",
        licence_raw="CC_BY_4_0",
        licence_normalized="CC-BY",
        licence_status="approved",
        attribution="A",
    )
    counts = deduplicate_candidates([c_gbif_syndicated, c_dup_url, c_inat])
    assert counts["duplicate_url"] == 1
    assert counts["duplicate_cross_source_obs"] == 1
    assert c_inat.duplicate_status == "unique"
    assert c_gbif_syndicated.duplicate_status == "duplicate_cross_source_obs"
    assert c_dup_url.duplicate_status == "duplicate_url"


def test_select_preview_candidates_prioritizes_wg_and_excludes_bad() -> None:
    def _cand(cid: str, geo: str, lic: str = "approved", url_status: str = "accessible", dup: str = "unique", flags: str = "") -> CandidateImage:
        return CandidateImage(
            candidate_id=cid,
            species_id="pavo_cristatus",
            kingdom="animals",
            biological_category="birds",
            scientific_name="Pavo cristatus",
            common_name="Indian Peafowl",
            dataset_source="iNaturalist_API",
            occurrence_or_observation_id=cid,
            external_inat_obs_id=cid,
            basis_of_record="HUMAN_OBSERVATION",
            image_url=f"https://example.org/{cid}.jpg",
            licence_raw="cc-by",
            licence_normalized="CC-BY",
            licence_status=lic,
            attribution="A",
            geographical_coverage=geo,
            url_check_status=url_status,
            duplicate_status=dup,
            quality_flags=flags,
        )

    cands = [
        _cand("global_ok", "global"),
        _cand("wg_ok", "western_ghats;india;global"),
        _cand("bad_lic", "western_ghats;india;global", lic="disallowed"),
        _cand("broken", "western_ghats;india;global", url_status="broken"),
        _cand("dup", "western_ghats;india;global", dup="duplicate_url"),
        _cand("tiny", "western_ghats;india;global", flags="too_small"),
    ]
    selected = select_preview_candidates(cands, max_per_species=1)
    assert [c.candidate_id for c in selected] == ["wg_ok"]


def test_default_shortlist_covers_all_required_categories_and_valid_taxonomy() -> None:
    categories = {sp["category"] for sp in DEFAULT_SHORTLIST}
    for req in ("birds", "insects", "mammals", "aquatic", "reptiles", "amphibians"):
        assert req in categories, f"Missing required category: {req}"
    assert any(sp["kingdom"] == "plants" for sp in DEFAULT_SHORTLIST)
    for sp in DEFAULT_SHORTLIST:
        res = validate_taxonomy(sp["scientific_name"], sp["kingdom"], sp["category"])
        assert res.is_valid, f"Invalid shortlist entry: {sp} -> {res.reason}"


def test_resolve_inat_image_url_upgrades_square_to_large_and_medium() -> None:
    sq = "https://inaturalist-open-data.s3.amazonaws.com/photos/12345/square.jpeg"
    large, size_l = resolve_inat_image_url(sq, target_size="large")
    med, size_m = resolve_inat_image_url(sq, target_size="medium")
    assert large == "https://inaturalist-open-data.s3.amazonaws.com/photos/12345/large.jpeg"
    assert size_l == "large"
    assert med == "https://inaturalist-open-data.s3.amazonaws.com/photos/12345/medium.jpeg"
    assert size_m == "medium"

    non_inat = "https://example.org/photos/square.jpg"
    unchanged, size_u = resolve_inat_image_url(non_inat, target_size="large")
    assert unchanged == non_inat
    assert size_u == "original"


def test_recover_gbif_attribution_and_licence_policy() -> None:
    # Recovers observer name + institution when media fields are empty.
    attr, src, author = recover_gbif_attribution(
        {"recordedBy": "Ganesh Raghunathan", "institutionCode": "NCF-India"},
        {},
    )
    assert attr == "Ganesh Raghunathan (NCF-India)"
    assert src == "occ.recordedBy+institutionCode"
    assert author == "Ganesh Raghunathan"
    assert evaluate_attribution_policy(attr, src, "CC-BY") == "recovered"

    # Generic placeholder "admin" alone is rejected.
    attr2, src2, _ = recover_gbif_attribution({"recordedBy": "admin"}, {})
    assert attr2 == ""
    assert evaluate_attribution_policy(attr2, src2, "CC-BY") == "missing_required"
    assert evaluate_attribution_policy(attr2, src2, "CC-BY-SA") == "missing_required"
    # CC0 does not legally require attribution.
    assert evaluate_attribution_policy(attr2, src2, "CC0") == "not_required_cc0"


def test_select_excludes_preserved_specimen_missing_attr_and_square_thumbnails() -> None:
    def _c(
        cid: str,
        *,
        basis: str = "HUMAN_OBSERVATION",
        lic_norm: str = "CC-BY",
        attr_status: str = "present",
        url: str | None = None,
    ) -> CandidateImage:
        return CandidateImage(
            candidate_id=cid,
            species_id="pavo_cristatus",
            kingdom="animals",
            biological_category="birds",
            scientific_name="Pavo cristatus",
            common_name="Indian Peafowl",
            dataset_source="GBIF",
            occurrence_or_observation_id=cid,
            external_inat_obs_id="",
            basis_of_record=basis,
            image_url=url or f"https://example.org/{cid}.jpg",
            licence_raw=lic_norm,
            licence_normalized=lic_norm,
            licence_status="approved",
            attribution="Author" if attr_status == "present" else "",
            attribution_status=attr_status,
            geographical_coverage="western_ghats;india;global",
            url_check_status="accessible",
        )

    cands = [
        _c("ok_ccby"),
        _c("ok_cc0_no_attr", lic_norm="CC0", attr_status="not_required_cc0"),
        _c("excl_specimen", basis="PRESERVED_SPECIMEN"),
        _c("excl_ccby_no_attr", lic_norm="CC-BY", attr_status="missing_required"),
        _c("excl_square", url="https://inaturalist-open-data.s3.amazonaws.com/photos/1/square.jpg"),
    ]
    selected = select_preview_candidates(cands, max_per_species=10)
    assert {c.candidate_id for c in selected} == {"ok_ccby", "ok_cc0_no_attr"}
    reasons = {c.candidate_id: c.exclusion_reason for c in cands}
    assert reasons["excl_specimen"] == "preserved_specimen"
    assert reasons["excl_ccby_no_attr"] == "missing_required_attribution"
    assert reasons["excl_square"] == "thumbnail_url"


def test_reconciliation_handles_disallowed_duplicates_exactly() -> None:
    def _c(cid: str, lic: str, dup: str) -> CandidateImage:
        return CandidateImage(
            candidate_id=cid,
            species_id="sp",
            kingdom="animals",
            biological_category="birds",
            scientific_name="Pavo cristatus",
            common_name="Peafowl",
            dataset_source="GBIF",
            occurrence_or_observation_id=cid,
            external_inat_obs_id="",
            basis_of_record="HUMAN_OBSERVATION",
            image_url=f"https://example.org/{cid}.jpg",
            licence_raw=lic,
            licence_normalized=lic,
            licence_status=lic,
            attribution="A",
            duplicate_status=dup,
        )

    cands = [
        _c("1", "approved", "unique"),
        _c("2", "approved", "duplicate_cross_source_obs"),
        _c("3", "approved", "duplicate_url"),
        _c("4", "disallowed", "unique"),
        _c("5", "disallowed", "duplicate_url"),
    ]
    rec = compute_reconciliation(cands)
    assert rec["approved_total"] == 3
    assert rec["approved_unique"] == 1
    assert rec["approved_duplicate_url"] == 1
    assert rec["disallowed_or_missing_duplicate_url"] == 1
    assert rec["all_duplicate_url"] == 2
