"""Phase 3 – Part B: Openly licensed biodiversity text & taxonomy acquisition.

Collects structured, source-attributed species information for the 22 approved
species without combining or flattening descriptions across sources.

Sources queried (no credentials required, CC0 / CC-BY / CC-BY-SA compatible):
- GBIF Species API (taxonomy, synonyms, vernacular names, distributions, descriptions)
- Catalogue of Life / ChecklistBank API (dataset 3LR, CC BY 4.0)
- iNaturalist Taxa API (taxonomy, preferred common name, Wikipedia link, status pointer)
- Wikipedia REST Summary API (CC BY-SA 4.0 species summary, attributed separately)

Sources documented but NOT bypassed / NOT scraped:
- IUCN Red List API (requires token; standard terms are non-commercial)
- Plants of the World Online (no verified CC0/CC-BY/CC-BY-SA commercial-safe API)
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from src.dataset.acquisition_preview import (
    APPROVED_LICENCES,
    DEFAULT_SHORTLIST,
    normalize_licence,
)
from src.dataset.dataset_discovery import MetadataClient
from src.dataset.taxonomy_mapper import make_species_id, strip_author_citation, validate_taxonomy
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.text_acquisition")

USER_AGENT = (
    "HACKHERE-BeyondTheCanopy/0.4 (OOTY HACKS 2026 biodiversity text metadata acquisition; "
    "CC0/CC-BY/CC-BY-SA only)"
)

TEXT_MANIFEST_HEADERS: list[str] = [
    "record_id",
    "species_id",
    "scientific_name",
    "kingdom",
    "biological_category",
    "info_category",  # "taxonomy" | "description" | "habitat_distribution" | "vernacular_names" | "synonyms" | "conservation_pointer"
    "dataset_source",
    "source_url",
    "licence_raw",
    "licence_normalized",
    "licence_status",
    "attribution",
    "local_relative_path",
    "validation_status",  # "valid" | "excluded_licence" | "missing_fields" | "conflict_flagged"
    "notes",
    "fetched_at_utc",
]

TAXONOMY_HEADERS: list[str] = [
    "species_id",
    "scientific_name_shortlist",
    "dataset_source",
    "source_taxon_id",
    "accepted_scientific_name",
    "rank",
    "taxonomic_status",
    "kingdom",
    "phylum",
    "class_name",
    "order",
    "family",
    "genus",
    "licence_normalized",
    "attribution",
    "source_url",
    "conflict_flag",
]

HABITAT_DIST_HEADERS: list[str] = [
    "record_id",
    "species_id",
    "scientific_name",
    "dataset_source",
    "info_type",  # "distribution" | "habitat" | "ecology" | "behaviour" | "diet" | "reproduction"
    "locality_or_area",
    "country",
    "establishment_means",
    "threat_status_note",
    "text_excerpt",
    "licence_normalized",
    "attribution",
    "source_url",
]

VERNACULAR_SYN_HEADERS: list[str] = [
    "species_id",
    "scientific_name",
    "dataset_source",
    "entry_type",  # "vernacular_name" | "synonym"
    "value",
    "language",
    "licence_normalized",
    "attribution",
    "source_url",
]

CONSERVATION_HEADERS: list[str] = [
    "species_id",
    "scientific_name",
    "dataset_source",
    "status_code",
    "status_name",
    "authority_or_place",
    "licence_note",
    "usable_under_policy",  # "yes" | "restricted_reference_only" | "unavailable"
    "source_url",
    "notes",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _detect_taxonomy_conflicts(tax_rows: list[dict[str, str]]) -> dict[str, list[str]]:
    """Flag species where GBIF, COL, or iNaturalist disagree on accepted scientific name/family/order."""
    by_sp: dict[str, list[dict[str, str]]] = {}
    for r in tax_rows:
        by_sp.setdefault(r["species_id"], []).append(r)

    conflicts: dict[str, list[str]] = {}
    for sp_id, rows in by_sp.items():
        issues: list[str] = []
        acc_names = {
            (r["dataset_source"], strip_author_citation(r["accepted_scientific_name"]).lower())
            for r in rows
            if r["accepted_scientific_name"]
        }
        unique_names = {n for _, n in acc_names if n}
        if len(unique_names) > 1:
            issues.append(f"accepted_name_mismatch:{sorted(acc_names)}")

        families = {(r["dataset_source"], r["family"].strip().lower()) for r in rows if r["family"]}
        if len({f for _, f in families if f}) > 1:
            issues.append(f"family_mismatch:{sorted(families)}")

        orders = {(r["dataset_source"], r["order"].strip().lower()) for r in rows if r["order"]}
        if len({o for _, o in orders if o}) > 1:
            issues.append(f"order_mismatch:{sorted(orders)}")

        if issues:
            conflicts[sp_id] = issues
            for r in rows:
                r["conflict_flag"] = "; ".join(issues)
    return conflicts


def _fetch_gbif_text(
    client: MetadataClient,
    species: dict[str, str],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]], list[dict[str, str]], list[str]]:
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    tax_rows: list[dict[str, str]] = []
    hab_rows: list[dict[str, str]] = []
    ver_rows: list[dict[str, str]] = []
    profile_entries: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, str]] = []
    errors: list[str] = []

    try:
        match, _ = client.get_json(
            "https://api.gbif.org/v1/species/match",
            params={"name": sci, "strict": "true"},
            cache_name=f"phase3_text/gbif_{sp_id}_match.json",
        )
        usage_key = match.get("usageKey") or match.get("acceptedUsageKey")
        if not usage_key:
            errors.append(f"gbif_match_empty:{sci}")
            return tax_rows, hab_rows, ver_rows, profile_entries, manifest_rows, errors

        sp_url = f"https://www.gbif.org/species/{usage_key}"
        detail, _ = client.get_json(
            f"https://api.gbif.org/v1/species/{usage_key}",
            cache_name=f"phase3_text/gbif_{sp_id}_detail.json",
        )
        accepted = str(detail.get("canonicalName") or detail.get("scientificName") or sci)
        tax_rows.append(
            {
                "species_id": sp_id,
                "scientific_name_shortlist": sci,
                "dataset_source": "GBIF_Backbone",
                "source_taxon_id": str(usage_key),
                "accepted_scientific_name": accepted,
                "rank": str(detail.get("rank") or ""),
                "taxonomic_status": str(detail.get("taxonomicStatus") or ""),
                "kingdom": str(detail.get("kingdom") or ""),
                "phylum": str(detail.get("phylum") or ""),
                "class_name": str(detail.get("class") or ""),
                "order": str(detail.get("order") or ""),
                "family": str(detail.get("family") or ""),
                "genus": str(detail.get("genus") or ""),
                "licence_normalized": "CC-BY",
                "attribution": "GBIF Backbone Taxonomy (CC BY 4.0)",
                "source_url": sp_url,
                "conflict_flag": "",
            }
        )
        manifest_rows.append(
            {
                "record_id": f"gbif_tax_{usage_key}",
                "species_id": sp_id,
                "scientific_name": sci,
                "kingdom": species["kingdom"],
                "biological_category": species["category"],
                "info_category": "taxonomy",
                "dataset_source": "GBIF_Backbone",
                "source_url": sp_url,
                "licence_raw": "CC BY 4.0",
                "licence_normalized": "CC-BY",
                "licence_status": "approved",
                "attribution": "GBIF Backbone Taxonomy",
                "local_relative_path": "datasets/text/taxonomy.csv",
                "validation_status": "valid",
                "notes": f"usageKey={usage_key}",
                "fetched_at_utc": _utc_now_iso(),
            }
        )

        # Vernacular names (English + Hindi + Tamil + Malayalam + unlabelled capped).
        vern, _ = client.get_json(
            f"https://api.gbif.org/v1/species/{usage_key}/vernacularNames",
            params={"limit": 100},
            cache_name=f"phase3_text/gbif_{sp_id}_vernacular.json",
        )
        seen_vn: set[tuple[str, str]] = set()
        for v in vern.get("results", []):
            name = str(v.get("vernacularName") or "").strip()
            lang = str(v.get("language") or "").strip().lower()
            if not name or (lang and lang not in {"eng", "en", "hin", "tam", "mal", "kan", "mar"}):
                continue
            key = (name.lower(), lang)
            if key in seen_vn:
                continue
            seen_vn.add(key)
            ver_rows.append(
                {
                    "species_id": sp_id,
                    "scientific_name": sci,
                    "dataset_source": "GBIF_Backbone",
                    "entry_type": "vernacular_name",
                    "value": name,
                    "language": lang,
                    "licence_normalized": "CC-BY",
                    "attribution": str(v.get("source") or "GBIF Backbone Taxonomy"),
                    "source_url": sp_url,
                }
            )

        # Synonyms.
        syns, _ = client.get_json(
            f"https://api.gbif.org/v1/species/{usage_key}/synonyms",
            params={"limit": 50},
            cache_name=f"phase3_text/gbif_{sp_id}_synonyms.json",
        )
        seen_syn: set[str] = set()
        for s in syns.get("results", []):
            sname = str(s.get("scientificName") or "").strip()
            if not sname or sname.lower() in seen_syn:
                continue
            seen_syn.add(sname.lower())
            ver_rows.append(
                {
                    "species_id": sp_id,
                    "scientific_name": sci,
                    "dataset_source": "GBIF_Backbone",
                    "entry_type": "synonym",
                    "value": sname,
                    "language": "la",
                    "licence_normalized": "CC-BY",
                    "attribution": "GBIF Backbone Taxonomy",
                    "source_url": sp_url,
                }
            )

        # Distributions.
        dists, _ = client.get_json(
            f"https://api.gbif.org/v1/species/{usage_key}/distributions",
            params={"limit": 50},
            cache_name=f"phase3_text/gbif_{sp_id}_distributions.json",
        )
        for idx, d in enumerate(dists.get("results", [])):
            loc = str(d.get("locality") or "").strip()
            cc = str(d.get("country") or "").strip()
            if not loc and not cc:
                continue
            hab_rows.append(
                {
                    "record_id": f"gbif_dist_{usage_key}_{idx}",
                    "species_id": sp_id,
                    "scientific_name": sci,
                    "dataset_source": "GBIF_Species_Distributions",
                    "info_type": "distribution",
                    "locality_or_area": loc,
                    "country": cc,
                    "establishment_means": str(d.get("establishmentMeans") or ""),
                    "threat_status_note": str(d.get("threatStatus") or ""),
                    "text_excerpt": "",
                    "licence_normalized": "CC-BY",
                    "attribution": str(d.get("source") or "GBIF Species Distribution"),
                    "source_url": sp_url,
                }
            )

        # Descriptions (preserve individual source attribution & exclude non-approved licences).
        descs, _ = client.get_json(
            f"https://api.gbif.org/v1/species/{usage_key}/descriptions",
            params={"limit": 40},
            cache_name=f"phase3_text/gbif_{sp_id}_descriptions.json",
        )
        kept_desc = 0
        for idx, d in enumerate(descs.get("results", [])):
            text = str(d.get("description") or "").strip()
            lang = str(d.get("language") or "").strip().lower()
            dtype = str(d.get("type") or "general").strip().lower()
            src_name = str(d.get("source") or "").strip()
            if not text or (lang and lang not in {"eng", "en"}):
                continue
            # GBIF species descriptions come from individual checklists; do NOT assume licence if absent.
            raw_lic = str(d.get("license") or "").strip()
            norm_lic, lic_status = normalize_licence(raw_lic)
            if lic_status != "approved" or norm_lic not in APPROVED_LICENCES:
                manifest_rows.append(
                    {
                        "record_id": f"gbif_desc_{usage_key}_{idx}",
                        "species_id": sp_id,
                        "scientific_name": sci,
                        "kingdom": species["kingdom"],
                        "biological_category": species["category"],
                        "info_category": "description",
                        "dataset_source": f"GBIF_Description:{src_name or 'unspecified'}",
                        "source_url": sp_url,
                        "licence_raw": raw_lic or "unspecified",
                        "licence_normalized": norm_lic,
                        "licence_status": lic_status,
                        "attribution": src_name,
                        "local_relative_path": "",
                        "validation_status": "excluded_licence",
                        "notes": f"type={dtype}; excluded because per-description licence is missing or disallowed",
                        "fetched_at_utc": _utc_now_iso(),
                    }
                )
                continue
            kept_desc += 1
            profile_entries.append(
                {
                    "record_id": f"gbif_desc_{usage_key}_{idx}",
                    "species_id": sp_id,
                    "scientific_name": sci,
                    "common_name": species.get("common_name", ""),
                    "kingdom": species["kingdom"],
                    "biological_category": species["category"],
                    "info_type": dtype,
                    "text": text,
                    "language": lang or "en",
                    "dataset_source": f"GBIF_Description:{src_name or 'unspecified'}",
                    "source_url": sp_url,
                    "licence": norm_lic,
                    "attribution": src_name or "GBIF contributing checklist",
                    "fetched_at_utc": _utc_now_iso(),
                }
            )
            manifest_rows.append(
                {
                    "record_id": f"gbif_desc_{usage_key}_{idx}",
                    "species_id": sp_id,
                    "scientific_name": sci,
                    "kingdom": species["kingdom"],
                    "biological_category": species["category"],
                    "info_category": "description",
                    "dataset_source": f"GBIF_Description:{src_name or 'unspecified'}",
                    "source_url": sp_url,
                    "licence_raw": raw_lic,
                    "licence_normalized": norm_lic,
                    "licence_status": lic_status,
                    "attribution": src_name or "GBIF contributing checklist",
                    "local_relative_path": "datasets/text/species_profiles.jsonl",
                    "validation_status": "valid",
                    "notes": f"type={dtype}",
                    "fetched_at_utc": _utc_now_iso(),
                }
            )
        if kept_desc == 0 and descs.get("results"):
            logger.debug("GBIF descriptions for %s had no explicitly approved per-description licences.", sci)

    except Exception as exc:
        errors.append(f"gbif_text:{type(exc).__name__}: {exc}")

    return tax_rows, hab_rows, ver_rows, profile_entries, manifest_rows, errors


def _fetch_col_taxonomy(
    client: MetadataClient,
    species: dict[str, str],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[str]]:
    """Query Catalogue of Life (ChecklistBank dataset 3LR, CC BY 4.0)."""
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    tax_rows: list[dict[str, str]] = []
    manifest_rows: list[dict[str, str]] = []
    errors: list[str] = []

    try:
        data, _ = client.get_json(
            "https://api.checklistbank.org/dataset/3LR/nameusage/search",
            params={"q": sci, "rank": "SPECIES", "limit": 5},
            cache_name=f"phase3_text/col_{sp_id}_search.json",
        )
        results = data.get("result", []) or []
        chosen = None
        for item in results:
            usage = item.get("usage") or {}
            name_obj = usage.get("name") or {}
            sname = strip_author_citation(str(name_obj.get("scientificName") or ""))
            if sname.lower() == sci.lower():
                chosen = item
                if str(usage.get("status") or "").lower() == "accepted":
                    break
        if not chosen:
            errors.append(f"col_no_exact_match:{sci}")
            return tax_rows, manifest_rows, errors

        usage = chosen.get("usage") or {}
        usage_id = str(usage.get("id") or "")
        cls_map = {str(c.get("rank") or "").lower(): str(c.get("name") or "") for c in (chosen.get("classification") or [])}
        acc_name = str((usage.get("name") or {}).get("scientificName") or sci)
        src_url = f"https://www.catalogueoflife.org/data/taxon/{usage_id}" if usage_id else "https://www.catalogueoflife.org/"

        tax_rows.append(
            {
                "species_id": sp_id,
                "scientific_name_shortlist": sci,
                "dataset_source": "Catalogue_of_Life",
                "source_taxon_id": usage_id,
                "accepted_scientific_name": acc_name,
                "rank": str((usage.get("name") or {}).get("rank") or "species"),
                "taxonomic_status": str(usage.get("status") or ""),
                "kingdom": cls_map.get("kingdom", ""),
                "phylum": cls_map.get("phylum", ""),
                "class_name": cls_map.get("class", ""),
                "order": cls_map.get("order", ""),
                "family": cls_map.get("family", ""),
                "genus": cls_map.get("genus", ""),
                "licence_normalized": "CC-BY",
                "attribution": "Catalogue of Life (CC BY 4.0)",
                "source_url": src_url,
                "conflict_flag": "",
            }
        )
        manifest_rows.append(
            {
                "record_id": f"col_tax_{usage_id}",
                "species_id": sp_id,
                "scientific_name": sci,
                "kingdom": species["kingdom"],
                "biological_category": species["category"],
                "info_category": "taxonomy",
                "dataset_source": "Catalogue_of_Life",
                "source_url": src_url,
                "licence_raw": "CC BY 4.0",
                "licence_normalized": "CC-BY",
                "licence_status": "approved",
                "attribution": "Catalogue of Life (ChecklistBank 3LR)",
                "local_relative_path": "datasets/text/taxonomy.csv",
                "validation_status": "valid",
                "notes": f"col_id={usage_id}",
                "fetched_at_utc": _utc_now_iso(),
            }
        )
    except Exception as exc:
        errors.append(f"col_text:{type(exc).__name__}: {exc}")

    return tax_rows, manifest_rows, errors


def _fetch_inat_and_wikipedia_text(
    client: MetadataClient,
    species: dict[str, str],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]], list[dict[str, str]], list[str]]:
    """Query iNaturalist Taxa API + Wikipedia REST Summary API (CC BY-SA 4.0)."""
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    tax_rows: list[dict[str, str]] = []
    cons_rows: list[dict[str, str]] = []
    profile_entries: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, str]] = []
    errors: list[str] = []

    wiki_title_hint = sci.replace(" ", "_")
    try:
        data, _ = client.get_json(
            "https://api.inaturalist.org/v1/taxa",
            params={"q": sci, "rank": "species", "per_page": 5},
            cache_name=f"phase3_text/inat_taxon_{sp_id}.json",
        )
        taxon = None
        for t in data.get("results", []):
            if strip_author_citation(str(t.get("name") or "")).lower() == sci.lower():
                taxon = t
                break
        if taxon:
            tid = str(taxon.get("id") or "")
            turl = f"https://www.inaturalist.org/taxa/{tid}"
            tax_rows.append(
                {
                    "species_id": sp_id,
                    "scientific_name_shortlist": sci,
                    "dataset_source": "iNaturalist_Taxa",
                    "source_taxon_id": tid,
                    "accepted_scientific_name": str(taxon.get("name") or sci),
                    "rank": str(taxon.get("rank") or ""),
                    "taxonomic_status": "active" if taxon.get("is_active") else "inactive",
                    "kingdom": species["kingdom"],
                    "phylum": "",
                    "class_name": "",
                    "order": "",
                    "family": "",
                    "genus": str(taxon.get("name") or "").split()[0] if taxon.get("name") else "",
                    "licence_normalized": "CC-BY",
                    "attribution": "iNaturalist Taxa API",
                    "source_url": turl,
                    "conflict_flag": "",
                }
            )
            manifest_rows.append(
                {
                    "record_id": f"inat_tax_{tid}",
                    "species_id": sp_id,
                    "scientific_name": sci,
                    "kingdom": species["kingdom"],
                    "biological_category": species["category"],
                    "info_category": "taxonomy",
                    "dataset_source": "iNaturalist_Taxa",
                    "source_url": turl,
                    "licence_raw": "iNaturalist API metadata",
                    "licence_normalized": "CC-BY",
                    "licence_status": "approved",
                    "attribution": "iNaturalist",
                    "local_relative_path": "datasets/text/taxonomy.csv",
                    "validation_status": "valid",
                    "notes": f"taxon_id={tid};preferred_common_name={taxon.get('preferred_common_name', '')}",
                    "fetched_at_utc": _utc_now_iso(),
                }
            )
            wiki_url = str(taxon.get("wikipedia_url") or "")
            if "/wiki/" in wiki_url:
                wiki_title_hint = wiki_url.rsplit("/wiki/", 1)[-1]

            cs = taxon.get("conservation_status") or {}
            if cs:
                auth = str(cs.get("authority") or "")
                is_iucn = "iucn" in auth.lower()
                cons_rows.append(
                    {
                        "species_id": sp_id,
                        "scientific_name": sci,
                        "dataset_source": "iNaturalist_Taxa_Conservation_Pointer",
                        "status_code": str(cs.get("status") or ""),
                        "status_name": str(cs.get("status_name") or ""),
                        "authority_or_place": auth or str((cs.get("place") or {}).get("display_name") or ""),
                        "licence_note": "IUCN non-commercial terms apply — reference only" if is_iucn else "verify_source_authority_terms",
                        "usable_under_policy": "restricted_reference_only",
                        "source_url": turl,
                        "notes": "Recorded as source pointer only; IUCN Red List API was NOT queried due to token & non-commercial terms.",
                    }
                )
    except Exception as exc:
        errors.append(f"inat_taxon:{type(exc).__name__}: {exc}")

    if not cons_rows:
        cons_rows.append(
            {
                "species_id": sp_id,
                "scientific_name": sci,
                "dataset_source": "IUCN_Red_List_Excluded",
                "status_code": "",
                "status_name": "",
                "authority_or_place": "IUCN Red List",
                "licence_note": "API token required; standard terms non-commercial",
                "usable_under_policy": "unavailable",
                "source_url": "https://www.iucnredlist.org/",
                "notes": "Not fetched to respect IUCN API credentials and non-commercial terms.",
            }
        )

    # Wikipedia REST Summary API (explicitly CC BY-SA 4.0).
    try:
        encoded_title = quote(wiki_title_hint, safe="_")
        wdata, _ = client.get_json(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}",
            cache_name=f"phase3_text/wikipedia_{sp_id}.json",
        )
        extract = str(wdata.get("extract") or "").strip()
        page_url = str((wdata.get("content_urls") or {}).get("desktop", {}).get("page") or "")
        if extract and page_url:
            rec_id = f"wiki_{sp_id}_{wdata.get('pageid', '')}"
            profile_entries.append(
                {
                    "record_id": rec_id,
                    "species_id": sp_id,
                    "scientific_name": sci,
                    "common_name": species.get("common_name", ""),
                    "kingdom": species["kingdom"],
                    "biological_category": species["category"],
                    "info_type": "species_description",
                    "text": extract,
                    "language": "en",
                    "dataset_source": "Wikipedia_EN",
                    "source_url": page_url,
                    "licence": "CC-BY-SA",
                    "attribution": f"Wikipedia contributors, '{wdata.get('title', sci)}' (CC BY-SA 4.0)",
                    "revision_id": str(wdata.get("revision") or ""),
                    "fetched_at_utc": _utc_now_iso(),
                }
            )
            manifest_rows.append(
                {
                    "record_id": rec_id,
                    "species_id": sp_id,
                    "scientific_name": sci,
                    "kingdom": species["kingdom"],
                    "biological_category": species["category"],
                    "info_category": "description",
                    "dataset_source": "Wikipedia_EN",
                    "source_url": page_url,
                    "licence_raw": "CC BY-SA 4.0",
                    "licence_normalized": "CC-BY-SA",
                    "licence_status": "approved",
                    "attribution": f"Wikipedia contributors ({wdata.get('title', sci)})",
                    "local_relative_path": "datasets/text/species_profiles.jsonl",
                    "validation_status": "valid",
                    "notes": f"revision={wdata.get('revision', '')}",
                    "fetched_at_utc": _utc_now_iso(),
                }
            )
    except Exception as exc:
        errors.append(f"wikipedia:{type(exc).__name__}: {exc}")

    return tax_rows, cons_rows, profile_entries, manifest_rows, errors


def run_text_acquisition(
    root_dir: str | Path | None = None,
    shortlist: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Acquire, validate, and store structured source-attributed biodiversity text data."""
    pm = PathManager.from_root(root_dir)
    pm.ensure_core_dirs()
    text_dir = pm.datasets_dir / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    client = MetadataClient(cache_dir=pm.datasets_dir / "raw_metadata", min_delay_seconds=0.35, user_agent=USER_AGENT)
    target_species = shortlist or DEFAULT_SHORTLIST

    all_tax: list[dict[str, str]] = []
    all_hab: list[dict[str, str]] = []
    all_ver: list[dict[str, str]] = []
    all_cons: list[dict[str, str]] = []
    all_profiles: list[dict[str, Any]] = []
    all_manifest: list[dict[str, str]] = []
    errors_by_sp: dict[str, list[str]] = {}

    for sp in target_species:
        tax = validate_taxonomy(sp["scientific_name"], sp["kingdom"], sp["category"])
        if not tax.is_valid:
            continue
        sci = tax.scientific_name
        sp_errs: list[str] = []

        t_gbif, h_gbif, v_gbif, p_gbif, m_gbif, e_gbif = _fetch_gbif_text(client, sp)
        t_col, m_col, e_col = _fetch_col_taxonomy(client, sp)
        t_inat, c_inat, p_wiki, m_iw, e_iw = _fetch_inat_and_wikipedia_text(client, sp)

        all_tax.extend(t_gbif + t_col + t_inat)
        all_hab.extend(h_gbif)
        all_ver.extend(v_gbif)
        all_cons.extend(c_inat)
        all_profiles.extend(p_gbif + p_wiki)
        all_manifest.extend(m_gbif + m_col + m_iw)
        sp_errs.extend(e_gbif + e_col + e_iw)
        if sp_errs:
            errors_by_sp[sci] = sp_errs

    conflicts = _detect_taxonomy_conflicts(all_tax)

    # Deduplicate profiles by (species_id, dataset_source, record_id).
    seen_prof: set[str] = set()
    unique_profiles: list[dict[str, Any]] = []
    dup_profiles = 0
    for p in all_profiles:
        if p["record_id"] in seen_prof:
            dup_profiles += 1
            continue
        seen_prof.add(p["record_id"])
        unique_profiles.append(p)

    # Write structured outputs under datasets/text/.
    profiles_path = text_dir / "species_profiles.jsonl"
    with profiles_path.open("w", encoding="utf-8") as fh:
        for p in unique_profiles:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    tax_path = text_dir / "taxonomy.csv"
    with tax_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TAXONOMY_HEADERS)
        w.writeheader()
        w.writerows(all_tax)

    hab_path = text_dir / "habitats_and_distribution.csv"
    with hab_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HABITAT_DIST_HEADERS)
        w.writeheader()
        w.writerows(all_hab)

    ver_path = text_dir / "vernacular_and_synonyms.csv"
    with ver_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=VERNACULAR_SYN_HEADERS)
        w.writeheader()
        w.writerows(all_ver)

    cons_path = text_dir / "conservation_status.csv"
    with cons_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CONSERVATION_HEADERS)
        w.writeheader()
        w.writerows(all_cons)

    man_path = pm.metadata_dir / "phase3_text_manifest.csv"
    with man_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TEXT_MANIFEST_HEADERS)
        w.writeheader()
        w.writerows(all_manifest)

    # Build report counts.
    valid_manifest = [r for r in all_manifest if r["validation_status"] == "valid"]
    excluded_manifest = [r for r in all_manifest if r["validation_status"] == "excluded_licence"]
    by_source = Counter(r["dataset_source"] for r in valid_manifest)
    by_licence = Counter(r["licence_normalized"] for r in valid_manifest)
    by_info_cat = Counter(r["info_category"] for r in valid_manifest)
    profiles_by_sp = Counter(p["scientific_name"] for p in unique_profiles)
    dists_by_sp = Counter(h["scientific_name"] for h in all_hab)
    tax_by_sp = Counter(t["scientific_name_shortlist"] for t in all_tax)

    missing_descriptions = [
        sp["scientific_name"]
        for sp in target_species
        if profiles_by_sp.get(strip_author_citation(sp["scientific_name"]), 0) == 0
    ]

    report: dict[str, Any] = {
        "schema_version": "3.text.1",
        "generated_at_utc": _utc_now_iso(),
        "approved_licence_policy": sorted(APPROVED_LICENCES),
        "species_count": len(target_species),
        "total_manifest_records": len(all_manifest),
        "total_valid_records": len(valid_manifest),
        "total_excluded_licence_records": len(excluded_manifest),
        "duplicate_profiles_removed": dup_profiles,
        "species_profiles_count": len(unique_profiles),
        "taxonomy_rows_count": len(all_tax),
        "habitats_and_distribution_rows": len(all_hab),
        "vernacular_and_synonyms_rows": len(all_ver),
        "conservation_pointer_rows": len(all_cons),
        "taxonomy_conflicts_flagged": conflicts,
        "sources_valid": dict(by_source),
        "licences_valid": dict(by_licence),
        "info_categories_valid": dict(by_info_cat),
        "missing_descriptions_species": missing_descriptions,
        "per_species": {
            strip_author_citation(sp["scientific_name"]): {
                "taxonomy_sources": tax_by_sp.get(strip_author_citation(sp["scientific_name"]), 0),
                "descriptions": profiles_by_sp.get(strip_author_citation(sp["scientific_name"]), 0),
                "distributions": dists_by_sp.get(strip_author_citation(sp["scientific_name"]), 0),
            }
            for sp in target_species
        },
        "restricted_or_excluded_sources": {
            "IUCN_Red_List_API": "Requires API token; standard terms are non-commercial. Not queried.",
            "POWO": "No verified CC0/CC-BY/CC-BY-SA commercial-safe API. Not scraped.",
        },
        "errors_by_species": errors_by_sp,
    }

    json_path = pm.reports_dir / "phase3_text_acquisition_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 3 – Biodiversity Text Acquisition Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "## Summary",
        "",
        f"- **Species covered:** {report['species_count']}",
        f"- **Valid attributed manifest records:** **{report['total_valid_records']:,}** (excluded by licence check: {report['total_excluded_licence_records']:,})",
        f"- **Species profile descriptions (`species_profiles.jsonl`):** {report['species_profiles_count']:,}",
        f"- **Taxonomy records (`taxonomy.csv`):** {report['taxonomy_rows_count']:,}",
        f"- **Habitat/distribution rows (`habitats_and_distribution.csv`):** {report['habitats_and_distribution_rows']:,}",
        f"- **Vernacular/synonym rows (`vernacular_and_synonyms.csv`):** {report['vernacular_and_synonyms_rows']:,}",
        f"- **Conservation pointer rows (`conservation_status.csv`):** {report['conservation_pointer_rows']:,}",
        f"- **Taxonomy conflicts flagged (not silently resolved):** {len(conflicts)}",
        f"- **Sources (valid):** `{dict(by_source)}`",
        f"- **Licences (valid):** `{dict(by_licence)}`",
        "",
        "## Per-Species Coverage",
        "",
        "| Scientific Name | Taxonomy Sources | Approved Descriptions | Distributions |",
        "|---|---:|---:|---:|",
    ]
    for sci, info in report["per_species"].items():
        lines.append(
            f"| *{sci}* | {info['taxonomy_sources']} | {info['descriptions']} | {info['distributions']} |"
        )

    lines.extend(
        [
            "",
            "## Source Restrictions & Limitations",
            "",
            "- **IUCN Red List API:** Excluded — requires API token and non-commercial terms apply.",
            "- **POWO:** Excluded — no verified CC0/CC-BY/CC-BY-SA bulk/API access.",
            "- **GBIF Descriptions:** Per-description licences missing or disallowed are explicitly excluded in `phase3_text_manifest.csv`.",
        ]
    )
    if conflicts:
        lines.extend(["", "## Flagged Taxonomy Conflicts", ""])
        for sp_id, c_list in conflicts.items():
            lines.append(f"- `{sp_id}`: {'; '.join(c_list)}")

    md_path = pm.reports_dir / "phase3_text_acquisition_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_text_acquisition()
    print(
        f"Text acquisition complete: valid_records={rep['total_valid_records']}, "
        f"profiles={rep['species_profiles_count']}, "
        f"taxonomy_rows={rep['taxonomy_rows_count']}, "
        f"distributions={rep['habitats_and_distribution_rows']}, "
        f"conflicts={len(rep['taxonomy_conflicts_flagged'])}"
    )
