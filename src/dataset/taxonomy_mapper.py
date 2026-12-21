"""Taxonomy validation, canonical scientific-name normalization, and folder mapping.

Design principles:
- Scientific names are the canonical species identity.
- Two common names are never assumed to refer to the same species.
- Unidentified / genus-only / invalid labels are flagged rather than merged into
  known species folders.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ANIMAL_CATEGORIES: frozenset[str] = frozenset(
    {
        "birds",
        "insects",
        "mammals",
        "aquatic",
        "reptiles",
        "amphibians",
        "other_animals",
    }
)

PLANT_CATEGORIES: frozenset[str] = frozenset(
    {
        "trees",
        "flowers",
        "shrubs",
        "herbs",
        "ferns",
        "other_plants",
    }
)

VALID_KINGDOMS: dict[str, frozenset[str]] = {
    "animals": ANIMAL_CATEGORIES,
    "plants": PLANT_CATEGORIES,
}

# Accept singular aliases in user YAML configs and normalize cleanly.
_KINGDOM_ALIASES: dict[str, str] = {
    "animal": "animals",
    "animals": "animals",
    "animalia": "animals",
    "plant": "plants",
    "plants": "plants",
    "plantae": "plants",
}

_CATEGORY_ALIASES: dict[str, str] = {
    "bird": "birds",
    "aves": "birds",
    "insect": "insects",
    "insecta": "insects",
    "mammal": "mammals",
    "mammalia": "mammals",
    "fish": "aquatic",
    "actinopterygii": "aquatic",
    "elasmobranchii": "aquatic",
    "chondrichthyes": "aquatic",
    "aquatic_animals": "aquatic",
    "reptile": "reptiles",
    "reptilia": "reptiles",
    "amphibian": "amphibians",
    "amphibia": "amphibians",
    "tree": "trees",
    "flower": "flowers",
    "shrub": "shrubs",
    "herb": "herbs",
    "fern": "ferns",
    "pteridophyta": "ferns",
}

# Tokens that explicitly denote unidentified or ambiguous entries.
_UNKNOWN_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "unknown",
        "unidentified",
        "unlabeled",
        "empty",
        "none",
        "null",
        "na",
        "n/a",
        "sp",
        "sp.",
        "spp",
        "spp.",
        "cf",
        "cf.",
        "aff",
        "aff.",
        "indet",
        "indet.",
    }
)

_BINOMIAL_RE = re.compile(
    r"^[A-Z][a-z]+(?:-[a-z]+)?\s+[a-z][a-z-]+(?:\s+(?:subsp\.|var\.|f\.|ssp\.)?\s*[a-z][a-z-]+)?$"
)
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class TaxonomyResult:
    """Result of validating and normalizing a taxonomic label."""

    is_valid: bool
    scientific_name: str
    species_id: str
    kingdom: str
    category: str
    status: str
    reason: str = ""


def normalize_kingdom(kingdom: str) -> str:
    """Normalize kingdom name to ``'animals'`` or ``'plants'``."""
    key = (kingdom or "").strip().lower()
    if key in _KINGDOM_ALIASES:
        return _KINGDOM_ALIASES[key]
    raise ValueError(
        f"Unsupported kingdom {kingdom!r}. Expected one of: {sorted(VALID_KINGDOMS)}."
    )


def normalize_category(kingdom: str, category: str) -> str:
    """Validate and normalize a biological category within a kingdom."""
    norm_kingdom = normalize_kingdom(kingdom)
    key = (category or "").strip().lower().replace(" ", "_")
    key = _CATEGORY_ALIASES.get(key, key)
    valid = VALID_KINGDOMS[norm_kingdom]
    if key not in valid:
        raise ValueError(
            f"Category {category!r} is not valid for kingdom {norm_kingdom!r}. "
            f"Valid categories: {sorted(valid)}."
        )
    return key


def strip_author_citation(raw_name: str) -> str:
    """Remove trailing taxonomic authority citations like ``L.`` or ``(Linnaeus, 1758)``.

    Keeps the binomial (and optional infraspecific rank + epithet).
    """
    cleaned = " ".join((raw_name or "").replace("_", " ").split())
    if not cleaned:
        return ""
    tokens = cleaned.split(" ")
    if len(tokens) < 2:
        return cleaned

    kept = [tokens[0].capitalize(), tokens[1].lower()]
    if len(tokens) >= 4 and tokens[2].lower() in {"subsp.", "ssp.", "var.", "f."}:
        if re.match(r"^[a-z][a-z-]+$", tokens[3]):
            kept.extend([tokens[2].lower(), tokens[3].lower()])
    return " ".join(kept)


def make_species_id(scientific_name: str) -> str:
    """Build a stable, Windows-safe lowercase snake_case folder ID from a scientific name.

    Example:
        >>> make_species_id("Pavo cristatus")
        'pavo_cristatus'
        >>> make_species_id("Hibiscus rosa-sinensis")
        'hibiscus_rosa_sinensis'
    """
    base = strip_author_citation(scientific_name).lower()
    slug = _SLUG_INVALID_RE.sub("_", base).strip("_")
    if not slug:
        raise ValueError(f"Cannot generate species_id from empty name: {scientific_name!r}")
    return slug


def is_valid_scientific_name(raw_name: str) -> tuple[bool, str, str]:
    """Check whether ``raw_name`` looks like a valid binomial/trinomial scientific name.

    Returns:
        Tuple ``(is_valid, normalized_name, reason)``.
    """
    if not raw_name or not raw_name.strip():
        return False, "", "missing_scientific_name"

    raw_lower = raw_name.strip().lower()
    if raw_lower in _UNKNOWN_TOKENS:
        return False, "", "unidentified_label"

    raw_tokens = raw_lower.replace("_", " ").split()
    if any(tok in {"sp", "sp.", "spp", "spp.", "cf", "cf.", "aff", "aff.", "unknown"} for tok in raw_tokens):
        return False, "", "ambiguous_or_incomplete_taxon"

    candidate = strip_author_citation(raw_name)
    tokens = candidate.split()
    if len(tokens) < 2:
        return False, candidate, "genus_or_single_token_only"

    if not _BINOMIAL_RE.match(candidate):
        return False, candidate, "invalid_binomial_format"

    return True, candidate, "ok"


def validate_taxonomy(
    scientific_name: str,
    kingdom: str,
    category: str,
) -> TaxonomyResult:
    """Validate kingdom, category, and scientific name together."""
    try:
        norm_kingdom = normalize_kingdom(kingdom)
    except ValueError as exc:
        return TaxonomyResult(
            is_valid=False,
            scientific_name="",
            species_id="",
            kingdom=kingdom or "",
            category=category or "",
            status="invalid_kingdom",
            reason=str(exc),
        )

    try:
        norm_category = normalize_category(norm_kingdom, category)
    except ValueError as exc:
        return TaxonomyResult(
            is_valid=False,
            scientific_name="",
            species_id="",
            kingdom=norm_kingdom,
            category=category or "",
            status="invalid_category",
            reason=str(exc),
        )

    ok, norm_name, reason = is_valid_scientific_name(scientific_name)
    if not ok:
        return TaxonomyResult(
            is_valid=False,
            scientific_name=norm_name,
            species_id="",
            kingdom=norm_kingdom,
            category=norm_category,
            status="invalid_scientific_name",
            reason=reason,
        )

    return TaxonomyResult(
        is_valid=True,
        scientific_name=norm_name,
        species_id=make_species_id(norm_name),
        kingdom=norm_kingdom,
        category=norm_category,
        status="valid",
        reason="ok",
    )


def infer_animal_category_from_class(class_name: str | None) -> str:
    """Best-effort mapping of taxonomic class to HACKHERE animal category."""
    if not class_name:
        return "other_animals"
    key = class_name.strip().lower()
    mapping = {
        "aves": "birds",
        "insecta": "insects",
        "mammalia": "mammals",
        "reptilia": "reptiles",
        "amphibia": "amphibians",
        "actinopterygii": "aquatic",
        "chondrichthyes": "aquatic",
        "elasmobranchii": "aquatic",
        "cephalopoda": "aquatic",
        "malacostraca": "aquatic",
        "anthozoa": "aquatic",
        "gastropoda": "other_animals",
        "arachnida": "other_animals",
    }
    return mapping.get(key, "other_animals")


def infer_plant_category_from_hint(hint: str | None) -> str:
    """Best-effort mapping of growth-form/class hint to HACKHERE plant category.

    Because botanical growth form (tree/shrub/herb/flower) is not uniquely implied
    by genus alone, unknown hints safely map to ``other_plants`` instead of guessing.
    """
    if not hint:
        return "other_plants"
    key = hint.strip().lower()
    if key in PLANT_CATEGORIES:
        return key
    if key in _CATEGORY_ALIASES and _CATEGORY_ALIASES[key] in PLANT_CATEGORIES:
        return _CATEGORY_ALIASES[key]
    if "fern" in key or "polypodiopsida" in key or "pterido" in key:
        return "ferns"
    if "tree" in key:
        return "trees"
    if "shrub" in key:
        return "shrubs"
    if "herb" in key:
        return "herbs"
    if "flower" in key:
        return "flowers"
    return "other_plants"
