from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any


CURATED_LOCATIONS = [
    {"name": "Anchorage", "type": "Land Hub", "phase": "Land Hub", "region": "Southcentral Alaska"},
    {"name": "Cooper Landing", "type": "Land Hub", "phase": "Land Hub", "region": "Kenai Peninsula"},
    {"name": "Denali National Park", "type": "Land Hub", "phase": "Land Hub", "region": "Interior Alaska"},
    {"name": "Fairbanks", "type": "Land Hub", "phase": "Land Hub", "region": "Interior Alaska"},
    {"name": "Girdwood", "type": "Land Hub", "phase": "Land Hub", "region": "Southcentral Alaska"},
    {"name": "Haines", "type": "Cruise Port", "phase": "Cruise Port", "region": "Southeast Alaska"},
    {"name": "Homer", "type": "Land Hub", "phase": "Land Hub", "region": "Kenai Peninsula"},
    {"name": "Hubbard Glacier", "type": "Cruise Scenic Area", "phase": "Cruise Port", "region": "Gulf of Alaska"},
    {"name": "Icy Strait Point", "type": "Cruise Port", "phase": "Cruise Port", "region": "Southeast Alaska"},
    {"name": "Juneau", "type": "Cruise Port", "phase": "Cruise Port", "region": "Southeast Alaska"},
    {"name": "Kenai", "type": "Land Hub", "phase": "Land Hub", "region": "Kenai Peninsula"},
    {"name": "Ketchikan", "type": "Cruise Port", "phase": "Cruise Port", "region": "Southeast Alaska"},
    {"name": "Seward", "type": "Land Hub", "phase": "Land Hub", "region": "Kenai Peninsula"},
    {"name": "Skagway", "type": "Cruise Port", "phase": "Cruise Port", "region": "Southeast Alaska"},
    {"name": "Sitka", "type": "Cruise Port", "phase": "Cruise Port", "region": "Southeast Alaska"},
    {"name": "Talkeetna", "type": "Land Hub", "phase": "Land Hub", "region": "Matanuska-Susitna Valley"},
    {"name": "Valdez", "type": "Land Hub", "phase": "Land Hub", "region": "Prince William Sound"},
    {"name": "Vancouver, BC", "type": "Cruise Port", "phase": "Cruise Port", "region": "British Columbia"},
    {"name": "Whittier", "type": "Cruise Port", "phase": "Cruise Port", "region": "Southcentral Alaska"},
    {"name": "White Pass & Yukon Route", "type": "Rail Destination", "phase": "Cruise Port", "region": "Skagway-Yukon corridor"},
    {"name": "Alaska Railroad - Denali Star route", "type": "Rail Destination", "phase": "Land Hub", "region": "Anchorage-Denali corridor"},
    {"name": "Glenn Highway corridor", "type": "Road Destination", "phase": "Land Hub", "region": "Southcentral Alaska"},
    {"name": "Seward Highway corridor", "type": "Road Destination", "phase": "Land Hub", "region": "Southcentral Alaska / Kenai Peninsula"},
    {"name": "Richardson Highway - Valdez corridor", "type": "Road Destination", "phase": "Land Hub", "region": "Interior Alaska / Prince William Sound"},
    {"name": "Glacier Bay National Park", "type": "Cruise Scenic Area", "phase": "Cruise Port", "region": "Southeast Alaska"},
    {"name": "Inside Passage", "type": "Cruise Scenic Area", "phase": "Cruise Port", "region": "Southeast Alaska"},
]


def _location_name(value: str | Mapping[str, Any]) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        name = value.get("name")
        if isinstance(name, str):
            return name.strip()
    raise TypeError("A location must be a string or a mapping with a string 'name'.")


def display_hub_name(value: str | Mapping[str, Any]) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", _location_name(value)).strip()


def _location_identity(value: str | Mapping[str, Any]) -> frozenset[str]:
    normalized = display_hub_name(value).casefold().replace(" via ", " ")
    return frozenset(re.findall(r"[a-z0-9]+", normalized))


def _as_items(value: Any, field_name: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, Mapping)):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return list(value)
    raise ValueError(f"{field_name} must be a string, mapping, or sequence.")


def _normalize_text_items(value: Any, field_name: str) -> list[str]:
    items = _as_items(value, field_name)
    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, Mapping):
            text = next(
                (
                    candidate.strip()
                    for key in ("idea", "title", "name", "text")
                    if isinstance((candidate := item.get(key)), str)
                ),
                "",
            )
            if not text:
                raise ValueError(
                    f"Each {field_name} mapping must contain a string "
                    "'idea', 'title', 'name', or 'text'."
                )
        else:
            raise ValueError(f"Each {field_name} item must be a string or mapping.")
        if text and text.casefold() not in seen:
            normalized.append(text)
            seen.add(text.casefold())
    return normalized


def normalize_place_selections(value: Any) -> list[str]:
    return _normalize_text_items(value, "selected places")


def normalize_excursion_ideas(value: Any) -> list[str]:
    return _normalize_text_items(value, "excursion ideas")


def _normalize_location_record(
    value: Any,
    curated_by_identity: dict[frozenset[str], dict[str, Any]],
    land_dates: str,
    cruise_dates: str,
) -> dict[str, Any]:
    if isinstance(value, str):
        source: dict[str, Any] = {"name": value}
    elif isinstance(value, Mapping):
        source = dict(value)
    else:
        raise ValueError("Each excursion location must be a string or mapping.")

    try:
        name = _location_name(source)
    except TypeError as exc:
        raise ValueError(
            "Each excursion location needs a string name."
        ) from exc
    if not name:
        raise ValueError("Excursion location names cannot be blank.")
    curated = curated_by_identity.get(_location_identity(name), {})
    phase = source.get("phase")
    if not isinstance(phase, str) or phase not in {"Cruise Port", "Land Hub"}:
        phase = curated.get("phase", "Land Hub")
    canonical_name = curated.get("name", name)
    location = {
        **source,
        "name": canonical_name,
        "phase": phase,
        "type": (
            source.get("type")
            if isinstance(source.get("type"), str) and source["type"].strip()
            else curated.get("type", phase)
        ),
        "region": (
            source.get("region")
            if isinstance(source.get("region"), str) and source["region"].strip()
            else curated.get("region", "Alaska")
        ),
        "date_window": (
            source.get("date_window")
            if isinstance(source.get("date_window"), str) and source["date_window"].strip()
            else cruise_dates if phase == "Cruise Port" else land_dates
        ),
        "traveler_added": source.get("traveler_added", False)
        if isinstance(source.get("traveler_added", False), bool)
        else False,
    }
    return location


def normalize_trip_config(
    base_config: Mapping[str, Any],
    curated_locations: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    if not isinstance(base_config, Mapping):
        raise ValueError("The trip configuration must be a mapping.")
    config = copy.deepcopy(dict(base_config))
    curated_by_identity: dict[frozenset[str], dict[str, Any]] = {}
    catalog = CURATED_LOCATIONS if curated_locations is None else curated_locations
    for place in catalog:
        if not isinstance(place, Mapping) or not isinstance(place.get("name"), str):
            continue
        curated_by_identity[_location_identity(place["name"])] = dict(place)

    raw_hubs = config.get("active_land_hubs")
    if raw_hubs is None:
        raw_hubs = config.get("preferred_hubs", [])
    hubs = _normalize_text_items(raw_hubs, "preferred hubs")
    config["preferred_hubs"] = hubs
    config["active_land_hubs"] = hubs.copy()

    raw_excursions = config.get("excursions_config", {})
    if not isinstance(raw_excursions, Mapping):
        raise ValueError("excursions_config must be a mapping.")
    excursions_config = copy.deepcopy(dict(raw_excursions))
    land_dates = config.get("land_dates")
    cruise_dates = config.get("cruise_dates")
    land_dates = land_dates if isinstance(land_dates, str) else ""
    cruise_dates = cruise_dates if isinstance(cruise_dates, str) else ""
    config["land_dates"] = land_dates
    config["cruise_dates"] = cruise_dates
    raw_locations = excursions_config.get(
        "locations", config.get("active_excursion_locations", [])
    )
    excursions_config["locations"] = [
        _normalize_location_record(
            location,
            curated_by_identity,
            land_dates,
            cruise_dates,
        )
        for location in _as_items(raw_locations, "excursion locations")
    ]
    excursions_config["activity_interests"] = _normalize_text_items(
        excursions_config.get("activity_interests", []),
        "activity interests",
    )
    if "options_per_port_or_hub" not in excursions_config:
        if excursions_config["locations"]:
            raise ValueError(
                "excursions_config.options_per_port_or_hub is required when locations are active."
            )
        excursions_config["options_per_port_or_hub"] = 0
    config["excursions_config"] = excursions_config
    config["active_excursion_locations"] = copy.deepcopy(
        excursions_config["locations"]
    )
    config["traveler_added_excursion_ideas"] = _normalize_text_items(
        config.get("traveler_added_excursion_ideas", []),
        "traveler-added excursion ideas",
    )
    config["must_haves"] = _normalize_text_items(
        config.get("must_haves", []),
        "must-haves",
    )
    changes = config.get("traveler_changes", {})
    config["traveler_changes"] = (
        copy.deepcopy(dict(changes)) if isinstance(changes, Mapping) else {}
    )
    general_notes = config.get("general_notes", "")
    if not isinstance(general_notes, str):
        raise ValueError("general_notes must be a string when provided.")
    config["general_notes"] = general_notes
    return config


def _unique_locations(locations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[frozenset[str]] = set()
    for location in locations:
        identity = _location_identity(str(location["name"]))
        if identity and identity not in seen:
            unique.append(location)
            seen.add(identity)
    return unique


def build_agent_config(
    base_config: dict[str, Any],
    land_dates: str,
    selected_places: list[str | Mapping[str, Any]],
    excursion_ideas: list[str],
    notes: str,
    curated_locations: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    curated_locations = (
        CURATED_LOCATIONS if curated_locations is None else curated_locations
    )
    config = normalize_trip_config(base_config, curated_locations)
    if not isinstance(land_dates, str):
        raise ValueError("Land dates must be a string.")
    selected_place_values = _as_items(selected_places, "selected places")
    excursion_ideas = normalize_excursion_ideas(excursion_ideas)
    if notes is None:
        notes = ""
    if not isinstance(notes, str):
        raise ValueError("Group notes must be a string.")
    original_locations = config["excursions_config"]["locations"]
    original_land_locations = [
        location
        for location in original_locations
        if location.get("phase") != "Cruise Port"
    ]
    original_cruise_locations = [
        location
        for location in original_locations
        if location.get("phase") == "Cruise Port"
    ]
    original_hubs = config.get("preferred_hubs", [])
    original_hub_identities = {_location_identity(hub) for hub in original_hubs}
    original_cruise_identities = {
        _location_identity(str(location["name"]))
        for location in original_cruise_locations
    }
    raw_curated_by_identity = {
        _location_identity(str(place["name"])): dict(place)
        for place in curated_locations or []
        if isinstance(place, Mapping) and isinstance(place.get("name"), str)
    }
    curated_by_identity = {
        identity: _normalize_location_record(
            place,
            raw_curated_by_identity,
            land_dates,
            config.get("cruise_dates", ""),
        )
        for identity, place in raw_curated_by_identity.items()
    }
    normalized_selections: list[dict[str, Any]] = []
    mapping_selection_identities: set[frozenset[str]] = set()
    for selected in selected_place_values:
        try:
            selected_name = _location_name(selected)
        except TypeError as exc:
            raise ValueError(
                "Each selected place must be a string or mapping with a string name."
            ) from exc
        if not selected_name:
            raise ValueError("Selected place names cannot be blank.")
        identity = _location_identity(selected_name)
        place = curated_by_identity.get(identity)
        if place:
            normalized_selections.append(copy.deepcopy(place))
        elif isinstance(selected, Mapping):
            normalized_selections.append({**selected, "name": _location_name(selected)})
            mapping_selection_identities.add(identity)
        else:
            normalized_selections.append({"name": _location_name(selected)})
    selected_identities = {
        _location_identity(place) for place in normalized_selections
    }
    selected_by_identity = {
        _location_identity(place): place for place in normalized_selections
    }

    active_hubs: list[str] = []
    for selected in normalized_selections:
        identity = _location_identity(selected)
        if identity in original_hub_identities:
            configured_hub = next(
                hub for hub in original_hubs
                if _location_identity(hub) == identity
            )
            active_hubs.append(display_hub_name(configured_hub))
        elif identity in curated_by_identity:
            place = curated_by_identity[identity]
            if place.get("phase") != "Cruise Port":
                active_hubs.append(place["name"])
        elif (
            identity in mapping_selection_identities
            and selected.get("phase", "Land Hub") != "Cruise Port"
        ):
            active_hubs.append(selected["name"])
    active_hubs = list(dict.fromkeys(active_hubs))
    active_hub_identities = {_location_identity(hub) for hub in active_hubs}

    active_land_locations: list[dict[str, Any]] = []
    for hub in active_hubs:
        identity = _location_identity(hub)
        configured = next(
            (
                location
                for location in original_land_locations
                if _location_identity(str(location["name"])) == identity
            ),
            None,
        )
        if configured:
            active_location = copy.deepcopy(configured)
        else:
            place = curated_by_identity.get(
                identity, selected_by_identity.get(identity, {})
            )
            active_location = {
                "name": hub,
                "phase": "Land Hub",
                "type": place.get("type", "Land Hub"),
                "region": place.get("region", "Alaska"),
                "date_window": land_dates,
                "traveler_added": True,
            }
        active_land_locations.append(active_location)

    active_cruise_locations = [
        copy.deepcopy(location)
        for location in original_cruise_locations
        if _location_identity(str(location["name"])) in selected_identities
    ]
    active_cruise_locations.extend(
        {
            "name": place["name"],
            "phase": place["phase"],
            "type": place["type"],
            "region": place["region"],
            "date_window": config["cruise_dates"],
            "traveler_added": True,
        }
        for identity, place in curated_by_identity.items()
        if identity in selected_identities
        and identity not in original_cruise_identities
        and place.get("phase") == "Cruise Port"
    )
    active_cruise_locations.extend(
        {
            "name": place["name"],
            "phase": place.get("phase", "Cruise Port"),
            "type": place.get("type", "Cruise Port"),
            "region": place.get("region", "Alaska"),
            "date_window": config["cruise_dates"],
            "traveler_added": True,
        }
        for identity, place in selected_by_identity.items()
        if identity not in original_cruise_identities
        and identity not in curated_by_identity
        and place.get("phase") == "Cruise Port"
    )
    active_locations = _unique_locations(
        active_cruise_locations + active_land_locations
    )
    active_location_identities = {
        _location_identity(str(location["name"])) for location in active_locations
    }

    added_hubs = [
        hub for hub in active_hubs
        if _location_identity(hub) not in original_hub_identities
    ]
    removed_hubs = [
        display_hub_name(hub) for hub in original_hubs
        if _location_identity(hub) not in active_hub_identities
    ]
    added_locations = [
        location for location in active_locations if location.get("traveler_added")
    ]
    removed_locations = [
        {
            "name": str(location["name"]),
            "phase": str(location.get("phase", "Land Hub")),
        }
        for location in original_locations
        if _location_identity(str(location["name"])) not in active_location_identities
    ]
    active_ideas = list(dict.fromkeys(idea.strip() for idea in excursion_ideas if idea.strip()))
    original_ideas = config["excursions_config"]["activity_interests"]
    original_idea_lookup = {idea.casefold() for idea in original_ideas}
    active_idea_lookup = {idea.casefold() for idea in active_ideas}
    added_ideas = [
        idea for idea in active_ideas if idea.casefold() not in original_idea_lookup
    ]
    removed_ideas = [
        idea for idea in original_ideas if idea.casefold() not in active_idea_lookup
    ]

    config["land_dates"] = land_dates
    config["preferred_hubs"] = active_hubs
    config["active_land_hubs"] = active_hubs
    config["active_excursion_locations"] = copy.deepcopy(active_locations)
    config["inactive_land_location_names"] = [
        item["name"] for item in removed_locations if item["phase"] != "Cruise Port"
    ]
    config["excursions_config"]["locations"] = active_locations
    config["excursions_config"]["activity_interests"] = active_ideas
    config["traveler_added_excursion_ideas"] = added_ideas
    config["traveler_general_notes"] = notes.strip()
    config["traveler_changes"] = {
        "added_hubs": added_hubs,
        "removed_hubs": removed_hubs,
        "added_locations": [
            {"name": str(location["name"]), "phase": str(location.get("phase", ""))}
            for location in added_locations
        ],
        "removed_locations": removed_locations,
        "excursion_ideas": added_ideas,
        "removed_excursion_ideas": removed_ideas,
        "active_excursion_ideas": active_ideas,
        "group_notes": notes.strip(),
    }
    config["must_haves"] = [
        item
        for item in config.get("must_haves", [])
        if "primary route:" not in item.casefold()
    ]
    return config
