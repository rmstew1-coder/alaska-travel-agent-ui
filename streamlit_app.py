from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys
import uuid
from difflib import get_close_matches
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import streamlit as st
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "trip_config.yaml"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_ITINERARY_CACHE = OUTPUTS_DIR / "default_itinerary_cache.json"
DEFAULT_ITINERARY_CACHE_TTL = timedelta(days=30)
DEFAULT_ITINERARY_CACHE_VERSION = 1
PRECOMPUTED_DEFAULT_DIR = PROJECT_ROOT / "precomputed_default"
PRECOMPUTED_DEFAULT_MANIFEST = PRECOMPUTED_DEFAULT_DIR / "manifest.json"

os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from itinerary_config import (
    CURATED_LOCATIONS,
    build_agent_config,
    display_hub_name,
    normalize_excursion_ideas,
    normalize_place_selections,
    normalize_trip_config,
)
from AK_agent import alaska_agent, load_trip_config


def build_runtime_agent_config(
    base_config: dict[str, Any],
    land_dates: str,
    selected_places: list[Any],
    excursion_ideas: list[str],
    notes: str,
) -> dict[str, Any]:
    config = build_agent_config(
        base_config,
        land_dates,
        selected_places,
        excursion_ideas,
        notes,
        CURATED_LOCATIONS,
    )
    if not config["active_land_hubs"]:
        raise ValueError("Select at least one active land hub.")
    config["normalize_lodging_hub_names"] = True
    return config


def config_fingerprint(config: dict[str, Any]) -> str:
    payload = json.dumps(
        {"version": DEFAULT_ITINERARY_CACHE_VERSION, "config": config},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_default_itinerary_cache(fingerprint: str) -> dict[str, Any] | None:
    if not DEFAULT_ITINERARY_CACHE.is_file():
        return None
    try:
        cache_age = datetime.now(timezone.utc).timestamp() - DEFAULT_ITINERARY_CACHE.stat().st_mtime
        if cache_age > DEFAULT_ITINERARY_CACHE_TTL.total_seconds():
            return None
        cache = json.loads(DEFAULT_ITINERARY_CACHE.read_text(encoding="utf-8"))
        if not isinstance(cache, dict):
            raise ValueError("The saved itinerary cache has an invalid format.")
        if cache.get("fingerprint") != fingerprint:
            return None
        result = cache.get("result")
        required_fields = (
            "itinerary_html",
            "lodging_html",
            "excursions_html",
            "run_tag",
            "land_dates",
            "preferred_hubs",
            "active_locations",
            "traveler_changes",
            "active_excursion_ideas",
            "notes",
        )
        if not isinstance(result, dict) or not all(
            field in result for field in required_fields
        ):
            raise ValueError("The saved itinerary cache is incomplete.")
        for field in ("itinerary_html", "lodging_html", "excursions_html"):
            path = Path(result[field])
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            path = path.resolve()
            if not path.is_relative_to(OUTPUTS_DIR.resolve()) or not path.is_file():
                raise ValueError(f"The cached {field} report is missing or invalid.")
            result[field] = str(path)
        return result
    except (OSError, TypeError, ValueError) as exc:
        st.warning(f"Saved default itinerary cache could not be used: {exc}")
        return None


def save_default_itinerary_cache(
    fingerprint: str,
    result: dict[str, Any],
) -> None:
    temporary_path = DEFAULT_ITINERARY_CACHE.with_name(
        f"{DEFAULT_ITINERARY_CACHE.stem}.{uuid.uuid4().hex}.tmp"
    )
    try:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        cache = {
            "fingerprint": fingerprint,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "result": result,
        }
        temporary_path.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(DEFAULT_ITINERARY_CACHE)
    except (OSError, TypeError, ValueError) as exc:
        st.warning(f"Could not save the default itinerary cache: {exc}")


def load_precomputed_default_itinerary(
    fingerprint: str,
    default_config: dict[str, Any],
) -> dict[str, Any] | None:
    if not PRECOMPUTED_DEFAULT_MANIFEST.is_file():
        return None
    try:
        manifest = json.loads(
            PRECOMPUTED_DEFAULT_MANIFEST.read_text(encoding="utf-8")
        )
        if not isinstance(manifest, dict) or manifest.get("fingerprint") != fingerprint:
            return None
        report_files = manifest.get("reports")
        if not isinstance(report_files, dict):
            raise ValueError("The precomputed itinerary manifest is invalid.")

        report_paths: dict[str, str] = {}
        for field in ("itinerary_html", "lodging_html", "excursions_html"):
            filename = report_files.get(field)
            if not isinstance(filename, str) or not filename:
                raise ValueError(f"The precomputed {field} report is not configured.")
            path = (PRECOMPUTED_DEFAULT_DIR / filename).resolve()
            if not path.is_relative_to(PRECOMPUTED_DEFAULT_DIR.resolve()) or not path.is_file():
                raise ValueError(f"The precomputed {field} report is missing or invalid.")
            report_paths[field] = str(path)

        return {
            **report_paths,
            "run_tag": manifest.get("run_tag", "Precomputed default"),
            "land_dates": default_config["land_dates"],
            "preferred_hubs": copy.deepcopy(default_config["active_land_hubs"]),
            "active_locations": copy.deepcopy(
                default_config["active_excursion_locations"]
            ),
            "traveler_changes": copy.deepcopy(default_config["traveler_changes"]),
            "active_excursion_ideas": copy.deepcopy(
                default_config["excursions_config"]["activity_interests"]
            ),
            "notes": default_config["general_notes"],
        }
    except (OSError, TypeError, ValueError) as exc:
        st.warning(f"Precomputed default itinerary could not be used: {exc}")
        return None


def normalized_place_name(value: str) -> str:
    clean_name = display_hub_name(value)
    return "".join(character for character in clean_name.casefold() if character.isalnum())


def add_excursion_idea() -> None:
    idea = st.session_state.new_excursion_idea.strip()
    if not idea:
        st.session_state.excursion_idea_error = "Enter an excursion idea."
        return
    if any(
        existing.casefold() == idea.casefold()
        for existing in st.session_state.traveler_excursion_ideas
    ):
        st.session_state.excursion_idea_error = "That excursion idea has already been added."
        return

    st.session_state.traveler_excursion_ideas.append(idea)
    st.session_state.excursion_idea_error = ""
    st.session_state.new_excursion_idea = ""


def add_places(accept_suggested_custom: bool = False) -> None:
    st.session_state.place_error = ""
    st.session_state.place_feedback = ""
    options = st.session_state.get("place_option_lookup", {})
    selected_options = normalize_place_selections(
        st.session_state.get("place_selector", [])
    )
    typed_name = (
        st.session_state.get("place_suggestion", "")
        if accept_suggested_custom
        else st.session_state.get("new_place_name", "").strip()
    )
    candidates: list[tuple[str, bool]] = [
        (options.get(normalized_place_name(place), place), False)
        for place in selected_options
    ]

    if typed_name:
        if (
            len(typed_name) > 100
            or re.fullmatch(r"[\w][\w .,'’&()/\-]*", typed_name) is None
        ):
            st.session_state.place_error = (
                "Enter a place name using letters, numbers, spaces, or common place-name punctuation."
            )
            return
        typed_key = normalized_place_name(typed_name)
        canonical_name = options.get(typed_key)
        if canonical_name:
            candidates.append((canonical_name, False))
        else:
            suggestions = get_close_matches(
                typed_name,
                list(options.values()),
                n=1,
                cutoff=0.78,
            )
            if suggestions and not accept_suggested_custom:
                st.session_state.place_suggestion = typed_name
                st.session_state.place_error = (
                    f"'{typed_name}' is close to '{suggestions[0]}'. "
                    "Choose the suggested place, or explicitly add your text as a custom place."
                )
                return
            candidates.append((typed_name, True))

    if not candidates:
        st.session_state.place_error = "Choose or type a place before adding it."
        return

    active_places = st.session_state.traveler_places
    custom_places = st.session_state.traveler_custom_places
    active_keys = {normalized_place_name(place) for place in active_places}
    added_places = []
    added_custom_places = []
    for name, is_custom in candidates:
        key = normalized_place_name(name)
        if key in active_keys:
            continue
        active_places.append(name)
        active_keys.add(key)
        if is_custom:
            custom_places[key] = {
                "name": name,
                "type": "Land Hub",
                "phase": "Land Hub",
                "region": "Alaska",
            }
            added_custom_places.append(name)
        else:
            added_places.append(name)

    st.session_state.place_selector = []
    st.session_state.new_place_name = ""
    st.session_state.place_suggestion = ""
    if added_custom_places:
        st.session_state.place_feedback = (
            "Added custom place(s): "
            + ", ".join(added_custom_places)
            + ". The agent will research them as land hubs."
        )
    elif added_places:
        st.session_state.place_feedback = "Added: " + ", ".join(added_places)
    else:
        st.session_state.place_feedback = "Those places are already active."


def remove_place(index: int) -> None:
    place = st.session_state.traveler_places.pop(index)
    st.session_state.traveler_custom_places.pop(normalized_place_name(place), None)


def remove_excursion_idea(index: int) -> None:
    st.session_state.traveler_excursion_ideas.pop(index)


def render_report(path: str, report_name: str) -> None:
    report_path = Path(path)
    if not report_path.is_file():
        st.error(f"{report_name} report was not found: {report_path}")
        return

    document = report_path.read_text(encoding="utf-8")
    body_match = re.search(r"<body\b[^>]*>(.*?)</body\s*>", document, re.IGNORECASE | re.DOTALL)
    if body_match is None:
        st.error(f"{report_name} report does not contain an HTML body.")
        return

    body = re.sub(
        r"<div\s+class=['\"]nav-bar['\"]>.*?</div\s*>",
        "",
        body_match.group(1),
        count=1,
        flags=re.IGNORECASE | re.DOTALL,
    )
    st.html(
        """
        <style>
          .trip-report {
            color: #e6eaed;
            background: #151a1e;
            padding: 1rem;
            line-height: 1.65;
          }
          .trip-report .container {
            max-width: 100%;
            background: #1b242b;
            box-shadow: none;
          }
          .trip-report table {
            width: 100%;
            border-collapse: collapse;
            color: #e6eaed;
            background: #202a31;
          }
          .trip-report th, .trip-report td {
            border: 1px solid #cbd5e1;
            padding: 8px;
            text-align: left;
            vertical-align: top;
          }
          .trip-report th { background: #344d5b; color: #ffffff; }
          .trip-report td { background: #202a31; color: #e6eaed; }
          .trip-report tr:nth-child(even) td { background: #29343c; }
          .trip-report h1, .trip-report h2 { color: #d7e5ea; }
          .trip-report h3 {
            color: #e4edf0;
            background: #2c3941;
            border-left-color: #7595a2;
          }
          .trip-report .nav-bar { background: #253741; }
          .trip-report .nav-bar a { background: #405967; }
          .trip-report .nav-bar a:hover { background: #4d6c7d; }
          .trip-report a { color: #90c5db; }
        </style>
        """
        f'<div class="trip-report">{body}</div>'
    )


st.set_page_config(page_title="Alaska Trip Planner", page_icon="🧭", layout="wide")

if "base_config" not in st.session_state:
    try:
        base_config = normalize_trip_config(
            load_trip_config(str(CONFIG_PATH)),
            CURATED_LOCATIONS,
        )
        if not isinstance(base_config, dict):
            raise ValueError("The trip configuration must contain a YAML mapping.")
        st.session_state.base_config = base_config
    except (OSError, TypeError, yaml.YAMLError, ValueError) as exc:
        st.error(f"Could not load {CONFIG_PATH.name}: {exc}")
        st.stop()

try:
    base_config = normalize_trip_config(
        st.session_state.base_config,
        CURATED_LOCATIONS,
    )
except (TypeError, ValueError) as exc:
    st.error(f"Invalid trip configuration: {exc}")
    st.stop()
st.session_state.base_config = base_config
if "traveler_land_dates" not in st.session_state:
    st.session_state.traveler_land_dates = base_config["land_dates"]
notes_state_warning = ""
saved_notes = st.session_state.get(
    "traveler_general_notes", base_config.get("general_notes", "")
)
if isinstance(saved_notes, str):
    st.session_state.traveler_general_notes = saved_notes
else:
    notes_state_warning = "Reset invalid saved group notes; notes must be text."
    st.session_state.traveler_general_notes = ""
place_defaults = list(
    dict.fromkeys(
        [display_hub_name(hub) for hub in base_config.get("preferred_hubs", [])]
        + [
            location["name"]
            for location in base_config.get("excursions_config", {}).get("locations", [])
            if location.get("phase") == "Cruise Port"
        ]
    )
)
place_keys = {normalized_place_name(place) for place in place_defaults}
place_options = place_defaults + [
    place["name"]
    for place in CURATED_LOCATIONS
    if normalized_place_name(place["name"]) not in place_keys
]
place_option_keys = {normalized_place_name(place) for place in place_options}
place_option_lookup = {
    normalized_place_name(place): place for place in place_options
}
st.session_state.place_option_lookup = place_option_lookup
place_state_warning = ""
try:
    st.session_state.traveler_places = normalize_place_selections(
        st.session_state.get("traveler_places", place_defaults)
    )
except ValueError as exc:
    place_state_warning = f"Reset invalid saved place selections: {exc}"
    st.session_state.traveler_places = place_defaults

raw_custom_places = st.session_state.get("traveler_custom_places", {})
if not isinstance(raw_custom_places, dict):
    raw_custom_places = {}
custom_places = {}
for place in st.session_state.traveler_places:
    place_key = normalized_place_name(place)
    if place_key in place_option_keys:
        continue
    custom_place = raw_custom_places.get(place_key)
    if not isinstance(custom_place, dict) or not isinstance(
        custom_place.get("name"), str
    ):
        custom_place = {
            "name": place,
            "type": "Land Hub",
            "phase": "Land Hub",
            "region": "Alaska",
        }
    custom_places[place_key] = custom_place
st.session_state.traveler_custom_places = custom_places

try:
    selected_place_controls = normalize_place_selections(
        st.session_state.get("place_selector", [])
    )
    st.session_state.place_selector = [
        place
        for place in selected_place_controls
        if normalized_place_name(place) in place_option_keys
    ]
except ValueError:
    st.session_state.place_selector = []
if not isinstance(st.session_state.get("new_place_name", ""), str):
    st.session_state.new_place_name = ""
for state_key in ("place_feedback", "place_error"):
    if state_key not in st.session_state or not isinstance(
        st.session_state[state_key], str
    ):
        st.session_state[state_key] = ""
if "place_suggestion" not in st.session_state or not isinstance(
    st.session_state.place_suggestion, str
):
    st.session_state.place_suggestion = ""
try:
    st.session_state.traveler_excursion_ideas = normalize_excursion_ideas(
        st.session_state.get(
            "traveler_excursion_ideas",
            base_config.get("excursions_config", {}).get("activity_interests", []),
        )
    )
except ValueError as exc:
    st.error(f"Invalid saved excursion ideas: {exc}")
    st.stop()
for state_key, default in (
    ("new_excursion_idea", ""),
    ("excursion_idea_error", ""),
):
    if state_key not in st.session_state:
        st.session_state[state_key] = default

st.title("🧭 Alaska Trip Planner")
st.caption(
    "The default itinerary is preloaded. Update trip places or excursion interests, "
    "then generate a refreshed itinerary when needed."
)
if place_state_warning:
    st.warning(place_state_warning)
if notes_state_warning:
    st.warning(notes_state_warning)

with st.sidebar:
    st.header("Trip dates")
    land_dates = st.text_input("Land dates", key="traveler_land_dates")
    st.caption(f"Traveler count: {base_config.get('group_size', 'Not configured')} (locked)")
    st.header("Locations and hubs")
    for index, place in enumerate(st.session_state.traveler_places):
        place_col, remove_col = st.columns([5, 1])
        place_col.write(place)
        remove_col.button(
            "Remove",
            key=f"remove_place_{index}",
            on_click=remove_place,
            args=(index,),
        )
    selected_places = [
        st.session_state.traveler_custom_places.get(
            normalized_place_name(place),
            place,
        )
        for place in st.session_state.traveler_places
    ]
    st.caption("Added places inherit trip dates from the active itinerary; no per-place dates are entered.")
    st.multiselect(
        "Find curated places",
        options=place_options,
        key="place_selector",
        help=(
            "Type to filter the curated Alaska, cruise, rail, and road places, then add your selection."
        ),
    )
    st.text_input(
        "Or type a custom place",
        key="new_place_name",
        help="Custom places are added as land hubs and researched by the agent.",
    )
    st.button("Add place", on_click=add_places)
    if st.session_state.place_error:
        st.warning(st.session_state.place_error)
    if st.session_state.place_suggestion:
        st.button(
            f"Add '{st.session_state.place_suggestion}' as a custom place anyway",
            key="add_custom_place_anyway",
            on_click=add_places,
            args=(True,),
        )
    if st.session_state.place_feedback:
        st.info(st.session_state.place_feedback)

    st.header("Excursion ideas")
    for index, idea in enumerate(st.session_state.traveler_excursion_ideas):
        idea_col, remove_col = st.columns([5, 1])
        idea_col.write(idea)
        remove_col.button(
            "Remove",
            key=f"remove_idea_{index}",
            on_click=remove_excursion_idea,
            args=(index,),
        )
    with st.form("new_excursion_idea_form"):
        st.text_input("Add an excursion idea", key="new_excursion_idea", max_chars=200)
        st.form_submit_button("Add idea", on_click=add_excursion_idea)
    if st.session_state.excursion_idea_error:
        st.warning(st.session_state.excursion_idea_error)

    notes = st.text_area(
        "General group notes",
        key="traveler_general_notes",
        height=120,
    )
    generate = st.button("Generate Itinerary", type="primary", use_container_width=True)

default_agent_config = build_runtime_agent_config(
    base_config,
    base_config["land_dates"],
    place_defaults,
    base_config.get("excursions_config", {}).get("activity_interests", []),
    base_config.get("general_notes", ""),
)
default_config_fingerprint = config_fingerprint(default_agent_config)

if "last_result" not in st.session_state:
    initial_result = load_default_itinerary_cache(default_config_fingerprint)
    if initial_result is None:
        initial_result = load_precomputed_default_itinerary(
            default_config_fingerprint,
            default_agent_config,
        )
    if initial_result is not None:
        st.session_state.last_result = initial_result

if generate:
    if not land_dates.strip():
        st.error("Land dates cannot be blank.")
    else:
        st.session_state.pop("last_result", None)
        try:
            agent_config = build_runtime_agent_config(
                base_config,
                land_dates,
                selected_places,
                st.session_state.traveler_excursion_ideas,
                notes,
            )
            current_fingerprint = config_fingerprint(agent_config)
            with st.spinner("Researching options and generating the itinerary..."):
                result = alaska_agent.invoke({"config": agent_config})
            st.session_state.last_result = {
                "itinerary_html": result["itinerary_html"],
                "lodging_html": result["lodging_html"],
                "excursions_html": result["excursions_html"],
                "run_tag": result.get("run_tag", ""),
                "land_dates": land_dates,
                "preferred_hubs": agent_config["active_land_hubs"],
                "active_locations": copy.deepcopy(
                    agent_config["active_excursion_locations"]
                ),
                "traveler_changes": copy.deepcopy(agent_config["traveler_changes"]),
                "active_excursion_ideas": copy.deepcopy(
                    agent_config["excursions_config"]["activity_interests"]
                ),
                "notes": notes,
            }
            if current_fingerprint == default_config_fingerprint:
                save_default_itinerary_cache(
                    current_fingerprint,
                    st.session_state.last_result,
                )
            st.success("Itinerary generated.")
        except Exception as exc:
            st.error(f"Itinerary generation failed: {exc}")
            st.exception(exc)

itinerary_tab, lodging_tab, excursions_tab, additions_tab = st.tabs(
    ["Itinerary", "Lodging", "Excursions & Fishing", "Additions & Notes"]
)

with itinerary_tab:
    if "last_result" in st.session_state:
        render_report(st.session_state.last_result["itinerary_html"], "Itinerary")
    else:
        st.info("The saved default itinerary is unavailable. Click Generate Itinerary to build one.")

with lodging_tab:
    if "last_result" in st.session_state:
        render_report(st.session_state.last_result["lodging_html"], "Lodging")
    else:
        st.info("The saved default lodging report is unavailable. Click Generate Itinerary to build one.")

with excursions_tab:
    if "last_result" in st.session_state:
        render_report(st.session_state.last_result["excursions_html"], "Excursions & Fishing")
    else:
        st.info("The saved default excursion report is unavailable. Click Generate Itinerary to build one.")

with additions_tab:
    if "last_result" in st.session_state:
        generated_inputs = st.session_state.last_result
        if generated_inputs["run_tag"]:
            st.caption(f"Generated from run: {generated_inputs['run_tag']}")
        st.subheader(f"Land dates: {generated_inputs['land_dates']}")

        st.subheader("Active land hubs")
        if generated_inputs["preferred_hubs"]:
            for hub in generated_inputs["preferred_hubs"]:
                st.markdown(f"- {hub}")
        else:
            st.write("No active land hubs.")

        st.subheader("Active excursion locations")
        if generated_inputs["active_locations"]:
            for location in generated_inputs["active_locations"]:
                st.markdown(
                    f"- **{location['name']}** · {location.get('phase', '')}"
                )
        else:
            st.write("No active excursion locations.")

        changes = generated_inputs["traveler_changes"]
        st.subheader("Location changes")
        for change_label, change_key in (
            ("Added hubs", "added_hubs"),
            ("Removed hubs", "removed_hubs"),
            ("Added locations", "added_locations"),
            ("Removed locations", "removed_locations"),
        ):
            st.markdown(f"**{change_label}**")
            changes_for_key = changes[change_key]
            if changes_for_key:
                for change in changes_for_key:
                    name = change["name"] if isinstance(change, dict) else change
                    st.markdown(f"- {name}")
            else:
                st.write("None")

        st.subheader("Active excursion ideas")
        if generated_inputs["active_excursion_ideas"]:
            for idea in generated_inputs["active_excursion_ideas"]:
                st.markdown(f"- {idea}")
        else:
            st.write("No excursion ideas selected.")
        if changes["excursion_ideas"]:
            st.markdown("**Added ideas**")
            for idea in changes["excursion_ideas"]:
                st.markdown(f"- {idea}")
        if changes["removed_excursion_ideas"]:
            st.markdown("**Removed ideas**")
            for idea in changes["removed_excursion_ideas"]:
                st.markdown(f"- {idea}")

        if changes["group_notes"].strip():
            st.subheader("General group notes")
            st.write(changes["group_notes"])
    else:
        st.info("Your selected hubs and additions will appear here after generation.")
