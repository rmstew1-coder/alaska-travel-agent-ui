import os
import re
import time
import sys
import yaml
import shutil
import webbrowser
import markdown
import pandas as pd
from collections import Counter
from datetime import date, datetime, timedelta
from html import escape, unescape
from typing import TypedDict, List, Dict, Any, Iterable
from urllib.parse import urlsplit, urlunsplit
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator
from langchain_google_genai import ChatGoogleGenerativeAI
from ddgs import DDGS
from langgraph.graph import StateGraph, END
from itinerary_config import normalize_trip_config

load_dotenv()

CURATED_BOOKING_SOURCES = [
    ("Ketchikan - Taquan Air Misty Fjords Flightseeing", "https://taquanair.com/tours/misty-fjords-flightseeing/"),
    ("Juneau - Juneau Whale Watch reservations", "https://www.juneauwhalewatch.com/book-a-tour/"),
    ("Juneau - Juneau Tours reservations", "https://www.juneautours.com/book-a-tour/"),
    ("Skagway - White Pass & Yukon Route excursions", "https://wpyr.com/excursions/"),
    ("Skagway - White Pass Summit booking", "https://wpyr.com/excursions/product/summit-excursion/"),
    ("Skagway - White Pass Steam Summit booking", "https://wpyr.com/excursions/product/steam-summit-loop-excursion/"),
    ("Icy Strait Point - official excursion listings", "https://icystraitpoint.com/excursion/"),
    ("Seward - Fish Seward Alaska 6-pack charters", "https://fishsewardalaska.com/"),
    ("Seward - Fish Seward Alaska online reservations", "https://fareharbor.com/embeds/book/fishsewardalaska/?full-items=yes"),
    ("Denali - NPS transit bus information", "https://www.nps.gov/dena/planyourvisit/shuttles.htm"),
    ("Denali - Reserve Denali transit reservations", "https://reservedenali.ahlsmsworld.com/ReserveDenali/Plan-Your-Trip/"),
    ("Girdwood - Alaska Wildlife Conservation Center tours", "https://alaskawildlife.org/education/tours/"),
    ("Anchorage - Anchorage Trolley one-hour tour", "https://anchoragetrolley.com/tours/one-hour-tour/"),
    ("Anchorage - Alaska Native Heritage Center tickets", "https://www.alaskanative.net/ticket-order/"),
    ("Anchorage - Anchorage Museum admission tickets", "https://ancm.ticketapp.org/portal/pages/tickets"),
    ("Alaska Railroad - official reservations and rail tours", "https://www.alaskarailroad.com/"),
]

CURATED_LODGING_SOURCES = {
    "harbor 360 hotel": "https://harbor360hotel.com/",
    "harbor 360 hotel seward": "https://harbor360hotel.com/",
    "hotel seward": "https://hotelsewardalaska.com/",
    "breeze inn": "https://breezeinn.com/",
    "resurrection lodge on the bay": "https://resurrectionlodge.com/",
    "denali princess wilderness lodge": "https://www.princesslodges.com/denali-princess-wilderness-lodge-fact-sheet-9/",
    "denali park village": "https://www.denaliparkvillage.com/",
    "hotel captain cook": "https://captaincook.com/",
    "the hotel captain cook": "https://captaincook.com/",
    "anchorage marriott downtown": "https://www.marriott.com/en-us/hotels/ancdt-anchorage-marriott-downtown/overview/",
    "historic anchorage hotel": "https://www.historicanchoragehotel.com/",
}


def normalize_https_url(value: str | None) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urlsplit(unescape(value.strip()))
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme.casefold() != "https"
        or not hostname
        or parsed.username
        or parsed.password
    ):
        return None

    normalized_host = hostname.casefold()
    if ":" in normalized_host and not normalized_host.startswith("["):
        normalized_host = f"[{normalized_host}]"
    if port and port != 443:
        normalized_host = f"{normalized_host}:{port}"
    normalized_path = parsed.path.rstrip("/")
    return urlunsplit(
        ("https", normalized_host, normalized_path, parsed.query, "")
    )


def match_verified_https_url(
    candidate: str | None,
    verified_urls: Iterable[str],
) -> str | None:
    candidate_key = normalize_https_url(candidate)
    if candidate_key is None:
        return None
    for verified_url in verified_urls:
        if normalize_https_url(verified_url) == candidate_key:
            return verified_url.strip()
    return None


def load_trip_config(config_path: str = "trip_config.yaml") -> Dict[str, Any]:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return normalize_trip_config(config)

class FlightOption(BaseModel):
    origin_airport: str
    routing_summary: str
    estimated_per_person_usd: float
    pros_and_cons: str

class TransitLegDetail(BaseModel):
    day_and_date: str = Field(description="Exact date (e.g., 'Mon, May 31, 2027')")
    transport_mode: str = Field(description="'Flight', 'Cruise', 'Motorcoach', 'Rental Minivan', 'Alaska Railroad', or 'Park Bus'")
    coming_from: str = Field(description="Exact starting point for this trip leg")
    going_to: str = Field(description="Exact destination for this trip leg")
    leg_miles: int = Field(description="Exact distance in miles FOR THIS SPECIFIC LEG ONLY (0 for flights/cruise)")
    travel_duration: str = Field(description="Exact transit duration (e.g., '2 hrs 45 mins driving' or '8 hrs 15 mins on train')")
    schedule_window: str = Field(description="Departure and arrival times (e.g., 'Departs 8:20 AM -> Arrives 4:35 PM' or 'Flexible self-drive')")
    rental_car_status: str = Field(description="Current rental-car state for this leg, including pickup, active rental day, drop-off, or no car")
    key_logistics_note: str = Field(description="One concise operational note (e.g., 'Whittier tunnel opens on the half-hour', 'Checked bags handled by rail')")

class DeepLodgingOption(BaseModel):
    hub_city: str
    nights_in_hub: int
    property_name: str
    category: str
    room_setup_for_5: str
    est_nightly_group_usd: float
    est_hub_stay_total_usd: float
    location_and_transit: str
    pros: List[str]
    cons_and_booking_tips: str
    is_top_advisor_pick: bool

class DetailedExcursionOption(BaseModel):
    location_name: str
    phase: str
    activity_date: date = Field(description="Primary planned date for this activity, as a calendar date in 2027")
    date_window: str
    excursion_title: str
    booking_channel: str
    operator_examples: str
    booking_url: str | None = Field(
        default=None,
        description=(
            "HTTPS booking URL copied exactly from the verified URL inventory, "
            "or null when no relevant verified URL was found"
        ),
    )
    booking_details: str = Field(description="Specific steps for booking, including which operator or site to use, reservation timing, and relevant policies")
    duration_and_activity_level: str
    est_per_person_usd: float
    est_group_total_usd: float
    pros: List[str]
    cons_and_logistics: str
    is_top_advisor_pick: bool

class ItinerarySegment(BaseModel):
    segment_order: int
    phase: str
    date_span: str
    nights: int
    headline: str
    lodging_or_ship: str
    transport_summary: str
    detailed_narrative: str
    key_highlights: List[str]
    group_land_cost_usd: float

class DailyItineraryOverview(BaseModel):
    trip_date: date
    phase: str
    location: str
    daily_plan: str
    overnight: str

class FullAlaskaPlan(BaseModel):
    trip_title: str
    executive_overview: str
    daily_overview: List[DailyItineraryOverview]
    total_van_rental_days: int
    total_trip_driving_miles: int = Field(description="Total self-driven miles for the entire land portion")
    total_trip_rail_miles: int = Field(description="Total train miles for the entire land portion")
    group_size: int
    total_land_budget_cap: float
    land_grand_total_usd: float = Field(default=0.0)
    per_person_land_cost_usd: float = Field(default=0.0)
    flight_comparison: List[FlightOption]
    step_by_step_transit_log: List[TransitLegDetail] = Field(description="Every single transit leg across the full trip with explicit Coming From, Going To, Leg Miles, Duration, and Schedule")
    deep_lodging_guide: List[DeepLodgingOption]
    deep_excursions_guide: List[DetailedExcursionOption]
    logistics_warnings: List[str] = Field(default_factory=list)
    segments: List[ItinerarySegment]

    @model_validator(mode="after")
    def validate_totals(self):
        self.land_grand_total_usd = round(sum(s.group_land_cost_usd for s in self.segments), 2)
        self.per_person_land_cost_usd = round(self.land_grand_total_usd / max(self.group_size, 1), 2)
        return self


def ground_plan_booking_urls(
    plan: FullAlaskaPlan,
    verified_urls: Iterable[str],
) -> list[str]:
    warnings = []
    for excursion in plan.deep_excursions_guide:
        if not excursion.booking_url:
            continue
        matched_url = match_verified_https_url(excursion.booking_url, verified_urls)
        if matched_url is None:
            warnings.append(
                f"Removed an unverified booking URL for {excursion.location_name} "
                f"({excursion.excursion_title}); no direct link is shown."
            )
            excursion.booking_url = None
        else:
            excursion.booking_url = matched_url
    return warnings


class PlannerState(TypedDict):
    config: Dict[str, Any]
    research_context: str
    verified_booking_urls: List[str]
    plan_data: dict
    itinerary_html: str
    transit_html: str
    lodging_html: str
    excursions_html: str
    xlsx_path: str

primary_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.15, max_retries=1, timeout=240).with_structured_output(FullAlaskaPlan)
fallback_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.15, max_retries=1, timeout=240).with_structured_output(FullAlaskaPlan)
resilient_planner_llm = primary_llm.with_fallbacks([fallback_llm])

def research_node(state: PlannerState) -> dict:
    print("🔍 Researching active Alaska stops, transit, lodging & excursions...")
    queries = [
        ("Avis Alaska Whittier cruise terminal rental pickup Anchorage drop-off logistics", False),
    ]
    config = normalize_trip_config(state["config"])
    active_locations = config["excursions_config"]["locations"]
    active_land_hubs = config["active_land_hubs"]
    for location in active_locations:
        name = location["name"]
        region = location.get("region", "")
        place_type = location.get("type", location.get("phase", ""))
        queries.append(
            (
                f"official {name} {region} {place_type} Alaska excursion tour booking",
                True,
            )
        )
        if location.get("phase") != "Cruise Port":
            queries.extend(
                [
                    (f"{name} Alaska lodging hotels cabins group booking", False),
                    (f"{name} Alaska transportation transit route schedule", False),
                ]
            )
    if any("denali" in hub.casefold() or "rail" in hub.casefold() for hub in active_land_hubs):
        queries.append(("Alaska Railroad Denali Star official timetable booking", True))
    for idea in config.get("traveler_added_excursion_ideas", []):
        queries.append((f"official Alaska operator booking {idea} excursion", True))

    notes = []
    research_errors = []
    booking_urls = []
    with DDGS() as ddgs:
        for q, is_booking_query in queries:
            try:
                for r in ddgs.text(q, max_results=5):
                    url = (r.get("href") or r.get("url") or r.get("link") or "").strip()
                    normalized_url = normalize_https_url(url)
                    if normalized_url is None:
                        continue
                    parsed_url = urlsplit(url)
                    hostname = (parsed_url.hostname or "").casefold()
                    if hostname == "bing.com" or hostname.endswith(
                        (".bing.com", ".doubleclick.net")
                    ):
                        continue
                    notes.append(f"[{q}] {r.get('title')} ({url}): {r.get('body')}")
                    if is_booking_query:
                        booking_urls.append(url)
                time.sleep(0.8)
            except Exception as exc:
                research_errors.append(
                    f"Research query failed for {q!r}: {type(exc).__name__}: {exc}"
                )
    notes.extend(research_errors)
    active_place_text = " ".join(
        [
            *active_land_hubs,
            *(location["name"] for location in active_locations),
        ]
    ).casefold()
    for label, url in CURATED_BOOKING_SOURCES:
        source_area = label.split(" - ", 1)[0].casefold()
        if source_area == "alaska railroad":
            is_relevant = any(
                "denali" in hub.casefold() or "rail" in hub.casefold()
                for hub in active_land_hubs
            )
        else:
            is_relevant = source_area in active_place_text
        if is_relevant:
            notes.append(f"[Verified booking source] {label}: {url}")
            booking_urls.append(url)
    unique_booking_urls = list(dict.fromkeys(booking_urls))
    notes.append(
        "VERIFIED HTTPS BOOKING URL INVENTORY:\n"
        + (
            "\n".join(f"- {url}" for url in unique_booking_urls)
            if unique_booking_urls
            else "- No verified booking URLs were returned for this run."
        )
    )
    return {
        "research_context": "\n".join(notes) or "No web research results were available.",
        "verified_booking_urls": unique_booking_urls,
    }


def _hub_label_key(label: str) -> str:
    without_via = re.sub(r"\bvia\b", " ", label.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", without_via))


def _canonicalize_lodging_hub_labels(
    lodging_options: list[DeepLodgingOption],
    active_hubs: list[str],
) -> None:
    active_by_key: dict[str, list[str]] = {}
    for hub in active_hubs:
        key = _hub_label_key(hub)
        if key:
            active_by_key.setdefault(key, []).append(hub)

    for option in lodging_options:
        key = _hub_label_key(option.hub_city)
        matches = active_by_key.get(key, []) if key else []
        if len(matches) == 1:
            option.hub_city = matches[0]


def _lodging_property_link(property_name: str) -> str:
    property_key = " ".join(re.findall(r"[a-z0-9]+", property_name.casefold()))
    url = CURATED_LODGING_SOURCES.get(property_key)
    if not url:
        return escape(property_name, quote=False)
    return (
        f"<a href='{escape(url, quote=True)}' target='_blank' "
        f"rel='noopener noreferrer'>{escape(property_name, quote=False)}</a>"
    )


def _format_lodging_dates(daily_overview: list[dict], hub_city: str) -> str:
    hub_key = _hub_label_key(hub_city)
    stay_dates = []
    for day in daily_overview:
        overnight = str(day.get("overnight", ""))
        overnight_city = re.split(r"\s+[—–-]\s+", overnight, maxsplit=1)[0]
        overnight_key = _hub_label_key(overnight_city)
        if not (
            overnight_key == hub_key
            or hub_key.startswith(f"{overnight_key} ")
            or overnight_key.startswith(f"{hub_key} ")
        ):
            continue
        try:
            stay_dates.append(date.fromisoformat(str(day["trip_date"])))
        except (KeyError, TypeError, ValueError):
            continue

    if not stay_dates:
        return ""

    stay_dates = sorted(set(stay_dates))
    ranges = []
    range_start = range_end = stay_dates[0]
    for current in stay_dates[1:]:
        if current == range_end + timedelta(days=1):
            range_end = current
            continue
        ranges.append(_format_date_range(range_start, range_end))
        range_start = range_end = current
    ranges.append(_format_date_range(range_start, range_end))
    return " and ".join(ranges)


def _format_date_range(start: date, end: date) -> str:
    if start == end:
        return f"{start.strftime('%B')} {start.day}"
    if start.year == end.year and start.month == end.month:
        return f"{start.strftime('%B')} {start.day}–{end.day}"
    return f"{start.strftime('%B')} {start.day}–{end.strftime('%B')} {end.day}"


def planner_node(state: PlannerState) -> dict:
    cfg = normalize_trip_config(state["config"])
    l_cfg = cfg["lodging_config"]
    e_cfg = cfg["excursions_config"]
    active_land_hubs = cfg["active_land_hubs"]
    if not active_land_hubs:
        raise ValueError("At least one active land hub is required to generate the itinerary.")

    def format_required_location(stop: dict) -> str:
        details = [stop["phase"]]
        if stop.get("type"):
            details.append(f"type: {stop['type']}")
        if stop.get("region"):
            details.append(f"region: {stop['region']}")
        details.append(f"date window: {stop['date_window']}")
        return (
            f"- {stop['name']} ({'; '.join(details)}): "
            f"exactly {e_cfg['options_per_port_or_hub']} options"
        )

    required_excursion_locations = "\n".join(
        format_required_location(stop) for stop in e_cfg["locations"]
    )
    required_lodging_hubs = "\n".join(
        f"- Exact hub_city `{hub}`: exactly {l_cfg['options_per_hub']} options"
        for hub in active_land_hubs
    )
    traveler_changes = cfg.get("traveler_changes", {})

    def format_change(key: str) -> str:
        values = traveler_changes.get(key, [])
        if not values:
            return "None"
        return ", ".join(
            str(value.get("name", "")) if isinstance(value, dict) else str(value)
            for value in values
        )

    print("🗺️  Building the itinerary from the active hubs and excursion locations...")
    verified_url_inventory = state.get("verified_booking_urls", [])
    verified_url_inventory_text = (
        "\n".join(f"- {url}" for url in verified_url_inventory)
        if verified_url_inventory
        else "- No verified HTTPS booking URLs were returned."
    )

    prompt = f"""
    You are an expert, detail-obsessed Alaska travel logistics planner building a 16-calendar-day trip from May 23 through June 7, 2027
    for {cfg['group_size']} adults. Eliminate all ambiguity around where the group is coming from, where they are going,
    exact leg miles vs. total trip miles, and exact train/drive durations.

    CONFIGURATION:
    - Travelers: {cfg['group_size']} Adults | Airports: {cfg['home_airport']} vs {', '.join(cfg['alternate_airports'])}
    - Pre-Cruise: {cfg['pre_cruise_date']} in {cfg['pre_cruise_city']}
    - Cruise: {cfg['cruise_line_and_ship']} ({cfg['cruise_dates']}) — {cfg['cruise_details']}
    - Land Portion: {cfg['land_nights']} nights ({cfg['land_dates']}), flying home from {cfg['departure_airport_home']}
    - Rental Car Preference: {cfg['rental_car_company']} — {cfg['rental_car_notes']}
    - ACTIVE LAND HUBS (use these exact names): {', '.join(active_land_hubs)}
    - Lodging Config: {l_cfg['options_per_hub']} options per hub | Styles: {', '.join(l_cfg['preferred_styles'])} | Setup: {l_cfg['room_configuration']} | Tier: {l_cfg['tier_focus']} | Priorities: {' ; '.join(l_cfg['priorities'])}
    - REQUIRED LODGING GROUPS:
    {required_lodging_hubs}
    Each `hub_city` must exactly equal one active hub above. Treat compound hubs as indivisible names: if `Anchorage via Girdwood` is active, do not split it into `Anchorage` or `Girdwood`; include those only if each is separately active. Do not create lodging groups for inactive or inferred sub-hubs.
    - Excursions Config: {e_cfg['options_per_port_or_hub']} options per port/hub | Interests: {', '.join(e_cfg['activity_interests'])} | Philosophy: {e_cfg['booking_philosophy']} | Pace: {e_cfg['pace_and_fitness']} | Fishing: {e_cfg.get('fishing_preferences', '')} | Splurges: {' ; '.join(e_cfg['splurge_candidates'])}
    - ACTIVE EXCURSION LOCATIONS (only these locations receive excursion options):
    {required_excursion_locations}

    TRAVELER CHANGES:
    - Added hubs: {format_change('added_hubs')}
    - Removed hubs: {format_change('removed_hubs')}
    - Added locations: {format_change('added_locations')}
    - Removed locations: {format_change('removed_locations')}
    - New excursion ideas: {', '.join(traveler_changes.get('excursion_ideas', [])) or 'None'}
    - Removed excursion ideas: {', '.join(traveler_changes.get('removed_excursion_ideas', [])) or 'None'}
    - Group notes: {traveler_changes.get('group_notes', '') or 'None'}

    RESEARCH CONTEXT:
    {state['research_context']}

    VERIFIED HTTPS BOOKING URL INVENTORY:
    {verified_url_inventory_text}
    Use a URL only when it is relevant and copied exactly from this inventory. If there is no relevant verified URL, set `booking_url` to null and state that no verified direct link was found. Never invent a URL or reuse a URL for an unrelated location.

    MANDATORY MUST-HAVES:
    - {chr(10).join(cfg.get("must_haves", []))}
    - Budget Cap: ${cfg["land_budget_cap_usd"]:,.2f} total.

    DAILY EXECUTIVE SUMMARY:
    - Return exactly one `daily_overview` entry for every calendar date from 2027-05-23 through 2027-06-07 inclusive (16 dates).
    - Include Vancouver pre-cruise travel, the May 24 embarkation, every cruise day and port, Whittier disembarkation, every land day, and the June 7 flight home.
    - Cruise schedule: May 24 embark Vancouver; May 25 Inside Passage; May 26 Ketchikan; May 27 Juneau; May 28 Skagway; May 29 Glacier Bay and Icy Strait Point; May 30 Hubbard Glacier; May 31 disembark Whittier.
    - Each entry must state the date, phase, location, a concise but useful day's plan, and where the group sleeps that night. Format `overnight` as the overnight city or vessel followed by the specific property when known (for example, `Seward — Harbor 360 Hotel`); avoid generic values such as `Seward Lodging`. Repeat the same overnight value on every consecutive date spent at that stay. Do not combine dates into multi-day entries.

    DYNAMIC LAND ITINERARY AND ROUTING:
    - Keep the configured cruise schedule, land dates, total land-night count, group size, budget cap, rental-car preference, and non-location-specific pickup/drop-off logistics.
    - Plan the land portion around every ACTIVE LAND HUB above, assigning realistic day order, dates, night counts, transit flow, lodging, and excursions/fishing options within the fixed land dates and total land nights.
    - Order active hubs geographically and use feasible driving, rail, shuttle, or other configured transit. Preserve configured rental-car pickup/drop-off endpoints and duration when feasible.
    - Route descriptions or named stops in the existing rental notes and must-haves are legacy preferences when they conflict with the active list: do not visit a removed location or recreate the former fixed route. Do not include removed locations in itinerary days, lodging, transit stops, or activities. Mention an inactive place only when it is an unavoidable transit endpoint required by the configured rental logistics, and do not treat it as a hub or overnight.
    - Allocate overnight stays only among active hubs; do not recommend lodging for a removed location. Add any routing compromise or infeasible car constraint to `logistics_warnings`.
    - Keep multi-night land hubs consolidated in the detailed itinerary. Provide exactly {l_cfg['options_per_hub']} lodging options for each required lodging group above, and no other lodging options. Group options together under their exact `hub_city`.
    - Use real, currently operating lodging properties; do not invent property names, room categories, room configurations, policies, or amenities. Treat rooming and rates for {cfg['group_size']} adults as items to confirm directly, not guaranteed availability.
    - Recalculate transit days, locations, driving/rail totals, and rental status from the selected route. Do not reuse stale mileage or route details from an earlier itinerary.

    TRANSIT LOG: For every movement, populate `coming_from`, `going_to`, `leg_miles` (for that leg only), `travel_duration`, `schedule_window`, and `rental_car_status`.
    EXCURSIONS: Return exactly {e_cfg['options_per_port_or_hub']} distinct activities for EACH active excursion location above; do not reduce this to one top pick per location or merge locations.
    Every entry must use the exact location name above, have an `activity_date` within its `date_window`, and have a unique title for that location. Include a concrete operator and useful booking steps/policies/lead time. Use only a relevant HTTPS URL copied exactly from the verified inventory; if none is available, set `booking_url` to null and provide booking steps without a direct link.
    """

    result: FullAlaskaPlan = resilient_planner_llm.invoke(prompt)
    expected_dates = {
        date(2027, 5, 23) + timedelta(days=offset)
        for offset in range(16)
    }
    daily_dates = [item.trip_date for item in result.daily_overview]
    if len(daily_dates) != len(expected_dates) or set(daily_dates) != expected_dates:
        raise ValueError("The daily overview must contain exactly one entry for every date from May 23 through June 7, 2027.")

    excursion_counts = Counter(item.location_name for item in result.deep_excursions_guide)
    required_count = e_cfg["options_per_port_or_hub"]
    incomplete_locations = [
        stop["name"]
        for stop in e_cfg["locations"]
        if excursion_counts[stop["name"]] != required_count
    ]
    active_location_names = {stop["name"] for stop in e_cfg["locations"]}
    unexpected_locations = sorted(set(excursion_counts) - active_location_names)
    if incomplete_locations or unexpected_locations:
        raise ValueError(
            f"Expected exactly {required_count} excursion options for each active location "
            f"and none for inactive locations. Invalid counts for: "
            f"{', '.join(incomplete_locations) or 'none'}; unexpected locations: "
            f"{', '.join(unexpected_locations) or 'none'}."
        )

    lodging_required_count = l_cfg["options_per_hub"]
    if cfg.get("normalize_lodging_hub_names", False):
        _canonicalize_lodging_hub_labels(
            result.deep_lodging_guide,
            active_land_hubs,
        )
    lodging_counts = Counter(item.hub_city for item in result.deep_lodging_guide)
    incomplete_hubs = [
        hub for hub in active_land_hubs
        if lodging_counts[hub] != lodging_required_count
    ]
    unexpected_hubs = sorted(set(lodging_counts) - set(active_land_hubs))
    if incomplete_hubs or unexpected_hubs:
        raise ValueError(
            f"Expected exactly {lodging_required_count} lodging options for each active hub "
            f"and none for inactive hubs. Invalid counts for: "
            f"{', '.join(incomplete_hubs) or 'none'}; unexpected hubs: "
            f"{', '.join(unexpected_hubs) or 'none'}."
        )
    active_hub_order = {
        hub: index for index, hub in enumerate(active_land_hubs)
    }
    result.deep_lodging_guide.sort(
        key=lambda option: active_hub_order[option.hub_city]
    )

    result.logistics_warnings.extend(
        ground_plan_booking_urls(result, verified_url_inventory)
    )
    for stop in e_cfg["locations"]:
        titles = [
            item.excursion_title
            for item in result.deep_excursions_guide
            if item.location_name == stop["name"]
        ]
        if len(set(titles)) != len(titles):
            raise ValueError(f"Excursion options for {stop['name']} must have distinct titles.")
    return {"plan_data": result.model_dump()}

HTML_CSS = """
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.6; color: #1f2937; max-width: 1160px; margin: 28px auto; padding: 0 20px; background: #f3f4f6; }
  .nav-bar { background: #0f2942; padding: 12px 24px; border-radius: 10px; margin-bottom: 20px; display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
  .nav-bar span { color: #93c5fd; font-weight: 600; margin-right: 6px; }
  .nav-bar a { color: #ffffff; text-decoration: none; background: #1e40af; padding: 6px 13px; border-radius: 6px; font-size: 0.90em; font-weight: 500; }
  .nav-bar a:hover { background: #0284c7; }
  .container { background: #ffffff; padding: 40px 48px; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.06); }
  h1 { color: #0f2942; border-bottom: 3px solid #0284c7; padding-bottom: 12px; }
  h2 { color: #0369a1; margin-top: 34px; border-bottom: 1px solid #e5e7eb; padding-bottom: 6px; }
  h3 { color: #1e3a8a; background: #eff6ff; padding: 8px 14px; border-left: 4px solid #2563eb; border-radius: 4px; margin-top: 26px; }
  h4 { color: #111827; font-size: 1.12em; margin-bottom: 4px; margin-top: 22px; }
  table { width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 0.89em; }
  th, td { border: 1px solid #d1d5db; padding: 9px 10px; text-align: left; vertical-align: top; }
  th { background: #0f2942; color: #ffffff; }
  tr:nth-child(even) { background: #f9fafb; }
  .table-wrap { overflow-x: auto; }
  .excursion-overview { min-width: 680px; table-layout: fixed; }
  .excursion-overview th:nth-child(1) { width: 15%; }
  .excursion-overview th:nth-child(2) { width: 27%; }
  .excursion-overview th:nth-child(3) { width: 21%; }
  .excursion-overview th:nth-child(4) { width: 37%; }
  .excursion-overview td { overflow-wrap: anywhere; }
  .ncl-badge { display: inline-block; padding: 2px 8px; border-radius: 999px; background: #e0f2fe; color: #075985; font-weight: 700; }
  @media (max-width: 1000px) {
    .excursion-overview th:nth-child(1) { width: 18%; }
    .excursion-overview th:nth-child(2) { width: 26%; }
    .excursion-overview th:nth-child(3) { width: 22%; }
    .excursion-overview th:nth-child(4) { width: 34%; }
  }
  ul { margin-top: 6px; padding-left: 22px; }
  li { margin-bottom: 4px; }
  hr { border: 0; border-top: 1px solid #e5e7eb; margin: 28px 0; }
  @media print { .nav-bar { display: none; } body { background: #fff; margin: 0; } .container { box-shadow: none; padding: 0; } }
</style>
"""

def save_html(md_text: str, title: str, filepath: str, nav_links: Dict[str, str]):
    nav_html = "<div class='nav-bar'><span>Alaska 2027 Planner:</span>" + "".join(
        [f"<a href='{fname}'>{label}</a>" for label, fname in nav_links.items()]
    ) + "</div>"
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    doc = f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{title}</title>{HTML_CSS}</head><body>{nav_html}<div class='container'>{body}</div></body></html>"
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(doc)


def _ncl_catalog_excursion(
    location_name: str,
    activity_date: date,
    code: str,
    slug: str,
    title: str,
    duration_and_activity_level: str,
    adult_starting_rate: float,
    highlight: str,
    logistics_note: str,
    group_size: int,
) -> dict[str, Any]:
    return {
        "location_name": location_name,
        "phase": "Cruise Port",
        "activity_date": activity_date,
        "date_window": f"{activity_date.strftime('%B')} {activity_date.day}, {activity_date.year}",
        "excursion_title": title,
        "booking_channel": "NCL Shore Excursion",
        "operator_examples": "Norwegian Cruise Line",
        "booking_url": f"https://www.ncl.com/shore-excursions/{code}/{slug}",
        "booking_details": (
            f"Review the official NCL listing and confirm this option, price, and "
            f"departure time are available for the May {activity_date.day} Norwegian Jade call."
        ),
        "duration_and_activity_level": duration_and_activity_level,
        "est_per_person_usd": adult_starting_rate,
        "est_group_total_usd": adult_starting_rate * group_size,
        "pros": [highlight],
        "cons_and_logistics": (
            f"NCL public adult starting rate checked Dec 6, 2026; confirm current "
            f"fare and sailing availability in My NCL. {logistics_note}"
        ),
        "is_top_advisor_pick": False,
        "is_ncl_catalog_option": True,
    }


def export_node(state: PlannerState) -> dict:
    cfg = state["config"]
    plan = state["plan_data"]

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_tag = f"{timestamp}_{cfg['group_size']}pax_{cfg['land_nights']}nights"
    run_dir = os.path.join("outputs", run_tag)
    latest_dir = os.path.join("outputs", "latest")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(latest_dir, exist_ok=True)

    with open(os.path.join(run_dir, "config_snapshot.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    itin_name = cfg["output_itinerary_html"]
    trans_name = cfg.get("output_transit_html", "alaska_2027_transit_logistics.html")
    lodg_name = cfg["output_lodging_html"]
    exc_name = cfg["output_excursions_html"]
    nav_links = {
        "📋 Master Itinerary": itin_name,
        "🚐 Transit, Driving & Rail": trans_name,
        "🏨 Deep Lodging Guide": lodg_name,
        "🧭 Excursions & Fishing": exc_name,
    }

    itin_html = os.path.join(run_dir, itin_name)
    trans_html = os.path.join(run_dir, trans_name)
    lodg_html = os.path.join(run_dir, lodg_name)
    exc_html = os.path.join(run_dir, exc_name)
    md_file = os.path.join(run_dir, cfg["output_markdown"])
    xlsx_file = os.path.join(run_dir, cfg["output_excel"])

    print(f"📁 Saving 4 linked reports + Excel workbook to: {run_dir}/")

    # 1. Master Itinerary
    lines = [
        f"# {plan['trip_title']}",
        f"*Generated: {timestamp} | Run Folder: `{run_tag}`*\n",
        "## 📋 Executive Summary (At-a-Glance)\n",
        f"{plan['executive_overview']}\n",
        f"- **Travelers:** {plan['group_size']} Adults | **Trip dates:** May 23 – June 7, 2027 (16 calendar days)",
        f"- **Entire Land Trip Totals:** **{plan['total_trip_driving_miles']} driving miles** ({plan['total_van_rental_days']} van rental days) + **{plan['total_trip_rail_miles']} rail miles**",
        f"- **Est. Land & Pre-Cruise Cost:** **${plan['land_grand_total_usd']:,.2f}** (**${plan['per_person_land_cost_usd']:,.2f}/person**)\n",
    ]
    daily_overview = sorted(plan["daily_overview"], key=lambda item: item["trip_date"])
    lodging_stays: list[dict[str, Any]] = []
    for day_number, item in enumerate(daily_overview, start=1):
        overnight = item["overnight"].strip()
        if lodging_stays and lodging_stays[-1]["overnight"] == overnight:
            lodging_stays[-1]["days"].append(day_number)
        else:
            lodging_stays.append({"overnight": overnight, "days": [day_number]})

    lines.extend([
        "### 🛏️ Lodging by Consecutive Stay",
        "*Each row represents one continuous stay; day labels show where you sleep each night.*\n",
        "| Night-by-night plan | Overnight city / vessel and lodging |",
        "| :--- | :--- |",
    ])
    for stay in lodging_stays:
        day_labels = "; ".join(
            f"Day {day_number}: {stay['overnight']}"
            for day_number in stay["days"]
        )
        lines.append(f"| {day_labels} | {stay['overnight']} |")

    lines.extend([
        "\n### 📅 Daily Plan\n",
        "| Day | Date | Phase | Location | Daily Plan | Overnight |",
        "| :---: | :--- | :--- | :--- | :--- | :--- |",
    ])
    for day_number, item in enumerate(daily_overview, start=1):
        lines.append(
            f"| {day_number} | {item['trip_date']} | {item['phase']} | {item['location']} | "
            f"Day {day_number} — {item['location']}: {item['daily_plan']} | {item['overnight']} |"
        )

    lines.extend([
        "\n---\n## ✈️ Open-Jaw Flights (Maryland → Vancouver YVR / Anchorage ANC → Maryland)\n",
        "| Origin | Routing | Est. Per Person | Advisor Notes |",
        "| :--- | :--- | ---: | :--- |"
    ])
    for f in plan["flight_comparison"]:
        lines.append(f"| **{f['origin_airport']}** | {f['routing_summary']} | ${f['estimated_per_person_usd']:,.0f} | {f['pros_and_cons']} |")

    lines.append("\n---\n## 🗓️ Complete Door-to-Door Itinerary\n")
    current_phase = ""
    for s in plan["segments"]:
        if s["phase"] != current_phase:
            current_phase = s["phase"]
            lines.append(f"### {current_phase}\n")
        nights_label = f"{s['nights']} Night{'s' if s['nights'] != 1 else ''}" if s["nights"] > 0 else "Travel Day"
        cost_label = f" | **Est. Group Cost:** ${s['group_land_cost_usd']:,.0f}" if s["group_land_cost_usd"] > 0 else ""
        lines.append(f"#### {s['date_span']} — {s['headline']} ({nights_label})")
        lines.append(f"**Stay / Vessel:** {s['lodging_or_ship']} | **Transport:** {s['transport_summary']}{cost_label}\n")
        lines.append(f"{s['detailed_narrative']}\n")
        for act in s["key_highlights"]:
            lines.append(f"- {act}")
        lines.append("")

    md_content = "\n".join(lines)
    with open(md_file, "w", encoding="utf-8") as f:
        f.write(md_content)
    save_html(md_content, plan["trip_title"], itin_html, nav_links)

    # 2. Dedicated Transit, Driving & Rail Logistics Guide
    t_lines = [
        "# 🚐 Alaska 2027 Transit, Driving & Rail Logistics Guide",
        f"*Run: `{run_tag}` — Active land hubs: {', '.join(cfg.get('active_land_hubs', cfg['preferred_hubs']))}.*\n",
        "## ⏱️ Leg-by-Leg Movement & Timetable Log\n",
        "*Note: **Leg Miles** shows the exact distance for that single point-to-point movement.*\n",
        "| Date | Mode | Coming From | Going To | Leg Miles | Duration | Schedule Window | Rental Car Status | Key Logistics Note |",
        "| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- | :--- |"
    ]
    for leg in plan["step_by_step_transit_log"]:
        m_str = f"{leg['leg_miles']} mi" if leg["leg_miles"] > 0 else "—"
        t_lines.append(
            f"| **{leg['day_and_date']}** | {leg['transport_mode']} | {leg['coming_from']} | {leg['going_to']} | "
            f"**{m_str}** | {leg['travel_duration']} | {leg['schedule_window']} | {leg['rental_car_status']} | {leg['key_logistics_note']} |"
        )
    save_html("\n".join(t_lines), "Alaska 2027 Transit & Rail Logistics", trans_html, nav_links)

    # 3. Standalone Deep Lodging Guide
    l_lines = [
        f"# 🏨 Alaska 2027 Deep Lodging Guide ({plan['group_size']} Adults)",
        f"*Run: `{run_tag}` — One top pick per location, with alternatives and direct property links below.*\n",
        "*Rates and room availability are not live quotes; confirm current pricing and occupancy for the full group directly with each property.*\n",
        "| Stay | Recommended property | Why it fits |",
        "| :--- | :--- | :--- |"
    ]
    lodging_by_hub: dict[str, list[dict]] = {}
    for lodging in plan["deep_lodging_guide"]:
        lodging_by_hub.setdefault(lodging["hub_city"], []).append(lodging)

    top_picks = {}
    for hub_city, options in lodging_by_hub.items():
        top_pick = next(
            (option for option in options if option["is_top_advisor_pick"]),
            options[0],
        )
        top_picks[hub_city] = top_pick
        stay_dates = _format_lodging_dates(plan["daily_overview"], hub_city)
        stay_summary = f"**{hub_city}**"
        if stay_dates:
            stay_summary += f"<br>{stay_dates}"
        nights = top_pick["nights_in_hub"]
        stay_summary += f"<br>{nights} night{'s' if nights != 1 else ''}"
        why_it_fits = (top_pick["pros"] or [top_pick["location_and_transit"]])[0]
        l_lines.append(
            f"| {stay_summary} | {_lodging_property_link(top_pick['property_name'])} | "
            f"{why_it_fits.replace('|', '/')} |"
        )

    for hub_city, options in lodging_by_hub.items():
        top_pick = top_picks[hub_city]
        stay_dates = _format_lodging_dates(plan["daily_overview"], hub_city)
        stay_label = f"{stay_dates} · " if stay_dates else ""
        nights = top_pick["nights_in_hub"]
        stay_label += f"{nights} night{'s' if nights != 1 else ''}"
        if hub_city == "Anchorage" and stay_dates and " and " in stay_dates:
            stay_label += " total, split reservations"
        l_lines.append(
            f"\n---\n## 📍 {hub_city} ({stay_label})\n"
            f"### ⭐ **ADVISOR TOP PICK:** {_lodging_property_link(top_pick['property_name'])}"
        )

        l_lines.append(f"- **Style:** {top_pick['category']}")
        l_lines.append(f"- **Location & Transit:** {top_pick['location_and_transit']}")
        if top_pick["pros"]:
            l_lines.append(f"- **Highlights:** {' | '.join(top_pick['pros'])}")
        l_lines.append(f"- **Booking Notes:** {top_pick['cons_and_booking_tips']}")
        l_lines.append(
            f"- **Rates & Rooming:** Confirm current rates and occupancy for "
            f"{plan['group_size']} adults directly with the property.\n"
        )
        alternatives = [option for option in options if option is not top_pick]
        if alternatives:
            l_lines.append("### Alternatives\n")
            for option in alternatives:
                l_lines.append(
                    f"#### {_lodging_property_link(option['property_name'])}"
                )
                l_lines.append(f"- **Style:** {option['category']}")
                l_lines.append(f"- **Location & Transit:** {option['location_and_transit']}")
                if option["pros"]:
                    l_lines.append(f"- **Highlights:** {' | '.join(option['pros'])}")
                l_lines.append(f"- **Booking Notes:** {option['cons_and_booking_tips']}")
                l_lines.append(
                    f"- **Rates & Rooming:** Confirm current rates and occupancy for "
                    f"{plan['group_size']} adults directly with the property.\n"
                )
    save_html("\n".join(l_lines), "Alaska 2027 Deep Lodging Guide", lodg_html, nav_links)

    # 4. Standalone Excursions & Fishing Guide
    e_lines = [
        f"# 🧭 Alaska 2027 Excursions, Fishing & Land Activities Guide ({plan['group_size']} Adults)",
        f"*Run: `{run_tag}` — Cruise-port options are compared below; full details for cruise and land activities follow.*\n",
        "## 🛳️ Cruise-Port Excursion Comparison\n",
        "*NCL catalog options are public listings, not confirmation of availability for this sailing; confirm inventory, departure times, and current fares in My NCL.*\n",
        "<div class='table-wrap'>",
        "<table class='excursion-overview'>",
        "<thead><tr><th>Port / date</th><th>Excursion</th><th>Booking channel</th><th>Top pick / why it fits</th></tr></thead>",
        "<tbody>",
    ]
    excursions = sorted(plan["deep_excursions_guide"], key=lambda ex: ex["activity_date"])
    group_size = plan["group_size"]
    ncl_catalog_excursions = [
        _ncl_catalog_excursion(
            "Juneau", date(2027, 5, 27), "JNU_55", "Mendenhall-Glacier-Explorer",
            "Mendenhall Glacier Explorer", "3 hours | Activity level 1 (Easy)",
            89.99, "Compact road-access visit for glacier viewpoints and nearby trails.",
            "Visitor-center hours may vary with the ship call.", group_size,
        ),
        _ncl_catalog_excursion(
            "Juneau", date(2027, 5, 27), "JNU_11", "Whale-Watching-Wildlife-Quest",
            "Whale Watching & Wildlife Quest", "4 hours | Activity level 1 (Easy)",
            259.99, "Naturalist-led catamaran cruise focused on humpback whales and other wildlife.",
            "Wildlife sightings are not guaranteed.", group_size,
        ),
        _ncl_catalog_excursion(
            "Juneau", date(2027, 5, 27), "JNU_12", "Mendenhall-Glacier-Whale-Quest",
            "Mendenhall Glacier & Whale Quest", "5.5 hours | See NCL listing for activity level",
            269.99, "Pairs Mendenhall Glacier viewing with a wildlife cruise from Auke Bay.",
            "Longer duration; confirm the ship-call schedule and visitor-center hours.", group_size,
        ),
        _ncl_catalog_excursion(
            "Juneau", date(2027, 5, 27), "JNU_18", "Mendenhall-Glacier-By-Helicopter-Guided-Walk",
            "Mendenhall Glacier by Helicopter & Guided Walk",
            "2.25 hours | Flightseeing and guided glacier walk", 489.99,
            "Short flightseeing excursion with a helicopter landing and guided glacier walk.",
            "Weather, aircraft weight limits, and walking requirements apply.", group_size,
        ),
        _ncl_catalog_excursion(
            "Skagway", date(2027, 5, 28), "SGY_01", "White-Pass-Scenic-Railway",
            "White Pass Scenic Railway", "2.75 hours | Activity level 1 (Easy)",
            249.99, "A shorter historic railway ride climbing toward White Pass summit scenery.",
            "Verify train departure time and boarding arrangements for the ship call.", group_size,
        ),
        _ncl_catalog_excursion(
            "Skagway", date(2027, 5, 28), "SGY_76",
            "White-Pass-Railway-Klondike-Gold-Fields-Panning",
            "White Pass Railway, Klondike Gold Fields & Panning",
            "5 hours | Passport required for Canada crossing", 329.99,
            "Combines White Pass rail scenery, a motorcoach return, and gold panning.",
            "Requires valid cross-border travel documents; longer port-day commitment.", group_size,
        ),
        _ncl_catalog_excursion(
            "Skagway", date(2027, 5, 28), "SGY_32", "Musher-s-Camp-Gold-Panning",
            "Musher's Camp & Gold Panning", "2.75 hours | Activity level 1 (Easy)",
            229.99, "Pairs a musher-camp visit and sled-dog encounter with gold panning.",
            "Includes some walking and steps; check accessibility needs.", group_size,
        ),
        _ncl_catalog_excursion(
            "Skagway", date(2027, 5, 28), "SGY_49",
            "White-Pass-Railway-Suspension-Bridge",
            "White Pass Railway & Suspension Bridge",
            "5 hours | Passport required for Canada crossing", 299.99,
            "Combines the scenic railway with a cross-border Yukon suspension-bridge stop.",
            "Requires valid cross-border travel documents; longer port-day commitment.", group_size,
        ),
    ]
    guide_excursions = sorted(
        [*excursions, *ncl_catalog_excursions],
        key=lambda ex: ex["activity_date"],
    )
    cruise_excursions = [
        excursion for excursion in guide_excursions
        if excursion["phase"] == "Cruise Port"
    ]
    for ex in cruise_excursions:
        reason = (ex["pros"] or [ex["cons_and_logistics"]])[0]
        if ex.get("is_ncl_catalog_option"):
            recommendation = "NCL catalog option"
        else:
            recommendation = "⭐ Top pick" if ex["is_top_advisor_pick"] else "Alternative"
        decision = f"{recommendation} — {reason}"
        booking_channel = ex["booking_channel"]
        booking_channel_html = escape(booking_channel, quote=False)
        if "ncl" in booking_channel.casefold() or "norwegian" in booking_channel.casefold():
            booking_channel_html = f"<span class='ncl-badge'>{booking_channel_html}</span>"
        activity_date = ex["activity_date"]
        if not isinstance(activity_date, date):
            activity_date = date.fromisoformat(str(activity_date))
        port_and_date = (
            f"{escape(ex['location_name'], quote=False)}<br>"
            f"{escape(activity_date.strftime('%B') + ' ' + str(activity_date.day), quote=False)}"
        )
        e_lines.append(
            f"<tr><td>{port_and_date}</td>"
            f"<td><strong>{escape(ex['excursion_title'], quote=False)}</strong></td>"
            f"<td>{booking_channel_html}</td>"
            f"<td>{escape(decision.replace('|', '/'), quote=False)}</td>"
            f"</tr>"
        )
    e_lines.extend(["</tbody>", "</table>", "</div>\n"])

    current_loc = ""
    for ex in guide_excursions:
        loc_header = f"{ex['location_name']} ({ex['phase']} — {ex['date_window']})"
        if loc_header != current_loc:
            current_loc = loc_header
            e_lines.append(f"\n---\n## 📍 {loc_header}\n")
        if ex.get("is_ncl_catalog_option"):
            badge = "🔹 **NCL CATALOG OPTION:** "
        else:
            badge = "⭐ **ADVISOR TOP PICK:** " if ex["is_top_advisor_pick"] else "🔹 **Alternative Option:** "
        e_lines.append(f"### {badge}{ex['excursion_title']}")
        e_lines.append(f"- **Activity Date:** {ex['activity_date']}")
        e_lines.append(f"- **Booking Channel & Operator:** **{ex['booking_channel']}** ({ex['operator_examples']})")
        booking_url = ex.get("booking_url")
        parsed_url = urlsplit(booking_url) if booking_url else None
        if parsed_url and parsed_url.scheme == "https" and parsed_url.hostname:
            operator_label = escape(ex["operator_examples"], quote=False)
            e_lines.append(f'- **Booking Link:** <a href="{escape(booking_url, quote=True)}" target="_blank" rel="noopener noreferrer">Book with {operator_label}</a>')
        else:
            e_lines.append("- **Booking Link:** No verified direct booking URL available.")
        e_lines.append(f"- **How to Book:** {ex['booking_details']}")
        e_lines.append(f"- **Duration & Pace:** {ex['duration_and_activity_level']}")
        e_lines.append(f"- **Estimated Cost:** ~${ex['est_per_person_usd']:,.0f}/person (**${ex['est_group_total_usd']:,.0f}** group total)")
        e_lines.append(f"- **Pros & Highlights:** {' | '.join(ex['pros'])}")
        e_lines.append(f"- **Cons, Timing & Booking Tips:** {ex['cons_and_logistics']}\n")
    if plan.get("logistics_warnings"):
        e_lines.extend(
            [
                "\n---\n## ⚠️ Planning & Verification Notes\n",
                *[f"- {warning}" for warning in plan["logistics_warnings"]],
            ]
        )
    save_html("\n".join(e_lines), "Alaska 2027 Excursions & Fishing Guide", exc_html, nav_links)

    # 5. Multi-Tab Excel Workbook
    seg_df = pd.DataFrame(plan["segments"])
    seg_df["key_highlights"] = seg_df["key_highlights"].apply(lambda x: " | ".join(x))
    transit_df = pd.DataFrame(plan["step_by_step_transit_log"])
    lodging_df = pd.DataFrame(plan["deep_lodging_guide"])
    lodging_df["pros"] = lodging_df["pros"].apply(lambda x: " | ".join(x))
    excursions_df = pd.DataFrame(excursions)
    excursions_df["pros"] = excursions_df["pros"].apply(lambda x: " | ".join(x))
    flights_df = pd.DataFrame(plan["flight_comparison"])

    with pd.ExcelWriter(xlsx_file, engine="openpyxl") as writer:
        seg_df.to_excel(writer, sheet_name="Master Itinerary", index=False)
        transit_df.to_excel(writer, sheet_name="Transit & Rail Log", index=False)
        lodging_df.to_excel(writer, sheet_name="Lodging Options", index=False)
        excursions_df.to_excel(writer, sheet_name="Excursions & Fishing", index=False)
        flights_df.to_excel(writer, sheet_name="Flight Comparison", index=False)

    for fname in os.listdir(run_dir):
        shutil.copy2(os.path.join(run_dir, fname), os.path.join(latest_dir, fname))

    return {
        "itinerary_html": itin_html,
        "transit_html": trans_html,
        "lodging_html": lodg_html,
        "excursions_html": exc_html,
        "xlsx_path": xlsx_file,
        "run_tag": run_tag,
    }

workflow = StateGraph(PlannerState)
workflow.add_node("research", research_node)
workflow.add_node("plan", planner_node)
workflow.add_node("export", export_node)

workflow.set_entry_point("research")
workflow.add_edge("research", "plan")
workflow.add_edge("plan", "export")
workflow.add_edge("export", END)

alaska_agent = workflow.compile()

if __name__ == "__main__":
    config_file = sys.argv[1] if len(sys.argv) > 1 else "trip_config.yaml"
    trip_cfg = load_trip_config(config_file)
    final_state = alaska_agent.invoke({"config": trip_cfg})
    plan = final_state["plan_data"]

    print(f"\n✅ {plan['trip_title']}")
    print(f"📏 Entire Land Trip: {plan['total_trip_driving_miles']} driving mi + {plan['total_trip_rail_miles']} rail mi")
    print(f"💰 Land Total: ${plan['land_grand_total_usd']:,.2f} (${plan['per_person_land_cost_usd']:,.2f}/person)")
    webbrowser.open("file://" + os.path.abspath(final_state["itinerary_html"]))
