import os
import time
import sys
import yaml
import shutil
import webbrowser
import markdown
import pandas as pd
from collections import Counter
from datetime import date, datetime, timedelta
from html import escape
from typing import TypedDict, List, Dict, Any
from urllib.parse import urlsplit
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator
from langchain_google_genai import ChatGoogleGenerativeAI
from ddgs import DDGS
from langgraph.graph import StateGraph, END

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

def load_trip_config(config_path: str = "trip_config.yaml") -> Dict[str, Any]:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class FlightOption(BaseModel):
    origin_airport: str
    routing_summary: str
    estimated_per_person_usd: float
    pros_and_cons: str

class TransitLegDetail(BaseModel):
    day_and_date: str = Field(description="Exact date (e.g., 'Mon, May 31, 2027')")
    transport_mode: str = Field(description="'Flight', 'Cruise', 'Motorcoach', 'Rental Minivan', 'Alaska Railroad', or 'Park Bus'")
    coming_from: str = Field(description="Exact starting point (e.g., 'Whittier Cruise Terminal' or 'Anchorage Rail Depot')")
    going_to: str = Field(description="Exact destination (e.g., 'Seward Harbor' or 'Denali Rail Depot')")
    leg_miles: int = Field(description="Exact distance in miles FOR THIS SPECIFIC LEG ONLY (0 for flights/cruise)")
    travel_duration: str = Field(description="Exact transit duration (e.g., '2 hrs 45 mins driving' or '8 hrs 15 mins on train')")
    schedule_window: str = Field(description="Departure and arrival times (e.g., 'Departs 8:20 AM -> Arrives 4:35 PM' or 'Flexible self-drive')")
    rental_car_status: str = Field(description="e.g., 'No Car', 'Pick up 7-Pax Avis Minivan at Whittier Harbor (Day 1 of 4)', 'Active Van (Day 2 of 4)', 'Drop off Avis Van in Anchorage (Day 4 of 4)'")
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
    booking_url: str = Field(description="Required HTTPS booking or reservation URL copied exactly from a research result")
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
    print("🔍 Researching Avis Whittier pickup, mileage, Denali Star timetables, lodging & excursions...")
    queries = [
        ("Avis Whittier Alaska cruise terminal hours minivan Anchorage", False),
        ("Whittier to Seward driving distance miles Anton Anderson tunnel", False),
        ("Alaska Railroad Denali Star timetable Anchorage Denali", False),
        ("Seward Alaska 6 pack halibut charter rates license", False),
        ("Seward Girdwood Denali Anchorage cabins lodges group rates", False),
        ("official Ketchikan Alaska excursion operator booking Taquan Air bear viewing kayak fishing", True),
        ("official Juneau Alaska whale watching glacier excursion operator booking", True),
        ("official Skagway Alaska White Pass railway dog sled excursion booking", True),
        ("official Icy Strait Point Alaska whale watching bear viewing zipline excursion booking", True),
        ("official Seward Alaska fishing charter Kenai Fjords boat tour booking", True),
        ("official Girdwood Anchorage Alaska Alyeska tram wildlife conservation center tour booking", True),
        ("official Denali National Park tour transit bus reservation booking 2027", True),
        ("official Anchorage Alaska tour booking Anchorage trolley cultural activities", True),
        ("Alaska Railroad official Denali Star reservation booking", True),
    ]
    notes = []
    booking_urls = []
    with DDGS() as ddgs:
        for q, is_booking_query in queries:
            try:
                for r in ddgs.text(q, max_results=5):
                    url = r.get("href") or r.get("url") or r.get("link")
                    if not url:
                        continue
                    parsed_url = urlsplit(url)
                    hostname = (parsed_url.hostname or "").lower()
                    if (
                        parsed_url.scheme != "https"
                        or not hostname
                        or hostname == "bing.com"
                        or hostname.endswith((".bing.com", ".doubleclick.net"))
                    ):
                        continue
                    notes.append(f"[{q}] {r.get('title')} ({url}): {r.get('body')}")
                    if is_booking_query:
                        booking_urls.append(url)
                time.sleep(0.8)
            except Exception:
                pass
    for label, url in CURATED_BOOKING_SOURCES:
        notes.append(f"[Verified booking source] {label}: {url}")
        booking_urls.append(url)
    return {
        "research_context": "\n".join(notes) or "No web research results were available.",
        "verified_booking_urls": list(dict.fromkeys(booking_urls)),
    }

def planner_node(state: PlannerState) -> dict:
    cfg = state["config"]
    l_cfg = cfg["lodging_config"]
    e_cfg = cfg["excursions_config"]
    required_excursion_locations = "\n".join(
        f"- {stop['name']} ({stop['phase']}; {stop['date_window']}): exactly {e_cfg['options_per_port_or_hub']} options"
        for stop in e_cfg["locations"]
    )
    if not state["verified_booking_urls"]:
        raise ValueError("Excursion research returned no HTTPS booking URLs; refusing to generate unverified links.")
    print("🗺️  Building the primary itinerary, leg-by-leg transit tables, lodging & excursions...")

    prompt = f"""
    You are an elite, detail-obsessed Alaska travel logistics planner building a 16-calendar-day trip from May 23 through June 7, 2027
    for {cfg['group_size']} adults. Eliminate all ambiguity around where the group is coming from, where they are going,
    exact leg miles vs. total trip miles, and exact train/drive durations.

    CONFIGURATION:
    - Travelers: {cfg['group_size']} Adults | Airports: {cfg['home_airport']} vs {', '.join(cfg['alternate_airports'])}
    - Pre-Cruise: {cfg['pre_cruise_date']} in {cfg['pre_cruise_city']}
    - Cruise: {cfg['cruise_line_and_ship']} ({cfg['cruise_dates']}) — {cfg['cruise_details']}
    - Land Portion: {cfg['land_nights']} nights ({cfg['land_dates']}), flying home from {cfg['departure_airport_home']}
    - Rental Car Preference: {cfg['rental_car_company']} — {cfg['rental_car_notes']}
    - Target Land Hubs: {', '.join(cfg['preferred_hubs'])}
    - Lodging Config: {l_cfg['options_per_hub']} options per hub | Styles: {', '.join(l_cfg['preferred_styles'])} | Setup: {l_cfg['room_configuration']} | Tier: {l_cfg['tier_focus']} | Priorities: {' ; '.join(l_cfg['priorities'])}
    - Excursions Config: {e_cfg['options_per_port_or_hub']} options per port/hub | Interests: {', '.join(e_cfg['activity_interests'])} | Philosophy: {e_cfg['booking_philosophy']} | Pace: {e_cfg['pace_and_fitness']} | Fishing: {e_cfg.get('fishing_preferences', '')} | Splurges: {' ; '.join(e_cfg['splurge_candidates'])}

    RESEARCH CONTEXT:
    {state['research_context']}

    MANDATORY MUST-HAVES:
    - {chr(10).join(cfg.get("must_haves", []))}
    - Budget Cap: ${cfg["land_budget_cap_usd"]:,.2f} total.

    DAILY EXECUTIVE SUMMARY:
    - Return exactly one `daily_overview` entry for every calendar date from 2027-05-23 through 2027-06-07 inclusive (16 dates).
    - Include Vancouver pre-cruise travel, the May 24 embarkation, every cruise day and port, Whittier disembarkation, every land day, and the June 7 flight home.
    - Cruise schedule: May 24 embark Vancouver; May 25 Inside Passage; May 26 Ketchikan; May 27 Juneau; May 28 Skagway; May 29 Glacier Bay and Icy Strait Point; May 30 Hubbard Glacier; May 31 disembark Whittier.
    - Each entry must state the date, phase, location, a concise but useful day's plan, and where the group sleeps that night. Do not combine dates into multi-day entries.

    PRIMARY TRANSIT ROUTE:
    - Mon May 31: Disembark Whittier, pick up a 7-passenger Avis minivan at Whittier Harbor, pass through the 9:00 AM Anton Anderson Tunnel window, and drive directly to Seward (~90 mi / 2h) for 2 nights (May 31-June 1).
    - Tue June 1: Seward full day (6-pack halibut/rockfish charter for 5 adults). Active Avis van (Day 2 of 4).
    - Wed June 2: Drive Seward -> Girdwood/Alyeska -> Anchorage (~127 mi / 3h). Stay in the Girdwood/Anchorage hub for 2 nights (June 2-3). Active Avis van (Day 3 of 4).
    - Thu June 3: Sightseeing and return the Avis minivan in Anchorage (Day 4 of 4; include the one-way drop fee).
    - Fri June 4: Board the Denali Star Train Anchorage -> Denali (8:20 AM - 4:35 PM, 237 rail mi, 2 nights: June 4-5).
    - Sat June 5: Denali National Park transit/shuttle bus (car-free).
    - Sun June 6: Board the Denali Star Train Denali -> Anchorage (12:30 PM - 8:00 PM, 237 rail mi, 1 night pre-flight).
    - Mon June 7: Fly ANC -> Maryland ({cfg["home_airport"]}).
    - Set `total_van_rental_days` = 4, `total_trip_driving_miles` = ~250, and `total_trip_rail_miles` = 474.
    TRANSIT LOG: For every movement, populate `coming_from`, `going_to`, `leg_miles` (for that leg only), `travel_duration`, `schedule_window`, and `rental_car_status`.
    ITINERARY: Keep multi-night land hubs as single entries and provide {l_cfg['options_per_hub']} lodging options per hub.
    EXCURSIONS: Return exactly {e_cfg['options_per_port_or_hub']} distinct activities for EACH required location below; do not reduce this to one top pick per location or merge locations:
    {required_excursion_locations}
    Every entry must use the exact location name above, have an `activity_date` within its `date_window`, and have a unique title for that location. Include a concrete operator, useful booking steps/policies/lead time, and an HTTPS booking URL copied exactly from the verified booking URLs in the research context. Never invent or omit a URL. Choose a different activity if the research has no booking URL for the proposed one.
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
    if incomplete_locations:
        raise ValueError(
            f"Expected exactly {required_count} excursion options for each required location; "
            f"invalid counts for: {', '.join(incomplete_locations)}."
        )

    verified_urls = {url.rstrip("/") for url in state["verified_booking_urls"]}
    for excursion in result.deep_excursions_guide:
        parsed_url = urlsplit(excursion.booking_url)
        if (
            parsed_url.scheme != "https"
            or not parsed_url.hostname
            or excursion.booking_url.rstrip("/") not in verified_urls
        ):
            raise ValueError(
                f"Excursion booking URL must be an HTTPS URL found in the research results: "
                f"{excursion.excursion_title} ({excursion.booking_url})."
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

def export_node(state: PlannerState) -> dict:
    cfg = state["config"]
    plan = state["plan_data"]

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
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
        "| Day | Date | Phase | Location | Daily Plan | Overnight |",
        "| :---: | :--- | :--- | :--- | :--- | :--- |"
    ]
    daily_overview = sorted(plan["daily_overview"], key=lambda item: item["trip_date"])
    for day_number, item in enumerate(daily_overview, start=1):
        lines.append(
            f"| {day_number} | {item['trip_date']} | {item['phase']} | {item['location']} | "
            f"{item['daily_plan']} | {item['overnight']} |"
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
        f"*Run: `{run_tag}` — Primary route: Avis 7-Passenger Minivan (Whittier Direct -> Anchorage) + Round-Trip Denali Star Train.*\n",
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
        f"*Run: `{run_tag}` — Edit `lodging_config` in `trip_config.yaml` to explore different room setups or price tiers.*\n",
        "| Hub | Nights | Property Name | Style & Room Setup | Est. Nightly (Group) | Est. Hub Total | Top Pick? |",
        "| :--- | :---: | :--- | :--- | ---: | ---: | :---: |"
    ]
    for l in plan["deep_lodging_guide"]:
        star = "⭐ YES" if l["is_top_advisor_pick"] else "Option"
        l_lines.append(f"| {l['hub_city']} | {l['nights_in_hub']} | **{l['property_name']}** | {l['category']} ({l['room_setup_for_5']}) | ${l['est_nightly_group_usd']:,.0f} | ${l['est_hub_stay_total_usd']:,.0f} | {star} |")

    current_hub = ""
    for l in plan["deep_lodging_guide"]:
        if l["hub_city"] != current_hub:
            current_hub = l["hub_city"]
            l_lines.append(f"\n---\n## 📍 {current_hub} ({l['nights_in_hub']} Night{'s' if l['nights_in_hub'] != 1 else ''})\n")
        badge = "⭐ **ADVISOR TOP PICK:** " if l["is_top_advisor_pick"] else "🔹 **Alternative Option:** "
        l_lines.append(f"### {badge}{l['property_name']}")
        l_lines.append(f"- **Category & Setup:** {l['category']} — *{l['room_setup_for_5']}*")
        l_lines.append(f"- **Estimated Cost (5 Adults):** ~${l['est_nightly_group_usd']:,.0f}/night (**${l['est_hub_stay_total_usd']:,.0f}** total)")
        l_lines.append(f"- **Location & Transit:** {l['location_and_transit']}")
        l_lines.append(f"- **Pros:** {' | '.join(l['pros'])}")
        l_lines.append(f"- **Trade-offs & Booking Strategy:** {l['cons_and_booking_tips']}\n")
    save_html("\n".join(l_lines), "Alaska 2027 Deep Lodging Guide", lodg_html, nav_links)

    # 4. Standalone Excursions & Fishing Guide
    e_lines = [
        f"# 🧭 Alaska 2027 Excursions, Fishing & Land Activities Guide ({plan['group_size']} Adults)",
        f"*Run: `{run_tag}` — Chronological activities with booking details and verified reservation links.*\n",
        "| Date | Phase | Port / Hub | Excursion / Activity | Booking Channel | Est. Per Person | Est. Group (5) | Top Pick? |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :---: |"
    ]
    excursions = sorted(plan["deep_excursions_guide"], key=lambda ex: ex["activity_date"])
    for ex in excursions:
        star = "⭐ YES" if ex["is_top_advisor_pick"] else "Option"
        e_lines.append(f"| {ex['activity_date']} | {ex['phase']} | {ex['location_name']} | **{ex['excursion_title']}** | {ex['booking_channel']} | ${ex['est_per_person_usd']:,.0f} | ${ex['est_group_total_usd']:,.0f} | {star} |")

    current_loc = ""
    for ex in excursions:
        loc_header = f"{ex['location_name']} ({ex['phase']} — {ex['date_window']})"
        if loc_header != current_loc:
            current_loc = loc_header
            e_lines.append(f"\n---\n## 📍 {loc_header}\n")
        badge = "⭐ **ADVISOR TOP PICK:** " if ex["is_top_advisor_pick"] else "🔹 **Alternative Option:** "
        e_lines.append(f"### {badge}{ex['excursion_title']}")
        e_lines.append(f"- **Activity Date:** {ex['activity_date']}")
        e_lines.append(f"- **Booking Channel & Operator:** **{ex['booking_channel']}** ({ex['operator_examples']})")
        booking_url = ex.get("booking_url")
        parsed_url = urlsplit(booking_url) if booking_url else None
        if parsed_url and parsed_url.scheme in {"http", "https"} and parsed_url.hostname:
            operator_label = escape(ex["operator_examples"], quote=False)
            e_lines.append(f'- **Booking Link:** <a href="{escape(booking_url, quote=True)}" target="_blank" rel="noopener noreferrer">Book with {operator_label}</a>')
        else:
            e_lines.append("- **Booking Link:** No verified direct booking URL available.")
        e_lines.append(f"- **How to Book:** {ex['booking_details']}")
        e_lines.append(f"- **Duration & Pace:** {ex['duration_and_activity_level']}")
        e_lines.append(f"- **Estimated Cost:** ~${ex['est_per_person_usd']:,.0f}/person (**${ex['est_group_total_usd']:,.0f}** group total)")
        e_lines.append(f"- **Pros & Highlights:** {' | '.join(ex['pros'])}")
        e_lines.append(f"- **Cons, Timing & Booking Tips:** {ex['cons_and_logistics']}\n")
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

    return {"itinerary_html": itin_html, "transit_html": trans_html, "lodging_html": lodg_html, "excursions_html": exc_html, "xlsx_path": xlsx_file}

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
