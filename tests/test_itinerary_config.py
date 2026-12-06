import copy
import unittest

from itinerary_config import (
    _location_identity,
    build_agent_config,
    normalize_trip_config,
)


CURATED = [
    {
        "name": "Talkeetna",
        "type": "Land Hub",
        "phase": "Land Hub",
        "region": "Matanuska-Susitna Valley",
    },
    {
        "name": "Haines",
        "type": "Cruise Port",
        "phase": "Cruise Port",
        "region": "Southeast Alaska",
    },
]


class BuildAgentConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base_config = {
            "land_dates": "May 31 - June 7, 2027",
            "cruise_dates": "May 24 - May 31, 2027",
            "cruise_details": "Norwegian Jade itinerary remains fixed.",
            "group_size": 5,
            "rental_car_company": "Avis",
            "preferred_hubs": [
                "Seward (2 Nights)",
                "Anchorage via Girdwood (2 Nights)",
                "Denali National Park (2 Nights)",
                "Anchorage (1 Night pre-flight)",
            ],
            "excursions_config": {
                "options_per_port_or_hub": 4,
                "locations": [
                    {"name": "Ketchikan", "phase": "Cruise Port", "date_window": "May 26, 2027"},
                    {"name": "Seward", "phase": "Land Hub", "date_window": "June 1, 2027"},
                    {"name": "Girdwood / Anchorage", "phase": "Land Hub", "date_window": "June 2-3, 2027"},
                    {"name": "Denali National Park", "phase": "Land Hub", "date_window": "June 5, 2027"},
                    {"name": "Anchorage", "phase": "Land Hub", "date_window": "June 6, 2027"},
                ],
                "activity_interests": ["Wildlife viewing", "Glacier access"],
            },
            "must_haves": [
                "Use the primary route: Seward -> Girdwood -> Anchorage.",
                "Keep the complete cruise itinerary.",
            ],
            "land_budget_cap_usd": 20000,
            "rental_car_notes": "Whittier pickup and Anchorage drop-off.",
            "output_itinerary_html": "itinerary.html",
            "output_lodging_html": "lodging.html",
        }

    def test_selected_places_rebuild_all_active_locations_and_changes(self) -> None:
        original = copy.deepcopy(self.base_config)
        selected_places = [
            "Anchorage via Girdwood (2 Nights)",
            "Denali National Park (2 Nights)",
            "Anchorage (1 Night pre-flight)",
            "Ketchikan",
            "Talkeetna",
            "Haines",
        ]
        config = build_agent_config(
            self.base_config,
            "May 31 - June 7, 2027",
            selected_places,
            ["Wildlife viewing", "Fishing from shore", "Glacier flightseeing"],
            "Keep travel days relaxed.",
            CURATED,
        )

        locations = config["excursions_config"]["locations"]
        names = [location["name"] for location in locations]
        self.assertIn("Ketchikan", names)
        self.assertIn("Talkeetna", names)
        self.assertIn("Haines", names)
        self.assertNotIn("Seward", names)
        self.assertNotIn("Seward", config["active_land_hubs"])
        self.assertIn("Seward", config["inactive_land_location_names"])
        self.assertEqual(config["traveler_changes"]["added_hubs"], ["Talkeetna"])
        self.assertEqual(
            [item["name"] for item in config["traveler_changes"]["removed_locations"]],
            ["Seward"],
        )
        self.assertEqual(
            config["traveler_changes"]["excursion_ideas"],
            ["Fishing from shore", "Glacier flightseeing"],
        )
        self.assertEqual(config["traveler_changes"]["removed_excursion_ideas"], ["Glacier access"])
        self.assertEqual(config["traveler_general_notes"], "Keep travel days relaxed.")
        self.assertEqual(config["land_budget_cap_usd"], 20000)
        self.assertEqual(config["rental_car_notes"], "Whittier pickup and Anchorage drop-off.")
        self.assertEqual(config["output_itinerary_html"], "itinerary.html")
        self.assertNotIn("primary route:", " ".join(config["must_haves"]).casefold())
        self.assertEqual(self.base_config, original)

    def test_default_places_keep_yaml_windows_and_interests(self) -> None:
        base_places = self.base_config["preferred_hubs"] + ["Ketchikan"]
        config = build_agent_config(
            self.base_config,
            "May 31 - June 7, 2027",
            base_places,
            self.base_config["excursions_config"]["activity_interests"],
            "",
            CURATED,
        )

        land_locations = [
            location for location in config["excursions_config"]["locations"]
            if location["phase"] == "Land Hub"
        ]
        self.assertEqual(
            {location["name"]: location["date_window"] for location in land_locations},
            {
                "Seward": "June 1, 2027",
                "Girdwood / Anchorage": "June 2-3, 2027",
                "Denali National Park": "June 5, 2027",
                "Anchorage": "June 6, 2027",
            },
        )
        self.assertEqual(
            config["excursions_config"]["activity_interests"],
            ["Wildlife viewing", "Glacier access"],
        )

    def test_string_and_mapping_selections_normalize_to_canonical_hub_names(self) -> None:
        original = copy.deepcopy(self.base_config)
        selected_places = [
            {"name": "Seward (2 Nights)", "region": "Kenai Peninsula"},
            {"name": "Anchorage via Girdwood (2 Nights)", "region": "Southcentral Alaska"},
            "Denali National Park (2 Nights)",
            {"name": "Anchorage", "region": "Southcentral Alaska"},
            "Ketchikan",
            {"name": "Talkeetna", "region": "Matanuska-Susitna Valley"},
        ]
        config = build_agent_config(
            self.base_config,
            "May 31 - June 7, 2027",
            selected_places,
            ["Wildlife viewing"],
            "",
            CURATED,
        )

        self.assertEqual(
            config["active_land_hubs"],
            [
                "Seward",
                "Anchorage via Girdwood",
                "Denali National Park",
                "Anchorage",
                "Talkeetna",
            ],
        )
        self.assertEqual(
            _location_identity("Talkeetna"),
            _location_identity({"name": "Talkeetna", "region": "Interior Alaska"}),
        )
        talkeetna = next(
            location
            for location in config["active_excursion_locations"]
            if location["name"] == "Talkeetna"
        )
        self.assertEqual(talkeetna["region"], "Matanuska-Susitna Valley")
        self.assertEqual(config["land_budget_cap_usd"], original["land_budget_cap_usd"])
        self.assertEqual(config["rental_car_notes"], original["rental_car_notes"])
        self.assertEqual(config["rental_car_company"], original["rental_car_company"])
        self.assertEqual(config["cruise_details"], original["cruise_details"])
        self.assertEqual(config["group_size"], original["group_size"])
        self.assertEqual(
            config["output_itinerary_html"], original["output_itinerary_html"]
        )
        self.assertEqual(config["output_lodging_html"], original["output_lodging_html"])
        self.assertEqual(self.base_config, original)

    def test_normalizes_string_locations_and_unhashable_optional_phase(self) -> None:
        raw_config = {
            "land_dates": "May 31 - June 7, 2027",
            "cruise_dates": "May 24 - May 31, 2027",
            "preferred_hubs": "Seward (2 Nights)",
            "excursions_config": {
                "options_per_port_or_hub": 2,
                "locations": [
                    "Ketchikan",
                    {"name": "Seward", "phase": ["malformed"]},
                ],
            },
        }

        normalized = normalize_trip_config(raw_config)

        self.assertEqual(normalized["preferred_hubs"], ["Seward (2 Nights)"])
        self.assertEqual(normalized["active_land_hubs"], ["Seward (2 Nights)"])
        locations = normalized["excursions_config"]["locations"]
        ketchikan = next(item for item in locations if item["name"] == "Ketchikan")
        seward = next(item for item in locations if item["name"] == "Seward")
        self.assertEqual(ketchikan["phase"], "Cruise Port")
        self.assertEqual(ketchikan["date_window"], "May 24 - May 31, 2027")
        self.assertEqual(seward["phase"], "Land Hub")
        self.assertEqual(seward["region"], "Kenai Peninsula")
        self.assertEqual(seward["date_window"], "May 31 - June 7, 2027")

    def test_missing_optional_excursion_fields_normalize_to_empty_values(self) -> None:
        normalized = normalize_trip_config(
            {
                "preferred_hubs": None,
                "excursions_config": {},
            }
        )

        self.assertEqual(normalized["preferred_hubs"], [])
        self.assertEqual(normalized["excursions_config"]["locations"], [])
        self.assertEqual(
            normalized["excursions_config"]["activity_interests"], []
        )
        self.assertEqual(
            normalized["excursions_config"]["options_per_port_or_hub"], 0
        )

    def test_invalid_location_mapping_raises_clear_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "string name"):
            normalize_trip_config(
                {
                    "excursions_config": {
                        "options_per_port_or_hub": 1,
                        "locations": [{"title": "Missing name"}],
                    }
                }
            )


if __name__ == "__main__":
    unittest.main()
