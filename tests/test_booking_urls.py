from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import AK_agent
from itinerary_config import build_agent_config


class BookingUrlTests(unittest.TestCase):
    def test_matching_normalizes_trailing_slashes_and_minor_url_formatting(self) -> None:
        verified = ["https://example.com/book/?activity=charter"]

        matched = AK_agent.match_verified_https_url(
            "  HTTPS://EXAMPLE.COM/book///?activity=charter#reserve  ",
            verified,
        )

        self.assertEqual(matched, verified[0])

    def test_unmatched_or_non_https_urls_have_no_verified_fallback(self) -> None:
        verified = ["https://example.com/book/"]

        self.assertIsNone(
            AK_agent.match_verified_https_url("https://other.example/book/", verified)
        )
        self.assertIsNone(
            AK_agent.match_verified_https_url("http://example.com/book/", verified)
        )
        self.assertIsNone(AK_agent.match_verified_https_url(None, []))

    def test_plan_replaces_unmatched_urls_and_reports_the_fallback(self) -> None:
        matched_excursion = SimpleNamespace(
            booking_url="https://example.com/book",
            location_name="Ketchikan",
            excursion_title="Grounded tour",
        )
        unmatched_excursion = SimpleNamespace(
            booking_url="https://fabricated.example/book",
            location_name="Talkeetna",
            excursion_title="Unverified tour",
        )
        plan = SimpleNamespace(
            deep_excursions_guide=[matched_excursion, unmatched_excursion]
        )

        warnings = AK_agent.ground_plan_booking_urls(
            plan,
            ["https://example.com/book/"],
        )

        self.assertEqual(matched_excursion.booking_url, "https://example.com/book/")
        self.assertIsNone(unmatched_excursion.booking_url)
        self.assertEqual(len(warnings), 1)
        self.assertIn("Talkeetna", warnings[0])

    def test_research_targets_added_hubs_and_ideas_and_lists_grounded_urls(self) -> None:
        config_path = Path(__file__).resolve().parents[1] / "trip_config.yaml"
        base_config = AK_agent.load_trip_config(str(config_path))
        selected_places = [
            hub for hub in base_config["preferred_hubs"]
            if not hub.startswith("Seward")
        ]
        selected_places.extend(
            location["name"]
            for location in base_config["excursions_config"]["locations"]
            if location.get("phase") == "Cruise Port"
        )
        selected_places.append("Talkeetna")
        config = build_agent_config(
            base_config,
            base_config["land_dates"],
            selected_places,
            base_config["excursions_config"]["activity_interests"]
            + ["River fishing excursion"],
            "",
            [
                {
                    "name": "Talkeetna",
                    "type": "Land Hub",
                    "phase": "Land Hub",
                    "region": "Matanuska-Susitna Valley",
                }
            ],
        )
        queries: list[str] = []

        class FakeDDGS:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def text(self, query, max_results):
                queries.append(query)
                if "Avis" in query:
                    raise RuntimeError("research service unavailable")
                if "Talkeetna" in query:
                    return [{"href": "https://talkeetna.example/book/", "title": "Talkeetna booking", "body": "Bookings"}]
                if "River fishing excursion" in query:
                    return [{"href": "https://fishing.example/river", "title": "River fishing", "body": "Bookings"}]
                return []

        with (
            patch.object(AK_agent, "DDGS", FakeDDGS),
            patch.object(AK_agent.time, "sleep"),
        ):
            result = AK_agent.research_node({"config": config})

        self.assertTrue(any("Talkeetna" in query for query in queries))
        self.assertTrue(any("River fishing excursion" in query for query in queries))
        self.assertFalse(any("Seward" in query for query in queries))
        self.assertIn("https://talkeetna.example/book/", result["verified_booking_urls"])
        self.assertIn("https://fishing.example/river", result["verified_booking_urls"])
        self.assertIn("VERIFIED HTTPS BOOKING URL INVENTORY", result["research_context"])
        self.assertIn("https://talkeetna.example/book/", result["research_context"])
        self.assertIn("Research query failed", result["research_context"])
        self.assertIn("research service unavailable", result["research_context"])


if __name__ == "__main__":
    unittest.main()
