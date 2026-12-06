import unittest
from pathlib import Path
from unittest.mock import patch

import AK_agent
from streamlit.testing.v1 import AppTest


class StreamlitPlaceInputTests(unittest.TestCase):
    def test_dropdown_and_custom_places_persist_and_reset_inputs(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        app = AppTest.from_file(str(app_path), default_timeout=30).run()

        self.assertFalse(app.exception, [str(error.value) for error in app.exception])
        self.assertIn("traveler_places", app.session_state)
        self.assertIn("place_selector", app.session_state)
        self.assertNotEqual(
            app.session_state["traveler_places"],
            app.session_state["place_selector"],
        )
        self.assertIn(
            "Traveler count: 5 (locked)",
            [caption.value for caption in app.caption],
        )
        self.assertEqual(
            [tab.label for tab in app.tabs],
            ["Itinerary", "Lodging", "Excursions & Fishing", "Additions & Notes"],
        )
        visible_input_labels = [
            widget.label.casefold()
            for widget in [*app.text_input, *app.text_area, *app.number_input]
        ]
        self.assertFalse(
            any(
                term in label
                for term in ("cruise", "rental", "budget", "tier", "output_")
                for label in visible_input_labels
            ),
            visible_input_labels,
        )

        app.multiselect[0].set_value(["Fairbanks"])
        next(button for button in app.button if button.label == "Add place").click()
        app.run()

        self.assertIn("Fairbanks", app.session_state["traveler_places"])
        self.assertEqual(app.session_state["place_selector"], [])

        custom_input = next(
            widget for widget in app.text_input
            if widget.label == "Or type a custom place"
        )
        custom_input.set_value("Ninilchik")
        next(button for button in app.button if button.label == "Add place").click()
        app.run()

        self.assertIn("Ninilchik", app.session_state["traveler_places"])
        custom_key = "ninilchik"
        self.assertEqual(
            app.session_state["traveler_custom_places"][custom_key]["phase"],
            "Land Hub",
        )
        self.assertEqual(
            next(
                widget for widget in app.text_input
                if widget.label == "Or type a custom place"
            ).value,
            "",
        )

        custom_input = next(
            widget for widget in app.text_input
            if widget.label == "Or type a custom place"
        )
        custom_input.set_value("Talkeetn")
        next(button for button in app.button if button.label == "Add place").click()
        app.run()
        self.assertNotIn("Talkeetn", app.session_state["traveler_places"])
        self.assertEqual(app.session_state["place_suggestion"], "Talkeetn")
        next(
            button
            for button in app.button
            if button.key == "add_custom_place_anyway"
        ).click()
        app.run()
        self.assertIn("Talkeetn", app.session_state["traveler_places"])
        self.assertEqual(app.session_state["place_suggestion"], "")

        self.assertEqual(
            next(widget for widget in app.text_input if widget.label == "Land dates").value,
            "May 31 - June 7, 2027",
        )
        self.assertEqual(
            [
                widget.label
                for widget in app.text_input
                if "date" in widget.label.casefold()
            ],
            ["Land dates"],
        )

        generated = {}

        def fake_invoke(payload):
            generated["config"] = payload["config"]
            return {
                "itinerary_html": "missing-itinerary.html",
                "lodging_html": "missing-lodging.html",
                "excursions_html": "missing-excursions.html",
            }

        with patch.object(AK_agent.alaska_agent, "invoke", side_effect=fake_invoke):
            next(
                button for button in app.button
                if button.label == "Generate Itinerary"
            ).click()
            app.run()

        generated_config = generated["config"]
        active_names = {
            place["name"] for place in generated_config["active_excursion_locations"]
        }
        self.assertIn("Ninilchik", active_names)
        self.assertIn("Talkeetn", active_names)
        self.assertFalse(app.exception, [str(error.value) for error in app.exception])
        self.assertFalse(app.exception, [str(error.value) for error in app.exception])


if __name__ == "__main__":
    unittest.main()
