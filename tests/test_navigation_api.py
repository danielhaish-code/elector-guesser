from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import _visitor_ids, app
from electroguesser_schematics import SCHEMATIC_IDS
from sim_runner import _resolve_ngspice_executable


class NavigationPageTests(unittest.TestCase):
    def test_home_offers_tuning_and_electroguesser(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn('href="/tune"', response.text)
        self.assertIn('href="/electroguesser"', response.text)

    def test_tuning_page_starts_with_folded_examples_and_no_radio_or_amp_presets(self) -> None:
        response = TestClient(app).get("/tune")

        self.assertEqual(response.status_code, 200)
        self.assertIn('<details class="panel examples">', response.text)
        self.assertNotIn('data-preset="amp"', response.text)
        self.assertNotIn('data-preset="fm"', response.text)
        self.assertIn("Upload and tune", response.text)

    def test_electroguesser_is_a_separate_page_with_autocomplete_and_eight_guesses(self) -> None:
        response = TestClient(app).get("/electroguesser")

        self.assertEqual(response.status_code, 200)
        self.assertIn('list="device-options"', response.text)
        self.assertIn("8 guesses for each of 20 circuits", response.text)
        self.assertIn('id="next-button"', response.text)
        self.assertEqual(response.text.count('{ id: "'), 20)
        self.assertIn("/api/electroguesser/schematics/${encodeURIComponent(device.id)}", response.text)
        for schematic_id in SCHEMATIC_IDS:
            self.assertIn(f'id: "{schematic_id}"', response.text)

    def test_all_pages_show_the_shared_visitor_counter(self) -> None:
        client = TestClient(app)
        for path in ("/", "/tune", "/electroguesser"):
            with self.subTest(path=path):
                response = client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn('id="visitor-count"', response.text)
                self.assertIn('src="/static/visitor-counter.js"', response.text)
        self.assertEqual(client.get("/static/visitor-counter.js").status_code, 200)

    def test_evolve_reports_missing_ngspice_as_service_unavailable(self) -> None:
        with patch("app.ngspice_available", return_value=False):
            response = TestClient(app).post("/api/evolve", data={"preset": "amp"})

        self.assertEqual(response.status_code, 503)
        self.assertIn("NGSPICE_EXE", response.json()["detail"])

    def test_ngspice_executable_can_be_configured_for_cloud(self) -> None:
        with TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "ngspice"
            executable.touch()
            with patch.dict(os.environ, {"NGSPICE_EXE": str(executable)}):
                self.assertEqual(_resolve_ngspice_executable(), executable)


class VisitorCountTests(unittest.TestCase):
    def setUp(self) -> None:
        _visitor_ids.clear()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.client.close()
        _visitor_ids.clear()

    def test_one_browser_is_counted_once_across_site_pages(self) -> None:
        first_response = self.client.get("/")
        self.assertEqual(first_response.status_code, 200)
        visitor_id = self.client.cookies.get("site_visitor_id")
        self.assertTrue(visitor_id)

        self.client.get("/tune")
        self.client.get("/electroguesser")
        self.assertEqual(self.client.get("/api/visitor-count").json(), {"visitors": 1})

        other_client = TestClient(app)
        try:
            response = other_client.get("/electroguesser")
            self.assertEqual(response.status_code, 200)
            self.assertNotEqual(other_client.cookies.get("site_visitor_id"), visitor_id)
            self.assertEqual(
                other_client.get("/api/visitor-count").json(),
                {"visitors": 2},
            )
        finally:
            other_client.close()


if __name__ == "__main__":
    unittest.main()
