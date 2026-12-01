"""Unit tests for Gemini shelf inspection, Q&A dialogue, and visualizer."""

import unittest
from pathlib import Path

from vision import DetectedProduct, GeminiShelfClient, ShelfAnalyzer, ShelfVisualizer


class TestShelfQA(unittest.TestCase):

    def setUp(self):
        self.image_path = Path("data/sample_cvs_shelf.jpg")
        self.analyzer = ShelfAnalyzer()

    def test_shelf_inspection_products_and_summary(self):
        inspection = self.analyzer.inspect_shelf(self.image_path)

        self.assertIsNotNone(inspection)
        self.assertGreater(len(inspection.spoken_summary), 20)
        self.assertGreaterEqual(len(inspection.products), 3)

        # Check product data completeness
        for p in inspection.products:
            self.assertTrue(len(p.name) > 0)
            self.assertTrue(len(p.brand) > 0)
            self.assertEqual(len(p.box_2d), 4)
            ymin, xmin, ymax, xmax = p.box_2d
            self.assertGreaterEqual(ymin, 0)
            self.assertLessEqual(ymax, 1000)
            self.assertGreater(ymax, ymin)
            self.assertGreater(xmax, xmin)

    def test_conversational_qa(self):
        self.analyzer.inspect_shelf(self.image_path)

        # Query oil-free
        ans_oil = self.analyzer.ask("Which one is oil-free?")
        self.assertIn("Neutrogena", ans_oil)

        # Query dry skin
        ans_dry = self.analyzer.ask("What do you recommend for dry skin?")
        self.assertIn("CeraVe", ans_dry)

    def test_target_locking_and_coordinates(self):
        self.analyzer.inspect_shelf(self.image_path)

        # Target selection query
        ans_target = self.analyzer.ask("I want the CeraVe, please guide my hand")
        self.assertIn("Target locked", ans_target)
        self.assertIsNotNone(self.analyzer.selected_target)
        self.assertEqual(self.analyzer.selected_target.brand, "CeraVe")

        # Pixel bounding box calculation
        pixel_box = self.analyzer.get_target_pixel_box()
        self.assertIsNotNone(pixel_box)
        x1, y1, x2, y2 = pixel_box
        self.assertGreater(x2, x1)
        self.assertGreater(y2, y1)

    def test_shelf_visualizer_rendering(self):
        inspection = self.analyzer.inspect_shelf(self.image_path)
        test_out = Path("data/test_detection_output.jpg")

        ShelfVisualizer.draw_detections(
            image_path=self.image_path,
            inspection=inspection,
            target_product_id="p1",
            output_path=test_out,
        )

        self.assertTrue(test_out.exists())
        self.assertGreater(test_out.stat().st_size, 1000)

        # Clean up
        test_out.unlink(missing_ok=True)

    def test_live_qa_includes_image_context_and_history(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        client = GeminiShelfClient(api_key="dummy-key")
        client.client = MagicMock()
        client.last_image_bytes = b"fake-jpeg-bytes"
        client.last_image_mime_type = "image/jpeg"
        client.last_inspection = ShelfAnalyzer().inspect_shelf(self.image_path)
        client.last_inspection.is_simulated = False

        client.client.models.generate_content.return_value = SimpleNamespace(
            text="The CeraVe tub is on the left."
        )

        ans = client.ask_question("Where is the CeraVe?")
        self.assertEqual(ans, "The CeraVe tub is on the left.")

        call_kwargs = client.client.models.generate_content.call_args.kwargs
        contents = call_kwargs["contents"]
        self.assertEqual(len(contents), 2)  # [image_part, prompt]
        self.assertIn("CeraVe Moisturizing Cream", contents[1])
        self.assertEqual(len(client.conversation_history), 2)


if __name__ == "__main__":
    unittest.main()

