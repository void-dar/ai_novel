from pathlib import Path
import unittest

FRONTEND_PATH = Path(__file__).parents[1] / "frontend" / "index.html"


class FrontendRouteTests(unittest.TestCase):
    def test_root_serves_the_frontend_html(self):
        try:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient
            from ai_novel.routes.frontend import router as frontend_router
        except ModuleNotFoundError as error:
            if error.name == "fastapi":
                self.skipTest("FastAPI is not installed in the active Python environment")
            raise

        app = FastAPI()
        app.include_router(frontend_router)

        with TestClient(app) as client:
            response = client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"].split(";")[0], "text/html")
        self.assertEqual(response.text, FRONTEND_PATH.read_text(encoding="utf-8"))


class FrontendMarkupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = FRONTEND_PATH.read_text(encoding="utf-8")

    def test_workspace_nav_tabs_expose_the_active_view_accessibly(self):
        # Replaced the old collapsible left/right rail design with a
        # tab-based header nav (Read / Generate / References / Story); the
        # active tab must be exposed to assistive tech via aria-current,
        # not just a visual "active" class.
        self.assertIn('<nav class="app-nav" aria-label="Workspace sections">', self.html)
        for view in ("reader", "generation", "references", "story"):
            self.assertIn(f"currentView === '{view}' ? 'page' : null", self.html)

    def test_vue_mounts_outside_the_element_with_reactive_dark_mode_class(self):
        self.assertIn('<div id="app-root">', self.html)
        self.assertIn(".mount('#app-root')", self.html)
        self.assertRegex(
            self.html,
            r'<div id="app"[^>]*:class="\{ \x27dark-reading\x27: darkMode \}"',
        )

    def test_tablet_right_collapse_keeps_the_two_column_grid_and_left_collapse(self):
        self.assertIn(
            "#app.right-collapsed { grid-template-columns: 15rem minmax(20rem, 1fr); }",
            self.html,
        )
        self.assertIn(
            "#app.left-collapsed.right-collapsed { grid-template-columns: 5rem minmax(20rem, 1fr); }",
            self.html,
        )

    def test_dark_reading_uses_its_dark_ink_for_page_text(self):
        self.assertIn(".dark-reading { --page:", self.html)
        self.assertRegex(self.html, r"\.dark-reading\s*\{[^}]*color:\s*var\(--ink\)")

    def test_global_error_retry_control_has_recommended_hit_height(self):
        self.assertRegex(
            self.html,
            r"\.global-error button\s*\{[^}]*min-height:\s*2\.75rem",
        )


if __name__ == "__main__":
    unittest.main()
