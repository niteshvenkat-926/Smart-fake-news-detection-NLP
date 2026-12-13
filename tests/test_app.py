"""Streamlit UI integration tests using streamlit.testing.v1.AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestStreamlitApp:
    """Automated UI tests verifying page rendering, validation, and predictions."""

    def test_app_renders_home_page_without_errors(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception
        assert len(at.sidebar.radio) == 1
        assert at.sidebar.radio[0].value == "Home"

    def test_navigation_to_all_pages(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()

        for page_name in [
            "News Prediction",
            "Model Performance",
            "Advanced Evaluation",
            "About Project",
            "Home",
        ]:
            at.sidebar.radio[0].set_value(page_name).run()
            assert not at.exception
            assert at.sidebar.radio[0].value == page_name

    def test_news_prediction_empty_input_shows_error(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        at.sidebar.radio[0].set_value("News Prediction").run()
        assert not at.exception

        # If model is trained, test Predict button with empty text
        predict_buttons = [b for b in at.button if b.label == "Predict"]
        if predict_buttons:
            predict_buttons[0].click().run()
            assert not at.exception
            assert len(at.error) >= 1

    def test_news_prediction_with_valid_article(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        at.sidebar.radio[0].set_value("News Prediction").run()

        predict_buttons = [b for b in at.button if b.label == "Predict"]
        if predict_buttons and len(at.text_area) > 0:
            at.text_area[0].set_value(
                "Reuters reports that federal economic policymakers met in Washington "
                "to discuss annual inflation projections and banking stability."
            ).run()
            predict_buttons = [b for b in at.button if b.label == "Predict"]
            predict_buttons[0].click().run()
            assert not at.exception
            # Expect warning disclaimer & info confidence explanation
            assert len(at.warning) >= 1
            assert len(at.info) >= 1

    def test_news_prediction_with_lime_checkbox(self):
        at = AppTest.from_file(APP_PATH, default_timeout=45)
        at.run()
        at.sidebar.radio[0].set_value("News Prediction").run()

        predict_buttons = [b for b in at.button if b.label == "Predict"]
        if predict_buttons and len(at.text_area) > 0 and len(at.checkbox) > 0:
            at.text_area[0].set_value(
                "WASHINGTON (Reuters) - Senate lawmakers passed the annual federal budget."
            ).run()
            at.checkbox[0].check().run()
            predict_buttons = [b for b in at.button if b.label == "Predict"]
            predict_buttons[0].click().run()
            assert not at.exception
            assert len(at.dataframe) >= 1
