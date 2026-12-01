from pathlib import Path


EXAMPLE_ENV = Path(__file__).resolve().parents[1] / ".env.example"


def host_test_environment(model_dir: str) -> dict[str, str]:
    """Use the production template with host paths and a mocked OCR runtime."""
    return {
        "IMAGE_TRANSLATION_ENV_FILE": str(EXAMPLE_ENV),
        "PROMPTS_DIR": "configs/prompts",
        "NO_TRANSLATE_TERMS_FILE": "configs/no_translate_terms.json",
        "OCR_TEXTLINE_MODEL_DIR": model_dir,
        "OCR_DETECTION_MODEL_DIR": model_dir,
        "OCR_RECOGNITION_MODEL_DIR": model_dir,
        "TASK_SERVICE_BASE_URL": "",
    }
