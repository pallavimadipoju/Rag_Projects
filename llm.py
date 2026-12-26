# import os
# from openai import OpenAI  # Groq's API is OpenAI-compatible

# MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


# def get_client():
#     key = os.getenv("GROQ_API_KEY")
#     if not key:
#         raise RuntimeError("Set the GROQ_API_KEY environment variable first")
#     return OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")

# def get_available_models():
#     """Fetch all models available through the Groq API key."""
#     client = get_client()

#     try:
#         models = client.models.list()

#         available_models = [
#             model.id for model in models.data
#         ]

#         print("\nAvailable Groq Models:")
#         for index, model in enumerate(available_models, start=1):
#             print(f"{index}. {model}")

#         return available_models

#     except Exception as e:
#         print(f"Error fetching models: {e}")
#         return []


# if __name__ == "__main__":
#     get_available_models()

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def get_client():
    key = os.getenv("GROQ_API_KEY")

    if not key:
        raise RuntimeError("GROQ_API_KEY not found. Check your .env file.")

    print("API key loaded successfully!")

    return OpenAI(
        api_key=key,
        base_url="https://api.groq.com/openai/v1"
    )


def get_available_models():
    print("Fetching available Groq models...", flush=True)

    try:
        client = get_client()

        models = client.models.list()

        print("\nAvailable Groq Models:", flush=True)

        if not models.data:
            print("No models returned.")
            return []

        available_models = []

        for index, model in enumerate(models.data, start=1):
            print(f"{index}. {model.id}", flush=True)
            available_models.append(model.id)

        return available_models

    except Exception as e:
        print(f"API Error: {type(e).__name__}: {e}", flush=True)
        return []


if __name__ == "__main__":
    print("Python script started!", flush=True)
    get_available_models()
