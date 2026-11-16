import os
from dotenv import load_dotenv
from google import genai

# Load GOOGLE_API_KEY from .env
load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

print("Testing direct Google Gemini API...")

response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents="Say only: Google API connection is working."
)

print("\nRESULT:")
print(response.text)