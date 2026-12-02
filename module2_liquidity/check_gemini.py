"""Verify the new google-genai SDK + key, list Flash models. Run: python check_gemini.py"""
import os
from google import genai

client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))
print("✅ google-genai OK")
for m in client.models.list():
    if "flash" in m.name:
        print(" -", m.name)