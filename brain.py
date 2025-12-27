import os
from groq import Groq
from dotenv import load_dotenv

# Load the secret .env file
load_dotenv()

# Get the key safely
API_KEY = os.getenv("GROQ_API_KEY")

# Check if key is missing
if not API_KEY:
    raise ValueError("API Key not found! Make sure you have a .env file with GROQ_API_KEY.")

client = Groq(api_key=API_KEY)

def ask_ai(text):
    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful voice assistant. Keep answers short (under 2 sentences)."
                },
                {
                    "role": "user",
                    "content": text
                }
            ],
            temperature=1,
            max_tokens=1024,
            top_p=1,
            stream=False,
            stop=None,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    print(ask_ai("Hello"))