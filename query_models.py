import os, time
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

def _retry(fn, retries=3, delay=10):
    for i in range(retries):
        try:
            return fn()
        except Exception as e:
            if i == retries - 1: raise
            print(f"Retry {i+1} after error: {e}"); time.sleep(delay)

def query_gemma2(prompt: str) -> str:
    return _retry(lambda: groq_client.chat.completions.create(
        model="gemma2-9b-it",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0, max_tokens=512
    ).choices[0].message.content)

MODEL_MAP = {"gemma2-9b": query_gemma2}
