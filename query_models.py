import os, time
import google.generativeai as genai
from groq import Groq
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.environ["GEMINI_API_KEY"])
groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
hf_client   = InferenceClient(token=os.environ["HF_TOKEN"])

def _retry(fn, retries=3, delay=10):
    for i in range(retries):
        try:
            return fn()
        except Exception as e:
            if i == retries - 1: raise
            print(f"Retry {i+1} after error: {e}"); time.sleep(delay)

def query_gemini_flash(prompt: str) -> str:
    m = genai.GenerativeModel("gemini-1.5-flash",
            generation_config={"temperature": 0.0, "max_output_tokens": 512})
    return _retry(lambda: m.generate_content(prompt).text)

def query_gemini_pro(prompt: str) -> str:
    m = genai.GenerativeModel("gemini-1.5-pro",
            generation_config={"temperature": 0.0, "max_output_tokens": 512})
    return _retry(lambda: m.generate_content(prompt).text)

def query_llama(prompt: str) -> str:
    return _retry(lambda: groq_client.chat.completions.create(
        model="llama3-70b-8192",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0, max_tokens=512
    ).choices[0].message.content)

def query_mixtral(prompt: str) -> str:
    return _retry(lambda: groq_client.chat.completions.create(
        model="mixtral-8x7b-32768",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0, max_tokens=512
    ).choices[0].message.content)

def query_mistral(prompt: str) -> str:
    return _retry(lambda: hf_client.text_generation(
        prompt, model="mistralai/Mistral-7B-Instruct-v0.3",
        temperature=0.01, max_new_tokens=512
    ))

MODEL_MAP = {
    "gemini_flash": query_gemini_flash,
    "gemini_pro":   query_gemini_pro,
    "llama":        query_llama,
    "mixtral":      query_mixtral,
    "mistral":      query_mistral,
}
