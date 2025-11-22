import requests

resp = requests.post(
    "http://127.0.0.1:11434/api/generate",
    json={
        "model": "mistral",
        "prompt": "Hello World"
        }
)

print(resp.text)
