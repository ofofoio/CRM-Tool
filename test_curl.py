import requests

url = "http://localhost:3000/api/v1/prediction/569e4b52-e83a-4037-a804-41866c9e680d"
payload = {"question": "Hey, how are you?"}

try:
    print(f"Sending request to {url}...")
    response = requests.post(url, json=payload)
    
    print(f"\nStatus Code: {response.status_code}")
    print("Response Body:")
    print(response.json())
    
except Exception as e:
    print(f"Error: {e}")