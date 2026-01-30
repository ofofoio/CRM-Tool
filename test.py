import os
import requests
from dotenv import load_dotenv

# Load your API key
load_dotenv()
api_key = os.environ.get("GOOGLE_API_KEY")

if not api_key:
    print("❌ Error: GOOGLE_API_KEY not found in .env file.")
else:
    print(f"🔑 Checking models for key: {api_key[:10]}...")
    
    # URL to list models from Google AI Studio
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    
    try:
        response = requests.get(url)
        
        if response.status_code == 200:
            data = response.json()
            models = data.get('models', [])
            print(f"\n✅ SUCCESS! Found {len(models)} models available to you:\n")
            
            valid_models = []
            for m in models:
                # We only care about models that can generate text (content)
                if 'generateContent' in m.get('supportedGenerationMethods', []):
                    name = m['name'].replace('models/', '')
                    print(f"  • {name}")
                    valid_models.append(name)
            
            print("\n👉 ACTION: Pick one of the names above (e.g., 'gemini-1.5-flash')")
            print("   and paste it into your server.py file as GEMINI_LLM_MODEL")
            
        else:
            print(f"\n❌ API Error: {response.status_code}")
            print(f"Message: {response.text}")
            
    except Exception as e:
        print(f"\n❌ Connection Error: {e}")