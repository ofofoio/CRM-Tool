"""
Test script to verify Flowise connection and response format
"""
import requests
import json
import time
import sys
import io
import os
from dotenv import load_dotenv

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Load environment variables
load_dotenv()

# Flowise Configuration - Read from environment variables
FLOWISE_CHATFLOW_ID = os.environ.get('FLOWISE_CHATFLOW_ID', '569e4b52-e83a-4037-a804-41866c9e680d')
FLOWISE_BASE_URL = os.environ.get('FLOWISE_BASE_URL', 'http://localhost:3000')
FLOWISE_API_URL = f"{FLOWISE_BASE_URL}/api/v1/prediction/{FLOWISE_CHATFLOW_ID}"

print("=" * 60)
print("Testing Flowise Connection")
print("=" * 60)

# Test 1: Simple connection test
print("\n1. Testing basic connection...")
try:
    response = requests.get("http://localhost:3000", timeout=5)
    print(f"   ✅ Flowise is reachable (Status: {response.status_code})")
except requests.exceptions.ConnectionError:
    print("   ❌ Cannot connect to Flowise at localhost:3000")
    print("   💡 Make sure Flowise is running!")
    exit(1)
except Exception as e:
    print(f"   ⚠️  Connection test error: {e}")

# Test 2: API endpoint test
print("\n2. Testing API endpoint...")
payload = {
    "question": "Hello, can you hear me?",
    "overrideConfig": {"returnIntermediateSteps": False}
}

print(f"   URL: {FLOWISE_API_URL}")
print(f"   Payload: {json.dumps(payload, indent=2)}")
print("   Sending request...")

start_time = time.time()
try:
    response = requests.post(
        FLOWISE_API_URL, 
        json=payload, 
        timeout=60,
        headers={"Content-Type": "application/json"}
    )
    elapsed = time.time() - start_time
    
    print(f"   ✅ Response received in {elapsed:.2f} seconds")
    print(f"   Status Code: {response.status_code}")
    print(f"   Response Headers: {dict(response.headers)}")
    
    if response.status_code == 200:
        try:
            data = response.json()
            print(f"   ✅ Valid JSON response")
            print(f"   Response keys: {list(data.keys()) if isinstance(data, dict) else 'Not a dict'}")
            print(f"   Response preview:")
            print(json.dumps(data, indent=2)[:500])
            
            # Check for common response fields
            if isinstance(data, dict):
                text_fields = ['text', 'answer', 'response', 'data', 'message']
                found_text = None
                for field in text_fields:
                    if field in data and data[field]:
                        found_text = data[field]
                        print(f"\n   ✅ Found text in field '{field}': {str(found_text)[:200]}...")
                        break
                
                if not found_text:
                    print(f"\n   ⚠️  No text found in common fields. Full response:")
                    print(json.dumps(data, indent=2))
        except json.JSONDecodeError as e:
            print(f"   ❌ Invalid JSON: {e}")
            print(f"   Response text: {response.text[:500]}")
    else:
        print(f"   ❌ Error status: {response.status_code}")
        print(f"   Response: {response.text[:500]}")
        
except requests.exceptions.Timeout:
    elapsed = time.time() - start_time
    print(f"   ❌ Request timed out after {elapsed:.2f} seconds")
    print("   💡 Flowise might be slow or stuck. Check Flowise logs.")
except requests.exceptions.ConnectionError as e:
    print(f"   ❌ Connection error: {e}")
    print("   💡 Make sure Flowise is running and the Chatflow ID is correct")
except Exception as e:
    print(f"   ❌ Unexpected error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("Test Complete")
print("=" * 60)
