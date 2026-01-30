import os
import shutil
import logging
import re
import asyncio
import pandas as pd
import httpx
import io
import uuid
import json
from datetime import datetime, timezone
from urllib.parse import urlparse
from typing import Optional, Dict, Any, List, Tuple
import requests

# FastAPI Imports
from fastapi import FastAPI, Request, UploadFile, File, BackgroundTasks, Form
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# --- Graphiti & Gemini Imports ---
from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType
from graphiti_core.llm_client import LLMConfig
from graphiti_core.llm_client.gemini_client import GeminiClient
from graphiti_core.embedder.gemini import GeminiEmbedder, GeminiEmbedderConfig

# ✅ CRITICAL IMPORT FOR THE FIX
from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_MMR
from google import genai 

# --- Reranker Import ---
try:
    from graphiti_core.cross_encoder.client import CrossEncoderClient
except ImportError:
    from graphiti_core.cross_encoder import CrossEncoderClient

# --- APP SETUP ---
load_dotenv() 
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("GraphitiServer")

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Add CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 1. CONFIGURATION
# ==========================================
# Flowise Configuration - Read from environment variables
FLOWISE_CHATFLOW_ID = os.environ.get('FLOWISE_CHATFLOW_ID')
FLOWISE_BASE_URL = os.environ.get('FLOWISE_BASE_URL')
FLOWISE_API_URL = f"{FLOWISE_BASE_URL}/api/v1/prediction/{FLOWISE_CHATFLOW_ID}"

NEO4J_URI = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
NEO4J_USER = os.environ.get('NEO4J_USER', 'neo4j')
NEO4J_PASSWORD = os.environ.get('NEO4J_PASSWORD', 'password') 

LEMLIST_API_KEY = os.environ.get("LEMLIST_API_KEY")
LEMLIST_CAMPAIGN_ID = os.environ.get("LEMLIST_CAMPAIGN_ID", "") 

file_store = {}

# --- GOOGLE VERTEX SETUP ---
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "gcp-service-account.json"
GEMINI_MODEL = "gemini-2.5-pro"
GEMINI_EMBED_MODEL = "text-embedding-004" 

# ==========================================
# 2. HELPER CLASSES
# ==========================================

class SimpleReranker(CrossEncoderClient):
    """
    A dummy reranker that bypasses OpenAI requirements.
    It inherits from CrossEncoderClient to satisfy Pydantic validation.
    """
    def __init__(self):
        pass

    async def rank(self, query: str, documents: List[str], top_k: Optional[int] = None) -> List[str]:
        # Return the documents exactly as they were found
        return documents[:top_k] if top_k else documents

# ==========================================
# 3. ONTOLOGY DEFINITION
# ==========================================

class Person(BaseModel):
    headline: Optional[str] = Field(None, description="The person's professional headline.")
    linkedin_url: Optional[str] = Field(None, description="The full URL of the person's LinkedIn profile.")
    email: Optional[str] = Field(None, description="The primary contact email address for the person.")
    follower_count: Optional[int] = Field(None, description="The number of followers the person has.")
    connection_count: Optional[str] = Field(None, description="The number of connections, often as a string like '500+'.")
    about_summary: Optional[str] = Field(None, description="The original 'About' text from the person's profile.")
    professional_summary: Optional[str] = Field(None, description="A generated, professional summary about the person.")

class Company(BaseModel):
    linkedin_url: Optional[str] = Field(None, description="The full URL of the company's LinkedIn page.")
    industry: Optional[str] = Field(None, description="The industry the company operates in.")

class EducationalInstitution(BaseModel):
    linkedin_url: Optional[str] = Field(None, description="The full URL of the institution's LinkedIn page.")

class Skill(BaseModel):
    category: Optional[str] = Field(None, description="A broader category for the skill (e.g., 'Programming Language').")

class Project(BaseModel):
    start_date: Optional[str] = Field(None, description="The start date of the project.")
    end_date: Optional[str] = Field(None, description="The end date of the project.")
    description: Optional[str] = Field(None, description="A detailed description of the project.")
    
class Location(BaseModel):
    city: Optional[str] = Field(None, description="The city of the location.")
    state: Optional[str] = Field(None, description="The state or province of the location.")
    country: Optional[str] = Field(None, description="The country of the location.")

class WorksAt(BaseModel):
    job_title: Optional[str] = Field(None, description="The job title or role held.")
    employment_type: Optional[str] = Field(None, description="The type of employment (e.g., 'Full-time').")
    location: Optional[str] = Field(None, description="The location of this specific job.")
    description: Optional[str] = Field(None, description="A description of the role and responsibilities.")
    is_current: Optional[bool] = Field(None, description="A boolean flag indicating if this is the person's current job.")
    start_date: Optional[str] = Field(None, description="The start date of the employment.")
    end_date: Optional[str] = Field(None, description="The end date of the employment, or 'Present'.")

class LocatedIn(BaseModel):
    context: Optional[str] = Field("General", description="Context for the location (e.g., 'Primary Residence').")

class Attended(BaseModel):
    degree: Optional[str] = Field(None, description="The degree obtained (e.g., 'M.Phil.').")
    field_of_study: Optional[str] = Field(None, description="The field of study for the degree.")
    start_year: Optional[int] = Field(None, description="The start year of the education program.")
    end_year: Optional[int] = Field(None, description="The end year of the education program.")

class HasSkill(BaseModel):
    proficiency_level: Optional[str] = Field("Mentioned", description="An inferred proficiency level (e.g., 'Expert').")

class WorkedOn(BaseModel):
    role: Optional[str] = Field(None, description="The person's role on the project.")

class EmailEntity(BaseModel):
    address: Optional[str] = Field(None, description="The email address value.")
    type: Optional[str] = Field(None, description="Type of email, e.g., work, personal.")

class HasEmail(BaseModel):
    primary: Optional[bool] = Field(True, description="Whether this is the primary email for the person.")

class HasLinkedin(BaseModel):
    profile_url: Optional[str] = Field(None, description="The LinkedIn profile URL.")

entity_types = { "Person": Person, "Company": Company, "EducationalInstitution": EducationalInstitution, "Skill": Skill, "Project": Project, "Location": Location, "Email": EmailEntity }
edge_types = { "WorksAt": WorksAt, "LocatedIn": LocatedIn, "Attended": Attended, "HasSkill": HasSkill, "WorkedOn": WorkedOn, "HasEmail": HasEmail , "HasLinkedin": HasLinkedin }
edge_type_map = {
    ("Person", "Company"): ["WorksAt"],
    ("Person", "EducationalInstitution"): ["Attended"],
    ("Person", "Skill"): ["HasSkill"],
    ("Person", "Project"): ["WorkedOn"],
    ("Person", "Location"): ["LocatedIn"],
    ("Company", "Location"): ["LocatedIn"],
    ("Person", "Email"): ["HasEmail"],
}

# ==========================================
# 4. BACKGROUND PROCESSOR
# ==========================================

async def process_excel_background(file_path: str):
    logger.info(f"🚀 Background Task Started for: {file_path}")
    try:
        # 1. READ PROJECT ID
        try:
            with open("gcp-service-account.json", "r") as f:
                creds = json.load(f)
                project_id = creds.get("project_id")
        except FileNotFoundError:
            raise FileNotFoundError("Could not find 'gcp-service-account.json'.")

        if not project_id:
            raise ValueError("Could not find 'project_id' inside credentials.json")

        # 2. CREATE CLIENTS
        vertex_client = genai.Client(
            vertexai=True,
            project=project_id,
            location="us-central1"
        )

        gemini_client = GeminiClient(
            config=LLMConfig(model=GEMINI_MODEL),
            client=vertex_client
        )

        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
        os.environ["GOOGLE_CLOUD_LOCATION"] = "us-central1"
        
        gemini_embedder = GeminiEmbedder(
            config=GeminiEmbedderConfig(
                embedding_model=GEMINI_EMBED_MODEL,
                embedding_dim=768 
            ),
            client=vertex_client
        )
        
        # 3. INITIALIZE GRAPHITI
        graphiti = Graphiti(
            NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
            llm_client=gemini_client,
            embedder=gemini_embedder,
            cross_encoder=SimpleReranker() 
        )

        await graphiti.build_indices_and_constraints()
        logger.info(f"Graphiti connected to Local Neo4j using Vertex Project: {project_id}")

        df = pd.read_excel(file_path).fillna("")
        total = len(df)
        logger.info(f"Processing {total} rows...")

        for index, row in df.iterrows():
            row_text_parts = [f"{col}: {val}" for col, val in row.items() if val]

            # Promote email into a distinct Email entity hint for the LLM/ingestor
            try:
                email_columns = [c for c in df.columns if 'email' in c.lower()]
                email_val = None
                for c in email_columns:
                    val = str(row[c]).strip()
                    if val and val.lower() not in ['nan', 'none']:
                        email_val = val
                        break
                if email_val:
                    row_text_parts.append(f"Email: {email_val}")
                    row_text_parts.append(f"Email Entity: address={email_val}; type=work")
            except Exception as _e:
                logger.debug(f"Email entity enrichment failed: {_e}")

            row_text = "\n".join(row_text_parts)
            name_col = next((col for col in df.columns if 'name' in col.lower()), None)
            record_name = str(row[name_col]).strip() if name_col and row[name_col] else f"Row {index + 1}"

            logger.info(f"⏳ Ingesting ({index+1}/{total}): {record_name}")
            
            await graphiti.add_episode(
                name=f"OSINT Profile: {record_name}",
                episode_body=row_text,
                source=EpisodeType.text,
                source_description=f"Web Upload - {os.path.basename(file_path)}",
                reference_time=datetime.now(timezone.utc),
                entity_types=entity_types,
                edge_types=edge_types,
                edge_type_map=edge_type_map
            )
        
        logger.info("✅ Background Ingestion Complete!")

    except Exception as e:
        logger.error(f"❌ Error in background task: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if 'graphiti' in locals():
            await graphiti.close()
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Cleaned up {file_path}")

# ==========================================
# 5. ROUTES
# ==========================================

# --- Text Extractors ---
class ChatRequest(BaseModel):
    query: str

def extract_all_people(text):
    """
    Extract all available information about people from Flowise response text.
    Handles various formats and extracts all possible fields.
    """
    people = []
    chunks = re.split(r'(?i)(?=Name:)', text)
    for chunk in chunks:
        if not chunk.strip():
            continue
            
        person = {}
        
        # Extract Name
        name_match = re.search(r'Name:\s*(.*?)(?:\n|$|,|Email|Company|LinkedIn|Headline|Summary|About)', chunk, re.IGNORECASE)
        if name_match: 
            person['name'] = name_match.group(1).strip().rstrip(',').rstrip('.')
        
        # Extract Email - try multiple patterns
        email_match = None
        # Pattern 1: Email: email@domain.com
        email_match = re.search(r'(?:Email|E-mail|email|E-Mail)[:\s]*([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})', chunk, re.IGNORECASE)
        # Pattern 2: Just find any email address in the chunk
        if not email_match:
            email_match = re.search(r'([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})', chunk, re.IGNORECASE)
        if email_match:
            person['email'] = email_match.group(1).strip()
            logger.debug(f"📧 Extracted email: {person['email']} for person: {person.get('name', 'Unknown')}")
        
        # Extract Company
        company_patterns = [
            r'(?:Company|Works at|at|Organization)[:\s]*(.*?)(?:\n|$|,|Email|LinkedIn|Headline|Summary)',
            r'\sat\s+([A-Z][\w\s\.&]+?)(?:\n|$|\.|,|Email|LinkedIn)',
            r'Company:\s*(.*?)(?:\n|$)',
        ]
        for pattern in company_patterns:
            company_match = re.search(pattern, chunk, re.IGNORECASE)
            if company_match:
                person['company'] = company_match.group(1).strip().rstrip(',').rstrip('.')
                break
        
        # Extract LinkedIn URL
        linkedin_match = re.search(r'(?:LinkedIn|LinkedIn URL|Profile)[:\s]*(https?://(?:www\.)?linkedin\.com/[^\s\n]+)', chunk, re.IGNORECASE)
        if linkedin_match:
            person['linkedin_url'] = linkedin_match.group(1).strip()
        
        # Extract Headline/Title
        headline_patterns = [
            r'(?:Headline|Title|Position|Role)[:\s]*(.*?)(?:\n|$|,|Company|Email|LinkedIn|Summary)',
            r'Headline:\s*(.*?)(?:\n|$)',
        ]
        for pattern in headline_patterns:
            headline_match = re.search(pattern, chunk, re.IGNORECASE)
            if headline_match:
                person['headline'] = headline_match.group(1).strip().rstrip(',').rstrip('.')
                break
        
        # Extract Follower Count
        follower_match = re.search(r'(?:Followers|Follower Count)[:\s]*(\d+[KM]?\+?)', chunk, re.IGNORECASE)
        if follower_match:
            person['follower_count'] = follower_match.group(1).strip()
        
        # Extract Connection Count
        connection_match = re.search(r'(?:Connections|Connection Count)[:\s]*(\d+[KM]?\+?)', chunk, re.IGNORECASE)
        if connection_match:
            person['connection_count'] = connection_match.group(1).strip()
        
        # Extract About/Summary
        summary_patterns = [
            r'(?:About|Summary|Professional Summary|Description)[:\s]*(.*?)(?:\n\n|\n(?=Name:)|$)',
            r'About:\s*(.*?)(?:\n\n|$)',
        ]
        for pattern in summary_patterns:
            summary_match = re.search(pattern, chunk, re.IGNORECASE | re.DOTALL)
            if summary_match:
                summary_text = summary_match.group(1).strip()
                if len(summary_text) > 500:
                    summary_text = summary_text[:500] + "..."
                person['about_summary'] = summary_text
                break
        
        # Extract Location
        location_match = re.search(r'(?:Location|City|Based in)[:\s]*(.*?)(?:\n|$|,|Email|Company)', chunk, re.IGNORECASE)
        if location_match:
            person['location'] = location_match.group(1).strip().rstrip(',').rstrip('.')
        
        # Extract Skills
        skills_match = re.search(r'(?:Skills|Expertise)[:\s]*(.*?)(?:\n|$|,|Email|Company|Summary)', chunk, re.IGNORECASE)
        if skills_match:
            person['skills'] = skills_match.group(1).strip().rstrip(',').rstrip('.')
        
        # Extract Phone
        phone_match = re.search(r'(?:Phone|Phone Number|Mobile)[:\s]*([\+]?[\d\s\-\(\)]+)', chunk, re.IGNORECASE)
        if phone_match:
            person['phone'] = phone_match.group(1).strip()
        
        # Add person if we have at least a name
        if person.get('name'):
            people.append(person)
        # Also add if we have email or LinkedIn URL even without name
        elif person.get('email') or person.get('linkedin_url'):
            if not person.get('name'):
                person['name'] = person.get('email', '').split('@')[0] if person.get('email') else 'Unknown'
            people.append(person)
    
    return people

#def process_lemlist_sync(df: pd.DataFrame, api_key: str, campaign_id: str):
 #   logger.info(f"🔄 Starting Lemlist Sync for {len(df)} rows...")
    
  #  # 1. Define simple email regex
   # email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    
    #url = f"https://api.lemlist.com/api/campaigns/{campaign_id}/leads"
    
    #success_count = 0
    
    #for index, row in df.iterrows():
     #   try:
      #      email = str(row.get('email', '')).strip()
            
            # 2. Check for empty, NaN, OR invalid format
       #     if not email or email.lower() == 'nan' or not re.match(email_pattern, email):
        #        logger.warning(f"⚠️ Skipping invalid email at row {index}: {email}")
         #       continue

          #  name = str(row.get('name', ''))
           # payload = {
            #    "email": email,
             #   "firstName": name.split(' ')[0] if name else "",
              #  "companyName": str(row.get('company', '')),
               # "icebreaker": "I saw your profile on LinkedIn."
            
            
            # 3. Send Request
            #response = requests.post(url, json=payload, auth=(api_key, ''))
            
            #if response.status_code in [200, 201]:
             #   success_count += 1
            #else:
             #   logger.error(f"❌ Failed to add {email}: {response.text}")
                
        #except Exception as e:
         #   logger.error(f"❌ Error processing row {index}: {e}")
          #  continue

    #logger.info(f"✅ Lemlist Sync Complete. Successfully added {success_count} leads.")
def process_lemlist_sync(df: pd.DataFrame, api_key: str, campaign_id: str):
    logger.info(f"🔄 Starting Lemlist Sync for {len(df)} rows...")
    
    # 1. Define simple email regex
    email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    
    url = f"https://api.lemlist.com/api/campaigns/{campaign_id}/leads"
    
    success_count = 0
    
    for index, row in df.iterrows():
        try:
            email = str(row.get('email', '')).strip()
            
            # 2. Check for empty, NaN, OR invalid format
            if not email or email.lower() == 'nan' or not re.match(email_pattern, email):
                logger.warning(f"⚠️ Skipping invalid email at row {index}: {email}")
                continue

            name = str(row.get('name', ''))
            
            # --- NEW: Extract LinkedIn URL ---
            # Checks for 'linkedin_url' (from your extractor) or just 'linkedin'
            linkedin_url = str(row.get('linkedin_url', row.get('linkedin', ''))).strip()
            
            # Clean up 'nan' string if pandas read empty cell as string "nan"
            if linkedin_url.lower() == 'nan' or linkedin_url.lower() == 'none': 
                linkedin_url = ""

            payload = {
                "email": email,
                "firstName": name.split(' ')[0] if name else "",
                "companyName": str(row.get('company', '')),
                "icebreaker": "I saw your profile on LinkedIn.",
                "linkedinUrl": linkedin_url  # <--- CRITICAL ADDITION
            }
            
            # 3. Send Request
            response = requests.post(url, json=payload, auth=(api_key, ''))
            
            if response.status_code in [200, 201]:
                success_count += 1
            else:
                logger.error(f"❌ Failed to add {email}: {response.text}")
                
        except Exception as e:
            logger.error(f"❌ Error processing row {index}: {e}")
            continue

    logger.info(f"✅ Lemlist Sync Complete. Successfully added {success_count} leads.")
@app.get("/", response_class=HTMLResponse)
async def search_page(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/sync", response_class=HTMLResponse)
async def sync_page(request: Request):
    return templates.TemplateResponse("sync.html", {"request": request})

@app.post("/api/chat")
async def chat_endpoint(chat_req: ChatRequest):
    try:
        logger.info(f"📨 Received chat request: {chat_req.query}")
        query = chat_req.query.lower()
        people_list = []
        # Request comprehensive information from Flowise
        strict_query = f"""{query} 

Please provide detailed information for each person found, including:
- Name
- Email
- Company/Organization
- LinkedIn URL (if available)
- Headline/Job Title
- Location
- Skills/Expertise
- Follower Count (if available)
- Connection Count (if available)
- About/Summary (if available)
- Phone Number (if available)

Format each person's information clearly with labels like:
Name: [Name]
Email: [Email]
Company: [Company]
LinkedIn: [URL]
Headline: [Title]
Location: [Location]
Skills: [Skills]
Followers: [Count]
Connections: [Count]
About: [Summary]
Phone: [Number]

Separate each person with a blank line or clear delimiter."""
        
        payload = { "question": strict_query, "overrideConfig": {"returnIntermediateSteps": False} }
        
        logger.info(f"🔗 Calling Flowise at: {FLOWISE_API_URL}")
        logger.info(f"📤 Payload: {payload}")
        
        response = None
        try:
            logger.info("⏳ Sending POST request to Flowise (async)...")
            # Use async httpx for better FastAPI compatibility
            async with httpx.AsyncClient(timeout=300.0) as client:
                response = await client.post(
                    FLOWISE_API_URL, 
                    json=payload, 
                    headers={"Content-Type": "application/json"}
                )
            logger.info(f"📥 Flowise response received! Status: {response.status_code}")
            logger.info(f"📥 Response headers: {dict(response.headers)}")
        except httpx.ConnectError as e:
            logger.error(f"❌ Connection error to Flowise: {e}")
            logger.error(f"❌ Error type: {type(e).__name__}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
            return JSONResponse({"status": "error", "message": "Could not connect to Flowise at localhost:3000. Is it running?"}, status_code=502)
        except httpx.TimeoutException as e:
            logger.error(f"❌ Timeout error: {e}")
            logger.error(f"❌ Error type: {type(e).__name__}")
            return JSONResponse({"status": "error", "message": "Flowise request timed out. The query may be too complex or Flowise is slow."}, status_code=504)
        except httpx.HTTPStatusError as e:
            logger.error(f"❌ HTTP status error: {e}")
            logger.error(f"❌ Response: {e.response.text[:500] if e.response else 'No response'}")
            return JSONResponse({"status": "error", "message": f"Flowise returned error status {e.response.status_code if e.response else 'unknown'}"}, status_code=500)
        except httpx.RequestError as e:
            logger.error(f"❌ Request error: {e}")
            logger.error(f"❌ Error type: {type(e).__name__}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
            return JSONResponse({"status": "error", "message": f"Error calling Flowise: {str(e)}"}, status_code=500)
        except Exception as e:
            logger.error(f"❌ Unexpected error during Flowise request: {e}")
            logger.error(f"❌ Error type: {type(e).__name__}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
            return JSONResponse({"status": "error", "message": f"Unexpected error: {str(e)}"}, status_code=500)

        if response is None:
            logger.error("❌ Response object is None - request may have failed silently")
            return JSONResponse({"status": "error", "message": "No response received from Flowise"}, status_code=500)
            
        if response.status_code == 200:
            try:
                data = response.json()
                logger.info(f"✅ Flowise response data keys: {data.keys() if isinstance(data, dict) else 'Not a dict'}")
                
                # Handle different response formats from Flowise
                final_message = ""
                if isinstance(data, dict):
                    # Try different possible keys for the response text
                    final_message = data.get('text', '') or data.get('answer', '') or data.get('response', '') or str(data.get('data', ''))
                elif isinstance(data, str):
                    final_message = data
                else:
                    final_message = str(data)
                
                logger.info(f"📝 Extracted message length: {len(final_message)}")
                logger.info(f"📝 Message preview: {final_message[:200]}...")
                
                if not final_message:
                    logger.warning("⚠️ Empty response from Flowise")
                    return JSONResponse({"status": "error", "message": "Flowise returned an empty response. Please check your Flowise configuration."}, status_code=500)
                
                extracted = extract_all_people(final_message)
                logger.info(f"👥 Extracted {len(extracted)} people from response")
                
                # Log extraction details for debugging
                if extracted:
                    logger.info(f"📋 First person extracted: {extracted[0]}")
                    emails_found = sum(1 for p in extracted if p.get('email'))
                    logger.info(f"📧 Emails found in extraction: {emails_found} out of {len(extracted)}")
                
                people_list.extend(extracted)
            except json.JSONDecodeError as e:
                logger.error(f"❌ JSON decode error: {e}")
                logger.error(f"Response text: {response.text[:500]}")
                return JSONResponse({"status": "error", "message": f"Invalid JSON response from Flowise: {str(e)}"}, status_code=500)
        else:
            error_text = response.text[:500] if hasattr(response, 'text') else str(response)
            logger.error(f"❌ Flowise returned error status {response.status_code}: {error_text}")
            return JSONResponse({"status": "error", "message": f"Flowise Error (Status {response.status_code}): {error_text}"}, status_code=500)
            
        if not people_list: 
            logger.warning("⚠️ No people extracted from Flowise response")
            return JSONResponse({"status": "error", "message": f"No data found or format was incorrect. Flowise response: {final_message[:200]}..."}, status_code=400)

        # Build Graph Data for Frontend
        nodes = [{"id": 0, "label": "Target", "group": "center"}]
        edges = []
        node_id = 1
        for p in people_list:
            p_id = node_id
            nodes.append({"id": p_id, "label": p.get('name'), "group": "person"})
            edges.append({"from": 0, "to": p_id})
            node_id += 1
            c_name = p.get('company', 'Unknown')
            existing_c = next((n for n in nodes if n['label'] == c_name and n['group'] == 'company'), None)
            if existing_c: c_id = existing_c['id']
            else:
                c_id = node_id
                nodes.append({"id": c_id, "label": c_name, "group": "company"})
                node_id += 1
            edges.append({"from": p_id, "to": c_id})

        # Create DataFrame with all extracted fields
        df = pd.DataFrame(people_list)
        
        # Define preferred column order (most important fields first)
        preferred_columns = ['name', 'email', 'company', 'headline', 'linkedin_url', 
                             'location', 'skills', 'phone', 'follower_count', 
                             'connection_count', 'about_summary']
        
        # Ensure all preferred columns exist (add empty columns if missing)
        for col in preferred_columns:
            if col not in df.columns:
                df[col] = None
        
        # Reorder columns: preferred ones first, then any others
        existing_columns = df.columns.tolist()
        ordered_columns = [col for col in preferred_columns if col in existing_columns]
        remaining_columns = [col for col in existing_columns if col not in preferred_columns]
        df = df[ordered_columns + remaining_columns]
        
        # Log what fields were extracted and sample data
        logger.info(f"📊 Excel columns: {list(df.columns)}")
        logger.info(f"📊 Number of people: {len(df)}")
        if len(df) > 0:
            logger.info(f"📊 Sample row: {df.iloc[0].to_dict()}")
            # Check if email column has any values
            email_count = df['email'].notna().sum() if 'email' in df.columns else 0
            logger.info(f"📊 Emails found: {email_count} out of {len(df)}")
        
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer: 
            df.to_excel(writer, index=False, sheet_name='Leads')
        excel_buffer.seek(0)
        file_id = str(uuid.uuid4())
        file_store[file_id] = excel_buffer.getvalue()

        logger.info(f"✅ Successfully processed {len(people_list)} leads")
        return {
            "status": "success", 
            "message": f"Found {len(people_list)} leads.",
            "download_url": f"/download/{file_id}", 
            "graph_data": {"nodes": nodes, "edges": edges}
        }
    except Exception as e:
        logger.error(f"❌ Unexpected error in chat_endpoint: {e}", exc_info=True)
        return JSONResponse({"status": "error", "message": f"Internal server error: {str(e)}"}, status_code=500)

@app.post("/api/sync-lemlist")
async def sync_lemlist(background_tasks: BackgroundTasks, file: UploadFile = File(...), api_key: str = Form(default=LEMLIST_API_KEY), campaign_id: str = Form(default=LEMLIST_CAMPAIGN_ID)):
    try:
        contents = await file.read()
        df = pd.read_excel(io.BytesIO(contents))
        df.columns = df.columns.str.lower()
        if 'email' not in df.columns: return JSONResponse({"status": "error", "message": "Excel needs 'email' column."}, status_code=400)
        background_tasks.add_task(process_lemlist_sync, df, api_key, campaign_id)
        return {"status": "success", "message": f"Syncing {len(df)} rows in background."}
    except Exception as e: return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

@app.post("/ingest", response_class=HTMLResponse)
async def ingest_file(request: Request, background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    temp_filename = f"temp_{int(datetime.now().timestamp())}_{file.filename}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    background_tasks.add_task(process_excel_background, temp_filename)
    
    return templates.TemplateResponse("index.html", {
        "request": request, 
        "message": f"Successfully received {file.filename}. Processing started in background!"
    })

@app.get("/download/{file_id}")
async def download_file(file_id: str):
    if file_id in file_store:
        return StreamingResponse(io.BytesIO(file_store[file_id]), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": "attachment; filename=leads.xlsx"})
    return JSONResponse({"error": "Expired"}, status_code=404)

# ==========================================
# 6. UPDATED SEARCH ENDPOINT FOR FLOWISE
# ==========================================

@app.post("/api/search")
async def search_graphiti(chat_req: ChatRequest):
    """
    Advanced Search including explicit Email entity properties in the context.
    """
    logger.info(f"🔎 Recipe Search received: {chat_req.query}")

    try:
        with open("gcp-service-account.json", "r") as f:
            creds = json.load(f)
            project_id = creds.get("project_id")

        vertex_client = genai.Client(vertexai=True, project=project_id, location="us-central1")
        
        gemini_embedder = GeminiEmbedder(
            config=GeminiEmbedderConfig(embedding_model=GEMINI_EMBED_MODEL, embedding_dim=768),
            client=vertex_client
        )
        gemini_client = GeminiClient(config=LLMConfig(model=GEMINI_MODEL), client=vertex_client)
        
        graphiti = Graphiti(
            NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
            llm_client=gemini_client,
            embedder=gemini_embedder,
            cross_encoder=SimpleReranker()
        )

        node_search_config = COMBINED_HYBRID_SEARCH_MMR.model_copy(deep=True)
        node_search_config.limit = 100

        search_results = await graphiti._search(query=chat_req.query, config=node_search_config)
        
        json_results = []
        
        if search_results and search_results.nodes:
            for node in search_results.nodes:
                item = {}
                name = node.name or "Unknown"
                summary = node.summary or ""
                labels = list(node.labels) if node.labels else []
                props = getattr(node, 'properties', {}) or {}

                description_parts = [f"Name: {name}"]

                # Prefer explicit Email entity-like properties
                email_val = None
                for k in ['email', 'email_id', 'address', 'primary_email', 'contact_email']:
                    v = props.get(k)
                    if v:
                        email_val = v
                        break
                if email_val:
                    description_parts.append(f"Email: {email_val}")

                # LinkedIn if present
                linkedin_val = None
                for k in ['linkedin_url', 'linkedin', 'linkedin_profile', 'profile_url']:
                    v = props.get(k)
                    if v and 'linkedin.com' in str(v):
                        linkedin_val = v
                        break
                if linkedin_val:
                    description_parts.append(f"LinkedIn: {linkedin_val}")

                # Include label for Email nodes
                if 'Email' in labels and not email_val:
                    # Some email nodes may store value in name
                    if name and '@' in name:
                        description_parts.append(f"Email: {name}")

                if labels:
                    description_parts.append(f"Type: {', '.join(labels)}")
                if summary:
                    description_parts.append(f"Summary: {summary}")

                description = ", ".join(description_parts)

                item['pageContent'] = description
                item['name'] = name
                item['metadata'] = {
                    "uuid": getattr(node, 'uuid', ''),
                    "labels": ",".join(labels),
                    "source": "Graphiti Node Search"
                }

                json_results.append(item)

        await graphiti.close()
        
        if not json_results:
             return {"results": [{"pageContent": "No results found using Hybrid Search.", "metadata": {}}]}

        return {"results": json_results}

    except Exception as e:
        logger.error(f"Search Error: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)