import os
import shutil
import logging
import re
import asyncio
import pandas as pd
import requests
import io
import uuid
import json
from datetime import datetime, timezone
from urllib.parse import urlparse
from typing import Optional, Dict, Any, List, Tuple

# FastAPI Imports
from fastapi import FastAPI, Request, UploadFile, File, BackgroundTasks, Form
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Graphiti & OpenAI Imports
from openai import AsyncAzureOpenAI
from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType
from graphiti_core.llm_client import LLMConfig, OpenAIClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

# --- APP SETUP ---
load_dotenv() # This loads variables from your .env file
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("GraphitiServer")

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# ==========================================
# 1. CONFIGURATION (LOCAL SETUP)
# ==========================================

# [ACTION REQUIRED] Replace with your Local Flowise Chatflow ID
# 1. Go to localhost:3000 -> Open your Chatflow -> Click 'API' (top right) -> Copy the ID from the URL
FLOWISE_CHATFLOW_ID = "REPLACE_WITH_YOUR_ID" 
FLOWISE_API_URL = f"http://localhost:3000/api/v1/prediction/{FLOWISE_CHATFLOW_ID}"

# [ACTION REQUIRED] Local Neo4j Credentials
NEO4J_URI = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
NEO4J_USER = os.environ.get('NEO4J_USER', 'neo4j')
NEO4J_PASSWORD = os.environ.get('NEO4J_PASSWORD', 'password') 

# --- CHANGED: LEMLIST CONFIGURATION ---
# Now reads directly from your .env file
LEMLIST_API_KEY = os.environ.get("LEMLIST_API_KEY")

# We set a default here from .env, but the Frontend Input will override it if provided.
LEMLIST_CAMPAIGN_ID = os.environ.get("LEMLIST_CAMPAIGN_ID", "") 

file_store = {}

# Azure OpenAI (Required for Graphiti processing)
LLM_DEPLOYMENT = (os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME") or "gpt-4o-mini")
EMBED_DEPLOYMENT = (os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME") or "text-embedding-3-small")

# ==========================================
# 2. ONTOLOGY DEFINITION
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

entity_types = { "Person": Person, "Company": Company, "EducationalInstitution": EducationalInstitution, "Skill": Skill, "Project": Project, "Location": Location }
edge_types = { "WorksAt": WorksAt, "LocatedIn": LocatedIn, "Attended": Attended, "HasSkill": HasSkill, "WorkedOn": WorkedOn }
edge_type_map = {
    ("Person", "Company"): ["WorksAt"],
    ("Person", "EducationalInstitution"): ["Attended"],
    ("Person", "Skill"): ["HasSkill"],
    ("Person", "Project"): ["WorkedOn"],
    ("Person", "Location"): ["LocatedIn"],
    ("Company", "Location"): ["LocatedIn"],
}

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

# --- 3a. Azure Client Helper ---
def _select_api_version() -> str | None:
    v1 = os.environ.get("AZURE_OPENAI_API_VERSION")
    v2 = os.environ.get("AZURE_OPENAI_EMBEDDING_API_VERSION")
    pattern = r'^\d{4}-\d{2}-\d{2}(-preview)?$'
    if v1 and re.match(pattern, v1.strip()): return v1.strip()
    if v2 and re.match(pattern, v2.strip()): return v2.strip()
    return (v1 or v2 or "").strip() or None

def get_azure_client():
    api_key = (os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("AZURE_OPENAI_EMBEDDING_API_KEY") or "").strip() or None
    api_version = _select_api_version()
    azure_endpoint = (os.environ.get("AZURE_OPENAI_ENDPOINT") or os.environ.get("AZURE_OPENAI_API_BASE") or os.environ.get("AZURE_OPENAI_EMBEDDING_ENDPOINT"))

    if azure_endpoint:
        parsed = urlparse(azure_endpoint.strip())
        if parsed.scheme and parsed.netloc:
            azure_endpoint = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
        else:
            azure_endpoint = azure_endpoint.strip().rstrip("/")
            
    if not all([api_key, api_version, azure_endpoint]):
        raise ValueError("Missing Azure OpenAI credentials in .env")

    return AsyncAzureOpenAI(
        api_key=api_key,
        api_version=api_version,
        azure_endpoint=azure_endpoint,
        timeout=360.0,
        max_retries=3,
    )

# --- 3b. Background Graph Processor ---
async def process_excel_background(file_path: str):
    logger.info(f"🚀 Background Task Started for: {file_path}")
    try:
        azure_client = get_azure_client()
        
        # CONNECT TO LOCAL NEO4J HERE
        graphiti = Graphiti(
            NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
            llm_client=OpenAIClient(config=LLMConfig(small_model=LLM_DEPLOYMENT, model=LLM_DEPLOYMENT), client=azure_client),
            embedder=OpenAIEmbedder(config=OpenAIEmbedderConfig(embedding_model=EMBED_DEPLOYMENT), client=azure_client),
            cross_encoder=OpenAIRerankerClient(config=LLMConfig(model=LLM_DEPLOYMENT), client=azure_client),
        )

        await graphiti.build_indices_and_constraints()
        logger.info("Graphiti connected to Local Neo4j.")

        df = pd.read_excel(file_path).fillna("")
        total = len(df)
        logger.info(f"Processing {total} rows...")

        for index, row in df.iterrows():
            row_text_parts = [f"{col}: {val}" for col, val in row.items() if val]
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
    finally:
        await graphiti.close()
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Cleaned up {file_path}")

# --- 3c. Text Extractors ---
class ChatRequest(BaseModel):
    query: str

def extract_all_people(text):
    """Parses Flowise response to find people"""
    people = []
    chunks = re.split(r'(?i)(?=Name:)', text)
    for chunk in chunks:
        person = {}
        name_match = re.search(r'Name:\s*(.*?)(\n|$|,)', chunk, re.IGNORECASE)
        if name_match: person['name'] = name_match.group(1).strip()
        email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', chunk)
        if email_match: person['email'] = email_match.group(0).strip()
        if 'name' in person:
            company_match = re.search(r'\sat\s+([A-Z][\w\s\.]+?)(\n|$|\.|,)', chunk)
            person['company'] = company_match.group(1).strip() if company_match else "Unknown"
        if person.get('name'): people.append(person)
    return people

def process_lemlist_sync(df: pd.DataFrame, api_key: str, campaign_id: str):
    url = f"https://api.lemlist.com/api/campaigns/{campaign_id}/leads"
    for index, row in df.iterrows():
        try:
            email = str(row.get('email', '')).strip()
            if not email or email.lower() == 'nan': continue
            name = str(row.get('name', ''))
            payload = {
                "email": email,
                "firstName": name.split(' ')[0] if name else "",
                "companyName": str(row.get('company', '')),
                "icebreaker": "I saw your profile on LinkedIn."
            }
            requests.post(url, json=payload, auth=(api_key, ''))
        except: continue

# ==========================================
# 4. ROUTES
# ==========================================

@app.get("/", response_class=HTMLResponse)
async def search_page(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/sync", response_class=HTMLResponse)
async def sync_page(request: Request):
    return templates.TemplateResponse("sync.html", {"request": request})

# --- SEARCH API (Local Flowise) ---
@app.post("/api/chat")
async def chat_endpoint(chat_req: ChatRequest):
    try:
        query = chat_req.query.lower()
        people_list = []
        strict_query = f"{query} Please list every person found in this format: 'Name: [Name], Email: [Email], at [Company]'."
        
        # CONNECT TO LOCAL FLOWISE
        payload = { "question": strict_query, "overrideConfig": {"returnIntermediateSteps": False} }
        
        try:
            response = requests.post(FLOWISE_API_URL, json=payload, timeout=120)
        except requests.exceptions.ConnectionError:
             return JSONResponse({"status": "error", "message": "Could not connect to Flowise at localhost:3000. Is it running?"}, status_code=502)

        if response.status_code == 200:
            data = response.json()
            final_message = data.get('text', '')
            extracted = extract_all_people(final_message)
            people_list.extend(extracted)
        else:
            return JSONResponse({"status": "error", "message": f"Flowise Error: {response.text}"}, status_code=500)
            
        if not people_list: 
            return JSONResponse({"status": "error", "message": "No data found or format was incorrect."})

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

        # Generate Excel
        df = pd.DataFrame(people_list)
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer: df.to_excel(writer, index=False)
        excel_buffer.seek(0)
        file_id = str(uuid.uuid4())
        file_store[file_id] = excel_buffer.getvalue()

        return {
            "status": "success", 
            "message": f"Found {len(people_list)} leads.",
            "download_url": f"/download/{file_id}", 
            "graph_data": {"nodes": nodes, "edges": edges}
        }
    except Exception as e: 
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

# --- SYNC API (Lemlist) ---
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

# --- INGEST API (Graphiti/Local Neo4j) ---
@app.post("/ingest", response_class=HTMLResponse)
async def ingest_file(request: Request, background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    # 1. Save uploaded file temporarily
    temp_filename = f"temp_{int(datetime.now().timestamp())}_{file.filename}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # 2. Trigger background processing
    background_tasks.add_task(process_excel_background, temp_filename)
    
    # 3. Return page with success message
    return templates.TemplateResponse("index.html", {
        "request": request, 
        "message": f"Successfully received {file.filename}. Processing started in background!"
    })

# --- DOWNLOAD API ---
@app.get("/download/{file_id}")
async def download_file(file_id: str):
    if file_id in file_store:
        return StreamingResponse(io.BytesIO(file_store[file_id]), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": "attachment; filename=leads.xlsx"})
    return JSONResponse({"error": "Expired"}, status_code=404)