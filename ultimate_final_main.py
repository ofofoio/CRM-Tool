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
from typing import Optional, Dict, Any, List, Tuple
from types import SimpleNamespace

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
from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_MMR
from graphiti_core.cross_encoder import CrossEncoderClient 
from google import genai 

# --- APP SETUP ---
load_dotenv() 
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("GraphitiServer")

app = FastAPI()
templates = Jinja2Templates(directory="templates")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 1. CONFIGURATION
# ==========================================
FLOWISE_CHATFLOW_ID = os.environ.get('FLOWISE_CHATFLOW_ID')
FLOWISE_BASE_URL = os.environ.get('FLOWISE_BASE_URL')
FLOWISE_API_URL = f"{FLOWISE_BASE_URL}/api/v1/prediction/{FLOWISE_CHATFLOW_ID}"

NEO4J_URI = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
NEO4J_USER = os.environ.get('NEO4J_USER', 'neo4j')
NEO4J_PASSWORD = os.environ.get('NEO4J_PASSWORD', 'password') 

file_store = {}
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "gcp-service-account.json"
GEMINI_MODEL = "gemini-1.5-pro"
GEMINI_EMBED_MODEL = "text-embedding-004" 

# ==========================================
# 2. MODELS & UTILITIES
# ==========================================

class ChatRequest(BaseModel):
    query: str

class PeopleRequest(BaseModel): 
    query: str 
    location: Optional[str] = None

class SimpleReranker(CrossEncoderClient):
    def __init__(self): pass
    async def rank(self, query: str, documents: List[str], top_k: Optional[int] = None) -> List[str]:
        return documents[:top_k] if top_k else documents

# --- Deterministic Helpers ---
def coalesce_str(*vals) -> str:
    for v in vals:
        if v is None: continue
        s = str(v).strip()
        if s: return s
    return ""

def parse_dt(dt_val):
    try:
        if isinstance(dt_val, (int, float)): return str(dt_val)
        if isinstance(dt_val, str): return dt_val
        return str(dt_val) if dt_val is not None else None
    except Exception: return None

def _safe_getattrs(obj, *names):
    for n in names:
        try:
            v = getattr(obj, n, None)
            if v: return v
        except Exception: continue
    return None

def _get_attr(attrs: dict, keys: list) -> str:
    if not attrs: return ""
    for k, v in attrs.items():
        if any(key.lower() == k.lower() for key in keys): return str(v)
    return ""

def _find_email(attrs: dict) -> str:
    email = _get_attr(attrs, ['email', 'mail', 'email_address', 'work_email'])
    if email and '@' in email: return email
    for v in (attrs or {}).values():
        if isinstance(v, str) and '@' in v: return v
    return ""

def _find_linkedin(attrs: dict) -> str:
    link = _get_attr(attrs, ['linkedin', 'linkedin_url', 'profile', 'url'])
    if link and 'linkedin.com' in link: return link
    for v in (attrs or {}).values():
        if isinstance(v, str) and 'linkedin.com' in v: return v
    return ""

def _find_company(attrs: dict) -> str:
    return _get_attr(attrs, ['company', 'organization', 'works_at', 'employer'])

def _normalize_person_name(name: str) -> str:
    """Strip prefixes like 'OSINT Profile: ' so we store clean names and dedupe correctly."""
    if not name or not isinstance(name, str):
        return (name or "").strip()
    s = name.strip()
    for prefix in ("OSINT Profile:", "OSINT profile:", "Profile:"):
        if s.lower().startswith(prefix.lower()):
            s = s[len(prefix):].strip()
            break
    return s

# Names that are not real people (placeholders, relation labels, generic text)
NOT_PERSON_NAMES = frozenset({
    "unknown", "n/a", "na", "none", "null", "some people", "other", "others",
    "various", "multiple", "anonymous", "unknown person", "name", "person",
    "company", "organization", "user", "member", "contact", "lead", "someone",
    "worksat", "works at", "locatedin", "located in", "hasskill", "has skill",
    "has email", "hasemail", "has linkedin", "haslinkedin", "based in", "employed at",
    "works_at", "has_skill", "has_email",
})

# Single-word place names that sometimes appear as node names
SINGLE_WORD_PLACES = frozenset({
    "singapore", "sydney", "stockholm", "zurich", "pune", "ranchi", "mumbai",
    "bangalore", "delhi", "chennai", "hyderabad", "kolkata", "india", "usa", "uk",
})

# Location-like names: "City, State, Country" or ends with country/region
LOCATION_ENDINGS = re.compile(
    r",\s*(India|Australia|Sweden|Switzerland|Singapore|USA|U\.?S\.?A\.?|UK|U\.?K\.?|"
    r"Germany|France|Canada|Japan|China|Kerala|Maharashtra|Karnataka|Delhi|"
    r"New South Wales|Zurich|Jharkhand|Tamil Nadu|Telangana)\s*$",
    re.I,
)

def _looks_like_location(name: str) -> bool:
    """True if name looks like a place (e.g. 'Pune, Maharashtra, India')."""
    if not name or "," not in name:
        return False
    s = name.strip()
    # "City, State, Country" or "City, Region, Country"
    if LOCATION_ENDINGS.search(s):
        return True
    # Ends with known country/region as single word
    lower = s.lower()
    for end in ("india", "australia", "sweden", "switzerland", "singapore", "usa", "uk", "germany", "france"):
        if lower.endswith(end) and (len(lower) == len(end) or lower[-(len(end) + 1)] in " ,"):
            return True
    return False

def _is_likely_person_name(name: str) -> bool:
    """Filter out placeholder/generic names, relation labels, location-like names, and non-person entries."""
    if not name or not isinstance(name, str):
        return False
    s = name.strip()
    if len(s) < 2 or len(s) > 120:
        return False
    if s.lower() in NOT_PERSON_NAMES:
        return False
    if _looks_like_location(s):
        return False
    # Single-word place names
    if s.lower() in SINGLE_WORD_PLACES:
        return False
    # "Something, City" or "City, State, Country" (comma-separated place)
    if "," in s and any(
        p in s.lower() for p in ("india", "australia", "sweden", "switzerland", "maharashtra", "karnataka", "delhi", "kerala", "jharkhand")
    ):
        return False
    if re.match(r"^[\d\s\-\.\,\/]+$", s):  # only numbers/symbols
        return False
    if re.match(r"^(the|a|an)\s+\w+$", s, re.I) and len(s) < 15:  # "the company" etc
        return False
    # Company/lab names like "Samsung R&D Bangalore"
    if " r&d " in s.lower() or s.lower().strip().endswith(" r&d"):
        return False
    # All caps (likely labels/constants, not names) - unless it's a short acronym-like name
    if s.isupper() and len(s) > 3:
        return False
    # Names that start with common relation prefixes
    lower = s.lower()
    if any(lower.startswith(prefix) for prefix in ("has ", "has_", "works ", "works_", "located ", "based ", "employed ")):
        return False
    # Must contain at least one letter (not just numbers/symbols)
    if not re.search(r'[a-zA-Z]', s):
        return False
    return True

# --- THE AGGREGATOR ---
def aggregate_people_from_episodes(all_facts: List[Any], location_filter: Optional[str] = None) -> List[Dict[str, Any]]: 
    people: Dict[str, Dict[str, Any]] = {}
    
    def ensure_person(name: str):
        key = name.strip()
        if key not in people:
            people[key] = {
                "name": key, "email": "", "linkedin_url": "", "company": "",
                "locations": set(), "skills": set(), "attended": set(), "sources": set()
            }
        return people[key]

    loc_norm = (location_filter or "").strip().lower()
    
    relation_map = {
        'worksat': 'works at', 'works_at': 'works at', 'employed_at': 'works at',
        'hasemail': 'has email', 'has_email': 'has email',
        'locatedin': 'is located in', 'based_in': 'is located in',
        'hasskill': 'has the skill', 'has_skill': 'has the skill'
    }

    for fact in all_facts or []:
        try:
            subj = _safe_getattrs(fact, "source_node", "actor")
            obj = _safe_getattrs(fact, "target_node", "object")
            s_name = _normalize_person_name(coalesce_str(getattr(subj, "name", None)))
            o_name = coalesce_str(getattr(obj, "name", None))

            # Handle EntityNode: item is a node (person) with name + attributes, no source_node
            if subj is None and hasattr(fact, "name") and getattr(fact, "name"):
                node_name = _normalize_person_name(coalesce_str(getattr(fact, "name", None)))
                # Don't filter by @ or linkedin.com here - those might be in attributes, not the name itself
                if node_name and _is_likely_person_name(node_name):
                    attrs = getattr(fact, "attributes", {}) or {}
                    person = ensure_person(node_name)
                    if not person["email"]:
                        person["email"] = coalesce_str(_find_email(attrs)) or "N/A"
                    if not person["linkedin_url"]:
                        person["linkedin_url"] = coalesce_str(_find_linkedin(attrs)) or "N/A"
                    if not person["company"]:
                        person["company"] = coalesce_str(_find_company(attrs)) or "N/A"
                    loc_val = attrs.get("location") or attrs.get("locations")
                    if isinstance(loc_val, str) and loc_val.strip():
                        person["locations"].add(loc_val.strip())
                    elif isinstance(loc_val, (list, tuple)):
                        for loc in loc_val:
                            if isinstance(loc, str) and loc.strip():
                                person["locations"].add(loc.strip())
                    sk_val = attrs.get("skills") or attrs.get("skill")
                    if isinstance(sk_val, str) and sk_val.strip():
                        for s in re.split(r"[;,]", sk_val):
                            if s.strip():
                                person["skills"].add(s.strip())
                    elif isinstance(sk_val, (list, tuple)):
                        for sk in sk_val:
                            if isinstance(sk, str) and sk.strip():
                                person["skills"].add(sk.strip())
                continue

            # Skip if no subject name or if subject name looks like email/LinkedIn URL (not a person name)
            if not s_name:
                continue
            # If s_name looks like an email or LinkedIn URL, skip (it's not a person name)
            if "@" in s_name and ("@" in s_name.split()[0] if s_name.split() else False):  # email-like
                continue
            if "linkedin.com" in s_name.lower() and len(s_name.split()) == 1:  # URL-like
                continue
            if not _is_likely_person_name(s_name):
                continue

            rel_name = coalesce_str(getattr(fact, "name", None), getattr(fact, "relation", None))
            rel_key = (rel_name or '').strip().lower().replace(' ', '').replace('_', '')
            rel = relation_map.get(rel_key, rel_name.lower() if rel_name else "")
            
            attrs = getattr(fact, "attributes", {}) or {}
            subj_attrs = getattr(subj, "attributes", {}) or {}

            person = ensure_person(s_name)
            
            if not person["email"]: 
                person["email"] = coalesce_str(_find_email(subj_attrs), _find_email(attrs), o_name if rel == 'has email' else "")
            
            if not person["linkedin_url"]: 
                person["linkedin_url"] = coalesce_str(_find_linkedin(subj_attrs), _find_linkedin(attrs), o_name if (o_name and 'linkedin' in o_name.lower()) else "")

            if rel == "works at":
                person["company"] = o_name or _find_company(attrs) or person["company"]

            if rel == "is located in" and o_name: person["locations"].add(o_name)
            if rel == "has the skill" and o_name: person["skills"].add(o_name)
            
            source = coalesce_str(getattr(fact, "source_description", None), getattr(fact, "source", None))
            if source: person["sources"].add(source)
        except Exception: continue

    result = []
    for name, rec in people.items():
        if not _is_likely_person_name(rec["name"]):
            continue
        # Include all people with valid names - don't require additional data
        # (People might only have a name in the graph, which is still valid)
        locs = list(rec["locations"])
        if loc_norm and not any(loc_norm in l.lower() for l in locs): continue
        result.append({
            "name": rec["name"], "email": rec["email"] or "N/A", "linkedin_url": rec["linkedin_url"] or "N/A",
            "company": rec["company"] or "N/A", "locations": locs, "skills": sorted(list(rec["skills"])),
            "attended": sorted(list(rec["attended"])), "sources": sorted(list(rec["sources"]))
        })
    # Sort by quality: has email/LinkedIn first, then by name
    def _quality_key(p):
        has_email = (p["email"] or "").strip() not in ("", "N/A")
        has_linkedin = (p["linkedin_url"] or "").strip() not in ("", "N/A")
        return (not has_email, not has_linkedin, p["name"].lower())
    result.sort(key=_quality_key)
    return result

# ==========================================
# 3. ROUTES
# ==========================================

def _is_connection_error(exc: Exception) -> bool:
    """Detect Neo4j (or similar) connection failures."""
    msg = (str(exc) or "").lower()
    name = type(exc).__name__
    return (
        "connection" in msg or "refused" in msg or "failed to connect" in msg
        or "serviceunavailable" in name or "connectionrefused" in msg
    )

@app.get("/health")
async def health():
    """Check app and Neo4j connectivity. Use this to see why 'connection failed'."""
    try:
        from neo4j import AsyncGraphDatabase
        driver = AsyncGraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        await driver.verify_connectivity()
        await driver.close()
        return {"status": "ok", "neo4j": "connected", "uri": NEO4J_URI}
    except Exception as e:
        logger.warning(f"Health check Neo4j: {e}")
        return JSONResponse(
            {
                "status": "degraded",
                "neo4j": "disconnected",
                "error": str(e),
                "hint": "Start Neo4j (e.g. Docker: docker run -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j) or set NEO4J_URI in .env",
            },
            status_code=503,
        )

@app.get("/", response_class=HTMLResponse)
async def root_page(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

async def _search_people_and_excel(query: str, location_filter: Optional[str] = None):
    """Shared logic: Graphiti search, aggregate people, build Excel. Returns (people_list, download_file_id)."""
    with open("gcp-service-account.json", "r") as f:
        project_id = json.load(f).get("project_id")
    vertex_client = genai.Client(vertexai=True, project=project_id, location="us-central1")
    graphiti = Graphiti(
        NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
        llm_client=GeminiClient(config=LLMConfig(model=GEMINI_MODEL), client=vertex_client),
        embedder=GeminiEmbedder(config=GeminiEmbedderConfig(embedding_model=GEMINI_EMBED_MODEL, embedding_dim=768), client=vertex_client),
        cross_encoder=SimpleReranker(),
    )
    try:
        search_config = COMBINED_HYBRID_SEARCH_MMR.model_copy(deep=True)
        search_config.limit = 100
        search_results = await graphiti._search(query=query, config=search_config)
        all_data = []
        if hasattr(search_results, "episodes") and search_results.episodes:
            all_data.extend(search_results.episodes)
        if hasattr(search_results, "edges") and search_results.edges:
            all_data.extend(search_results.edges)
        if hasattr(search_results, "nodes") and search_results.nodes:
            all_data.extend(search_results.nodes)
        if not all_data:
            fallback_config = COMBINED_HYBRID_SEARCH_MMR.model_copy(deep=True)
            fallback_config.limit = 100
            fallback_results = await graphiti._search(query="Person", config=fallback_config)
            if hasattr(fallback_results, "edges") and fallback_results.edges:
                all_data.extend(fallback_results.edges)
            if hasattr(fallback_results, "nodes") and fallback_results.nodes:
                all_data.extend(fallback_results.nodes)
            if hasattr(fallback_results, "episodes") and fallback_results.episodes:
                all_data.extend(fallback_results.episodes)
        logger.info(f"📊 Total graph items collected: {len(all_data)} (episodes: {len(search_results.episodes) if hasattr(search_results, 'episodes') else 0}, edges: {len(search_results.edges) if hasattr(search_results, 'edges') else 0}, nodes: {len(search_results.nodes) if hasattr(search_results, 'nodes') else 0})")
        people = aggregate_people_from_episodes(all_data, location_filter=location_filter)
        logger.info(f"👥 People found after aggregation: {len(people)}")
        df = pd.DataFrame([
            {**p, "locations": "; ".join(p["locations"]), "skills": "; ".join(p["skills"]), "sources": "; ".join(p["sources"])}
            for p in people
        ])
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False)
        file_id = str(uuid.uuid4())
        file_store[file_id] = excel_buffer.getvalue()
        return people, file_id
    finally:
        await graphiti.close()

def _people_to_graph_data(people: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build frontend graph nodes/edges from people list."""
    nodes = [{"id": 0, "label": "Target", "group": "center"}]
    edges = []
    node_id = 1
    for p in people:
        p_id = node_id
        nodes.append({"id": p_id, "label": p.get("name", "?"), "group": "person"})
        edges.append({"from": 0, "to": p_id})
        node_id += 1
        c_name = (p.get("company") or "Unknown").strip() or "Unknown"
        existing = next((n for n in nodes if n.get("label") == c_name and n.get("group") == "company"), None)
        if existing:
            c_id = existing["id"]
        else:
            c_id = node_id
            nodes.append({"id": c_id, "label": c_name, "group": "company"})
            node_id += 1
        edges.append({"from": p_id, "to": c_id})
    return {"nodes": nodes, "edges": edges}

@app.post("/api/chat")
async def chat_endpoint(chat_req: ChatRequest):
    """Chat endpoint used by the UI: same search as /api/people, returns message + download_url + graph_data."""
    try:
        logger.info(f"📨 Chat request: {chat_req.query}")
        people, file_id = await _search_people_and_excel(chat_req.query, location_filter=None)
        if not people:
            return JSONResponse(
                {"status": "error", "message": "No people found for this query. Try a different search."},
                status_code=400,
            )
        graph_data = _people_to_graph_data(people)
        return {
            "status": "success",
            "message": f"Found {len(people)} leads.",
            "download_url": f"/download/{file_id}",
            "graph_data": graph_data,
        }
    except Exception as e:
        logger.error(f"❌ Chat endpoint error: {e}", exc_info=True)
        if _is_connection_error(e):
            return JSONResponse(
                {"status": "error", "message": "Database connection failed. Is Neo4j running?"},
                status_code=503,
            )
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

@app.post("/api/people") 
async def people_from_episodes(req: PeopleRequest): 
    try: 
        people, file_id = await _search_people_and_excel(req.query, location_filter=req.location)
        return {"status": "success", "count": len(people), "people": people, "download_url": f"/download/{file_id}"}
    except Exception as e:
        logger.error(f"❌ People Endpoint Error: {e}", exc_info=True)
        if _is_connection_error(e):
            return JSONResponse(
                {
                    "status": "error",
                    "message": "Database connection failed. Is Neo4j running?",
                    "detail": str(e),
                    "hint": "Check /health or start Neo4j (e.g. bolt://localhost:7687).",
                },
                status_code=503,
            )
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

@app.get("/download/{file_id}")
async def download_file(file_id: str):
    if file_id in file_store:
        return StreamingResponse(io.BytesIO(file_store[file_id]), 
                                  media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                  headers={"Content-Disposition": f"attachment; filename=leads_{file_id[:8]}.xlsx"})
    return JSONResponse({"error": "Expired"}, status_code=404)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)