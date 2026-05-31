import os
import sys
# Add src to python path to resolve package modules
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, HTTPException, Body
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from typing import List, Optional
import requests
from agents.coordinator import SAPAgentCoordinator

app = FastAPI(title="SAP Intelligent Procurement Orchestrator", version="1.0.0")

# Initialize agent coordinator
coordinator = SAPAgentCoordinator(simulator_url="http://127.0.0.1:8001")

# Mount static folder for HTML/CSS/JS frontend
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# ----------------------------------------------------------------------
# WEB API ENDPOINTS
# ----------------------------------------------------------------------

@app.get("/")
def get_dashboard():
    """Return the central visual dashboard dashboard."""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("<h2>Control Room Dashboard template is being compiled... Refresh in a few seconds!</h2>")

@app.get("/api/inventory")
def get_inventory():
    """Proxy query to retrieve all material inventory statuses from SAP Simulator."""
    try:
        r = requests.get(f"{coordinator.simulator_url}/sap/opu/odata/sap/API_INVENTORY_SRV/A_MaterialStock", timeout=2)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    
    # Offline fallback data
    return {
        "d": {
            "results": [
                {"Material": "MAT-1001", "Plant": "1010", "StorageLocation": "SL01", "CurrentStock": 180, "SafetyStock": 1500, "UnitOfMeasure": "PC", "LastUpdated": "Offline Fallback"},
                {"Material": "MAT-1002", "Plant": "1010", "StorageLocation": "SL02", "CurrentStock": 450, "SafetyStock": 1200, "UnitOfMeasure": "PC", "LastUpdated": "Offline Fallback"},
                {"Material": "MAT-1003", "Plant": "1010", "StorageLocation": "SL01", "CurrentStock": 8, "SafetyStock": 40, "UnitOfMeasure": "PC", "LastUpdated": "Offline Fallback"}
            ]
        }
    }

@app.get("/api/pos")
def get_purchase_orders():
    """Proxy query to retrieve all purchase orders from SAP Simulator."""
    try:
        r = requests.get(f"{coordinator.simulator_url}/sap/opu/odata/sap/API_PURCHASEORDER_PROCESS_SRV/A_PurchaseOrder", timeout=2)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
        
    return {"d": {"results": []}}

@app.post("/api/analyze/{mat_code}")
def run_analysis(mat_code: str):
    """
    Triggers Phase 1: Alerting & Forecasting.
    Calls PyTorch LSTM model, runs projections, and retrieves contract parameters via RAG.
    """
    # Enforce material code validation
    if mat_code not in ["MAT-1001", "MAT-1002", "MAT-1003"]:
        raise HTTPException(status_code=400, detail="Invalid Material Code. Choose MAT-1001, MAT-1002, or MAT-1003.")
        
    results = coordinator.run_forecast_and_eval(mat_code)
    if not results:
        raise HTTPException(status_code=500, detail="Forecasting failed. Make sure models/forecaster.pt exists.")
        
    return {
        "success": True,
        "data": results,
        "logs": coordinator.logs
    }

class DraftPORequest(BaseModel):
    eval_data: dict

@app.post("/api/purchase_order/draft")
def draft_purchase_order(payload: DraftPORequest):
    """
    Triggers Phase 2: Sourcing optimization.
    Calculates order sizes, audits bulk price brackets, and structures the OData body.
    """
    po_draft = coordinator.run_sourcing_and_po(payload.eval_data)
    return {
        "success": True,
        "draft": po_draft,
        "logs": coordinator.logs
    }

class ConfirmPORequest(BaseModel):
    po_draft: dict

@app.post("/api/purchase_order/post")
def confirm_purchase_order(payload: ConfirmPORequest):
    """
    Triggers Phase 3: SAP posting.
    Sends the drafted PO to the S/4HANA Simulator.
    """
    res = coordinator.post_to_sap(payload.po_draft)
    return {
        "success": True,
        "po_record": res,
        "logs": coordinator.logs
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
