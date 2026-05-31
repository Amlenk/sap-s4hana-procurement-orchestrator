import sys
import os
import pytest

# Add src to python path to import modules
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from agents.RAG import ContractRAGEngine
from agents.coordinator import SAPAgentCoordinator

def test_rag_semantic_search():
    """Verify that TF-IDF RAG searches match correct clauses in indexed contracts."""
    rag = ContractRAGEngine()
    
    # Query MAT-1001 for delivery SLAs
    results = rag.query_contract("MAT-1001", "lead time delivery business days SLA")
    assert "Lead Time" in results
    assert "business days" in results

def test_rag_structured_sla_extraction():
    """Verify RAG processes messy clauses into clean parameter dictionaries."""
    rag = ContractRAGEngine()
    
    # Extract MAT-1002 SLA details
    sla = rag.extract_structured_sla("MAT-1002")
    
    assert sla["MaterialCode"] == "MAT-1002"
    assert sla["SupplierCode"] == "VEND-2002"
    assert sla["LeadTimeDays"] == 12
    assert sla["BaseUnitPrice"] == 85.0
    assert sla["MaxCapacity"] == 500
    assert len(sla["DiscountTiers"]) == 3

def test_sourcing_planner_discount_optimization():
    """
    Verify Sourcing Planner recommends upgrading order quantity to unlock
    bulk discount tiers when cost-effective.
    """
    coordinator = SAPAgentCoordinator()
    
    # Inject mock low-stock scenario where:
    # Target safety stock is 1000, current stock is 760 (deficit is 240 units)
    # MAT-1001 pricing tiers:
    #   - 100-249 units: $22.50
    #   - 250+ units: $20.00
    # If we buy 240 units at $22.50 = $5,400 USD
    # If we buy 250 units at $20.00 = $5,000 USD
    # The agent should optimize by upgrading order size to 250 units, saving $400 USD!
    
    mock_eval = {
        "MaterialCode": "MAT-1001",
        "CurrentStock": 760,
        "SafetyStock": 1000,
        "P10_Forecast": [10.0] * 30, # Flat forecast
        "P50_Forecast": [15.0] * 30,
        "P90_Forecast": [0.0] * 30,  # Assume 0 forecasted demand for simplicity of deficit calculation
        "SLA": {
            "MaterialCode": "MAT-1001",
            "SupplierCode": "VEND-2001",
            "SupplierName": "Continental Metalwerks GmbH",
            "LeadTimeDays": 7,
            "BaseUnitPrice": 25.0,
            "DiscountTiers": [
                {"MinQty": 0, "MaxQty": 99, "Price": 25.0},
                {"MinQty": 100, "MaxQty": 249, "Price": 22.50},
                {"MinQty": 250, "MaxQty": 9999, "Price": 20.0}
            ],
            "DelayPenalty": "None",
            "MaxCapacity": None
        }
    }
    
    po_res = coordinator.run_sourcing_and_po(mock_eval)
    
    # Recommended quantity should be upgraded to 250 (instead of ideal deficit of 240)
    assert po_res["RecommendedQuantity"] == 250, f"Planner should have upgraded PO to 250 units, got {po_res['RecommendedQuantity']}"
    assert po_res["UnitPrice"] == 20.0, f"Planner unit price should be discounted to $20.00, got {po_res['UnitPrice']}"
    assert po_res["TotalValue"] == 5000.0, f"Planner total cost should be $5,000.00, got {po_res['TotalValue']}"
