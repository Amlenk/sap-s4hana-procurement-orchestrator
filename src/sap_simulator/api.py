from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

app = FastAPI(title="SAP S/4HANA OData Simulator", version="1.0.0")

# ----------------------------------------------------------------------
# SAP MOCK DATABASE
# ----------------------------------------------------------------------
PRODUCTS_DB = {
    "MAT-1001": {
        "Product": "MAT-1001",
        "ProductType": "FERT",
        "ProductGroup": "001",
        "BaseUnit": "PC",
        "ProductDescription": "Steel Bearing AX-10",
        "StandardPrice": 25.0
    },
    "MAT-1002": {
        "Product": "MAT-1002",
        "ProductType": "ROH",
        "ProductGroup": "002",
        "BaseUnit": "PC",
        "ProductDescription": "Copper Coil CC-40",
        "StandardPrice": 85.0
    },
    "MAT-1003": {
        "Product": "MAT-1003",
        "ProductType": "FERT",
        "ProductGroup": "003",
        "BaseUnit": "PC",
        "ProductDescription": "Hydraulic Actuator HA-20",
        "StandardPrice": 450.0
    }
}

INVENTORY_DB = {
    "MAT-1001": {
        "Material": "MAT-1001",
        "Plant": "1010",
        "StorageLocation": "SL01",
        "CurrentStock": 180,       # Initial deficit vs safety
        "SafetyStock": 1500,
        "UnitOfMeasure": "PC",
        "LastUpdated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    },
    "MAT-1002": {
        "Material": "MAT-1002",
        "Plant": "1010",
        "StorageLocation": "SL02",
        "CurrentStock": 450,       # Initial deficit vs safety
        "SafetyStock": 1200,
        "UnitOfMeasure": "PC",
        "LastUpdated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    },
    "MAT-1003": {
        "Material": "MAT-1003",
        "Plant": "1010",
        "StorageLocation": "SL01",
        "CurrentStock": 8,         # Initial deficit vs safety
        "SafetyStock": 40,
        "UnitOfMeasure": "PC",
        "LastUpdated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
}

PURCHASE_ORDERS_DB = [
    {
        "PurchaseOrder": "4500000001",
        "CompanyCode": "1010",
        "PurchaseOrderType": "NB",
        "Supplier": "VEND-2001",
        "SupplierName": "Continental Metalwerks GmbH",
        "PurchasingGroup": "001",
        "OrderDate": "2026-05-10",
        "Items": [
            {
                "PurchaseOrderItem": "10",
                "Material": "MAT-1001",
                "OrderQuantity": 500,
                "OrderPrice": 22.50,
                "NetPriceAmount": 11250.0
            }
        ]
    }
]

VENDORS_DB = {
    "MAT-1001": {"Code": "VEND-2001", "Name": "Continental Metalwerks GmbH"},
    "MAT-1002": {"Code": "VEND-2002", "Name": "Global Copper & Alloys LLC"},
    "MAT-1003": {"Code": "VEND-2003", "Name": "Precision Hydraulics Corp"}
}

# ----------------------------------------------------------------------
# PYDANTIC SCHEMAS FOR ODATA POST PAYLOADS
# ----------------------------------------------------------------------
class POItemCreateSchema(BaseModel):
    PurchaseOrderItem: str
    Material: str
    OrderQuantity: float
    OrderPrice: float

class POCreateSchema(BaseModel):
    CompanyCode: str = "1010"
    PurchaseOrderType: str = "NB"
    Supplier: str
    Items: List[POItemCreateSchema]

# ----------------------------------------------------------------------
# MOCK SAP ENDPOINTS
# ----------------------------------------------------------------------

@app.get("/sap/opu/odata/sap/API_INVENTORY_SRV/A_MaterialStock")
def get_material_stock(material: Optional[str] = None):
    """
    Simulates GET OData endpoint fetching ERP material inventory levels.
    Endpoint: /sap/opu/odata/sap/API_INVENTORY_SRV/A_MaterialStock?$filter=Material eq 'MAT-1001'
    """
    if material:
        if material in INVENTORY_DB:
            return {"d": {"results": [INVENTORY_DB[material]]}}
        raise HTTPException(status_code=404, detail=f"Material {material} not found in SAP Ledger")
    
    return {"d": {"results": list(INVENTORY_DB.values())}}

@app.put("/sap/opu/odata/sap/API_INVENTORY_SRV/A_MaterialStock/{material}")
def update_stock(material: str, stock: int = Body(..., embed=True)):
    """Utility endpoint to mock stock consumption/refill."""
    if material in INVENTORY_DB:
        INVENTORY_DB[material]["CurrentStock"] = stock
        INVENTORY_DB[material]["LastUpdated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return {"d": INVENTORY_DB[material]}
    raise HTTPException(status_code=404, detail="Material not found")

@app.get("/sap/opu/odata/sap/API_PURCHASEORDER_PROCESS_SRV/A_PurchaseOrder")
def get_purchase_orders():
    """
    Simulates GET Purchase Orders list.
    """
    return {"d": {"results": PURCHASE_ORDERS_DB}}

@app.post("/sap/opu/odata/sap/API_PURCHASEORDER_PROCESS_SRV/A_PurchaseOrder", status_code=201)
def create_purchase_order(payload: POCreateSchema):
    """
    Simulates POST OData request creating a Purchase Order in S/4HANA.
    Updates the stock of the ordered material automatically once purchase is created.
    """
    po_index = len(PURCHASE_ORDERS_DB) + 2
    po_number = f"45000000{po_index:02d}"
    
    po_items = []
    total_val = 0.0
    
    # Process items and verify pricing
    for item in payload.Items:
        if item.Material not in PRODUCTS_DB:
            raise HTTPException(status_code=400, detail=f"Invalid SAP Material Code: {item.Material}")
            
        net_val = round(item.OrderQuantity * item.OrderPrice, 2)
        total_val += net_val
        
        po_items.append({
            "PurchaseOrderItem": item.PurchaseOrderItem,
            "Material": item.Material,
            "OrderQuantity": item.OrderQuantity,
            "OrderPrice": item.OrderPrice,
            "NetPriceAmount": net_val
        })
        
        # Simulates automatic Goods Receipt inventory replenishment
        # Increases stock by ordered volume
        if item.Material in INVENTORY_DB:
            INVENTORY_DB[item.Material]["CurrentStock"] += int(item.OrderQuantity)
            INVENTORY_DB[item.Material]["LastUpdated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
    # Resolve vendor name
    supplier_name = "Unknown Supplier"
    for code, v_data in VENDORS_DB.items():
        if v_data["Code"] == payload.Supplier:
            supplier_name = v_data["Name"]
            break
            
    new_po = {
        "PurchaseOrder": po_number,
        "CompanyCode": payload.CompanyCode,
        "PurchaseOrderType": payload.PurchaseOrderType,
        "Supplier": payload.Supplier,
        "SupplierName": supplier_name,
        "PurchasingGroup": "001",
        "OrderDate": datetime.now().strftime("%Y-%m-%d"),
        "Items": po_items
    }
    
    PURCHASE_ORDERS_DB.append(new_po)
    print(f"SAP S/4HANA ERP Log: Created Purchase Order {po_number} - Total Value: ${total_val} USD")
    
    # Return structured SAP OData response schema
    return {"d": new_po}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
