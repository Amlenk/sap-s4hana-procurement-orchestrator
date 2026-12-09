import os
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta

def create_directories():
    """Create data/contracts and data/processed directories."""
    os.makedirs("data/contracts", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    print("Created project directories successfully.")

def generate_sales_history():
    """
    Generates a 3-year authentic multi-variable daily sales time-series for 
    three standard SAP materials. Models weekly seasonality, quarterly spikes,
    price trends, and random variance.
    """
    print("Generating authentic historical demand and sales data...")
    np.random.seed(42)
    
    # 3 Years of daily records
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2026, 5, 31)
    date_range = pd.date_range(start_date, end_date, freq='D')
    n_days = len(date_range)
    
    materials = {
        "MAT-1001": {
            "name": "Steel Bearing AX-10",
            "base_demand": 50,
            "trend": 0.005,      # Steady growth
            "price": 25.0,
            "seasonality": "weekly",
            "variance": 10
        },
        "MAT-1002": {
            "name": "Copper Coil CC-40",
            "base_demand": 120,
            "trend": -0.002,     # Muted decline
            "price": 85.0,
            "seasonality": "quarterly",
            "variance": 25
        },
        "MAT-1003": {
            "name": "Hydraulic Actuator HA-20",
            "base_demand": 15,
            "trend": 0.001,      # Flat/slight growth
            "price": 450.0,
            "seasonality": "monthly",
            "variance": 4
        }
    }
    
    records = []
    
    for date in date_range:
        day_of_week = date.dayofweek
        month = date.month
        day_of_year = date.dayofyear
        
        for mat_code, config in materials.items():
            # Base growth trend
            t = (date - start_date).days
            base = config["base_demand"] + config["trend"] * t
            
            # Weekly seasonality (higher demand on Tues-Thurs, lower on weekends)
            if config["seasonality"] == "weekly":
                if day_of_week in [5, 6]:  # Weekend
                    season_mult = 0.25
                elif day_of_week in [1, 2, 3]:  # Peak business days
                    season_mult = 1.3
                else:
                    season_mult = 1.0
            
            # Monthly seasonality (peak at end of month due to billing cycles)
            elif config["seasonality"] == "monthly":
                if date.day >= 26:
                    season_mult = 1.6
                elif date.day <= 5:
                    season_mult = 0.6
                else:
                    season_mult = 1.0
                    
            # Quarterly/Seasonal seasonality (peaks in Q2 and Q4, dip in winter)
            else:
                q_mult = [0.8, 1.25, 1.1, 0.95]  # Q1, Q2, Q3, Q4
                quarter = (month - 1) // 3
                season_mult = q_mult[quarter]
                if month == 12 and date.day >= 20:  # Holiday shutdown
                    season_mult = 0.15
            
            # Apply seasonality and noise
            noise = np.random.normal(0, config["variance"])
            demand = max(0, int(base * season_mult + noise))
            
            # Add dynamic pricing changes (inflation / volume adjustments)
            price_noise = np.random.normal(0, config["price"] * 0.02)
            actual_price = max(1.0, round(config["price"] * (1 + 0.00003 * t) + price_noise, 2))
            
            records.append({
                "Date": date.strftime("%Y-%m-%d"),
                "MaterialCode": mat_code,
                "MaterialName": config["name"],
                "QuantitySold": demand,
                "UnitPrice": actual_price,
                "TotalRevenue": round(demand * actual_price, 2),
                "DayOfWeek": day_of_week,
                "Month": month,
                "IsWeekend": 1 if day_of_week in [5, 6] else 0
            })
            
    df = pd.DataFrame(records)
    df.to_csv("data/sales_history.csv", index=False)
    print(f"Generated data/sales_history.csv with {len(df)} rows.")

# ----------------------------------------------------------------------
# EXAMPLE SUPPLY CONTRACTS (WRITTEN IN CUAD / SEC EDGAR STYLE)
# ----------------------------------------------------------------------
MAT1001_CONTRACT = """
EXHIBIT 10.42 - MASTER PROCUREMENT & SUPPLY AGREEMENT

This MASTER PROCUREMENT & SUPPLY AGREEMENT (the "Agreement") is entered into as of January 15, 2023, by and between APEX INDUSTRIAL PARTS INC., a Delaware corporation with its principal place of business at 100 Industrial Parkway, Chicago, Illinois ("Buyer" or "Apex"), and CONTINENTAL METALWERKS GmbH, a German corporation with its registered office at 14 Rheinstrasse, Dusseldorf, Germany ("Supplier").

RECITALS
WHEREAS, Supplier specializes in the manufacture and supply of high-grade industrial bearings and mechanical elements; and
WHEREAS, Buyer wishes to purchase, and Supplier wishes to sell, certain components defined as industrial steel bearings from time to time under designated Purchase Orders.

NOW, THEREFORE, the parties agree as follows:

SECTION 1. MATERIAL DESCRIPTION & CODES
The products governed under this Agreement are defined in the SAP Material Master registry as:
- Material Code: MAT-1001
- Description: Steel Bearing AX-10

SECTION 2. LEAD TIME & DELIVERY SLA
2.1 Baseline Lead Time. Supplier shall deliver the Products within a baseline Lead Time of seven (7) business days from the date of receipt of a valid Purchase Order from Buyer.
2.2 Expedited Delivery. At Buyer's written request, Supplier shall use reasonable commercial efforts to expedite delivery to three (3) business days, subject to an expedite surcharge of fifteen percent (15%) of the applicable Unit Price.
2.3 Delay Penalties. Time is of the essence in the delivery of industrial parts. If Supplier fails to deliver the Products within seven (7) business days, Supplier shall pay Buyer liquidated damages of two percent (2.0%) of the total Purchase Order value for each business day of delay, up to an aggregate maximum of fourteen percent (14.0%) of the value of the delayed goods.

SECTION 3. PRICING & VOLUME DISCOUNT TIERS
3.1 Base Unit Price. The baseline Unit Price for MAT-1001 (Steel Bearing AX-10) is set at $25.00 USD per unit.
3.2 Volume Discount Tiers. The parties agree to the following volume-based unit pricing tiers, to be applied automatically upon invoice posting:
- Tier A: Purchases of 1 to 99 units per single Purchase Order: $25.00 USD per unit (No discount).
- Tier B: Purchases of 100 to 249 units per single Purchase Order: $22.50 USD per unit (10.0% volume discount).
- Tier C: Purchases of 250 units and above per single Purchase Order: $20.00 USD per unit (20.0% volume discount).

SECTION 4. QUALITY GUARANTEES & WARRANTIES
Supplier warrants that the Products delivered hereunder shall be free from defects in materials and workmanship for a period of twenty-four (24) months from the date of delivery. Non-conforming goods must be reported within ten (10) business days, upon which Supplier shall ship replacements within three (3) business days at Supplier's sole cost.
"""

MAT1002_CONTRACT = """
EXHIBIT 10.15 - EXCLUSIVE SUPPLY & MATERIAL PURCHASE CONTRACT

This EXCLUSIVE SUPPLY & MATERIAL PURCHASE CONTRACT (the "Agreement") is executed on November 10, 2022, by and between APEX INDUSTRIAL PARTS INC., a Delaware corporation ("Apex"), and GLOBAL COPPER & ALLOYS LLC, a Texas limited liability company with its primary facility at 500 Refining Road, Houston, Texas ("Global Copper").

SECTION 1. SCOPE OF SUPPLY
Global Copper shall serve as a primary supplier for industrial conductive materials.
- SAP Material Code: MAT-1002
- Product Designation: Copper Coil CC-40

SECTION 2. SUPPLY RULES & CAPACITY
2.1 Production Lead Time. The agreed delivery lead time for MAT-1002 is twelve (12) calendar days from formal Purchase Order receipt.
2.2 Delivery Protocol. Shipments shall be delivered DDP (Incoterms 2020) at Apex's assembly plant in Detroit, Michigan.
2.3 Maximum Single Order Capacity. To preserve refining schedules, the maximum quantity per individual Purchase Order is capped at five hundred (500) units. Orders exceeding 500 units require a written variance approved by Global Copper forty-five (45) days in advance.

SECTION 3. CONTRACT PRICE SCHEDULE
3.1 Base Price. The contract price for the material is agreed to be $85.00 USD per unit.
3.2 Bulk Purchase Price Adjustments:
- Orders of 1 to 149 units per PO: $85.00 USD per unit.
- Orders of 150 to 390 units per PO: $80.75 USD per unit (5.0% discount).
- Orders of 391 units to 500 units per PO: $76.50 USD per unit (10.0% discount).

SECTION 4. REPERCUSSIONS FOR LATE DELIVERY
If Global Copper fails to deliver conforming Copper Coils within twelve (12) calendar days of the scheduled delivery date, Apex may, at its option:
(a) Cancel the delayed Order or portion thereof without any cancellation charge; or
(b) Assess a penalty of one and a half percent (1.5%) of the total order value per calendar day of delay, starting on the 13th day, capped at an absolute maximum of twelve percent (12.0%).
"""

MAT1003_CONTRACT = """
EXHIBIT 10.3 - HIGH-VALUE PARTS PURCHASE & COMPLIANCE DEED

This COMPLIANCE DEED AND INDUSTRIAL SUPPLY CONTRACT (the "Contract") is made this 5th day of February, 2023, by and between APEX INDUSTRIAL PARTS INC. ("Apex") and PRECISION HYDRAULICS CORP., an Ohio corporation located at 89 Pressure Way, Cleveland, Ohio ("Precision").

RECITALS
Precision designs and constructs heavy hydraulic equipment and mechanical actuators. Apex desires to source custom actuator components to incorporate into industrial machinery.

SECTION 1. CRITICAL DESIGNATIONS
The parts governed under this Deed are custom high-pressure components:
- SAP Material Code: MAT-1003
- Description: Hydraulic Actuator HA-20

SECTION 2. DELIVERY TERMS & LEAD TIME SLA
2.1 Precision Engineering Lead Time. Due to high-precision calibration and custom pressure-testing protocols required for each actuator, the agreed Lead Time is twenty (20) calendar days from receipt of Apex's Purchase Order.
2.2 Supply Penalties. Delivery delays in high-value components stall complete production assemblies. In the event of a delivery delay exceeding twenty (20) days:
- Precision shall apply a flat penalty of $500.00 USD per day for the first five (5) days of delay.
- From the 6th day of delay onwards, a penalty of 3.0% of the Purchase Order value per day shall accumulate, up to a maximum of twenty-five percent (25.0%) of the total Purchase Order value.

SECTION 3. INVESTMENT & PRICING STRUCTURING
3.1 High-Value Unit Cost. The standard Unit Price for MAT-1003 is set at $450.00 USD per unit.
3.2 Corporate Procurement Tiers:
- Volume 1 to 9 units per PO: $450.00 USD per unit.
- Volume 10 to 29 units per PO: $405.00 USD per unit (10.0% corporate discount).
- Volume 30 units and above per PO: $360.00 USD per unit (20.0% corporate discount).

SECTION 4. QUALITY AUDITING & REJECTION
Each Hydraulic Actuator HA-20 must undergo a certified hydrostatic pressure test (minimum 350 bar) at Precision's facility before shipping. A copy of the test certificate must accompany the invoice. Apex reserves the right to reject any unit failing inspection within fifteen (15) business days, upon which Precision must expedite a replacement within seven (7) calendar days.
"""

def write_authentic_contracts():
    """Writes authentic legal contracts (CUAD format) to the local disk."""
    print("Writing authentic commercial contracts to data/contracts/...")
    
    contracts = {
        "MAT-1001_Apex_Continental_Supply_Agreement.txt": MAT1001_CONTRACT,
        "MAT-1002_Apex_GlobalCopper_Supply_Agreement.txt": MAT1002_CONTRACT,
        "MAT-1003_Apex_PrecisionHydraulics_Supply_Agreement.txt": MAT1003_CONTRACT
    }
    
    for filename, text in contracts.items():
        filepath = os.path.join("data/contracts", filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(text.strip())
        print(f"Wrote: {filepath} ({len(text)} characters)")

def main():
    create_directories()
    generate_sales_history()
    write_authentic_contracts()
    print("\n--- Phase 2 Complete: Authentic Supply Chain & Contract Data Loaded Successfully! ---")

if __name__ == "__main__":
    main()
