# SAP S/4HANA Intelligent Procurement & Demand Orchestrator 🚀📦

A prototype pipeline bridging **Deep Temporal Forecasting (PyTorch)**, **Generative AI & Contract NLP (RAG)**, and **SAP ERP Integrations (FastAPI OData v4)**. 

The system automates supply chain auditing: it forecasts daily material demand under high-variance uncertainty, reads CUAD-style supply contracts to extract procurement policies, calculates cost-minimizing bulk-purchase amendments, and drafts transactional Purchase Orders directly in SAP S/4HANA.

---

## 🏛️ System Architecture

The application implements a decoupled, event-driven four-layer enterprise architecture:

```mermaid
graph TD
    subgraph "1. Data & Forecasting Layer (PyTorch)"
        A[Simulated daily sales & demand history] -->|Min-Max Preprocessing| B[Sliding Windows Generator]
        B --> C[PyTorch LSTM Attention Quantile Forecaster]
        C -->|P10, P50, P90 Projections| D[Stockout & Deficit Evaluator]
    end

    subgraph "2. SAP S/4HANA OData Simulator (FastAPI)"
        E[OData Services Core] -->|GET MaterialStock| D
        E -->|POST PurchaseOrder| I
    end

    subgraph "3. GenAI State Orchestrator"
        D -->|Low-Stock Alert Trigger| F[Agent Coordinator]
        F -->|Reads Vendor contracts via RAG| G[Sourcing & Contract RAG Agent]
        F -->|Calculates Optimized Reorder| H[Sourcing Planner Agent]
        F -->|Drafts OData Schemas| I[SAP Integrator Agent]
    end

    subgraph "4. Premium Control Room (HTML5/CSS3/JS)"
        J[Futuristic Dashboard Console] -->|Visualizes Projections| C
        J -->|Streams Log Terminal| F
        J -->|Triggers SAP OData Post| I
    end
```

### Core Portfolios Components:
1. **Multi-Horizon Quantile Forecaster (PyTorch)**: Implements an Encoder-Decoder LSTM model with Temporal Dot-Product Attention. Instead of predicting a simple mean (which causes stockouts 50% of the time), it predicts the **10th ($P_{10}$)**, **50th ($P_{50}$)**, and **90th ($P_{90}$)** percentiles. The $P_{90}$ forecast represents the *safety-stock threshold* needed to guarantee 90% service level compliance.
2. **Contract RAG NLP Auditor (scikit-learn + Regex)**: Implements a local semantic search engine over **example supply contracts written in the style of SEC EDGAR filings** (modelled on the Contract Understanding Atticus Dataset, CUAD). Segments raw documents, builds independent TF-IDF vector spaces, retrieves clauses via Cosine Similarity, and parses lead times, base prices and delay penalties with rules. There is no LLM in the loop yet, and the discount tiers for the three sample contracts are currently hard-coded.
3. **Decision Sourcing Planner (Python)**: An optimization engine that audits calculated deficits against RAG contract parameters. It automatically recommends ordering a slightly higher volume if unlocking a **Volume Discount Tier** minimizes overall capital acquisition costs, while enforcing supplier capacity limits.
4. **SAP S/4HANA OData Simulator (FastAPI)**: Implements mock S/4HANA database tables and standard compliant OData REST entities (`API_INVENTORY_SRV/A_MaterialStock`, `API_PURCHASEORDER_PROCESS_SRV/A_PurchaseOrder`), allowing full transaction posting and automatic stock replenishment without requiring external commercial ERP licenses.
5. **Futuristic Control Room Dashboard (FastAPI + Vanilla JS)**: A glassmorphic dark-mode single-page control panel featuring live Chart.js uncertainty boundaries, progressive typing terminal logs showing the agents' live thinking monologues, and interactive PO approval panels.

---

## 📐 Mathematical Formulation: Quantile Deep Forecasting

In enterprise inventory management, predicting the mean demand (MSE loss) leads to stockouts 50% of the time. To balance holding costs and stockout risk, we perform **Quantile Regression** to estimate the conditional quantiles of future demand.

### 1. The Pinball Loss (Quantile Loss)
For a target quantile $q \in \{0.1, 0.5, 0.9\}$, true daily demand $y_t$, and predicted demand $\hat{y}_{t, q}$, the Pinball Loss is:

$$\mathcal{L}_q(y_t, \hat{y}_{t, q}) = \max\left( q(y_t - \hat{y}_{t, q}), (q - 1)(y_t - \hat{y}_{t, q}) \right)$$

Which evaluates to:

$$\mathcal{L}_q(y_t, \hat{y}_{t, q}) = \begin{cases} 
q (y_t - \hat{y}_{t, q}) & \text{if } y_t \ge \hat{y}_{t, q} \\
(q - 1) (y_t - \hat{y}_{t, q}) & \text{if } y_t < \hat{y}_{t, q}
\end{cases}$$

*   **P90 Quantile ($q=0.9$)**: Severe penalty for underprediction ($0.9 \times \text{error}$). Used to set the **Safety Stock Ceiling**.
*   **P10 Quantile ($q=0.1$)**: Severe penalty for overprediction ($0.9 \times \text{error}$ in the opposite direction). Used to set the **Floor Reserve** to avoid capital locking.

### 2. Multi-Horizon Combined Loss
The model optimizes the mean Pinball Loss over a future prediction horizon $\tau = 30$ days:

$$\mathcal{L}_{\text{total}} = \frac{1}{N \cdot \tau} \sum_{i=1}^{N} \sum_{t=1}^{\tau} \sum_{q \in \{0.1, 0.5, 0.9\}} \mathcal{L}_q(y_{i, t}, \hat{y}_{i, t, q})$$

### 3. Monotonicity Constraint
To prevent crossing quantile errors (where mathematically $P_{10} > P_{50}$ due to estimation noise), the network implements a **Monotone Quantile Layer** in PyTorch:

$$\hat{y}_{t, P_{50}} = \hat{y}_{t, P_{10}} + \text{ReLU}(f_{P_{50}}(h_t) - \hat{y}_{t, P_{10}})$$

$$\hat{y}_{t, P_{90}} = \hat{y}_{t, P_{50}} + \text{ReLU}(f_{P_{90}}(h_t) - \hat{y}_{t, P_{50}})$$

---

## 📂 Project Topology

```text
sap-procurement-orchestrator/
├── data/
│   ├── contracts/               # Example supply agreements (CUAD-style)
│   └── sales_history.csv        # 3 Years daily transactional database
├── models/
│   └── forecaster.pt            # Serialized PyTorch weights & Scaler metadata
├── src/
│   ├── data_generator.py        # Prepares time-series and legal documents
│   ├── forecaster/
│   │   ├── model.py             # PyTorch LSTM + Attention model
│   │   └── train.py             # Model training & validation loop
│   ├── sap_simulator/
│   │   └── api.py               # FastAPI simulating S/4HANA OData services
│   ├── agents/
│   │   ├── RAG.py               # TF-IDF & Cosine Similarity search over PDFs
│   │   └── coordinator.py       # Custom State-Pattern multi-agent workflow manager
│   ├── web/
│   │   ├── main.py              # Central web gateway
│   │   └── static/
│   │       ├── index.html       # Cyberpunk Glassmorphic dashboard HTML
│   │       ├── style.css        # Premium dashboard styles
│   │       └── app.js           # Async Chart.js rendering & OData triggers
├── tests/
│   ├── test_forecaster.py       # PyTorch layer & Pinball loss validations
│   └── test_agents.py           # RAG retrieval & planner decision tests
├── requirements.txt             # Project dependencies
└── README.md                    # System documentation
```

---

## 🚀 Execution & Setup Guide

### 1. Installation
Isolate your environment and install dependencies:
```bash
python -m venv venv
source venv/Scripts/activate  # On macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Datasets
Prepare the 3-year historical sales database and the example supply agreements:
```bash
python src/data_generator.py
```

### 3. Train the Quantile Forecaster
Train the PyTorch Encoder-Decoder model. The script splits the data chronologically, runs 15 epochs, optimizes the pinball loss, and serializes the network + scaler parameters:
```bash
python src/forecaster/train.py
```

### 4. Run the SAP S/4HANA ERP Simulator (Terminal 1)
Start the simulated S/4HANA OData REST server:
```bash
python src/sap_simulator/api.py
```
The server will boot on `http://127.0.0.1:8001`.

### 5. Launch the Central Web Gateway & Dashboard (Terminal 2)
Start the orchestrator interface server:
```bash
python src/web/main.py
```
Open **`http://127.0.0.1:8000`** in your browser to enter the Control Room!

---

## 🧪 Automated Testing Suite

Verify the codebase integrity by running pytest from the root folder:
```bash
python -m pytest
```
Our suite tests model dimensions, monotonic ordering boundaries, TF-IDF RAG relevance thresholds, structured contract NLP parsing, and volume pricing optimization logic.

---

## 💡 Showcase of Master-Level Code

### 1. Custom Pinball Loss Function (PyTorch)
```python
class PinballLoss(nn.Module):
    def __init__(self, quantiles=[0.1, 0.5, 0.9]):
        super(PinballLoss, self).__init__()
        self.quantiles = quantiles

    def forward(self, preds, targets):
        loss = 0.0
        for i, q in enumerate(self.quantiles):
            pred_q = preds[:, :, i]
            diff = targets - pred_q
            loss_q = torch.max(q * diff, (q - 1) * diff)
            loss += loss_q.mean()
        return loss / len(self.quantiles)
```

### 2. Volume Discount Sourcing Optimization (Planner Agent)
```python
# Check if buying a slightly larger quantity actually saves aggregate acquisition cash
# MAT-1001 pricing tiers: 1-249 units @ $22.50 vs 250+ units @ $20.00
# ordering 240 units @ $22.50 = $5,400. Ordering 250 units @ $20.00 = $5,000.
# The planner automatically upgrades the volume to 250, saving overall costs.
for tier in discount_tiers:
    min_qty_tier = tier["MinQty"]
    tier_price = tier["Price"]
    
    if min_qty_tier > ideal_reorder:
        cost_current = ideal_reorder * chosen_price
        cost_tier = min_qty_tier * tier_price
        
        if cost_tier < cost_current or (cost_tier < cost_current * 1.05):
            chosen_qty = min_qty_tier
            chosen_price = tier_price
            break
```
