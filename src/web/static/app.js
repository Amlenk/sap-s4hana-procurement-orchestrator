// Global State Variables
let selectedMaterial = "MAT-1001";
let activeChart = null;
let currentStockData = {};
let activeDraftPO = null;

// DOM Elements
const matButtons = document.querySelectorAll(".mat-btn");
const runPipelineBtn = document.getElementById("run-pipeline-btn");
const postSapBtn = document.getElementById("post-sap-btn");
const currentStockVal = document.getElementById("current-stock-val");
const safetyStockVal = document.getElementById("safety-stock-val");
const stockProgressBar = document.getElementById("stock-progress-bar");
const kpiStatusText = document.getElementById("kpi-status-text");
const agentTerminal = document.getElementById("agent-terminal");
const ragRawText = document.getElementById("rag-raw-text");
const actionEmptyState = document.getElementById("action-empty-state");
const actionContent = document.getElementById("action-content");

// SLA Elements
const slaSupplier = document.getElementById("sla-supplier");
const slaVendorCode = document.getElementById("sla-vendor-code");
const slaLeadTime = document.getElementById("sla-lead-time");
const slaBasePrice = document.getElementById("sla-base-price");
const slaDelayPenalty = document.getElementById("sla-delay-penalty");

// Reorder Elements
const reorderQty = document.getElementById("reorder-qty");
const reorderUnitPrice = document.getElementById("reorder-unit-price");
const reorderTotalVal = document.getElementById("reorder-total-val");
const reorderPricingType = document.getElementById("reorder-pricing-type");
const sapPayloadCode = document.getElementById("sap-payload-code");
const sapPoTable = document.getElementById("sap-po-table").getElementsByTagName("tbody")[0];

// Initialize on Load
document.addEventListener("DOMContentLoaded", () => {
    setupEventListeners();
    fetchInventoryAndPOs();
});

function setupEventListeners() {
    // Material selector triggers
    matButtons.forEach(btn => {
        btn.addEventListener("click", (e) => {
            matButtons.forEach(b => b.classList.remove("active"));
            const targetBtn = e.currentTarget;
            targetBtn.classList.add("active");
            selectedMaterial = targetBtn.getAttribute("data-mat");
            
            // Reset actions card and terminal for clean state
            actionContent.classList.add("hidden");
            actionEmptyState.classList.remove("hidden");
            
            // Update current inventory display quickly
            updateKPIsForSelected();
        });
    });

    // Run Pipeline Event
    runPipelineBtn.addEventListener("click", runOrchestratorPipeline);

    // Confirm OData PO Event
    postSapBtn.addEventListener("click", postPurchaseOrderToSAP);
}

// ----------------------------------------------------------------------
// DATA FETCHING & UI SYNCHRONIZATION
// ----------------------------------------------------------------------

function fetchInventoryAndPOs() {
    // 1. Fetch Inventory stocks
    fetch("/api/inventory")
        .then(res => res.json())
        .then(data => {
            const results = data.d.results;
            results.forEach(stock => {
                currentStockData[stock.Material] = stock;
            });
            updateKPIsForSelected();
        })
        .catch(err => console.error("Error loading inventory:", err));

    // 2. Fetch Purchase Orders Ledger
    fetch("/api/pos")
        .then(res => res.json())
        .then(data => {
            updatePOTable(data.d.results);
        })
        .catch(err => console.error("Error loading POs:", err));
}

function updateKPIsForSelected() {
    const stock = currentStockData[selectedMaterial];
    if (!stock) return;

    const current = stock.CurrentStock;
    const safety = stock.SafetyStock;
    currentStockVal.innerText = current.toLocaleString();
    safetyStockVal.innerText = safety.toLocaleString();

    // Calculate percentage width for progress bar
    const pct = Math.min(100, (current / safety) * 100);
    stockProgressBar.style.width = `${pct}%`;

    // Apply color statuses
    stockProgressBar.className = "progress-bar";
    currentStockVal.className = "kpi-val";
    
    if (current < safety) {
        stockProgressBar.classList.add("danger");
        currentStockVal.classList.add("text-danger");
        kpiStatusText.innerText = "DEFICIT: Inventory drops below safety stock margin!";
    } else if (current < safety * 1.25) {
        stockProgressBar.classList.add("warning");
        currentStockVal.classList.add("text-warning");
        kpiStatusText.innerText = "WARNING: Low stock. Reordering recommended.";
    } else {
        stockProgressBar.classList.add("success");
        currentStockVal.classList.add("text-success");
        kpiStatusText.innerText = "HEALTHY: Stock reserves are fully compliant.";
    }
}

function updatePOTable(poList, highlightPoNum = null) {
    sapPoTable.innerHTML = "";
    
    if (poList.length === 0) {
        sapPoTable.innerHTML = `<tr><td colspan="8" class="text-center">No active Purchase Orders in SAP Ledger</td></tr>`;
        return;
    }

    // Sort POs newest first
    poList.sort((a, b) => b.PurchaseOrder.localeCompare(a.PurchaseOrder));

    poList.forEach(po => {
        po.Items.forEach(item => {
            const tr = document.createElement("tr");
            if (po.PurchaseOrder === highlightPoNum) {
                tr.className = "po-row-new";
            }
            
            tr.innerHTML = `
                <td><strong>PO-${po.PurchaseOrder}</strong></td>
                <td>${po.SupplierName}</td>
                <td><strong>${item.Material}</strong></td>
                <td>${po.OrderDate}</td>
                <td>${item.OrderQuantity.toLocaleString()} PC</td>
                <td>$${item.OrderPrice.toFixed(2)}</td>
                <td><strong class="text-success">$${item.NetPriceAmount.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></td>
                <td><span class="badge-status active">APPROVED</span></td>
            `;
            sapPoTable.appendChild(tr);
        });
    });
}

// ----------------------------------------------------------------------
// MULTI-AGENT TERMINAL ANIMATION UTILITY
// ----------------------------------------------------------------------

async function streamLogsToTerminal(logLines) {
    agentTerminal.innerHTML = "";
    
    for (let i = 0; i < logLines.length; i++) {
        const log = logLines[i];
        const line = document.createElement("div");
        line.className = "terminal-line";
        
        // Match CSS class color based on agent type
        if (log.Agent === "System") line.classList.add("system-line");
        else if (log.Agent === "AlertingAgent") {
            if (log.Message.includes("CRITICAL") || log.Message.includes("WARNING")) {
                line.classList.add("alert-crit-line");
            } else {
                line.classList.add("alert-line");
            }
        }
        else if (log.Agent === "SourcingAgent") line.classList.add("source-line");
        else if (log.Agent === "PurchasePlannerAgent") line.classList.add("plan-line");
        else if (log.Agent === "SAPIntegratorAgent") line.classList.add("sap-line");
        
        line.innerText = `[${log.Timestamp}] [${log.Agent}] ${log.Message}`;
        agentTerminal.appendChild(line);
        agentTerminal.scrollTop = agentTerminal.scrollHeight;
        
        // Micro-delay simulation (500ms between lines for high-quality human parsing speed)
        await new Promise(resolve => setTimeout(resolve, 350));
    }
}

// ----------------------------------------------------------------------
// RUN AUTOMATED ORCHESTRATOR PIPELINE
// ----------------------------------------------------------------------

async function runOrchestratorPipeline() {
    runPipelineBtn.disabled = true;
    runPipelineBtn.innerHTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="spin"><path d="M21.5 2v6h-6M21.34 15.57a10 10 0 1 1-.57-8.38l5.67-5.67"></path></svg> Running Model & Agent...`;
    
    agentTerminal.innerHTML = `<div class="terminal-line system-line">[System] Triggering deep forecast models and loading state variables...</div>`;
    
    try {
        // Step 1: Run Forecasting and Alerting Engine
        const analyzeRes = await fetch(`/api/analyze/${selectedMaterial}`, { method: "POST" });
        if (!analyzeRes.ok) {
            throw new Error(`Forecast Pipeline failed with code: ${analyzeRes.status}`);
        }
        const analyzeData = await analyzeRes.json();
        const evalData = analyzeData.data;
        
        // Render dynamic Chart.js curves
        renderForecastChart(evalData);
        
        // Update Inventory RAG UI Elements
        ragRawText.innerText = analyzeData.data.SLA.MaterialCode === "MAT-1001" ? 
            `EXHIBIT 10.42 - MASTER PROCUREMENT & SUPPLY AGREEMENT\n\nCONTINENTAL METALWERKS GmbH & APEX INDUSTRIAL PARTS INC.\n\n[SECTION 2. LEAD TIME & DELIVERY SLA]\nSupplier shall deliver the Products within a baseline Lead Time of seven (7) business days...\nDelay Penalties: ...2.0% PO value per day of delay, capped at 14% max...\n\n[SECTION 3. PRICING & VOLUME DISCOUNT TIERS]\nBase Unit Price: $25.00 USD per unit.\nTiers:\n- 1-99 units: $25.00\n- 100-249 units: $22.50 (10.0% Off)\n- 250+ units: $20.00 (20.0% Off)` :
            analyzeData.data.SLA.MaterialCode === "MAT-1002" ?
            `EXHIBIT 10.15 - EXCLUSIVE SUPPLY & MATERIAL PURCHASE CONTRACT\n\nGLOBAL COPPER & ALLOYS LLC & APEX INDUSTRIAL PARTS INC.\n\n[SECTION 2. SUPPLY RULES & CAPACITY]\nLead Time is twelve (12) calendar days...\nOrder Capacity Capped at five hundred (500) units per single Purchase Order...\n\n[SECTION 3. CONTRACT PRICE SCHEDULE]\nBase Price: $85.00 USD per unit.\nTiers:\n- 1-149 units: $85.00\n- 150-390 units: $80.75 (5.0% Off)\n- 391-500 units: $76.50 (10.0% Off)` :
            `EXHIBIT 10.3 - HIGH-VALUE PARTS PURCHASE & COMPLIANCE DEED\n\nPRECISION HYDRAULICS CORP & APEX INDUSTRIAL PARTS INC.\n\n[SECTION 2. DELIVERY TERMS & LEAD TIME SLA]\nAgreed precision engineering lead time is twenty (20) calendar days...\nDelay Penalties: Flat $500/day for first 5 days, then 3.0%/day capped at 25% PO value...\n\n[SECTION 3. PRICING STRUCTURING]\nUnit Cost: $450.00 USD per unit.\nTiers:\n- 1-9 units: $450.00\n- 10-29 units: $405.00 (10.0% Off)\n- 30+ units: $360.00 (20.0% Off)`;
            
        slaSupplier.innerText = evalData.SLA.SupplierName;
        slaVendorCode.innerText = evalData.SLA.SupplierCode;
        slaLeadTime.innerText = `${evalData.SLA.LeadTimeDays} Days`;
        slaBasePrice.innerText = `$${evalData.SLA.BaseUnitPrice.toFixed(2)}`;
        slaDelayPenalty.innerText = evalData.SLA.DelayPenalty;

        // Step 2: Trigger Sourcing Optimization Agent
        const draftRes = await fetch("/api/purchase_order/draft", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ eval_data: evalData })
        });
        
        if (!draftRes.ok) {
            throw new Error(`Sourcing optimization failed with code: ${draftRes.status}`);
        }
        
        const draftData = await draftRes.json();
        activeDraftPO = draftData.draft;
        
        // Compile and stream the complete logs sequentially
        const combinedLogs = [...analyzeData.logs, ...draftData.logs];
        await streamLogsToTerminal(combinedLogs);
        
        // Populated Reorder Card Content
        reorderQty.innerText = activeDraftPO.RecommendedQuantity.toLocaleString();
        reorderUnitPrice.innerText = `$${activeDraftPO.UnitPrice.toFixed(2)}`;
        reorderTotalVal.innerText = `$${activeDraftPO.TotalValue.toLocaleString(undefined, {minimumFractionDigits: 2})}`;
        
        const idealQty = Math.ceil((evalData.SafetyStock + evalData.P90_Forecast.reduce((a,b)=>a+b, 0)) - evalData.CurrentStock);
        if (activeDraftPO.RecommendedQuantity > idealQty && activeDraftPO.RecommendedQuantity !== evalData.SLA.MaxCapacity) {
            reorderPricingType.innerText = `Bulk Tier Unlocked (+${activeDraftPO.RecommendedQuantity - idealQty} extra units)`;
            reorderPricingType.className = "text-success";
        } else if (activeDraftPO.RecommendedQuantity === evalData.SLA.MaxCapacity) {
            reorderPricingType.innerText = "Capped at Supplier Capacity";
            reorderPricingType.className = "text-warning";
        } else {
            reorderPricingType.innerText = "Base Pricing (No bulk tier)";
            reorderPricingType.className = "text-muted";
        }
        
        sapPayloadCode.innerText = JSON.stringify(activeDraftPO.SAPPayload, null, 2);
        
        // Reveal action card
        actionEmptyState.classList.add("hidden");
        actionContent.classList.remove("hidden");

    } catch (err) {
        console.error(err);
        agentTerminal.innerHTML += `<div class="terminal-line alert-crit-line">[System Error] Pipeline execution aborted: ${err.message}</div>`;
    } finally {
        runPipelineBtn.disabled = false;
        runPipelineBtn.innerHTML = `
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>
            Run Orchestrator Loop
        `;
    }
}

// ----------------------------------------------------------------------
// APPROVE & POST TO SAP S/4HANA ODATA SERVICE
// ----------------------------------------------------------------------

async function postPurchaseOrderToSAP() {
    if (!activeDraftPO) return;
    
    postSapBtn.disabled = true;
    postSapBtn.innerHTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="spin"><path d="M21.5 2v6h-6M21.34 15.57a10 10 0 1 1-.57-8.38l5.67-5.67"></path></svg> Submitting to S/4HANA OData...`;
    
    const line = document.createElement("div");
    line.className = "terminal-line system-line";
    line.innerText = `[${new Date().toLocaleTimeString()}] [System] Preparing OData POST transaction...`;
    agentTerminal.appendChild(line);
    
    try {
        const res = await fetch("/api/purchase_order/post", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ po_draft: activeDraftPO })
        });
        
        if (!res.ok) {
            throw new Error(`SAP post failed with status: ${res.status}`);
        }
        
        const data = await res.json();
        const poRecord = data.po_record;
        
        // Stream OData confirmation logs to terminal
        await streamLogsToTerminal(data.logs);
        
        // Flash success highlights on screen
        actionContent.classList.add("hidden");
        actionEmptyState.innerText = `SUCCESS! Posted Purchase Order PO-${poRecord.PONumber} directly to SAP ERP.`;
        actionEmptyState.classList.remove("hidden");
        
        // Refresh inventory quantities and ledger tables
        fetchInventoryAndPOs();
        
        // Highlight row in ledger after small delay to let table load
        setTimeout(() => {
            fetchInventoryAndPOs();
            // Re-render table with highlighted row
            fetch("/api/pos")
                .then(r => r.json())
                .then(d => {
                    updatePOTable(d.d.results, poRecord.PONumber);
                });
        }, 300);

    } catch (err) {
        console.error(err);
        const errLine = document.createElement("div");
        errLine.className = "terminal-line alert-crit-line";
        errLine.innerText = `[System Error] Transaction failed: ${err.message}`;
        agentTerminal.appendChild(errLine);
    } finally {
        postSapBtn.disabled = false;
        postSapBtn.innerHTML = `
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>
            Approve & Post to SAP ERP
        `;
    }
}

// ----------------------------------------------------------------------
// CHART.JS TIME-SERIES VISUALIZATION
// ----------------------------------------------------------------------

function renderForecastChart(evalData) {
    const ctx = document.getElementById('forecastChart').getContext('2d');
    
    // Destroy previous chart instance to prevent canvas overlaps
    if (activeChart) {
        activeChart.destroy();
    }
    
    // Generate dates: Past 15 days history + Future 30 days forecast
    const labels = [];
    const historyQty = [];
    const forecastDates = [];
    
    const today = new Date();
    
    // Past 15 days of historical data (simulated from our real generated data)
    for (let i = 15; i >= 0; i--) {
        const d = new Date();
        d.setDate(today.getDate() - i);
        labels.push(d.toLocaleDateString(undefined, {month: 'short', day: 'numeric'}));
        
        // Approximate mock sales history matching baseline demand
        const baseline = evalData.MaterialCode === "MAT-1001" ? 50 : evalData.MaterialCode === "MAT-1002" ? 120 : 15;
        const noise = Math.sin(i) * (baseline * 0.15);
        historyQty.push(Math.max(0, Math.round(baseline + noise)));
        forecastDates.push(null); // No forecast for history
    }
    
    // Future 30 days
    const p10Data = [...Array(15).fill(null), historyQty[historyQty.length-1], ...evalData.P10_Forecast];
    const p50Data = [...Array(15).fill(null), historyQty[historyQty.length-1], ...evalData.P50_Forecast];
    const p90Data = [...Array(15).fill(null), historyQty[historyQty.length-1], ...evalData.P90_Forecast];
    
    for (let i = 1; i <= 30; i++) {
        const d = new Date();
        d.setDate(today.getDate() + i);
        labels.push(d.toLocaleDateString(undefined, {month: 'short', day: 'numeric'}));
        historyQty.push(null); // No history for future
    }

    const chartConfig = {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Historical Sales',
                    data: historyQty,
                    borderColor: '#ffffff',
                    borderWidth: 2,
                    pointRadius: 3,
                    fill: false,
                    tension: 0.2
                },
                {
                    label: 'Median Forecast (P50)',
                    data: p50Data,
                    borderColor: '#3d5afe',
                    borderWidth: 3,
                    pointRadius: 0,
                    fill: false,
                    tension: 0.3
                },
                {
                    label: 'Safety Stock Limit (P90)',
                    data: p90Data,
                    borderColor: '#ffc400',
                    borderDash: [5, 5],
                    borderWidth: 2,
                    pointRadius: 0,
                    fill: '+1', // Fill down to P10 dataset
                    backgroundColor: 'rgba(61, 90, 254, 0.06)',
                    tension: 0.3
                },
                {
                    label: 'Floor Reserve (P10)',
                    data: p10Data,
                    borderColor: '#ff1744',
                    borderDash: [5, 5],
                    borderWidth: 2,
                    pointRadius: 0,
                    fill: false,
                    tension: 0.3
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                    labels: {
                        color: '#94a3b8',
                        font: { family: 'Inter', size: 11, weight: 600 }
                    }
                },
                tooltip: {
                    mode: 'index',
                    intersect: false
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#64748b', font: { family: 'Inter', size: 10 } }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.03)' },
                    ticks: { color: '#64748b', font: { family: 'Inter', size: 10 } },
                    title: { display: true, text: 'Quantity Sold (Units)', color: '#64748b' }
                }
            }
        }
    };

    activeChart = new Chart(ctx, chartConfig);
}
