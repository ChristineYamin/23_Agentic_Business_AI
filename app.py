
import streamlit as st
import pandas as pd
from pathlib import Path
import requests
import json
import re

st.set_page_config(
    page_title="Intelligent Retail AI",
    page_icon="🧠",
    layout="wide"
)


# Define project paths
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Load project datasets
@st.cache_data
def load_project_data():

    inventory = pd.read_csv(
        PROCESSED_DIR / "inventory_recommendations.csv"
    )

    business = pd.read_csv(
        PROCESSED_DIR / "business_decision_plan.csv"
    )

    # Use Strategy B allocations
    business["allocated_order_qty"] = (
        business["new_allocated_qty"]
    )

    business["allocated_order_cost"] = (
        business["new_allocated_cost"]
    )

    return inventory, business


inventory_df, business_df = load_project_data()


# ==================================================
# READ-ONLY BUSINESS TOOLS
# ==================================================

def inventory_lookup(item_id):

    records = inventory_df.loc[
        inventory_df["item_id"] == item_id
    ]

    if records.empty:
        return {
            "status": "NOT_FOUND",
            "item_id": item_id
        }

    product = records.iloc[0]

    return {
        "item_id": item_id,
        "inventory_position": int(product["inventory_position"]),
        "reorder_point": float(product["reorder_point"]),
        "recommended_order_qty": int(
            product["recommended_order_qty"]
        ),
        "priority": str(product["priority"]),
        "approval_status": str(product["approval_status"])
    }


def business_risk_lookup(item_id):

    records = business_df.loc[
        business_df["item_id"] == item_id
    ]

    if records.empty:
        return {
            "status": "NOT_FOUND",
            "item_id": item_id
        }

    product = records.iloc[0]

    return {
        "item_id": item_id,
        "estimated_order_cost": float(
            product["estimated_order_cost"]
        ),
        "allocated_order_qty": int(
            product["allocated_order_qty"]
        ),
        "allocated_order_cost": float(
            product["allocated_order_cost"]
        ),
        "shortage_severity": str(
            product["shortage_severity"]
        ),
        "management_action": str(
            product["management_action"]
        ),
        "decision_status": str(
            product["decision_status"]
        )
    }


BUSINESS_TOOLS = {
    "inventory_lookup": inventory_lookup,
    "business_risk_lookup": business_risk_lookup
}


# ==================================================
# OLLAMA TOOL DEFINITIONS
# ==================================================

OLLAMA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inventory_lookup",
            "description": (
                "Retrieve a product's recommended reorder quantity, "
                "inventory position, reorder point, priority, "
                "and approval status. Use this tool for questions "
                "about stock levels or how many units to reorder."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "item_id": {
                        "type": "string",
                        "description": "Retail product identifier"
                    }
                },
                "required": ["item_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "business_risk_lookup",
            "description": (
                "Retrieve a product's estimated purchasing cost, "
                "allocated budget, funded quantity, shortage risk, "
                "and management action. Use this tool for financial "
                "and risk analysis. Funded quantity is NOT the "
                "recommended reorder quantity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "item_id": {
                        "type": "string",
                        "description": "Retail product identifier"
                    }
                },
                "required": ["item_id"]
            }
        }
    }
]


# ==================================================
# EVIDENCE REQUIREMENT DETECTION
# ==================================================

def detect_required_tools(question):

    question_lower = question.lower()

    inventory_keywords = [
        "inventory", "stock", "reorder",
        "reorder point", "units should",
        "priority", "quantity"
    ]

    financial_keywords = [
        "cost", "budget", "funded",
        "funding", "risk", "shortage",
        "allocated", "financial"
    ]

    required_tools = []

    if any(word in question_lower for word in inventory_keywords):
        required_tools.append("inventory_lookup")

    if any(word in question_lower for word in financial_keywords):
        required_tools.append("business_risk_lookup")

    return required_tools



def extract_item_id(question):

    match = re.search(
        r"\b(?:FOODS|HOBBIES|HOUSEHOLD)_\d+_\d+\b",
        question.upper()
    )

    return match.group(0) if match else None


# ==================================================
# EVIDENCE RECOVERY
# ==================================================

def recover_missing_evidence(
    question,
    executed_tools
):

    required_tools = detect_required_tools(question)

    missing_tools = [
        tool for tool in required_tools
        if tool not in executed_tools
    ]

    item_id = extract_item_id(question)

    recovered_results = {}

    if not item_id:
        return recovered_results

    for tool_name in missing_tools:

        recovered_results[tool_name] = (
            BUSINESS_TOOLS[tool_name](item_id)
        )

    return recovered_results

# ==================================================
# VERIFIED NUMERICAL BUSINESS REPORT
# ==================================================

def build_verified_report(question):

    item_id = extract_item_id(question)

    if item_id is None:
        return None

    inventory = inventory_lookup(item_id)
    finance = business_risk_lookup(item_id)

    if (
        inventory.get("status") == "NOT_FOUND"
        or finance.get("status") == "NOT_FOUND"
    ):
        return {
            "status": "NOT_FOUND",
            "item_id": item_id
        }

    recommended_qty = inventory["recommended_order_qty"]
    funded_qty = finance["allocated_order_qty"]

    if funded_qty == 0:
        funding_status = "UNFUNDED"
    elif funded_qty >= recommended_qty:
        funding_status = "FULLY FUNDED"
    else:
        funding_status = "PARTIALLY FUNDED"

    return {
        "status": "VERIFIED",
        "item_id": item_id,
        "inventory_position": inventory["inventory_position"],
        "reorder_point": inventory["reorder_point"],
        "recommended_order_qty": recommended_qty,
        "estimated_order_cost": finance["estimated_order_cost"],
        "funded_qty": funded_qty,
        "allocated_cost": finance["allocated_order_cost"],
        "shortage_severity": finance["shortage_severity"],
        "funding_status": funding_status,
        "approval_status": inventory["approval_status"],
        "decision_status": finance["decision_status"]
    }



# ==================================================
# BASIC NUMERICAL CONSISTENCY CHECK
# ==================================================

def check_ai_numbers(answer, verified_report):

    if not verified_report:
        return []

    if verified_report.get("status") != "VERIFIED":
        return []

    warnings = []

    valid_quantities = {
        float(verified_report["recommended_order_qty"]),
        float(verified_report["funded_qty"]),
        float(verified_report["inventory_position"]),
        float(verified_report["reorder_point"])
    }

    valid_costs = {
        round(float(verified_report["estimated_order_cost"]), 2),
        round(float(verified_report["allocated_cost"]), 2)
    }

    quantity_matches = re.findall(
        r"\b(\d[\d,]*(?:\.\d+)?)\s+units?\b",
        answer,
        flags=re.IGNORECASE
    )

    for value in quantity_matches:
        number = float(value.replace(",", ""))

        if number not in valid_quantities:
            warnings.append(
                f"Unverified quantity: {value} units"
            )

    cost_matches = re.findall(
        r"\$\s*(\d[\d,]*(?:\.\d+)?)",
        answer
    )

    for value in cost_matches:
        number = round(float(value.replace(",", "")), 2)

        if number not in valid_costs:
            warnings.append(
                f"Unverified financial amount: ${value}"
            )

    return list(dict.fromkeys(warnings))


# ==================================================
# LOCAL LLM TOOL-CALLING WORKFLOW
# ==================================================

def ask_business_agent(question):
    """Run read-only tools and recover required evidence before the final LLM answer."""
    url = "http://localhost:11434/api/chat"
    model = "llama3.2:latest"

    messages = [
        {
            "role": "system",
            "content": (
                "You are an intelligent retail business assistant. "
                "For product-specific inventory or financial questions, "
                "use the available business tools. "
                "Use only supplied tool evidence for business figures. "
                "Clearly distinguish recommended order quantities "
                "from budget-funded quantities. "
                "If a product is not found, say so without estimating figures. "
                "All purchasing decisions require manager approval. "
                "Never claim an order was executed."
            )
        },
        {"role": "user", "content": question}
    ]

    response = requests.post(
        url,
        json={
            "model": model,
            "messages": messages,
            "tools": OLLAMA_TOOLS,
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=180
    )
    response.raise_for_status()
    assistant_message = response.json()["message"]
    tool_calls = assistant_message.get("tool_calls", [])
    tools_used = []

    if tool_calls:
        # Tool messages must follow the assistant message that requested them.
        messages.append(assistant_message)

        for call in tool_calls:
            function_data = call.get("function", {})
            tool_name = function_data.get("name")
            arguments = function_data.get("arguments", {})

            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}

            if not isinstance(arguments, dict):
                arguments = {}

            item_id = arguments.get("item_id")

            if tool_name not in BUSINESS_TOOLS:
                tool_result = {"status": "ERROR", "message": "Unknown tool"}
            elif not isinstance(item_id, str) or not item_id.strip():
                tool_result = {"status": "ERROR", "message": "Valid item_id required"}
            else:
                tool_result = BUSINESS_TOOLS[tool_name](item_id.strip().upper())
                tools_used.append(tool_name)

            messages.append({
                "role": "tool",
                "tool_name": tool_name or "unknown",
                "content": json.dumps(tool_result)
            })

    # Deterministic recovery happens BEFORE the answer is generated.
    recovered = recover_missing_evidence(question, tools_used)
    for tool_name, evidence in recovered.items():
        messages.append({
            "role": "system",
            "content": (
                f"Additional verified data recovered by Python ({tool_name}): "
                f"{json.dumps(evidence)}. Use this evidence in your answer."
            )
        })

    if not tool_calls and not recovered:
        # General questions can be answered without business tools.
        return {
            "answer": assistant_message.get("content", ""),
            "tools_used": [],
            "recovered_tools": []
        }

    final_response = requests.post(
        url,
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=180
    )
    final_response.raise_for_status()
    answer = final_response.json()["message"].get("content", "")

    return {
        "answer": answer,
        "tools_used": tools_used,
        "recovered_tools": list(recovered.keys())
    }


st.title("Intelligent Retail Decision System")
st.caption(
    "Project 23 | Agentic AI for an Intelligent Business System"
)

st.info(
    "Research prototype combining demand forecasting, "
    "inventory planning, financial analysis, "
    "and local LLM-powered business assistance."
)


st.success("Project data loaded successfully!")

st.write("Inventory products:", len(inventory_df))
st.write("Business decision records:", len(business_df))


# Check whether local Ollama is available
@st.cache_data(ttl=30, show_spinner=False)
def ollama_is_available():
    try:
        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=2
        )
        response.raise_for_status()

        models = response.json().get("models", [])

        return any(
            model.get("name") in [
                "llama3.2:latest",
                "llama3.2"
            ]
            for model in models
        )

    except (requests.exceptions.RequestException,
            ValueError, TypeError):
        return False

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a module",
    [
        "Overview",
        "Demand Forecasting",
        "Inventory Planning",
        "Business Risk Analysis",
        "Agentic AI Assistant"
    ]
)


if page == "Overview":

    st.subheader("Business Overview")

    # Calculate business KPIs
    total_products = len(inventory_df)

    total_reorder_units = int(
        inventory_df["recommended_order_qty"].sum()
    )

    total_estimated_cost = (
        business_df["estimated_order_cost"].sum()
    )

    severe_risk_products = int(
        (business_df["shortage_severity"] == "SEVERE").sum()
    )

    # Display four KPIs
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Products Requiring Reorder",
        f"{total_products:,}"
    )

    col2.metric(
        "Recommended Order Units",
        f"{total_reorder_units:,}"
    )

    col3.metric(
        "Estimated Purchasing Cost",
        f"${total_estimated_cost:,.2f}"
    )

    col4.metric(
        "Severe Shortage Risks",
        f"{severe_risk_products:,}"
    )

    st.divider()

    # Budget allocation summary — Strategy B
    st.subheader("Purchasing Budget Allocation")

    allocated_cost = business_df["allocated_order_cost"].sum()
    simulated_budget = 100000

    budget_used_pct = min(
        allocated_cost / simulated_budget,
        1.0
    )

    st.progress(budget_used_pct)

    st.write(
        f"Allocated: **${allocated_cost:,.2f}** "
        f"out of **${simulated_budget:,.2f}** "
        "(simulated budget)"
    )

    st.divider()

    st.subheader("Shortage Risk Distribution")

    risk_counts = (
        business_df["shortage_severity"]
        .value_counts()
        .rename_axis("Risk Level")
        .reset_index(name="Products")
    )

    st.bar_chart(
        risk_counts.set_index("Risk Level")
    )


elif page == "Demand Forecasting":

    st.subheader("Demand Forecasting")

    st.write(
        "Explore the saved 28-day demand forecasts "
        "generated by our LightGBM model."
    )

    # Choose a product from the inventory records
    product_ids = sorted(
        inventory_df["item_id"].unique()
    )

    selected_product = st.selectbox(
        "Select a product",
        product_ids
    )

    product_data = inventory_df.loc[
        inventory_df["item_id"] == selected_product
    ].iloc[0]

    # Display forecast summary
    forecast_28d = float(
        product_data["predicted_demand_28d"]
    )

    avg_daily_demand = float(
        product_data["avg_daily_demand"]
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Demand — 28 Days",
        f"{forecast_28d:,.1f} units"
    )

    col2.metric(
        "Average Daily Demand",
        f"{avg_daily_demand:,.2f} units"
    )

    st.divider()

    st.subheader("Demand Forecast Summary")

    st.write(
        f"Product **{selected_product}** is expected "
        f"to have approximately **{forecast_28d:,.1f} units** "
        "of demand over the model's historical "
        "28-day evaluation horizon."
    )

    st.info(
        "These predictions refer to a historical M5 "
        "forecast period, not the next 28 days from today."
    )



elif page == "Inventory Planning":

    st.subheader("Inventory Planning")

    st.write(
        "Explore inventory levels and reorder recommendations "
        "generated from the demand forecasting model."
    )

    # Inventory summary
    total_products = len(inventory_df)

    high_priority = int(
        (inventory_df["priority"] == "HIGH").sum()
    )

    total_units = int(
        inventory_df["recommended_order_qty"].sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Products Requiring Reorder",
        f"{total_products:,}"
    )

    col2.metric(
        "High Priority Products",
        f"{high_priority:,}"
    )

    col3.metric(
        "Recommended Order Units",
        f"{total_units:,}"
    )

    st.divider()

    # Product selection
    st.subheader("Product Inventory Analysis")

    selected_product = st.selectbox(
        "Select Product",
        sorted(inventory_df["item_id"].unique()),
        key="inventory_product"
    )

    product = inventory_df.loc[
        inventory_df["item_id"] == selected_product
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Inventory Position",
        f"{int(product['inventory_position']):,} units"
    )

    col2.metric(
        "Reorder Point",
        f"{float(product['reorder_point']):,.1f} units"
    )

    col3.metric(
        "Recommended Order",
        f"{int(product['recommended_order_qty']):,} units"
    )

    st.write(
        f"**Priority:** {product['priority']}"
    )

    st.write(
        f"**Approval Status:** {product['approval_status']}"
    )

    st.divider()

    # Display all reorder recommendations
    st.subheader("Inventory Reorder Recommendations")

    display_columns = [
        "item_id",
        "inventory_position",
        "reorder_point",
        "recommended_order_qty",
        "priority",
        "approval_status"
    ]

    st.dataframe(
        inventory_df[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Inventory values and supplier assumptions are simulated. "
        "All purchase recommendations require manager approval."
    )


elif page == "Business Risk Analysis":

    st.subheader("Business Risk Analysis")

    st.write(
        "Evaluate purchasing costs, budget allocation, "
        "and potential inventory shortage risks."
    )

    # Strategy B financial summary
    total_cost = float(
        business_df["estimated_order_cost"].sum()
    )

    allocated_cost = float(
        business_df["allocated_order_cost"].sum()
    )

    unfunded_cost = total_cost - allocated_cost

    funded_products = int(
        (business_df["allocated_order_qty"] > 0).sum()
    )

    # Display financial KPIs
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Purchasing Cost",
        f"${total_cost:,.2f}"
    )

    col2.metric(
        "Budget Allocated",
        f"${allocated_cost:,.2f}"
    )

    col3.metric(
        "Unallocated Purchasing Cost",
        f"${unfunded_cost:,.2f}"
    )

    col4.metric(
        "Products Receiving Funding",
        funded_products
    )

    st.divider()

    # Budget allocation visualization
    st.subheader("Purchasing Budget")

    simulated_budget = 100000.0

    st.progress(
        min(allocated_cost / simulated_budget, 1.0)
    )

    st.caption(
        f"Strategy B allocated ${allocated_cost:,.2f} "
        f"of the simulated ${simulated_budget:,.2f} budget."
    )

    st.divider()

    # Shortage risk distribution
    st.subheader("Shortage Risk Distribution")

    risk_counts = (
        business_df["shortage_severity"]
        .value_counts()
        .reindex(["SEVERE", "MODERATE", "NONE"], fill_value=0)
    )

    st.bar_chart(risk_counts)

    st.divider()

    # Product-level risk analysis
    st.subheader("Individual Product Analysis")

    selected_risk_product = st.selectbox(
        "Select Product",
        sorted(business_df["item_id"].unique()),
        key="risk_product"
    )

    product = business_df.loc[
        business_df["item_id"] == selected_risk_product
    ].iloc[0]

    recommended_qty = int(
        product["recommended_order_qty"]
    )

    funded_qty = int(
        product["allocated_order_qty"]
    )

    if funded_qty == 0:
        funding_status = "UNFUNDED"
    elif funded_qty >= recommended_qty:
        funding_status = "FULLY FUNDED"
    else:
        funding_status = "PARTIALLY FUNDED"

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Estimated Order Cost",
        f"${product['estimated_order_cost']:,.2f}"
    )

    col2.metric(
        "Allocated Cost",
        f"${product['allocated_order_cost']:,.2f}"
    )

    col3.metric(
        "Funded Units",
        f"{funded_qty:,} / {recommended_qty:,}"
    )

    st.write(f"**Funding Status:** {funding_status}")

    st.write(
        f"**Shortage Severity:** "
        f"{product['shortage_severity']}"
    )

    st.write(
        f"**Recommended Action:** "
        f"{product['management_action']}"
    )

    st.warning(
        "All purchasing recommendations require "
        "human manager approval."
    )

    st.divider()

    # Full product risk table
    st.subheader("Business Risk Records")

    display_columns = [
        "item_id",
        "priority",
        "recommended_order_qty",
        "estimated_order_cost",
        "allocated_order_qty",
        "allocated_order_cost",
        "shortage_severity",
        "decision_status"
    ]

    st.dataframe(
        business_df[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Financial values and supplier assumptions are simulated. "
        "Shortage severity is an estimated planning risk, not a "
        "confirmed future stockout."
    )


elif page == "Agentic AI Assistant":

    st.subheader("Agentic AI Business Assistant")

    st.write(
        "Ask inventory and financial questions using "
        "Llama 3.2 and verified business tools."
    )

    st.info(
        "Local research prototype. All purchasing "
        "decisions require human approval."
    )

    user_question = st.text_input(
        "Ask a business question",
        placeholder=(
            "How many units should we reorder for FOODS_3_090?"
        )
    )

    if st.button("Ask AI"):

        if not user_question.strip():
            st.warning("Please enter a question.")

        else:
            with st.spinner("Agent is analyzing..."):

                try:
                    result = ask_business_agent(user_question)
                    verified_report = build_verified_report(user_question)

                    numerical_warnings = check_ai_numbers(
                        result["answer"],
                        verified_report
                    )


                    st.subheader("AI Response")
                    st.markdown(
                        result["answer"] or
                        "The model returned no text response."
                    )

                    # Display numerical validation results
                    if numerical_warnings:

                        st.warning(
                            "Potential numerical inconsistencies detected."
                        )

                        for warning in numerical_warnings:
                            st.write(f"⚠️ {warning}")

                        st.info(
                            "Refer to the Verified Business Report "
                            "for authoritative numerical values."
                        )

                    else:
                        st.caption(
                            "No inconsistencies found by the basic "
                            "numerical checker. This does not "
                            "guarantee the AI answer is correct."
                        )


                    # Display independently verified values
                    if verified_report is not None:

                        st.divider()
                        st.subheader("Verified Business Report")

                        if verified_report["status"] == "NOT_FOUND":
                            st.warning(
                                "Product not found in the available dataset."
                            )

                        else:
                            st.success(
                                "Values retrieved from saved business records."
                            )

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "Recommended Order",
                                f"{verified_report['recommended_order_qty']:,} units"
                            )

                            col2.metric(
                                "Estimated Cost",
                                f"${verified_report['estimated_order_cost']:,.2f}"
                            )

                            col3.metric(
                                "Funded Quantity",
                                f"{verified_report['funded_qty']:,} units"
                            )

                            col4, col5, col6 = st.columns(3)

                            col4.metric(
                                "Allocated Cost",
                                f"${verified_report['allocated_cost']:,.2f}"
                            )

                            col5.metric(
                                "Inventory Position",
                                f"{verified_report['inventory_position']:,} units"
                            )

                            col6.metric(
                                "Reorder Point",
                                f"{verified_report['reorder_point']:,.1f} units"
                            )

                            st.write(
                                "**Shortage Severity:**",
                                verified_report["shortage_severity"]
                            )

                            st.write(
                                "**Funding Status:**",
                                verified_report["funding_status"]
                            )

                            st.write(
                                "**Approval Status:**",
                                verified_report["approval_status"]
                            )

                            st.write(
                                "**Decision Status:**",
                                verified_report["decision_status"]
                            )

                            st.caption(
                                "Figures independently retrieved by Python. "
                                "Strategy B allocations are used."
                            )


                    st.write("**Tools Executed:**")

                    if result["tools_used"]:
                        for tool in result["tools_used"]:
                            st.write(f"✅ {tool}")
                    else:
                        st.write("No tools executed.")

                    # Display recovered evidence
                    recovered_tools = result.get(
                        "recovered_tools", []
                    )

                    if recovered_tools:
                        st.warning(
                            "Additional evidence was retrieved by Python."
                        )

                        st.write("**Recovered Tools:**")

                        for tool in recovered_tools:
                            st.write(f"🔍 {tool}")


                except requests.exceptions.RequestException as e:
                    st.error("Unable to communicate with Ollama.")
                    st.caption(str(e))

                except (KeyError, ValueError, TypeError) as e:
                    st.error("Unexpected AI response format.")
                    st.caption(str(e))

    st.caption(
        "Business data is historical or simulated. "
        "No real purchases are executed."
    )


else:
    st.subheader(page)
    st.write("Module development in progress.")


st.caption(
    "Historical Walmart M5 data. "
    "Business assumptions are simulated. "
    "No real purchases are executed."
)
