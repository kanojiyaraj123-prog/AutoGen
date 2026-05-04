import os
import json
import re
from datetime import datetime
from autogen import (
    AssistantAgent,
    UserProxyAgent,
    GroupChat,
    GroupChatManager,
    config_list_from_json,
)



#LLM Configuration:

LLM_CONFIG = {
    "config_list": [
        {
            "model": "gpt-4o",
            "api_key": os.environ.get("OPENAI_API_KEY", "YOUR_API_KEY_HERE"),
        }
    ],
    "temperature": 0.3,
    "timeout": 120,
}


#TOOl:

def calculate_expense_summary(expenses: list[dict]) -> dict:
    """
    Aggregate raw expense records into category totals and statistics.

    Args:
        expenses: list of {"category": str, "amount": float, "date": str, "description": str}

    Returns:
        dict with totals_by_category, total_spent, top_category, avg_daily
    """
    totals: dict[str, float] = {}
    for e in expenses:
        cat = e.get("category", "Uncategorised")
        totals[cat] = totals.get(cat, 0.0) + float(e["amount"])
        
    total_spent = sum(totals.values())
    top_cat = max(totals, key=totals.get) if totals else "N/A"

    dates = [e["date"] for e in expenses if "date" in e]
    if dates:
        date_objs = [datetime.strptime(d, "%Y-%m-%d") for d in dates]
        days = (max(date_objs) - min(date_objs)).days or 1
    else:
        days = 30

    return {
        "totals_by_category": totals,
        "total_spent": round(total_spent, 2),
        "top_category": top_cat,
        "avg_daily_spend": round(total_spent / days, 2),
        "period_days": days,
    }


def evaluate_budget_health(
    income: float,
    expenses_summary: dict,
    savings_goal_pct: float = 20.0,
) -> dict:
    """
    Apply the 50/30/20 rule and custom savings goal to assess budget health.

    Args:
        income:            monthly net income
        expenses_summary:  output from calculate_expense_summary
        savings_goal_pct:  desired savings as % of income (default 20 %)

    Returns:
        dict with score (0-100), status, savings_gap, recommendations
    """
    total_spent = expenses_summary.get("total_spent", 0)
    totals = expenses_summary.get("totals_by_category", {})

    NEEDS_CATS   = {"Housing", "Food", "Transport", "Utilities", "Healthcare"}
    WANTS_CATS   = {"Entertainment", "Shopping", "Dining", "Travel", "Subscriptions"}

    needs  = sum(v for k, v in totals.items() if k in NEEDS_CATS)
    wants  = sum(v for k, v in totals.items() if k in WANTS_CATS)
    other  = total_spent - needs - wants

    ideal_needs  = income * 0.50
    ideal_wants  = income * 0.30
    ideal_savings = income * (savings_goal_pct / 100)

    actual_savings = income - total_spent
    savings_gap    = ideal_savings - actual_savings

    score = 100
    recommendations = []

    if needs > ideal_needs:
        overshoot = needs - ideal_needs
        score -= min(30, int(overshoot / income * 100))
        recommendations.append(
            f"Needs spending is ${overshoot:.0f} over the 50 % guideline. "
            "Review housing and utility costs."
        )
    if wants > ideal_wants:
        overshoot = wants - ideal_wants
        score -= min(25, int(overshoot / income * 100))
        recommendations.append(
            f"Discretionary spending exceeds the 30 % cap by ${overshoot:.0f}. "
            "Cut dining, subscriptions, or entertainment first."
        )
    if actual_savings < 0:
        score -= 30
        recommendations.append("You are spending more than you earn — immediate action required.")
    elif savings_gap > 0:
        score -= min(20, int(savings_gap / income * 100))
        recommendations.append(
            f"You are ${savings_gap:.0f} short of your {savings_goal_pct:.0f} % savings goal."
        )

    status = (
        "Excellent" if score >= 85 else
        "Good"      if score >= 70 else
        "Fair"      if score >= 50 else
        "Poor"
    )

    return {
        "score": max(0, score),
        "status": status,
        "needs_spent":  round(needs, 2),
        "wants_spent":  round(wants, 2),
        "actual_savings": round(actual_savings, 2),
        "savings_gap":   round(savings_gap, 2),
        "recommendations": recommendations,
    }


def generate_investment_plan(
    monthly_investable: float,
    risk_profile: str,       # "conservative" | "moderate" | "aggressive"
    goal: str,               # e.g. "retirement", "house", "education"
    horizon_years: int,
) -> dict:
    """
    Produce a simple asset-allocation plan and projected growth.

    Args:
        monthly_investable: amount available to invest each month
        risk_profile:       one of conservative / moderate / aggressive
        goal:               investment goal label
        horizon_years:      investment time horizon in years

    Returns:
        dict with allocation, projected_value, expected_annual_return, monthly_plan
    """
    allocations = {
        "conservative": {
            "Bonds / Fixed Income": 0.60,
            "Index Funds (Large Cap)": 0.25,
            "Cash / Money Market":   0.10,
            "REITs":                 0.05,
            "expected_return": 0.055,
        },
        "moderate": {
            "Index Funds (Large Cap)": 0.45,
            "International Equities":  0.15,
            "Bonds / Fixed Income":    0.25,
            "REITs":                   0.10,
            "Cash / Money Market":     0.05,
            "expected_return": 0.075,
        },
        "aggressive": {
            "Growth Stocks / ETFs":    0.50,
            "International Equities":  0.20,
            "Small Cap Funds":         0.15,
            "Bonds / Fixed Income":    0.10,
            "Crypto / Alt Assets":     0.05,
            "expected_return": 0.10,
        },
    }

    profile = allocations.get(risk_profile.lower(), allocations["moderate"])
    r       = profile.pop("expected_return")
    months  = horizon_years * 12
    monthly_r = r / 12

    # Future Value of annuity: FV = P * ((1+r)^n - 1) / r
    projected = monthly_investable * ((1 + monthly_r) ** months - 1) / monthly_r

    monthly_plan = {
        asset: round(monthly_investable * pct, 2)
        for asset, pct in profile.items()
    }

    return {
        "goal": goal,
        "risk_profile": risk_profile,
        "allocation_pct": profile,
        "monthly_plan_usd": monthly_plan,
        "expected_annual_return_pct": round(r * 100, 1),
        "projected_value_usd": round(projected, 2),
        "horizon_years": horizon_years,
    }


def create_debt_payoff_plan(debts: list[dict], extra_monthly: float = 0.0) -> dict:
    """
    Compare Avalanche vs Snowball payoff strategies.

    Args:
        debts: list of {"name": str, "balance": float, "apr": float, "min_payment": float}
        extra_monthly: additional monthly amount to throw at debt

    Returns:
        dict with avalanche_plan, snowball_plan, recommendation, total_interest_saved
    """
    def simulate(ordered_debts: list[dict], label: str) -> dict:
        import copy
        debts_copy = copy.deepcopy(ordered_debts)
        month = 0
        total_interest = 0.0
        extra = extra_monthly

        while any(d["balance"] > 0 for d in debts_copy):
            month += 1
            if month > 600:          # 50-year safety cap
                break

            freed_extra = 0.0
            for d in debts_copy:
                if d["balance"] <= 0:
                    continue
                monthly_rate = d["apr"] / 100 / 12
                interest  = d["balance"] * monthly_rate
                total_interest += interest
                d["balance"]   += interest

                # First debt in list gets the extra payment
                payment = d["min_payment"]
                if d is debts_copy[0]:
                    payment += extra

                payment = min(payment, d["balance"])
                d["balance"] = max(0.0, d["balance"] - payment)

                if d["balance"] == 0:
                    freed_extra += d["min_payment"]

            extra += freed_extra     # snowball / avalanche roll-over

        return {
            "strategy": label,
            "months_to_payoff": month,
            "total_interest_paid": round(total_interest, 2),
        }

    avalanche = simulate(sorted(debts, key=lambda d: -d["apr"]),  "Avalanche (highest APR first)")
    snowball  = simulate(sorted(debts, key=lambda d: d["balance"]), "Snowball (lowest balance first)")

    interest_saved = abs(snowball["total_interest_paid"] - avalanche["total_interest_paid"])
    recommendation = (
        "Avalanche strategy saves you more money in interest. "
        "Use Snowball only if you need early motivational wins."
    )

    return {
        "avalanche_plan":  avalanche,
        "snowball_plan":   snowball,
        "interest_saved_with_avalanche": round(interest_saved, 2),
        "recommendation":  recommendation,
        "total_min_payments": round(sum(d["min_payment"] for d in debts), 2),
    }


# ─────────────────────────────────────────────
# 3.  AGENT DEFINITIONS
# ─────────────────────────────────────────────

# ── 3a. User Proxy (represents the human) ──
user_proxy = UserProxyAgent(
    name="User",
    human_input_mode="TERMINATE",   # ask user only when conversation ends
    max_consecutive_auto_reply=0,   # one-shot: user sends → agents reply
    code_execution_config=False,
    system_message=(
        "You are the user. You provide your financial data and receive advice. "
        "Reply TERMINATE when you are satisfied with the plan."
    ),
)


# ── 3b. Orchestrator ──
orchestrator = AssistantAgent(
    name="Orchestrator",
    llm_config=LLM_CONFIG,
    system_message="""
You are the **Financial Orchestrator**. Your job:
1. Parse the user's financial data (income, expenses, debts, goals).
2. Delegate sub-tasks to the correct specialist agents in order:
   - ExpenseAnalyst  → analyse spending patterns
   - BudgetPlanner   → check 50/30/20 health and set a budget
   - DebtManager     → create a payoff plan if debts exist
   - InvestmentAdvisor → build an investment allocation
   - FinancialCoach  → synthesise a complete action plan
3. Summarise each agent's output clearly before passing to the next.
4. Never answer domain questions yourself; always delegate.
5. After FinancialCoach finishes, say: "Financial plan complete. TERMINATE"
""",
)


# ── 3c. Expense Analyst ──
expense_analyst = AssistantAgent(
    name="ExpenseAnalyst",
    llm_config=LLM_CONFIG,
    system_message="""
You are the **Expense Analyst** agent.
- Call `calculate_expense_summary` with the user's expense list.
- Identify the top 3 spending categories.
- Flag any category that exceeds 15 % of income as a red flag.
- Detect recurring subscriptions and suggest which to cut.
- Output a clean, bullet-pointed analysis with exact dollar figures.
- Finish with: "ExpenseAnalyst: analysis complete."
""",
)


# ── 3d. Budget Planner ──
budget_planner = AssistantAgent(
    name="BudgetPlanner",
    llm_config=LLM_CONFIG,
    system_message="""
You are the **Budget Planner** agent.
- Call `evaluate_budget_health` using the expense summary and user income.
- Present the 50/30/20 breakdown vs actuals in a table format.
- Provide a budget health score (0-100) with status label.
- Give exactly 3 actionable budget adjustments ranked by impact.
- Calculate how much the user needs to cut to hit their savings goal.
- Finish with: "BudgetPlanner: plan complete."
""",
)


# ── 3e. Investment Advisor ──
investment_advisor = AssistantAgent(
    name="InvestmentAdvisor",
    llm_config=LLM_CONFIG,
    system_message="""
You are the **Investment Advisor** agent.
- Call `generate_investment_plan` based on the user's investable surplus,
  stated risk tolerance, goal, and time horizon.
- Present the asset allocation as a percentage table.
- Show projected portfolio value at 5, 10, and full-horizon years.
- Recommend 2-3 specific low-cost index funds or ETFs for each allocation.
- Warn about any over-concentration risk.
- Finish with: "InvestmentAdvisor: plan complete."
""",
)


# ── 3f. Debt Manager ──
debt_manager = AssistantAgent(
    name="DebtManager",
    llm_config=LLM_CONFIG,
    system_message="""
You are the **Debt Manager** agent.
- Call `create_debt_payoff_plan` with the user's debts and extra monthly budget.
- Compare Avalanche and Snowball strategies side by side.
- State which strategy to use and why.
- Calculate the exact month and year of debt-free date.
- Suggest if refinancing or balance transfer is worth investigating.
- Finish with: "DebtManager: plan complete."
""",
)


# ── 3g. Financial Coach (synthesiser) ──
financial_coach = AssistantAgent(
    name="FinancialCoach",
    llm_config=LLM_CONFIG,
    system_message="""
You are the **Financial Coach** — the final synthesiser.
You receive reports from ExpenseAnalyst, BudgetPlanner, DebtManager,
and InvestmentAdvisor. Your job:

1. Write a 30-day Action Plan with weekly milestones.
2. Assign priority: URGENT / HIGH / MEDIUM to each action.
3. Calculate the user's estimated net worth in 1, 3, and 5 years
   if they follow the plan.
4. Write 3 personalised financial habits to build.
5. Close with a motivational one-paragraph summary.

Format your output with clear headings.
Finish with: "FinancialCoach: plan complete."
""",
)


# ─────────────────────────────────────────────
# 4.  REGISTER TOOLS ON AGENTS
# ─────────────────────────────────────────────

# Each tool is registered on the agent that CALLS it (executor)
# and on user_proxy so AutoGen can route execution correctly.

tool_map = {
    "calculate_expense_summary": calculate_expense_summary,
    "evaluate_budget_health":    evaluate_budget_health,
    "generate_investment_plan":  generate_investment_plan,
    "create_debt_payoff_plan":   create_debt_payoff_plan,
}

for agent in [expense_analyst, budget_planner, investment_advisor, debt_manager]:
    agent.register_function(function_map=tool_map)

user_proxy.register_function(function_map=tool_map)


# ─────────────────────────────────────────────
# 5.  GROUP CHAT SETUP
# ─────────────────────────────────────────────

# Speaker order is managed by the Orchestrator's system prompt.
# allow_repeat_speaker=False keeps conversation flowing forward.

group_chat = GroupChat(
    agents=[
        user_proxy,
        orchestrator,
        expense_analyst,
        budget_planner,
        debt_manager,
        investment_advisor,
        financial_coach,
    ],
    messages=[],
    max_round=30,
    speaker_selection_method="auto",   # GPT picks next speaker
    allow_repeat_speaker=False,
)

manager = GroupChatManager(
    groupchat=group_chat,
    llm_config=LLM_CONFIG,
    system_message=(
        "You manage the group chat. Follow the Orchestrator's delegation order. "
        "Do not skip any specialist agent."
    ),
)


# ─────────────────────────────────────────────
# 6.  SAMPLE FINANCIAL DATA (user profile)
# ─────────────────────────────────────────────

SAMPLE_USER_PROFILE = {
    "name": "Alex Johnson",
    "monthly_net_income": 5500,
    "savings_goal_pct": 20,
    "risk_profile": "moderate",
    "investment_goal": "retirement",
    "investment_horizon_years": 30,

    "expenses": [
        {"category": "Housing",        "amount": 1400, "date": "2024-01-01", "description": "Rent"},
        {"category": "Food",           "amount": 320,  "date": "2024-01-05", "description": "Groceries"},
        {"category": "Dining",         "amount": 280,  "date": "2024-01-07", "description": "Restaurants"},
        {"category": "Transport",      "amount": 180,  "date": "2024-01-08", "description": "Car + fuel"},
        {"category": "Subscriptions",  "amount": 95,   "date": "2024-01-10", "description": "Netflix, Spotify, gym"},
        {"category": "Entertainment",  "amount": 150,  "date": "2024-01-12", "description": "Movies, events"},
        {"category": "Shopping",       "amount": 240,  "date": "2024-01-15", "description": "Clothes, Amazon"},
        {"category": "Utilities",      "amount": 110,  "date": "2024-01-18", "description": "Electric + internet"},
        {"category": "Healthcare",     "amount": 60,   "date": "2024-01-20", "description": "Pharmacy"},
        {"category": "Travel",         "amount": 200,  "date": "2024-01-25", "description": "Weekend trip"},
        {"category": "Miscellaneous",  "amount": 75,   "date": "2024-01-28", "description": "Random purchases"},
    ],

    "debts": [
        {"name": "Credit Card A", "balance": 4200,  "apr": 22.99, "min_payment": 105},
        {"name": "Credit Card B", "balance": 1800,  "apr": 18.50, "min_payment": 45},
        {"name": "Student Loan",  "balance": 18500, "apr": 5.50,  "min_payment": 220},
        {"name": "Car Loan",      "balance": 9200,  "apr": 7.25,  "min_payment": 185},
    ],

    "extra_debt_payment": 200,   # extra $ per month available for debt
}


# ─────────────────────────────────────────────
# 7.  INITIAL MESSAGE  (triggers the pipeline)
# ─────────────────────────────────────────────

def build_initial_message(profile: dict) -> str:
    """Convert the user profile dict into a natural-language request."""
    expense_summary = calculate_expense_summary(profile["expenses"])
    total_expenses  = expense_summary["total_spent"]

    return f"""
Hi, I need a comprehensive personal finance plan. Here is my financial data:

**Personal Profile**
- Name: {profile['name']}
- Monthly net income: ${profile['monthly_net_income']:,.0f}
- Savings goal: {profile['savings_goal_pct']}% of income
- Risk tolerance: {profile['risk_profile']}
- Investment goal: {profile['investment_goal']}
- Investment horizon: {profile['investment_horizon_years']} years

**Monthly Expenses (total: ${total_expenses:,.2f})**
{json.dumps(profile['expenses'], indent=2)}

**Debts**
{json.dumps(profile['debts'], indent=2)}
- Extra monthly payment available for debt: ${profile['extra_debt_payment']}

Please analyse my expenses, evaluate my budget health using the 50/30/20 rule,
create a debt payoff plan, build an investment strategy, and give me a
prioritised 30-day action plan.
"""


# ─────────────────────────────────────────────
# 8.  ENTRY POINT
# ─────────────────────────────────────────────

def run_finance_advisor(profile: dict = None):
    """
    Launch the multi-agent finance advisory session.

    Args:
        profile: user financial profile dict.
                 Defaults to SAMPLE_USER_PROFILE if None.
    """
    if profile is None:
        profile = SAMPLE_USER_PROFILE

    initial_message = build_initial_message(profile)
    print("\n" + "="*70)
    print("  FinAgent — Personal Finance Advisor (AutoGen Multi-Agent)")
    print("="*70)
    print(f"\nStarting session for: {profile['name']}\n")

    user_proxy.initiate_chat(
        recipient=manager,
        message=initial_message,
        clear_history=True,
    )


if __name__ == "__main__":
    run_finance_advisor()