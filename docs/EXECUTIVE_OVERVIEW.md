# Executive Overview & Cost Guide

This document explains **what the Multi-Agent Research System does** in plain English (without computer science jargon) and **how much it costs to run**.

---

## 1. What Does This System Do? (Plain-English Overview)

Think of this system as an **automated junior research team** on demand. Instead of asking a single AI chatbot one broad question—and hoping it doesn't miss key details or invent facts—this project coordinates a small team of specialized AI roles that check each other's work and pause for **human sign-off** before producing a final report.

### How the Team Works Together

Imagine giving a research question to a consulting team, such as: *"What are the pros, cons, and costs of switching our delivery fleet to electric vans?"*

1. **The Project Manager (Planner)**
   Breaks your main question into 3 to 5 focused sub-questions (for example: upfront vehicle prices, charging setup, maintenance savings, and tax incentives).
2. **The Field Researchers (Searchers)**
   Multiple researchers go out **at the same time**—one for each sub-question—to search web articles, reports, or internal company documents. They bring back concise facts, exact quotes, and source links.
3. **The Writer (Summarizer)**
   Combines everyone's notes, removes duplicate findings, and writes one organized report. Every factual claim includes a numbered reference (such as `[S1]` or `[S2]`) pointing to the exact source.
4. **The Strict Editor & Fact-Checker (Critic)**
   Reviews the draft before you ever see it, checking both factual accuracy and writing quality:
   - **Missing facts or citations:** Sends the **Researchers** back out to look up only the missing information.
   - **Facts are complete, but writing needs polish:** Skips extra research and sends the draft directly back to the **Writer** to reorganize or clarify—saving time and money.
5. **The Budget & Time Safety Limit (3-Try Cap)**
   To make sure the AI team never gets stuck in an endless loop of rewrites (or runs up a surprise bill), there is a strict built-in limit: after at most **3 review cycles**, automatic revisions stop and the draft is handed to a person.
6. **Your Final Sign-Off (Human-in-the-Loop)**
   Before anything is finalized, the system pauses, saves its progress, and presents the draft to a human reviewer. You can:
   - **Approve** the report as-is,
   - **Edit** the text directly, or
   - **Request targeted changes** with your own instructions.

   Because progress is saved at every step, you can close your laptop and resume the exact same session hours or days later.

### Why Use This Instead of a Standard Chatbot?

- **Fewer made-up facts:** Claims must link back to collected sources and pass an automated citation check before reaching you.
- **Faster, deeper coverage:** Several sub-questions are researched in parallel rather than relying on one shallow pass.
- **Predictable cost controls:** Routine note-taking uses fast, inexpensive AI, while writing and editing use stronger AI—all bounded by a 3-cycle cap.
- **Human accountability:** Nothing is published without a person's approval.

---

## 2. Cost Breakdown & Budget Estimates

There is **no fixed monthly license** to run the software itself. Locally, you only pay OpenAI on a pay-as-you-go basis for the text processed during each research run.

### OpenAI API Cost Per Report

The system splits work across two OpenAI model tiers to keep costs low:
- **Fast model (`gpt-4o-mini`)** for planning & reading search results: $0.15 per 1M input tokens / $0.60 per 1M output tokens.
- **Strong model (`gpt-4o`)** for writing & fact-checking: $2.50 per 1M input tokens / $10.00 per 1M output tokens.

| Scenario | What Happens During the Run | Estimated OpenAI Cost per Report |
| :--- | :--- | :--- |
| **Best case (1 pass)** | Draft passes fact-checking on the first try | **~$0.04 – $0.05** (4–5 cents) |
| **Typical case (1 revision)** | Editor requests one round of fixes or follow-up facts | **~$0.08 – $0.10** (8–10 cents) |
| **Worst case (hits 3-try cap)** | Reaches the hard 3-cycle cap before human review | **~$0.12 – $0.18** (12–18 cents) |
| **Budget / testing mode** | Using `gpt-4o-mini` for all roles in `.env` | **< $0.01** (under 1 cent) |

> **Rule of thumb:** A **$5** OpenAI API credit balance covers roughly **50 to 100 full research reports** on the default configuration (or 500+ reports in budget mode).

### Supporting Infrastructure Costs

| Component | Local Setup (Current Default) | Cloud / Team Deployment (Optional) |
| :--- | :--- | :--- |
| **Search Source** | **$0** (built-in mock search for testing) | **$0** on free tiers (~1,000 searches/mo on Tavily/Brave) or **~$0.02–$0.05 extra per report** on paid plans |
| **Saved Progress DB** | **$0** (local SQLite file on disk) | **$0** on free cloud Postgres tiers, or **$15–$30/month** for managed Postgres (Neon, Supabase, AWS RDS) |
| **App Hosting** | **$0** (runs on your computer) | **$5–$25/month** if hosted as an internal web service |

### Sample Monthly Budgets (Production)

- **Individual / Pilot (50 reports/month):** **~$5/month** total (OpenAI usage only; free tiers cover database and search).
- **Small Team (500 reports/month):** **~$50 – $90/month** (~$45–$60 OpenAI + ~$15–$30 managed database/search).
- **Department Scale (5,000 reports/month):** **~$450 – $700/month** (typically reduced 30–50% via OpenAI prompt caching and routing simpler topics to `gpt-4o-mini`).
