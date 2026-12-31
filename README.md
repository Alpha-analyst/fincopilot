# FinCoPilot: AI Personal Finance Copilot

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-frontend-61DAFB?logo=react&logoColor=black)
![MongoDB](https://img.shields.io/badge/MongoDB-Atlas-47A248?logo=mongodb&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-agents-1C3C3C)
![Render](https://img.shields.io/badge/Deployed%20on-Render-46E3B7?logo=render&logoColor=black)

### 🔗 Live app: **[fincopilot-wnq5.onrender.com](https://fincopilot-wnq5.onrender.com)**

> Hosted on Render's free tier: the first visit can take up to a minute while the server wakes up.

FinCoPilot is a full-stack personal finance platform with an AI copilot built in. Upload your bank statements and it cleans and categorises every transaction, tracks your goals, loans and investments with live market prices, and lets you **ask an AI agent questions about your money, or tell it to act**: create a goal, add funds, pay down a loan or update your portfolio.

It was built as my MBA capstone project in Business Analytics & Finance.

---

## What it does

| Area | Features |
|---|---|
| **Bank statements** | Upload CSV statements per bank and account; balances are recalculated, duplicates are blocked with transaction fingerprints, and an LLM cleans each description and assigns one of 14 categories in batches |
| **Dashboard and analytics** | Daily cash inflow and outflow, current balance, average daily burn and cash runway in days, spending by category, income sources, top merchants, and AI-written insights |
| **AI copilot** | A LangChain tool-calling agent with 12 tools that read **and change** your data: summary, goals, spending, recent transactions, portfolio, loans, live stock analysis. Pick the model: Groq Llama 3.3 70B (default), GPT-4o, Gemini 2.5 Flash, Claude or Grok |
| **Portfolio** | Track Indian and US stocks, mutual funds and SIPs, and crypto with live prices (Yahoo Finance and mfapi.in), automatic USD→INR conversion, and returns compared with the **NIFTY 50** or **S&P 500** |
| **Goals** | Create savings goals, add funds, edit and delete, by hand or through the copilot |
| **Loans** | Track loans and EMIs, make principal payments and see outstanding balances |
| **News** | Personalised market news for the stocks you hold (Finnhub) |
| **Smart notifications** | Alerts for upcoming EMIs and budget overspending |
| **Reports** | Download a full financial report as a PDF |
| **Security** | Passwords hashed with bcrypt, optional two-factor login (TOTP with a QR code for Google Authenticator), and account deletion |
| **MCP server** | `fi_mcp_server.py` exposes the same financial tools over the Model Context Protocol, so other AI assistants can use them |

## Architecture

```
React (Vite) frontend  ──►  FastAPI backend  ──►  MongoDB Atlas
   frontend/dist             backend/main.py        users, transactions, goals,
                                │                    loans, portfolio, chat history
                                ├── LangChain agent ──► Groq / OpenAI / Gemini / Claude / Grok
                                ├── yfinance ─────────► live prices, NIFTY 50 / S&P 500 benchmarks
                                ├── Finnhub ──────────► company and market news
                                └── Tavily ───────────► live web search for stock analysis
```

FastAPI serves both the REST API (`/api/...`) and the built React app, so the whole product runs as **one web service**.

## Tech stack

- **Backend:** Python, FastAPI, Uvicorn, Pandas, PyMongo, ReportLab (PDF), PyOTP + qrcode (2FA), bcrypt
- **AI:** LangChain tool-calling agents, Groq (Llama 3.3 70B), OpenAI, Google Gemini, Anthropic Claude, xAI Grok, Tavily search, MCP
- **Data:** MongoDB Atlas, Yahoo Finance (yfinance), mfapi.in (Indian mutual fund NAVs), Finnhub
- **Frontend:** React (Vite build) with Recharts dashboards
- **Hosting:** Render

## Project structure

```
fincopilot/
├── backend/
│   ├── main.py              # FastAPI app: all API routes, AI agent, analytics, reports
│   ├── fi_mcp_server.py     # MCP server exposing the financial tools
│   └── database/
│       ├── db.py            # MongoDB connection
│       └── init_db.py       # one-time setup: collections and indexes
├── frontend/dist/           # production build of the React app
├── requirements.txt
├── render.yaml              # one-click Render deployment
└── .env.example             # every environment variable the app needs
```

## Run it locally

```bash
git clone https://github.com/Alpha-analyst/fincopilot.git
cd fincopilot
pip install -r requirements.txt

cp .env.example backend/.env     # then fill in your own keys
cd backend
python database/init_db.py       # first run only: creates the collections
python main.py                   # open http://localhost:10000
```

At minimum you need `MONGO_URI` and `GROQ_API_KEY`. The other AI keys are only needed if you pick those models in the chat.

## Deploy on Render

1. Fork this repo and create a **Blueprint** in Render from it (`render.yaml` is included).
2. Add your environment variables from `.env.example` in Render's dashboard.
3. Render builds with `pip install -r requirements.txt` and starts with `cd backend && python main.py`.

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/signup`, `/api/login` | Accounts, with optional 2FA |
| POST | `/api/upload` | Upload a bank statement |
| GET | `/api/dashboard`, `/api/analytics` | Dashboard and analytics data |
| POST | `/api/chat` | Talk to the AI copilot |
| GET/POST/PUT/DELETE | `/api/goals`, `/api/loans`, `/api/portfolio` | Manage goals, loans and holdings |
| GET | `/api/analytics/market_comparison` | Portfolio vs NIFTY 50 / S&P 500 |
| GET | `/api/news/{user_id}` | Personalised news |
| GET | `/api/report/download/{user_id}` | PDF financial report |
| GET | `/api/2fa/setup` | QR code for two-factor login |

## Disclaimer

FinCoPilot is a portfolio project for education and demonstration. It is not financial advice.

## Author

**Subhadip Pal**, MBA (Business Analytics & Finance)
[GitHub](https://github.com/Alpha-analyst) · [LinkedIn](https://www.linkedin.com/in/subhadip-pal-analyst) · mr.subhadip.pal@gmail.com
