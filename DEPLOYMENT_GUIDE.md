# Deployment Guide for ChurnGuardAI

This guide walks you through deploying **ChurnGuardAI — Customer Churn Prediction** to Streamlit Community Cloud, Render, Hugging Face Spaces, or Docker.

---

## 🌟 Method 1: Streamlit Community Cloud (Recommended — 100% Free)

Streamlit Community Cloud deploys directly from your `Vaishnavi-0304/ChurnGuardAI` GitHub repository.

### Step 1: Open Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account (`Vaishnavi-0304`).
2. Click **"Create app"** (or **"New app"**) → **"Deploy a public app from GitHub"**.

### Step 2: Configure App Settings
- **Repository:** `Vaishnavi-0304/ChurnGuardAI`
- **Branch:** `main`
- **Main file path:** `app/main.py`
- **App URL (optional):** e.g., `churnguardai.streamlit.app`

### Step 3: Add Secrets (Important for GuardIQ & Persistent Accounts)
Click **"Advanced settings..."** before deploying:
1. **Python version:** Select **`3.11`**.
2. **Secrets (TOML format):** Paste your keys (never commit these to GitHub):
   ```toml
   # GuardIQ AI Assistant (Groq primary + optional fallbacks)
   GROQ_API_KEY = "your_groq_api_key"
   HUGGINGFACE_API_KEY = "your_huggingface_api_key"
   # GEMINI_API_KEY = "your_gemini_api_key"
   # OPENROUTER_API_KEY = "your_openrouter_api_key"

   # Optional: Managed PostgreSQL (e.g., Neon or Supabase) so user accounts
   # persist across Streamlit Cloud restarts/redeploys
   # DATABASE_URL = "postgresql://user:password@host:5432/dbname?sslmode=require"
   # AUTH_SECRET_KEY = "replace_with_a_long_random_hex_secret"
   ```
3. Click **"Deploy!"** and wait 1–2 minutes for dependencies to install.

> **Note on Account Persistence:** Without `DATABASE_URL`, ChurnGuardAI uses local SQLite (`database/users.db`), which resets whenever Streamlit Cloud sleeps or rebuilds the container. Adding a free managed PostgreSQL `DATABASE_URL` (e.g., Neon or Supabase) makes registered accounts and Remember Me tokens permanent.

---

## 🚀 Method 2: Render.com (Web Service + Managed PostgreSQL)

Render deployment is configured via `render.yaml` (including a `churnguard-db` PostgreSQL instance and auto-generated `AUTH_SECRET_KEY`):
1. Go to [dashboard.render.com](https://dashboard.render.com/) and connect `Vaishnavi-0304/ChurnGuardAI`.
2. Deploy via Blueprint (`render.yaml`) or Web Service:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app/main.py --server.port $PORT --server.address 0.0.0.0`
3. Add `GROQ_API_KEY` (and any optional fallback keys) under **Environment**.

---

## 🐳 Method 3: Docker Container Deployment

```powershell
docker build -t churnguard-ai .
docker run -d -p 8501:8501 --env-file .env --name churnguard-app churnguard-ai
```
Access the application at `http://localhost:8501`.

---

## 🔑 Demo Account Credentials
- **Email:** `demo@churnguard.ai`
- **Password:** `Admin@123`
*(Or register a new workspace account using the **Create Account** tab.)*
