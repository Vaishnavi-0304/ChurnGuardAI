"""
Main Streamlit Application Controller for ChurnGuardAI
Author: ChurnGuardAI Team
Description:
    Core entrypoint managing global session state, authenticated routing,
    dark SaaS styling, sidebar navigation, and modular page orchestration.
"""

import streamlit as st
import streamlit.components.v1 as components
import json
import sys
import os

# Set page configuration FIRST before any other streamlit commands
st.set_page_config(
    page_title="ChurnGuardAI | CUSTOMER CHURN PREDICTION",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Setup search paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
APP_DIR = os.path.join(BASE_DIR, "app")
for path in [BASE_DIR, SRC_DIR, APP_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from auth import (
    REMEMBER_COOKIE_NAME,
    init_db,
    revoke_remember_token,
    verify_remember_token,
)
from components.ui import apply_custom_css, render_brand_header
from pages.landing import render_landing_page
from pages.dashboard import render_dashboard_page
from pages.analytics import render_analytics_page
from pages.prediction import render_prediction_page
from pages.retention import render_retention_page
from pages.chatbot import render_chatbot_page
from pages.profile import render_profile_page

# Initialize database on startup (with safe migrations)
init_db()

# Apply global dark SaaS CSS
apply_custom_css()


def _read_remember_cookie() -> str:
    """Safely read the Remember Me cookie from Streamlit request context."""
    try:
        ctx = getattr(st, "context", None)
        if ctx is not None and hasattr(ctx, "cookies"):
            return ctx.cookies.get(REMEMBER_COOKIE_NAME, "") or ""
    except Exception:
        pass
    return ""


def _apply_pending_cookie_action():
    """Execute any queued browser cookie set/clear operation without storing raw passwords."""
    action = st.session_state.pop("pending_cookie_action", None)
    if not action:
        return
    mode, value, max_age = action
    if mode == "set" and value:
        safe_val = json.dumps(value)
        js = f"""
        <script>
        (function() {{
            try {{
                var isHttps = window.parent.location.protocol === 'https:';
                var cookieStr = "{REMEMBER_COOKIE_NAME}=" + encodeURIComponent({safe_val})
                    + "; path=/; max-age={int(max_age)}; SameSite=Lax"
                    + (isHttps ? "; Secure" : "");
                window.parent.document.cookie = cookieStr;
            }} catch (e) {{}}
        }})();
        </script>
        """
    else:
        js = f"""
        <script>
        (function() {{
            try {{
                var isHttps = window.parent.location.protocol === 'https:';
                var cookieStr = "{REMEMBER_COOKIE_NAME}=; path=/; max-age=0; Expires=Thu, 01 Jan 1970 00:00:00 GMT; SameSite=Lax"
                    + (isHttps ? "; Secure" : "");
                window.parent.document.cookie = cookieStr;
            }} catch (e) {{}}
        }})();
        </script>
        """
    components.html(js, height=0, width=0)


# Initialize session state variables
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "user" not in st.session_state:
    st.session_state["user"] = None
if "current_page" not in st.session_state:
    st.session_state["current_page"] = "Dashboard"

# Attempt secure Remember Me restoration when session is unauthenticated
if not st.session_state["authenticated"] and not st.session_state.get("skip_auto_login", False):
    remember_cookie = _read_remember_cookie()
    if remember_cookie:
        remembered_user = verify_remember_token(remember_cookie)
        if remembered_user:
            st.session_state["authenticated"] = True
            st.session_state["user"] = remembered_user
            st.session_state["active_remember_token"] = remember_cookie
        else:
            st.session_state["pending_cookie_action"] = ("clear", "", 0)

_apply_pending_cookie_action()

# ----------------------------------------------------
# STRICT GATE: Unauthenticated Users CANNOT Access App Pages
# ----------------------------------------------------
if not st.session_state["authenticated"]:
    with st.sidebar:
        render_brand_header()
        st.markdown("""
            <div style="background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 14px; margin-top: 10px; margin-bottom: 16px;">
                <div style="font-size: 0.75rem; color: #818cf8; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;">🔒 SECURE ACCESS</div>
                <div style="font-size: 0.82rem; color: #cbd5e1; margin-top: 4px; line-height: 1.4;">
                    Please sign in or register to access executive dashboards, customer analytics, and predictive models.
                </div>
            </div>
        """, unsafe_allow_html=True)

    # Render landing/login/register screen
    render_landing_page()

else:
    # ----------------------------------------------------
    # Authenticated Experience: Navigation Unlocked
    # ----------------------------------------------------
    user = st.session_state.get("user", {})
    
    with st.sidebar:
        render_brand_header()
        
        # Navigation items - Profile is strictly the LAST option
        pages = {
            "Dashboard": "📊 Dashboard",
            "Customer Analytics": "📈 Customer Analytics",
            "Predict Churn": "🔮 Predict Churn",
            "Retention Insights": "💡 Retention Insights",
            "GuardIQ": "✨ GuardIQ",
            "Profile": "👤 Profile"
        }
        
        page_keys = list(pages.keys())
        current = st.session_state.get("current_page", "Dashboard")
        if current not in page_keys:
            current = "Dashboard"
            st.session_state["current_page"] = "Dashboard"
            
        default_idx = page_keys.index(current)
        
        selected_page = st.radio(
            "Navigation",
            options=page_keys,
            format_func=lambda x: pages[x],
            index=default_idx,
            key="auth_nav_radio",
            label_visibility="collapsed"
        )
        st.session_state["current_page"] = selected_page
        
        st.markdown("<div style='margin-top: 36px;'></div>", unsafe_allow_html=True)
        
        # User session badge in sidebar bottom
        st.markdown(f"""
            <div style="background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 12px 14px; margin-bottom: 12px;">
                <div style="font-size: 0.72rem; color: #10b981; font-weight:700; text-transform: uppercase; letter-spacing: 0.05em;">● SIGNED IN</div>
                <div style="font-size: 0.92rem; font-weight: 700; color: #ffffff; margin-top: 2px;">{user.get('full_name', 'Workspace User')}</div>
                <div style="font-size: 0.78rem; color: #94a3b8;">{user.get('email', '')}</div>
                <div style="font-size: 0.72rem; color: #818cf8; margin-top: 4px;">{user.get('role', 'Strategist')}</div>
            </div>
        """, unsafe_allow_html=True)
        
        if st.button("Sign Out", use_container_width=True, key="sidebar_logout_btn"):
            cookie_to_revoke = _read_remember_cookie() or st.session_state.pop("active_remember_token", "")
            if cookie_to_revoke:
                revoke_remember_token(cookie_to_revoke)
            st.session_state.pop("active_remember_token", None)
            for key in list(st.session_state.keys()):
                if key.startswith("guardiq_"):
                    st.session_state.pop(key, None)
            st.session_state["authenticated"] = False
            st.session_state["user"] = None
            st.session_state["current_page"] = "Dashboard"
            st.session_state["skip_auto_login"] = True
            st.session_state["pending_cookie_action"] = ("clear", "", 0)
            st.rerun()

    # Route page dispatch (Dashboard loads by default on sign in)
    active_page = st.session_state.get("current_page", "Dashboard")
    
    if active_page == "Dashboard":
        render_dashboard_page()
    elif active_page == "Customer Analytics":
        render_analytics_page()
    elif active_page == "Predict Churn":
        render_prediction_page()
    elif active_page == "Retention Insights":
        render_retention_page()
    elif active_page == "GuardIQ":
        render_chatbot_page()
    elif active_page == "Profile":
        render_profile_page()
    else:
        render_dashboard_page()
