"""
GuardIQ — Your Intelligent Churn Assistant Page for ChurnGuardAI
Author: ChurnGuardAI Team
Description:
    Provides an employee-facing conversational AI assistant grounded in
    data/customer_churn.csv, Pandas analytics, and ChurnPredictor.predict_single(),
    with clickable suggested question cards, Plotly visualizations, and
    controlled LiteLLM multi-provider routing.
"""

import html
import os
import sys
import textwrap
from typing import Dict, List

import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from chatbot_context import (
    build_verified_fallback_summary,
    get_sample_customer_ids,
    load_churn_dataset,
    prepare_guardiq_context,
)
from components.ui import apply_custom_css, render_footer, render_page_header
from llm_router import generate_chat_response
from predict import ChurnPredictor


def _render_html(markup: str):
    """Render HTML cleanly without CommonMark treating indented lines as code blocks."""
    cleaned = textwrap.dedent(markup).strip()
    cleaned = "\n".join(line.lstrip() for line in cleaned.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


SUGGESTED_QUESTIONS: Dict[str, List[str]] = {
    "Customer Analytics": [
        "What is our current churn rate?",
        "How many customers have churned?",
        "Which customer segment has the highest churn?",
        "How does contract type affect churn?",
        "Which payment method has the highest churn?",
    ],
    "Customer Prediction": [
        "Why is this customer likely to churn?",
        "What factors influence this customer's churn risk?",
        "Explain the prediction probability.",
        "What actions can help retain this customer?",
    ],
    "Customer Behaviour": [
        "How does tenure affect churn?",
        "Do higher monthly charges increase churn?",
        "Which internet service customers churn more?",
        "What characteristics are common among churned customers?",
    ],
    "Retention Strategies": [
        "How can we reduce customer churn?",
        "How should we retain high-risk customers?",
        "What offers can help retain month-to-month customers?",
        "Which customers should the business prioritize?",
    ],
    "Business Insights": [
        "Summarize the important churn findings.",
        "What should management focus on?",
        "Identify the biggest retention opportunities.",
    ],
    "Reports": [
        "Generate a churn summary report.",
        "Generate an analytics summary.",
        "Generate a retention strategy report.",
    ],
}


@st.cache_data
def _get_dataset():
    return load_churn_dataset()


@st.cache_resource
def _get_predictor():
    return ChurnPredictor(os.path.join(PROJECT_ROOT, "models"))


def _get_user_scope_key() -> str:
    """Isolate conversation state per authenticated user."""
    user = st.session_state.get("user") or {}
    uid = user.get("id")
    email = user.get("email") or "guest"
    return f"{uid}_{email}" if uid is not None else str(email)


def _init_chat_state(scope_key: str) -> str:
    history_key = f"guardiq_history_{scope_key}"
    if history_key not in st.session_state:
        st.session_state[history_key] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am **GuardIQ**, your intelligent churn assistant for **ChurnGuardAI**. "
                    "Ask me about customer churn metrics, segment behaviour, individual churn predictions, "
                    "or retention strategies—or click any suggested question below to begin."
                ),
                "provider": None,
                "model": None,
                "fallback_used": False,
                "chart_fig": None,
                "chart_caption": None,
                "notice": None,
            }
        ]
    return history_key


def _process_user_question(
    question: str,
    history_key: str,
    df,
    predictor: ChurnPredictor,
    selected_customer_id: str,
):
    """Run grounded data/ML context lookup, call LiteLLM router, and append messages."""
    clean_q = (question or "").strip()
    if not clean_q:
        return

    st.session_state[history_key].append({"role": "user", "content": clean_q})

    active_prediction = st.session_state.get("last_prediction_result")
    context_bundle = prepare_guardiq_context(
        question=clean_q,
        df=df,
        active_prediction=active_prediction,
        selected_customer_id=selected_customer_id,
        predictor=predictor,
    )

    # Keep recent conversational turns for follow-up context (excluding welcome & system metadata)
    prior_turns = []
    for msg in st.session_state[history_key][1:-1][-6:]:
        prior_turns.append({"role": msg["role"], "content": msg["content"]})

    llm_messages = [
        {
            "role": "system",
            "content": context_bundle["system_prompt"] + "\n\n" + context_bundle["grounded_context"],
        },
        *prior_turns,
        {"role": "user", "content": clean_q},
    ]

    with st.spinner("GuardIQ is analyzing ChurnGuardAI data..."):
        llm_res = generate_chat_response(llm_messages)

    if llm_res["success"]:
        assistant_entry = {
            "role": "assistant",
            "content": llm_res["content"],
            "provider": llm_res["provider"],
            "model": llm_res["model"],
            "fallback_used": llm_res["fallback_used"],
            "chart_fig": context_bundle["chart_fig"],
            "chart_caption": context_bundle["chart_caption"],
            "notice": None,
        }
    else:
        fallback_text = build_verified_fallback_summary(clean_q, context_bundle)
        assistant_entry = {
            "role": "assistant",
            "content": fallback_text,
            "provider": None,
            "model": None,
            "fallback_used": False,
            "chart_fig": context_bundle["chart_fig"],
            "chart_caption": context_bundle["chart_caption"],
            "notice": llm_res["error_message"],
        }

    st.session_state[history_key].append(assistant_entry)


def _render_message(msg: Dict, chart_idx: int):
    """Render a user or GuardIQ assistant chat message with distinct styling."""
    if msg["role"] == "user":
        escaped = html.escape(msg["content"]).replace("\n", "<br>")
        _render_html(
            f"""
            <div class="guardiq-msg-row guardiq-user-row">
                <div class="guardiq-bubble guardiq-user-bubble">
                    <div class="guardiq-msg-meta">You</div>
                    <div class="guardiq-msg-body">{escaped}</div>
                </div>
            </div>
            """
        )
        return

    _render_html(
        """
        <div class="guardiq-msg-row guardiq-bot-row">
            <div class="guardiq-avatar">✨</div>
            <div class="guardiq-msg-meta" style="padding-top:7px;">
                <span>GuardIQ Assistant</span>
            </div>
        </div>
        """
    )

    with st.container(border=True):
        st.markdown(msg["content"])
        if msg.get("chart_fig") is not None:
            st.plotly_chart(
                msg["chart_fig"],
                use_container_width=True,
                key=f"guardiq_chart_{chart_idx}",
                config={"displayModeBar": False, "responsive": True},
            )
            if msg.get("chart_caption"):
                st.caption(msg["chart_caption"])


def render_chatbot_page():
    """Render the GuardIQ AI Assistant workspace."""
    render_page_header("GuardIQ", "Your Intelligent Churn Assistant")

    try:
        df = _get_dataset()
        predictor = _get_predictor()
    except Exception as exc:
        st.error(f"Unable to load ChurnGuardAI dataset or prediction engine: {exc}")
        return

    scope_key = _get_user_scope_key()
    history_key = _init_chat_state(scope_key)
    pending_key = f"guardiq_pending_q_{scope_key}"
    customer_select_key = f"guardiq_customer_id_{scope_key}"

    # Hero / Identity Bar (clean dark-purple/cyan branding without provider status box)
    _render_html(
        """
        <div class="guardiq-hero-card">
            <div class="guardiq-hero-left">
                <div class="guardiq-hero-icon">🛡️</div>
                <div>
                    <div class="guardiq-hero-title">GuardIQ <span>· Your Intelligent Churn Assistant</span></div>
                    <div class="guardiq-hero-desc">
                        Grounded in live ChurnGuardAI customer data, Pandas analytics, and ChurnPredictor risk scoring.
                    </div>
                </div>
            </div>
        </div>
        """
    )

    # Customer Context & Controls Toolbar
    sample_ids = get_sample_customer_ids(df, limit=8)
    has_active_pred = "last_prediction_result" in st.session_state
    active_pred_label = (
        f"Active Predict Churn Result ({st.session_state['last_prediction_result']['risk_level']} · "
        f"{st.session_state['last_prediction_result']['churn_probability_pct']}%)"
        if has_active_pred
        else "None from Predict Churn page yet"
    )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.4, 1.3, 0.7], gap="medium")
    with ctrl_col1:
        customer_options = ["Use Active Predict Churn Result / General"] + sample_ids
        selected_opt = st.selectbox(
            "Customer Prediction Context (Optional)",
            options=customer_options,
            key=customer_select_key,
            help="Select a sample Customer ID from data/customer_churn.csv or use your latest Predict Churn result.",
        )
        selected_cid = "" if selected_opt.startswith("Use Active") else selected_opt

    with ctrl_col2:
        custom_cid = st.text_input(
            "Or Enter Customer ID",
            placeholder="e.g. 9237-HQITU",
            key=f"guardiq_custom_cid_{scope_key}",
            help=f"Predict Churn status: {active_pred_label}",
        ).strip()
        if custom_cid:
            selected_cid = custom_cid

    with ctrl_col3:
        st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat", use_container_width=True, key=f"guardiq_clear_{scope_key}"):
            st.session_state.pop(history_key, None)
            st.session_state.pop(pending_key, None)
            _init_chat_state(scope_key)
            st.rerun()

    # Suggested Questions Panel
    with st.expander("💡 Suggested Questions by Category (Click any question to ask GuardIQ)", expanded=True):
        cat_names = list(SUGGESTED_QUESTIONS.keys())
        tabs = st.tabs(cat_names)
        for tab, cat_name in zip(tabs, cat_names):
            with tab:
                questions = SUGGESTED_QUESTIONS[cat_name]
                cols = st.columns(2, gap="small")
                for idx, q_text in enumerate(questions):
                    with cols[idx % 2]:
                        if st.button(
                            f"↗ {q_text}",
                            key=f"gq_sug_{scope_key}_{cat_name}_{idx}",
                            use_container_width=True,
                        ):
                            st.session_state[pending_key] = q_text
                            st.rerun()

    # Process any clicked suggested question before rendering history
    pending_question = st.session_state.pop(pending_key, None)
    if pending_question:
        _process_user_question(
            question=pending_question,
            history_key=history_key,
            df=df,
            predictor=predictor,
            selected_customer_id=selected_cid,
        )

    # Chat Input Bar (with Send button)
    with st.form(key=f"guardiq_input_form_{scope_key}", clear_on_submit=True):
        in_col, btn_col = st.columns([5, 1], gap="small")
        with in_col:
            typed_question = st.text_input(
                "Ask GuardIQ",
                placeholder="Ask about churn rate, segments, customer ID (e.g. 9237-HQITU), or retention strategies...",
                label_visibility="collapsed",
                key=f"guardiq_text_{scope_key}",
            )
        with btn_col:
            send_clicked = st.form_submit_button("Send ➤", use_container_width=True)

    if send_clicked and typed_question.strip():
        _process_user_question(
            question=typed_question.strip(),
            history_key=history_key,
            df=df,
            predictor=predictor,
            selected_customer_id=selected_cid,
        )
        st.rerun()

    # Render Conversation History
    st.markdown("<div class='section-label' style='margin-top:10px;'>CONVERSATION</div>", unsafe_allow_html=True)
    messages = st.session_state.get(history_key, [])
    for idx, message in enumerate(messages):
        _render_message(message, chart_idx=idx)

    render_footer()


if __name__ == "__main__":
    apply_custom_css()
    if not st.session_state.get("authenticated", False):
        st.warning("🔒 Authentication Required: Please sign in on the main portal to access GuardIQ.")
        st.stop()
    render_chatbot_page()
