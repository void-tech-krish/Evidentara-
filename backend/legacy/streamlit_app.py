"""Evidentara - Medical & Biomedical AI Research Assistant (Phase 1).

A Streamlit dashboard providing an academic research interface for domain-routed
inquiry across Medical and Biomedical domains powered by a shared local Ollama LLM.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path

# Add project root to path for reliable imports across execution modes
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from config.settings import get_settings  # noqa: E402
from src.evidentara.llm.answer_generator import (  # noqa: E402
    AnswerGenerator,
    GenerationResult,
)
from src.evidentara.llm.ollama_client import (  # noqa: E402
    OllamaClient,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaTimeoutError,
)
from src.evidentara.routing.domain_classifier import Domain  # noqa: E402
from src.evidentara.utils.logger import app_logger  # noqa: E402

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Evidentara – Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for Academic & Clinical Research Presentation
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.2rem;
    }
    .domain-card-med {
        background-color: #EFF6FF;
        border-left: 5px solid #3B82F6;
        padding: 1.1rem;
        border-radius: 6px;
        margin-bottom: 1rem;
    }
    .domain-card-bio {
        background-color: #F0FDF4;
        border-left: 5px solid #10B981;
        padding: 1.1rem;
        border-radius: 6px;
        margin-bottom: 1rem;
    }
    .status-badge-ok {
        background-color: #DEF7EC;
        color: #03543F;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-badge-warn {
        background-color: #FEF08A;
        color: #713F12;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-badge-err {
        background-color: #FDE8E8;
        color: #9B1C1C;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .safety-banner {
        background-color: #FFFBEB;
        border-left: 5px solid #F59E0B;
        padding: 0.85rem 1.1rem;
        border-radius: 6px;
        color: #92400E;
        font-size: 0.92rem;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .phase-badge {
        background-color: #E0E7FF;
        color: #3730A3;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        text-transform: uppercase;
        margin-left: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_system_components() -> tuple[OllamaClient, AnswerGenerator]:
    """Initialize singleton instances of Ollama client and AnswerGenerator."""
    settings = get_settings()
    client = OllamaClient(settings=settings)
    generator = AnswerGenerator(client=client, settings=settings)
    return client, generator


def render_sidebar(client: OllamaClient) -> tuple[bool, bool, list[str]]:
    """Render system diagnostics and status controls in the sidebar."""
    settings = get_settings()

    st.sidebar.image("https://img.icons8.com/fluency/96/caduceus.png", width=64)
    st.sidebar.title("Evidentara Control")
    st.sidebar.caption("Domain-Routed Biomedical Question Answering")

    st.sidebar.markdown("---")
    st.sidebar.subheader("System Status")

    # Python Version
    py_ver = platform.python_version()
    st.sidebar.write(f"**Python Runtime:** `{py_ver}`")

    # Ollama Connection Probe
    is_connected = client.check_connection()
    installed_models: list[str] = []
    is_model_available = False

    if is_connected:
        st.sidebar.markdown(
            '**Ollama Daemon:** <span class="status-badge-ok">CONNECTED</span>',
            unsafe_allow_html=True,
        )
        try:
            installed_models = client.list_models()
            is_model_available = client.check_model_available()
        except Exception:
            installed_models = []
            is_model_available = False
    else:
        st.sidebar.markdown(
            '**Ollama Daemon:** <span class="status-badge-err">OFFLINE</span>',
            unsafe_allow_html=True,
        )

    # Configured Model Status
    st.sidebar.write(f"**Target Model:** `{client.default_model}`")
    if is_connected:
        if is_model_available:
            st.sidebar.markdown(
                '**Model Availability:** <span class="status-badge-ok">READY</span>',
                unsafe_allow_html=True,
            )
        else:
            st.sidebar.markdown(
                '**Model Availability:** <span class="status-badge-warn">NOT FOUND</span>',
                unsafe_allow_html=True,
            )
    else:
        st.sidebar.markdown(
            '**Model Availability:** <span class="status-badge-err">UNAVAILABLE</span>',
            unsafe_allow_html=True,
        )

    # Thinking mode indicator
    thinking_state = "Enabled" if settings.OLLAMA_ENABLE_THINKING else "Disabled"
    st.sidebar.write(f"**Reasoning (Think):** `{thinking_state}`")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Ollama Environment")
    st.sidebar.text(f"URL: {client.base_url}")
    if installed_models:
        with st.sidebar.expander("Installed Models", expanded=False):
            for m in installed_models:
                st.code(m, language="text")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Research Roadmap")
    st.sidebar.markdown(
        """
        - 🟢 **Phase 1: Foundation** (Active)
        - ⚪ **Phase 2: RAG & Verification** (Planned)
        - ⚪ **Phase 3: Claim Verification** (Planned)
        - ⚪ **Phase 4: Evaluation Benchmark** (Planned)
        """
    )

    return is_connected, is_model_available, installed_models


def main() -> None:
    """Main application loop."""
    settings = get_settings()
    client, generator = get_system_components()

    # Sidebar diagnostics
    is_connected, is_model_available, _ = render_sidebar(client)

    # Header
    st.markdown('<div class="main-title">Evidentara Research Assistant</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">'
        "A Domain-Routed Retrieval-Augmented Generation Framework with Domain-Specific Evidence "
        "Verification for Reliable Medical and Biomedical Question Answering Using a Shared Large Language Model."
        '<span class="phase-badge">Phase 1 Prototype</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    # Safety Notice Banner (Mandatory Display)
    if settings.ENABLE_MEDICAL_DISCLAIMER:
        st.markdown(
            '<div class="safety-banner">'
            "<strong>Academic Research Safety Notice:</strong> "
            "This is an experimental academic research prototype, not a clinically validated medical system. "
            "It must not be used for diagnosis, prescriptions, or clinical treatment decisions. "
            "All responses in Phase 1 are direct model outputs and are <u>NOT evidence-verified</u>."
            "</div>",
            unsafe_allow_html=True,
        )

    # Main Tabs
    tab_test, tab_overview, tab_architecture, tab_roadmap = st.tabs(
        [
            "Interactive Testing",
            "Project Overview",
            "Architecture & Domains",
            "Research Status",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: MODEL TESTING
    # -------------------------------------------------------------------------
    with tab_test:
        st.subheader("Domain-Routed Model Testing")
        st.caption(
            "Phase 1 provides manual domain routing to evaluate zero-shot domain-prompted behavior "
            "with the shared Qwen3 4B LLM. External RAG and MedNLI/BioNLI claim verification will be linked in Phase 2."
        )

        # Connection warning if Ollama is unreachable
        if not is_connected:
            st.error(
                f"**Ollama Daemon Unreachable** at `{client.base_url}`.\n\n"
                "Please start your local Ollama server by running `ollama serve` in your terminal. "
                "The application interface remains operational, but query generation requires a running Ollama service."
            )
        elif not is_model_available:
            st.warning(
                f"**Model `{client.default_model}` is not detected** on your local Ollama server.\n\n"
                f"Install it locally via terminal: `ollama run {client.default_model}`"
            )

        # Domain selection cards
        col_med, col_bio = st.columns(2)
        with col_med:
            st.markdown(
                """
                <div class="domain-card-med">
                    <h4 style="color:#1E40AF; margin-top:0;">Domain A: Medical AI</h4>
                    <p style="font-size:0.88rem; color:#1F2937; margin-bottom:0.4rem;">
                        Focused on clinical concepts, diagnostic principles, patient education, symptomatology,
                        and standard therapeutic overviews.
                    </p>
                    <small><b>Prompt Mode:</b> Clinical education & explicit uncertainty abstention</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_bio:
            st.markdown(
                """
                <div class="domain-card-bio">
                    <h4 style="color:#065F46; margin-top:0;">Domain B: Biomedical AI</h4>
                    <p style="font-size:0.88rem; color:#1F2937; margin-bottom:0.4rem;">
                        Focused on molecular biology, functional genomics, signal transduction pathways,
                        biochemical mechanisms, and drug-target interactions.
                    </p>
                    <small><b>Prompt Mode:</b> Scientific peer-level rigor & quantitative grounding</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

        col_domain, col_sample = st.columns([1, 2])
        with col_domain:
            selected_domain_str = st.radio(
                "Select Target Domain:",
                options=["Medical AI", "Biomedical AI"],
                index=0,
                help="Manual domain routing for Phase 1. Automatic classifier routing will be implemented in Phase 2.",
            )
            selected_domain = Domain.MEDICAL if selected_domain_str == "Medical AI" else Domain.BIOMEDICAL

        # Sample queries selector
        with col_sample:
            if selected_domain == Domain.MEDICAL:
                samples = [
                    "What are the classical clinical manifestations of acute myocardial infarction?",
                    "What are the diagnostic criteria and initial management steps for Type 2 Diabetes?",
                    "How does antibiotic resistance develop in hospital-acquired infections?",
                ]
            else:
                samples = [
                    "How does the p53 tumor suppressor pathway induce cell cycle arrest and apoptosis?",
                    "Explain the biochemical mechanism of CRISPR-Cas9 directed double-strand break repair.",
                    "What are the molecular signaling cascades downstream of EGFR activation in lung adenocarcinoma?",
                ]
            chosen_sample = st.selectbox(
                "Load Sample Research Question (Optional):",
                ["-- Choose a sample question or write below --"] + samples,
            )

        # Query Input Box
        default_text = chosen_sample if chosen_sample != "-- Choose a sample question or write below --" else ""
        user_query = st.text_area(
            "Enter Research Question:",
            value=default_text,
            height=110,
            placeholder="Type your medical or biomedical inquiry here...",
        )

        generate_clicked = st.button("Generate Answer", type="primary", use_container_width=True)

        if generate_clicked:
            if not user_query.strip():
                st.warning("Please enter a research question before generating.")
            elif not is_connected:
                st.error("Cannot generate answer: Local Ollama daemon is offline.")
            else:
                with st.spinner(f"Generating response using shared {client.default_model}..."):
                    try:
                        result: GenerationResult = generator.generate_answer(
                            query=user_query,
                            domain=selected_domain,
                        )

                        # Output Presentation
                        st.markdown("### Generated Response")

                        # Domain & Latency Badges
                        c_meta1, c_meta2, c_meta3 = st.columns([1, 1, 2])
                        with c_meta1:
                            st.info(f"**Domain:** {result.domain.value.upper()}")
                        with c_meta2:
                            st.success(f"**Latency:** {result.duration_seconds:.2f}s")
                        with c_meta3:
                            st.warning("**Verification:** Unverified (Phase 1 Direct LLM)")

                        st.markdown(result.answer)

                        # Phase 1 Unverified Evidence Banner
                        st.info(result.disclaimer)

                        # System Prompt Inspector (Expandable)
                        with st.expander("Inspect Grounding System Prompt"):
                            st.code(result.system_prompt_used, language="markdown")

                    except OllamaConnectionError as e:
                        st.error(f"Connection Error: {e}")
                    except OllamaTimeoutError as e:
                        st.error(f"Request Timeout: {e}")
                    except OllamaModelNotFoundError as e:
                        st.error(f"Model Not Found: {e}")
                    except OllamaResponseError as e:
                        st.error(f"Ollama API Error: {e}")
                    except Exception as e:
                        app_logger.exception("Unexpected error during answer generation")
                        st.error(f"An unexpected error occurred: {e}")

    # -------------------------------------------------------------------------
    # TAB 2: PROJECT OVERVIEW
    # -------------------------------------------------------------------------
    with tab_overview:
        st.subheader("Evidentara Research Objective")
        st.markdown(
            """
            **Evidentara** is an academic research prototype designed to investigate domain routing,
            evidence-grounded retrieval, and post-generation claim verification across two interconnected
            yet distinct fields:

            - **Clinical Medicine (Medical AI):** Requires conservative, patient-safe explanations,
              symptom understanding, clinical guidelines, and explicit abstention from diagnostic claims.
            - **Biomedical Science (Biomedical AI):** Demands high precision in biochemical terminology,
              pathway mechanisms, molecular genetics, and pharmacological interactions.

            #### Key Architectural Tenet: A Shared 4B Parameter LLM
            Rather than loading distinct, heavy models for each domain, Evidentara utilizes a **single shared
            local LLM (`Qwen3:4b`)**, running efficiently on workstation-class hardware (e.g., NVIDIA RTX 4050 6GB VRAM).
            Domain specialization is achieved through:
            1. **Intelligent Domain Routing** (planned for Phase 2).
            2. **Domain-Specific Vector & BM25 Knowledge Bases** (planned for Phase 2).
            3. **Natural Language Inference (NLI) Verification** (MedNLI & BioNLI) (planned for Phase 2 & 3).
            """
        )

    # -------------------------------------------------------------------------
    # TAB 3: ARCHITECTURE & DOMAINS
    # -------------------------------------------------------------------------
    with tab_architecture:
        st.subheader("System Architecture")
        col_arch1, col_arch2 = st.columns(2)

        with col_arch1:
            st.markdown(
                """
                #### Medical AI Pipeline (Planned)
                - **Corpus:** Clinical guidelines, medical textbooks, symptom ontologies.
                - **Retrieval:** Hybrid BM25 + dense clinical embeddings.
                - **Verification:** MedNLI-informed entailment checking.
                - **Primary Guardrail:** Patient safety and diagnosis abstention.
                """
            )

        with col_arch2:
            st.markdown(
                """
                #### Biomedical AI Pipeline (Planned)
                - **Corpus:** PubMed abstracts, molecular biology manuals, UniProt/PDB annotations.
                - **Retrieval:** Hybrid BM25 + dense biomedical embeddings (e.g. BioLinkBERT).
                - **Verification:** BioNLI-informed evidence entailment.
                - **Primary Guardrail:** Mechanistic accuracy and anti-hallucination.
                """
            )

        st.markdown("---")
        st.markdown("#### Complete Evidentara Conceptual Flow")
        st.code(
            """
            [User Query]
                 │
                 ▼
        [Domain Classifier] (Phase 2)
                 │
         ┌───────┴───────┐
         ▼               ▼
    [Medical RAG]    [Biomedical RAG] (Phase 2)
    (Hybrid Search)  (Hybrid Search)
         │               │
         └───────┬───────┘
                 ▼
         [Shared Qwen3:4B LLM] (Phase 1 - Active)
                 │
                 ▼
     [Claim Extraction & Verification] (Phase 3)
     (MedNLI / BioNLI Entailment)
                 │
                 ▼
     [Confidence & Abstention Gating]
                 │
                 ▼
      [Verified Final Answer]
            """,
            language="text",
        )

    # -------------------------------------------------------------------------
    # TAB 4: RESEARCH STATUS
    # -------------------------------------------------------------------------
    with tab_roadmap:
        st.subheader("Implementation Roadmap & Current Status")

        modules = [
            ("Core Architecture & Local Ollama Interface", "Phase 1", "COMPLETED", "green"),
            ("Configuration & Settings Management", "Phase 1", "COMPLETED", "green"),
            ("Domain-Specific System Prompts", "Phase 1", "COMPLETED", "green"),
            ("Streamlit Research UI", "Phase 1", "COMPLETED", "green"),
            ("Domain Classifier (Med vs Bio)", "Phase 2", "PLANNED", "blue"),
            ("Medical Knowledge Base & Ingestion", "Phase 2", "PLANNED", "blue"),
            ("Biomedical Knowledge Base & Ingestion", "Phase 2", "PLANNED", "blue"),
            ("Hybrid BM25 + Dense Retrieval", "Phase 2", "PLANNED", "blue"),
            ("MedNLI-Informed Medical Verification", "Phase 2", "PLANNED", "blue"),
            ("BioNLI-Informed Biomedical Verification", "Phase 2", "PLANNED", "blue"),
            ("Claim-Level Evidence Checking", "Phase 3", "PLANNED", "blue"),
            ("Uncertainty Estimation & Abstention Gating", "Phase 3", "PLANNED", "blue"),
            ("Academic Benchmark Evaluation Suite", "Phase 4", "PLANNED", "blue"),
        ]

        for name, phase, status, _color in modules:
            c1, c2, c3 = st.columns([3, 1, 1])
            with c1:
                st.write(f"**{name}**")
            with c2:
                st.write(f"`{phase}`")
            with c3:
                badge_class = "status-badge-ok" if status == "COMPLETED" else "status-badge-warn"
                st.markdown(f'<span class="{badge_class}">{status}</span>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
