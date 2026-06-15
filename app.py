from dataclasses import asdict
from hashlib import sha256
from html import escape
from pathlib import Path
import os
import re

import streamlit as st

from thesis_chat import (
    ChatResult,
    ContentConflictError,
    ContentProposal,
    MistralAgentError,
    MistralSettings,
    create_mistral_chat_service,
)
from thesis_chat.diffing import proposal_diff_lines
from thesis_chat.models import ChatMessage


PROJECT_DIRECTORY = Path(__file__).resolve().parent
ACTOR = "Supervisor demo"
INDEX_SOURCE = "knowledge/index.md"
DEMO_PROMPTS = (
    "What makes JADS different from a conventional university department?",
    "Draft an email to my professor asking for feedback on a thesis chapter.",
    "Draft a Canvas announcement reminding students about a project deadline.",
    "Create a product backlog item for improving the student feedback process.",
)


st.set_page_config(
    page_title="JADS agent demo",
    page_icon=str(PROJECT_DIRECTORY / "static" / "favicon.svg"),
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1320px;
        padding-top: 2rem;
        padding-bottom: 7rem;
    }

    .st-key-chat_surface {
        max-width: 760px;
        margin: 0 auto;
    }

    .content-diff {
        overflow-x: auto;
        border: 1px solid rgba(49, 51, 63, 0.16);
        border-radius: 0.45rem;
        background: #f6f8fa;
        font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
        font-size: 0.8rem;
        line-height: 1.45;
    }

    .content-diff__line {
        min-height: 1.45em;
        padding: 0.05rem 0.65rem;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }

    .content-diff__line--header {
        color: #57606a;
        font-weight: 600;
    }

    .content-diff__line--hunk {
        color: #0550ae;
        background: #ddf4ff;
    }

    .content-diff__line--removed {
        color: #82071e;
        background: #ffebe9;
    }

    .content-diff__line--added {
        color: #116329;
        background: #dafbe1;
    }

    .source-path {
        color: rgba(49, 51, 63, 0.6);
        font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
        overflow-wrap: anywhere;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def initialize_state() -> None:
    defaults = {
        "messages": [],
        "selected_source": None,
        "service": None,
        "service_key": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def configure_service():
    st.sidebar.header("Model configuration")
    api_key = st.sidebar.text_input(
        "Mistral API key",
        value=os.environ.get("MISTRAL_API_KEY", ""),
        type="password",
        help="Used for this running session. The application does not write it to disk.",
    ).strip()
    model = st.sidebar.text_input(
        "Model",
        value=os.environ.get("MISTRAL_MODEL", "mistral-medium-3-5"),
    ).strip()

    if not api_key:
        st.title("JADS agent demo")
        st.info("Enter your own Mistral API key in the sidebar to start.")
        st.stop()
    if not model:
        st.sidebar.error("Enter a Mistral model name.")
        st.stop()

    settings = MistralSettings(api_key=api_key, model=model)
    service_key = sha256(f"{api_key}:{model}".encode("utf-8")).hexdigest()
    if st.session_state.service_key != service_key:
        st.session_state.service = create_mistral_chat_service(
            PROJECT_DIRECTORY,
            settings,
        )
        st.session_state.service_key = service_key
    return st.session_state.service


def result_to_dict(result: ChatResult) -> dict:
    serialized = asdict(result)
    serialized["sources"] = list(serialized["sources"])
    serialized["tool_calls"] = list(serialized["tool_calls"])
    return serialized


def proposal_from_dict(value: dict) -> ContentProposal:
    return ContentProposal(
        proposal_id=value["proposal_id"],
        source_label=value["source_label"],
        before_markdown=value["before_markdown"],
        after_markdown=value["after_markdown"],
        before_sha256=value["before_sha256"],
        after_sha256=value["after_sha256"],
    )


def history_for_model() -> tuple[ChatMessage, ...]:
    return tuple(
        ChatMessage(role=message["role"], content=message["content"])
        for message in st.session_state.messages
    )


def has_pending_proposal() -> bool:
    return any(
        message.get("result", {}).get("content_proposal")
        and message.get("proposal_status", "pending") == "pending"
        for message in st.session_state.messages
    )


def source_options(service) -> tuple[str, ...]:
    library = service.library
    knowledge = tuple(
        document.source_label for document in library.knowledge
    )
    skills = tuple(skill.source_label for skill in library.skills)
    return knowledge + skills


def open_source(source_label: str) -> None:
    st.session_state.selected_source = source_label


def render_tool_calls(result: dict, message_index: int) -> None:
    tool_calls = result.get("tool_calls", ())
    if not tool_calls:
        return

    with st.expander(f"Tool calls ({len(tool_calls)})"):
        for tool_index, tool in enumerate(tool_calls):
            label = f"`{tool['name']}` - {tool['source_label']}"
            text_column, button_column = st.columns([5, 1])
            with text_column:
                st.caption(label)
            with button_column:
                if st.button(
                    "Open",
                    key=f"tool-{message_index}-{tool_index}",
                    help=tool["description"],
                    use_container_width=True,
                ):
                    open_source(tool["source_label"])
                    st.rerun()


def render_proposal(service, message: dict, message_index: int) -> None:
    result = message.get("result", {})
    proposal_data = result.get("content_proposal")
    if not proposal_data:
        return

    proposal = proposal_from_dict(proposal_data)
    status = message.get("proposal_status", "pending")
    with st.expander(
        f"Proposed change - {proposal.source_label}",
        expanded=status == "pending",
    ):
        st.caption(
            "The file remains unchanged until this proposal is approved."
        )
        rendered_lines = "".join(
            (
                f"<div class='content-diff__line "
                f"content-diff__line--{line.kind}'>"
                f"{escape(line.text) or '&nbsp;'}</div>"
            )
            for line in proposal_diff_lines(proposal)
        )
        st.markdown(
            f"<div class='content-diff'>{rendered_lines}</div>",
            unsafe_allow_html=True,
        )

        if status == "approved":
            st.success("Approved and saved.")
            return
        if status == "rejected":
            st.info("Rejected. No maintained content was changed.")
            return
        if status == "conflict":
            st.error("The source changed. Ask for a new proposal.")
            return
        if status == "error":
            st.error("The action failed. The maintained file was not changed.")
            return

        reject_column, approve_column = st.columns(2)
        with reject_column:
            if st.button(
                "Reject",
                key=f"reject-{message_index}",
                use_container_width=True,
            ):
                try:
                    service.reject_content_proposal(proposal, ACTOR)
                except (OSError, ValueError):
                    message["proposal_status"] = "error"
                else:
                    message["proposal_status"] = "rejected"
                st.rerun()
        with approve_column:
            if st.button(
                "Approve",
                key=f"approve-{message_index}",
                type="primary",
                use_container_width=True,
            ):
                try:
                    service.approve_content_proposal(proposal, ACTOR)
                except ContentConflictError:
                    message["proposal_status"] = "conflict"
                except (OSError, ValueError):
                    message["proposal_status"] = "error"
                else:
                    message["proposal_status"] = "approved"
                st.rerun()


def render_message(service, message: dict, message_index: int) -> None:
    with st.chat_message(message["role"]):
        result = message.get("result")
        if result:
            render_tool_calls(result, message_index)
        st.markdown(message["content"])
        if result:
            render_proposal(service, message, message_index)
            usage = result["usage"]
            with st.expander("Message details"):
                st.caption(
                    f"Input tokens: {usage['input_tokens']} | "
                    f"Output tokens: {usage['output_tokens']} | "
                    f"Tool calls: {len(result.get('tool_calls', ())) }"
                )


def compact_markdown(source_text: str) -> str:
    return re.sub(
        r"^(#{1,4})(?=\s)",
        lambda match: f"{match.group(1)}##",
        source_text,
        flags=re.MULTILINE,
    )


def render_source_reader(service) -> None:
    options = source_options(service)
    selected = st.session_state.selected_source
    if selected not in options:
        st.session_state.selected_source = None
        return

    st.subheader("Maintained source")
    selected = st.selectbox(
        "Source",
        options,
        index=options.index(selected),
        label_visibility="collapsed",
    )
    st.session_state.selected_source = selected
    st.markdown(
        f"<p class='source-path'>{escape(selected)}</p>",
        unsafe_allow_html=True,
    )
    if st.button("Close source", use_container_width=True):
        st.session_state.selected_source = None
        st.rerun()

    library = service.library
    if selected == INDEX_SOURCE:
        document = library.knowledge_index
        st.markdown(f"### {document.title}")
        st.markdown(document.summary)
        for label, source_label in library.knowledge_index_links():
            st.markdown(f"- **{label}** - `{source_label}`")
    else:
        st.markdown(compact_markdown(library.source_text(selected)))


def reset_content(service) -> None:
    service.reset_content(ACTOR)
    st.session_state.messages = []
    st.session_state.selected_source = None


def answer_prompt(service, prompt: str) -> None:
    history = history_for_model()
    st.session_state.messages.append({"role": "user", "content": prompt})
    try:
        with st.spinner("Consulting maintained knowledge and skills..."):
            result = service.answer(prompt, history, actor=ACTOR)
    except MistralAgentError as exc:
        st.session_state.messages.pop()
        st.error(f"The agent could not complete the request: {exc}")
        return

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "result": result_to_dict(result),
        }
    )
    st.rerun()


initialize_state()
service = configure_service()

st.sidebar.divider()
st.sidebar.caption(
    "Knowledge and skill changes are stored locally in `.thesis_chat_data/`."
)
if st.sidebar.button("Reset knowledge and skills", use_container_width=True):
    reset_content(service)
    st.rerun()

selected_source = st.session_state.selected_source
if selected_source:
    chat_column, source_column = st.columns([1.1, 0.9], gap="large")
else:
    chat_column = st.container()
    source_column = None

with chat_column:
    with st.container(key="chat_surface"):
        st.title("JADS agent demo")
        st.caption(
            "A standalone demonstration of retrieval, task skills, "
            "and user-controlled knowledge ingestion."
        )

        if not st.session_state.messages:
            st.markdown("**Suggested prompts**")
            prompt_columns = st.columns(2)
            selected_prompt = None
            for index, demo_prompt in enumerate(DEMO_PROMPTS):
                with prompt_columns[index % 2]:
                    if st.button(
                        demo_prompt,
                        key=f"demo-{index}",
                        use_container_width=True,
                    ):
                        selected_prompt = demo_prompt
        else:
            selected_prompt = None

        for index, message in enumerate(st.session_state.messages):
            render_message(service, message, index)

if source_column is not None:
    with source_column:
        render_source_reader(service)

pending = has_pending_proposal()
prompt = st.chat_input(
    (
        "Approve or reject the proposed change first"
        if pending
        else "Ask about JADS or request a work draft"
    ),
    disabled=pending,
)
if prompt:
    selected_prompt = prompt

if selected_prompt:
    answer_prompt(service, selected_prompt)
