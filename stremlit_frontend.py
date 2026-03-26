"""
combined_frontend.py
====================
Single Streamlit app that combines:
  1. Multi-Utility RAG Chatbot  (langgraph_rag_backend_5)
  2. Blog Writing Agent         (bwa_backend)

No changes needed in either backend file.
Switch between modes using the sidebar navigation.
"""

from __future__ import annotations

# ── stdlib ──────────────────────────────────────────────────────────────────
import json
import os
import re
import uuid
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

# ── third-party ──────────────────────────────────────────────────────────────
import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# ── local backends ───────────────────────────────────────────────────────────
from multi_agent_bot import (
    chatbot,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
)
from blog_writing_agent import app as bwa_app


# ╔══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be the very first Streamlit call)
# ╚══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AI Toolkit — Chatbot & Blog Writer",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ╔══════════════════════════════════════════════════════════════════════════════
# ░░  SHARED HELPERS
# ╚══════════════════════════════════════════════════════════════════════════════

def safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


# ╔══════════════════════════════════════════════════════════════════════════════
# ░░  SIDEBAR — MODE SELECTOR
# ╚══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("🤖 AI Toolkit")
    st.divider()
    mode = st.radio(
        "Choose a tool",
        ["💬 Chatbot", "✍️ Blog Writer"],
        label_visibility="collapsed",
    )
    st.divider()


# ╔══════════════════════════════════════════════════════════════════════════════
# ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  MODE 1 : CHATBOT  ░░░░░░░░░░░░░░░░░░░░░░░░░░░
# ╚══════════════════════════════════════════════════════════════════════════════
if mode == "💬 Chatbot":

    # ── utility functions ────────────────────────────────────────────────────
    def generate_thread_id():
        return uuid.uuid4()

    def reset_chat():
        tid = generate_thread_id()
        st.session_state["thread_id"] = tid
        _add_thread(tid)
        st.session_state["message_history"] = []

    def _add_thread(thread_id):
        if thread_id not in st.session_state["chat_threads"]:
            st.session_state["chat_threads"].append(thread_id)

    def load_conversation(thread_id):
        state = chatbot.get_state(
            config={"configurable": {"thread_id": thread_id}}
        )
        return state.values.get("messages", [])

    # ── session setup ────────────────────────────────────────────────────────
    if "message_history" not in st.session_state:
        st.session_state["message_history"] = []

    if "thread_id" not in st.session_state:
        st.session_state["thread_id"] = generate_thread_id()

    if "chat_threads" not in st.session_state:
        st.session_state["chat_threads"] = retrieve_all_threads()

    if "ingested_docs" not in st.session_state:
        st.session_state["ingested_docs"] = {}

    _add_thread(st.session_state["thread_id"])

    thread_key = str(st.session_state["thread_id"])
    thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})
    threads = st.session_state["chat_threads"][::-1]
    selected_thread = None

    # ── sidebar (chatbot section) ────────────────────────────────────────────
    with st.sidebar:
        st.header("💬 Chatbot")
        st.markdown(f"**Thread ID:** `{thread_key}`")

        if st.button("New Chat", use_container_width=True):
            reset_chat()
            st.rerun()

        if thread_docs:
            latest_doc = list(thread_docs.values())[-1]
            st.success(
                f"Using `{latest_doc.get('filename')}` "
                f"({latest_doc.get('chunks')} chunks from {latest_doc.get('documents')} pages)"
            )
        else:
            st.info("No PDF indexed yet.")

        uploaded_pdf = st.file_uploader(
            "Upload a PDF for this chat", type=["pdf"]
        )
        if uploaded_pdf:
            if uploaded_pdf.name in thread_docs:
                st.info(f"`{uploaded_pdf.name}` already processed for this chat.")
            else:
                with st.status("Indexing PDF…", expanded=True) as status_box:
                    summary = ingest_pdf(
                        uploaded_pdf.getvalue(),
                        thread_id=thread_key,
                        filename=uploaded_pdf.name,
                    )
                    thread_docs[uploaded_pdf.name] = summary
                    status_box.update(
                        label="✅ PDF indexed", state="complete", expanded=False
                    )

        st.subheader("Past conversations")
        if not threads:
            st.write("No past conversations yet.")
        else:
            for tid in threads:
                if st.button(str(tid), key=f"side-thread-{tid}"):
                    selected_thread = tid

    # ── main area ────────────────────────────────────────────────────────────
    st.title("Multi Utility Chatbot")

    for message in st.session_state["message_history"]:
        with st.chat_message(message["role"]):
            st.text(message["content"])

    user_input = st.chat_input("Ask about your document or use tools")

    if user_input:
        st.session_state["message_history"].append(
            {"role": "user", "content": user_input}
        )
        with st.chat_message("user"):
            st.text(user_input)

        CONFIG = {
            "configurable": {"thread_id": thread_key},
            "metadata": {"thread_id": thread_key},
            "run_name": "chat_turn",
        }

        with st.chat_message("assistant"):
            status_holder: Dict[str, Any] = {"box": None}

            def ai_only_stream():
                for message_chunk, _ in chatbot.stream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=CONFIG,
                    stream_mode="messages",
                ):
                    if isinstance(message_chunk, ToolMessage):
                        tool_name = getattr(message_chunk, "name", "tool")
                        if status_holder["box"] is None:
                            status_holder["box"] = st.status(
                                f"🔧 Using `{tool_name}` …", expanded=True
                            )
                        else:
                            status_holder["box"].update(
                                label=f"🔧 Using `{tool_name}` …",
                                state="running",
                                expanded=True,
                            )
                    if isinstance(message_chunk, AIMessage):
                        yield message_chunk.content

            ai_message = st.write_stream(ai_only_stream())

            if status_holder["box"] is not None:
                status_holder["box"].update(
                    label="✅ Tool finished", state="complete", expanded=False
                )

        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_message}
        )

        doc_meta = thread_document_metadata(thread_key)
        if doc_meta:
            st.caption(
                f"Document indexed: {doc_meta.get('filename')} "
                f"(chunks: {doc_meta.get('chunks')}, pages: {doc_meta.get('documents')})"
            )

    st.divider()

    # load past thread if clicked
    if selected_thread:
        st.session_state["thread_id"] = selected_thread
        messages = load_conversation(selected_thread)
        temp_messages = []
        for msg in messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            temp_messages.append({"role": role, "content": msg.content})
        st.session_state["message_history"] = temp_messages
        st.session_state["ingested_docs"].setdefault(str(selected_thread), {})
        st.rerun()


# ╔══════════════════════════════════════════════════════════════════════════════
# ░░░░░░░░░░░░░░░░░░░░░░░░  MODE 2 : BLOG WRITER  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
# ╚══════════════════════════════════════════════════════════════════════════════
elif mode == "✍️ Blog Writer":

    # ── helpers ──────────────────────────────────────────────────────────────
    def bundle_zip(md_text: str, md_filename: str, images_dir: Path) -> bytes:
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr(md_filename, md_text.encode("utf-8"))
            if images_dir.exists() and images_dir.is_dir():
                for p in images_dir.rglob("*"):
                    if p.is_file():
                        z.write(p, arcname=str(p))
        return buf.getvalue()

    def images_zip(images_dir: Path) -> Optional[bytes]:
        if not images_dir.exists() or not images_dir.is_dir():
            return None
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in images_dir.rglob("*"):
                if p.is_file():
                    z.write(p, arcname=str(p))
        return buf.getvalue()

    def try_stream(graph_app, inputs: Dict[str, Any]) -> Iterator[Tuple[str, Any]]:
        try:
            for step in graph_app.stream(inputs, stream_mode="updates"):
                yield ("updates", step)
            out = graph_app.invoke(inputs)
            yield ("final", out)
            return
        except Exception:
            pass
        try:
            for step in graph_app.stream(inputs, stream_mode="values"):
                yield ("values", step)
            out = graph_app.invoke(inputs)
            yield ("final", out)
            return
        except Exception:
            pass
        out = graph_app.invoke(inputs)
        yield ("final", out)

    def extract_latest_state(
        current_state: Dict[str, Any], step_payload: Any
    ) -> Dict[str, Any]:
        if isinstance(step_payload, dict):
            if (
                len(step_payload) == 1
                and isinstance(next(iter(step_payload.values())), dict)
            ):
                inner = next(iter(step_payload.values()))
                current_state.update(inner)
            else:
                current_state.update(step_payload)
        return current_state

    # ── markdown renderer with local image support ───────────────────────────
    _MD_IMG_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
    _CAPTION_LINE_RE = re.compile(r"^\*(?P<cap>.+)\*$")

    def _resolve_image_path(src: str) -> Path:
        src = src.strip().lstrip("./")
        return Path(src).resolve()

    def render_markdown_with_local_images(md: str):
        matches = list(_MD_IMG_RE.finditer(md))
        if not matches:
            st.markdown(md, unsafe_allow_html=False)
            return

        parts: List[Tuple[str, str]] = []
        last = 0
        for m in matches:
            before = md[last : m.start()]
            if before:
                parts.append(("md", before))
            alt = (m.group("alt") or "").strip()
            src = (m.group("src") or "").strip()
            parts.append(("img", f"{alt}|||{src}"))
            last = m.end()
        tail = md[last:]
        if tail:
            parts.append(("md", tail))

        i = 0
        while i < len(parts):
            kind, payload = parts[i]
            if kind == "md":
                st.markdown(payload, unsafe_allow_html=False)
                i += 1
                continue
            alt, src = payload.split("|||", 1)
            caption = None
            if i + 1 < len(parts) and parts[i + 1][0] == "md":
                nxt = parts[i + 1][1].lstrip()
                if nxt.strip():
                    first_line = nxt.splitlines()[0].strip()
                    mcap = _CAPTION_LINE_RE.match(first_line)
                    if mcap:
                        caption = mcap.group("cap").strip()
                        rest = "\n".join(nxt.splitlines()[1:])
                        parts[i + 1] = ("md", rest)
            if src.startswith("http://") or src.startswith("https://"):
                st.image(src, caption=caption or (alt or None), use_container_width=True)
            else:
                img_path = _resolve_image_path(src)
                if img_path.exists():
                    st.image(str(img_path), caption=caption or (alt or None), use_container_width=True)
                else:
                    st.warning(f"Image not found: `{src}` (looked for `{img_path}`)")
            i += 1

    # ── past blogs helpers ───────────────────────────────────────────────────
    def list_past_blogs() -> List[Path]:
        cwd = Path(".")
        files = [p for p in cwd.glob("*.md") if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return files

    def read_md_file(p: Path) -> str:
        return p.read_text(encoding="utf-8", errors="replace")

    def extract_title_from_md(md: str, fallback: str) -> str:
        for line in md.splitlines():
            if line.startswith("# "):
                t = line[2:].strip()
                return t or fallback
        return fallback

    # ── sidebar (blog writer section) ────────────────────────────────────────
    with st.sidebar:
        st.header("✍️ Blog Writer")
        topic = st.text_area("Topic", height=120)
        as_of = st.date_input("As-of date", value=date.today())
        run_btn = st.button("🚀 Generate Blog", type="primary")

        st.divider()
        st.subheader("Past blogs")
        past_files = list_past_blogs()
        if not past_files:
            st.caption("No saved blogs found (*.md in current folder).")
            selected_md_file = None
        else:
            options: List[str] = []
            file_by_label: Dict[str, Path] = {}
            for p in past_files[:50]:
                try:
                    md_text = read_md_file(p)
                    title = extract_title_from_md(md_text, p.stem)
                except Exception:
                    title = p.stem
                label = f"{title}  ·  {p.name}"
                options.append(label)
                file_by_label[label] = p

            selected_label = st.radio(
                "Select a blog to load",
                options=options,
                index=0,
                label_visibility="collapsed",
            )
            selected_md_file = file_by_label.get(selected_label)

            if st.button("📂 Load selected blog"):
                if selected_md_file:
                    md_text = read_md_file(selected_md_file)
                    st.session_state["bwa_last_out"] = {
                        "plan": None,
                        "evidence": [],
                        "image_specs": [],
                        "final": md_text,
                    }
                    st.session_state["topic_prefill"] = extract_title_from_md(
                        md_text, selected_md_file.stem
                    )

    # ── session state ─────────────────────────────────────────────────────────
    if "bwa_last_out" not in st.session_state:
        st.session_state["bwa_last_out"] = None
    if "bwa_logs" not in st.session_state:
        st.session_state["bwa_logs"] = []

    # ── main area ─────────────────────────────────────────────────────────────
    st.title("Blog Writing Agent")

    tab_plan, tab_evidence, tab_preview, tab_images, tab_logs = st.tabs(
        ["🧩 Plan", "🔎 Evidence", "📝 Markdown Preview", "🖼️ Images", "🧾 Logs"]
    )

    logs: List[str] = []

    def log(msg: str):
        logs.append(msg)

    if run_btn:
        if not topic.strip():
            st.warning("Please enter a topic.")
            st.stop()

        inputs: Dict[str, Any] = {
            "topic": topic.strip(),
            "mode": "",
            "needs_research": False,
            "queries": [],
            "evidence": [],
            "plan": None,
            "as_of": as_of.isoformat(),
            "recency_days": 7,
            "sections": [],
            "merged_md": "",
            "md_with_placeholders": "",
            "image_specs": [],
            "final": "",
        }

        status = st.status("Running graph…", expanded=True)
        progress_area = st.empty()

        current_state: Dict[str, Any] = {}
        last_node = None

        for kind, payload in try_stream(bwa_app, inputs):
            if kind in ("updates", "values"):
                node_name = None
                if (
                    isinstance(payload, dict)
                    and len(payload) == 1
                    and isinstance(next(iter(payload.values())), dict)
                ):
                    node_name = next(iter(payload.keys()))
                if node_name and node_name != last_node:
                    status.write(f"➡️ Node: `{node_name}`")
                    last_node = node_name

                current_state = extract_latest_state(current_state, payload)

                summary = {
                    "mode": current_state.get("mode"),
                    "needs_research": current_state.get("needs_research"),
                    "queries": (
                        current_state.get("queries", [])[:5]
                        if isinstance(current_state.get("queries"), list)
                        else []
                    ),
                    "evidence_count": len(current_state.get("evidence", []) or []),
                    "tasks": (
                        len((current_state.get("plan") or {}).get("tasks", []))
                        if isinstance(current_state.get("plan"), dict)
                        else None
                    ),
                    "images": len(current_state.get("image_specs", []) or []),
                    "sections_done": len(current_state.get("sections", []) or []),
                }
                progress_area.json(summary)
                log(f"[{kind}] {json.dumps(payload, default=str)[:1200]}")

            elif kind == "final":
                out = payload
                st.session_state["bwa_last_out"] = out
                status.update(label="✅ Done", state="complete", expanded=False)
                log("[final] received final state")

    # ── render last result ────────────────────────────────────────────────────
    out = st.session_state.get("bwa_last_out")
    if out:
        # Plan tab
        with tab_plan:
            st.subheader("Plan")
            plan_obj = out.get("plan")
            if not plan_obj:
                st.info("No plan found in output.")
            else:
                if hasattr(plan_obj, "model_dump"):
                    plan_dict = plan_obj.model_dump()
                elif isinstance(plan_obj, dict):
                    plan_dict = plan_obj
                else:
                    plan_dict = json.loads(json.dumps(plan_obj, default=str))

                st.write("**Title:**", plan_dict.get("blog_title"))
                cols = st.columns(3)
                cols[0].write("**Audience:** " + str(plan_dict.get("audience")))
                cols[1].write("**Tone:** " + str(plan_dict.get("tone")))
                cols[2].write("**Blog kind:** " + str(plan_dict.get("blog_kind", "")))

                tasks = plan_dict.get("tasks", [])
                if tasks:
                    df = pd.DataFrame(
                        [
                            {
                                "id": t.get("id"),
                                "title": t.get("title"),
                                "target_words": t.get("target_words"),
                                "requires_research": t.get("requires_research"),
                                "requires_citations": t.get("requires_citations"),
                                "requires_code": t.get("requires_code"),
                                "tags": ", ".join(t.get("tags") or []),
                            }
                            for t in tasks
                        ]
                    ).sort_values("id")
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    with st.expander("Task details"):
                        st.json(tasks)

        # Evidence tab
        with tab_evidence:
            st.subheader("Evidence")
            evidence = out.get("evidence") or []
            if not evidence:
                st.info("No evidence returned (maybe closed_book mode or no Tavily key).")
            else:
                rows = []
                for e in evidence:
                    if hasattr(e, "model_dump"):
                        e = e.model_dump()
                    rows.append(
                        {
                            "title": e.get("title"),
                            "published_at": e.get("published_at"),
                            "source": e.get("source"),
                            "url": e.get("url"),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Preview tab
        with tab_preview:
            st.subheader("Markdown Preview")
            final_md = out.get("final") or ""
            if not final_md:
                st.warning("No final markdown found.")
            else:
                render_markdown_with_local_images(final_md)

                plan_obj = out.get("plan")
                if hasattr(plan_obj, "blog_title"):
                    blog_title = plan_obj.blog_title
                elif isinstance(plan_obj, dict):
                    blog_title = plan_obj.get("blog_title", "blog")
                else:
                    blog_title = extract_title_from_md(final_md, "blog")

                md_filename = f"{safe_slug(blog_title)}.md"
                st.download_button(
                    "⬇️ Download Markdown",
                    data=final_md.encode("utf-8"),
                    file_name=md_filename,
                    mime="text/markdown",
                )
                bundle = bundle_zip(final_md, md_filename, Path("images"))
                st.download_button(
                    "📦 Download Bundle (MD + images)",
                    data=bundle,
                    file_name=f"{safe_slug(blog_title)}_bundle.zip",
                    mime="application/zip",
                )

        # Images tab
        with tab_images:
            st.subheader("Images")
            specs = out.get("image_specs") or []
            images_dir = Path("images")
            if not specs and not images_dir.exists():
                st.info("No images generated for this blog.")
            else:
                if specs:
                    st.write("**Image plan:**")
                    st.json(specs)
                if images_dir.exists():
                    files = [p for p in images_dir.iterdir() if p.is_file()]
                    if not files:
                        st.warning("images/ exists but is empty.")
                    else:
                        for p in sorted(files):
                            st.image(str(p), caption=p.name, use_container_width=True)
                    z = images_zip(images_dir)
                    if z:
                        st.download_button(
                            "⬇️ Download Images (zip)",
                            data=z,
                            file_name="images.zip",
                            mime="application/zip",
                        )

        # Logs tab
        with tab_logs:
            st.subheader("Logs")
            if logs:
                st.session_state["bwa_logs"].extend(logs)
            st.text_area(
                "Event log",
                value="\n\n".join(st.session_state["bwa_logs"][-80:]),
                height=520,
            )
    else:
        with tab_preview:
            st.info("Enter a topic in the sidebar and click **Generate Blog**.")