import io
import json
import os
from datetime import datetime
from pathlib import Path

import streamlit as st

from coach import CoachError, GeminiCoach, OfflineCoach
from i18n import T
from samples import SAMPLES

st.set_page_config(page_title="CareerPilot", page_icon="🧭", layout="wide")
ss = st.session_state
ss.setdefault("history", {"attempts": [], "resumes": []})
ss.setdefault("q_index", 0)

with st.sidebar:
    lang = st.radio("語言 / Language", ["中文", "English"], horizontal=True, key="lang")
I = 0 if lang == "中文" else 1
AI_LANGUAGE = "Traditional Chinese (Taiwan)" if I == 0 else "English"


def t(key):
    return T[key][I]


def secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:  # no secrets file
        return ""


with st.sidebar:
    typed = st.text_input(t("key"), type="password", help=t("key_help"))
    api_key = typed or os.getenv("GEMINI_API_KEY", "") or secret("GEMINI_API_KEY")
    offline = st.checkbox(t("force_offline"), value=not api_key) or not api_key
    st.caption(t("privacy"))

coach = OfflineCoach() if offline else GeminiCoach(api_key)


def show_error(exc):
    code = str(exc).split(":")[0]
    st.error(T.get(f"err_{code}", T["err_api"])[I])


def pdf_text(data):
    from pypdf import PdfReader
    try:
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages).strip()
    except Exception:
        return ""


# ---------------------------------------------------------------- header
st.title("🧭 CareerPilot")
st.write(t("tagline"))
links = json.loads((Path(__file__).parent / "links.json").read_text(encoding="utf-8"))
if links.get("youtube"):
    st.link_button(t("video"), links["youtube"])
else:
    st.caption(t("video_missing"))
if coach.offline:
    st.warning(t("offline"))

tabs = st.tabs([t(k) for k in ("tab_input", "tab_match", "tab_interview", "tab_letter",
                               "tab_history")])


# ---------------------------------------------------------------- 1 input
def load_sample():
    sample = SAMPLES["zh" if ss.lang == "中文" else "en"]
    for key in ("resume", "job", "role"):
        ss[key] = sample[key]


def load_pdf():
    if ss.pdf is None:
        return
    text = pdf_text(ss.pdf.getvalue())
    if text:
        ss.resume = text
    ss.pdf_failed = not text


with tabs[0]:
    st.button(t("sample"), on_click=load_sample)
    st.file_uploader(t("upload"), type="pdf", key="pdf", on_change=load_pdf)
    if ss.get("pdf_failed") and ss.get("pdf") is not None:
        st.error(t("err_pdf"))
    left, right = st.columns(2)
    resume = left.text_area(t("resume"), key="resume", height=260)
    job = right.text_area(t("job"), key="job", height=260)
    role = left.text_input(t("role"), key="role")
    level_i = right.selectbox(t("level"), range(4), format_func=lambda i: t("levels")[i])
    level = T["levels"][1][level_i]
    if st.button(t("analyze"), type="primary"):
        try:
            with st.spinner(t("working")):
                result = coach.analyze(resume, job, role or "-", level, AI_LANGUAGE)
            ss.analysis = {"data": result, "resume": resume, "job": job, "role": role or "-",
                           "level": level}
            ss.q_index = 0
            for key in [k for k in ss if str(k).startswith(("fb_", "ans_"))] + ["letter_text"]:
                ss.pop(key, None)
            st.success(t("done"))
        except CoachError as exc:
            show_error(exc)

A = ss.get("analysis")

# ---------------------------------------------------------------- 2 match
with tabs[1]:
    if not A:
        st.info(t("need"))
    else:
        data = A["data"]
        st.metric(t("score"), f"{data['score']} / 100", help=t("score_help"))
        st.progress(data["score"] / 100)
        st.info(data["summary"])
        st.subheader(t("reqs"))
        icon = {"met": "✅", "partial": "🟡", "missing": "❌"}
        for r in sorted(data["requirements"], key=lambda r: ["missing", "partial", "met"].index(r["status"])):
            st.markdown(f"{icon[r['status']]} **{r['name']}** · {t(r['importance'])} · {t(r['status'])}")
            if r["evidence"]:
                st.caption(f"{t('evidence')}: {r['evidence']}")
            if r["advice"] and r["status"] != "met":
                st.caption(r["advice"])
            if r["downgraded"]:
                st.caption("⚠️ " + t("downgraded"))
        st.subheader(t("rewrites"))
        for item in data["rewrites"]:
            with st.container(border=True):
                st.markdown(f"**{t('before')}**")
                st.text(item["original"])
                st.markdown(f"**{t('after')}**")
                st.text(item["improved"])
                st.caption(f"{item['why']} {item['ask_user']}")
                if item["unsupported"]:
                    st.warning(t("warn") + " " + ", ".join(item["unsupported"]))
                elif item["original_found"]:
                    st.caption(t("checked"))
                else:
                    st.warning(t("not_found"))
        revised = A["resume"]
        for item in data["rewrites"]:
            # Only rewrites that passed the fact check are applied automatically.
            if not item["unsupported"] and item["original"] in revised:
                revised = revised.replace(item["original"], item["improved"], 1)
        c1, c2 = st.columns(2)
        if c1.button(t("save_resume")):
            ss.history["resumes"].append({"time": datetime.now().isoformat(timespec="seconds"),
                                          "role": A["role"], "score": data["score"], "text": revised})
            st.success(t("saved"))
        c2.download_button(t("download_resume"), revised, "resume_revised.txt")

# ---------------------------------------------------------------- 3 interview
with tabs[2]:
    if not A:
        st.info(t("need"))
    else:
        questions = A["data"]["questions"]
        i = st.selectbox(t("question"), range(len(questions)), key="q_index",
                         format_func=lambda n: f"{n + 1}. {questions[n]['question']}")
        q = questions[i]
        st.markdown(f"#### {q['question']}")
        st.caption(f"{q['type']} · {q['focus']}")
        if not coach.offline:
            audio = st.audio_input(t("audio"), key=f"audio_{i}")
            if audio and st.button(t("transcribe")):
                try:
                    with st.spinner(t("working")):
                        ss[f"ans_{i}"] = coach.transcribe(audio.getvalue())
                except CoachError as exc:
                    show_error(exc)
        answer = st.text_area(t("answer"), key=f"ans_{i}", height=150)
        c1, c2 = st.columns(2)
        if c1.button(t("grade"), type="primary"):
            try:
                with st.spinner(t("working")):
                    fb = coach.feedback(q["question"], answer, A["job"], A["role"], A["level"],
                                        AI_LANGUAGE)
                ss[f"fb_{i}"] = fb
                ss.history["attempts"].append({
                    "time": datetime.now().isoformat(timespec="seconds"), "role": A["role"],
                    "question": q["question"], "answer": answer, "score": fb["score"]})
            except CoachError as exc:
                show_error(exc)
        c2.button(t("next"), on_click=lambda: ss.update(q_index=(ss.q_index + 1) % len(questions)))
        fb = ss.get(f"fb_{i}")
        if fb:
            st.metric(t("total"), f"{fb['score']} / 100")
            for col, name, dim in zip(st.columns(4), t("dims"),
                                      ("relevance", "structure", "evidence", "clarity")):
                col.metric(name, f"{fb[dim]} / 5")
            for title, items in (("strengths", fb["strengths"]), ("improve", fb["improvements"])):
                if items:
                    st.markdown(f"**{t(title)}**\n" + "\n".join(f"- {x}" for x in items))
            st.markdown(f"**{t('better')}**")
            st.info(fb["better_answer"])

# ---------------------------------------------------------------- 4 cover letter
with tabs[3]:
    if not A:
        st.info(t("need"))
    else:
        if st.button(t("make_letter")):
            try:
                with st.spinner(t("working")):
                    out = coach.cover_letter(A["resume"], A["job"], A["role"], AI_LANGUAGE)
                ss.letter_text, ss.letter_flags = out["letter"], out["unsupported"]
            except CoachError as exc:
                show_error(exc)
        if "letter_text" in ss:
            if ss.letter_flags:
                st.warning(t("warn") + " " + ", ".join(ss.letter_flags))
            letter = st.text_area(t("letter"), key="letter_text", height=320)
            st.download_button(t("download"), letter, "cover_letter.txt")

# ---------------------------------------------------------------- 5 history
with tabs[4]:
    st.caption(t("history_note"))

    def import_history():
        if ss.imported is None:
            return
        try:
            data = json.loads(ss.imported.getvalue())
            assert all(isinstance(a["score"], int) and isinstance(a["question"], str)
                       for a in data["attempts"])
            assert all(isinstance(r["text"], str) and "time" in r and "role" in r and "score" in r
                       for r in data["resumes"])
            ss.history = {"attempts": data["attempts"], "resumes": data["resumes"]}
            ss.import_failed = False
        except Exception:
            ss.import_failed = True

    st.file_uploader(t("import"), type="json", key="imported", on_change=import_history)
    if ss.get("import_failed"):
        st.error(t("bad_file"))
    attempts = ss.history["attempts"]
    if not attempts and not ss.history["resumes"]:
        st.info(t("no_history"))
    if attempts:
        st.subheader(t("progress"))
        st.line_chart({t("attempt"): list(range(1, len(attempts) + 1)),
                       t("total"): [a["score"] for a in attempts]},
                      x=t("attempt"), y=t("total"))
        for a in reversed(attempts):
            with st.expander(f"{a['score']} · {a['question']}"):
                st.text(a.get("answer", ""))
                st.caption(a.get("time", ""))
    if ss.history["resumes"]:
        st.subheader(t("versions"))
        for r in reversed(ss.history["resumes"]):
            with st.expander(f"{r['time']} · {r['role']} · {r['score']}"):
                st.text(r["text"])
    st.download_button(t("export"), json.dumps(ss.history, ensure_ascii=False, indent=2),
                       "careerpilot_history.json", "application/json")
    st.button(t("clear"), on_click=lambda: ss.update(history={"attempts": [], "resumes": []}))
