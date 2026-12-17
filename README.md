# CareerPilot 🧭 履歷與面試教練

Compare a resume with a job post, rewrite weak bullets without inventing facts, practise the interview,
and keep track of progress. Streamlit + Google Gemini. Without a key it runs in a rule-based offline demo mode.

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
Get a free key at https://aistudio.google.com/apikey and paste it in the sidebar, or set `GEMINI_API_KEY`.
To use another model, set `CAREERPILOT_MODEL` (default `gemini-3.8-flash`).

## Finish the submission
1. Check the AI works: run the app with your key and try your own resume and a few job posts.
2. Retake the screenshots with real output and rebuild the PDFs:
   ```bash
   pip install playwright pytest pillow pypdf && playwright install chromium
   # Mac/Linux: export GEMINI_API_KEY=...      Windows PowerShell: $env:GEMINI_API_KEY="..."
   python tools/capture.py
   python tools/build_report.py
   ```
   Chinese text in the PDF needs a Chinese font (preinstalled on Windows and Mac).
3. Push this folder to a GitHub repository, then deploy at https://share.streamlit.io (main file `app.py`).
   Visitors can enter their own key. If you add yours under *Secrets*, everyone uses your quota.
4. Record the video (`VIDEO_SCRIPT.md`) and upload it to YouTube.
5. Put the three URLs in `links.json`, run `python tools/build_report.py` again, and redeploy.
   The video button then appears on the app's home page and the links on page 1 of the PDF.
6. Read the report and edit it so it matches what you saw and did.

## Test
```bash
python -m pytest -q
```

## Files
`app.py` interface · `coach.py` prompts, API, checks, scoring · `i18n.py` Chinese/English text ·
`samples.py` fictional sample data · `tools/` screenshots and report · `tests/`
