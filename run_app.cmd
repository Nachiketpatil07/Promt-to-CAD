@echo off
rem Start the Prompt to CAD demo (needs Ollama running for the default LLM).
cd /d "%~dp0"
"%USERPROFILE%\venvs\prompt2cad\Scripts\streamlit.exe" run app.py --server.port 8501 --browser.gatherUsageStats false %*
