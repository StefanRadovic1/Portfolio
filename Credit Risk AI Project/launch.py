import os,sys,time,subprocess
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parent
env=dict(os.environ)
env["CREDIT_RISK_API"]="http://127.0.0.1:8000"
# Avoid attaching to unrelated programs if ports are occupied.
import socket
for port in (8000,8501):
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1",port))==0:
            raise SystemExit(f"Port {port} is already in use. Close the previous application and retry.")
backend=subprocess.Popen([sys.executable,"-m","uvicorn","api:app","--host","127.0.0.1","--port","8000"],cwd=ROOT,env=env)
try:
    for _ in range(100):
        if backend.poll() is not None:raise RuntimeError("FastAPI stopped unexpectedly.")
        try:
            if httpx.get(env["CREDIT_RISK_API"]+"/health",timeout=.5,trust_env=False).is_success:break
        except httpx.HTTPError:pass
        time.sleep(.3)
    else:raise RuntimeError("FastAPI failed to start.")
    subprocess.run([sys.executable,"-m","streamlit","run","app.py","--server.port","8501"],cwd=ROOT,env=env,check=True)
finally:
    backend.terminate()
    try:backend.wait(timeout=5)
    except subprocess.TimeoutExpired:backend.kill()
