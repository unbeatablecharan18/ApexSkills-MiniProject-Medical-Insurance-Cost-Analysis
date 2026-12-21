"""Open the browser only after this local application has started."""
import socket, threading, time, urllib.request, webbrowser
import uvicorn

def open_when_ready():
    for _ in range(100):
        try:
            with urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=1) as response:
                if response.status==200:
                    webbrowser.open('http://127.0.0.1:8000')
                    return
        except OSError:time.sleep(.2)

if __name__=='__main__':
    with socket.socket() as s:
        try:s.bind(('127.0.0.1',8000))
        except OSError:raise SystemExit('Port 8000 is in use. Stop the previous local server and launch again.')
    threading.Thread(target=open_when_ready,daemon=True).start()
    uvicorn.run('insuralens.api:app',host='127.0.0.1',port=8000)
