from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

app = FastAPI()

sender: WebSocket | None = None
host: WebSocket | None = None


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    global sender, host

    await ws.accept()
    role = await ws.receive_text()

    if role == "sender":
        sender = ws
        print("Sender connected")
    elif role == "host":
        host = ws
        print("Host connected")
    else:
        await ws.close(code=1008)
        return

    try:
        while True:
            msg = await ws.receive_text()

            if ws == sender and host:
                await host.send_text(msg)
            elif ws == host and sender:
                await sender.send_text(msg)
    except WebSocketDisconnect:
        if ws == sender:
            sender = None
            print("Sender disconnected")
        elif ws == host:
            host = None
            print("Host disconnected")


app.mount("/", StaticFiles(directory="static", html=True), name="static")
