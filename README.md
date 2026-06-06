# Simple WebRTC Client and Host

This is a small LAN video-call demo.

The Client can turn on their camera and microphone, then connect to the Host. The Host can choose a fake contact to open the call screen, receive the Client stream, and optionally turn on their own camera and microphone for local preview only.

The Host camera and microphone are not sent back to the Client.

## Project Files

    project/
    |-- server.py
    |-- requirements.txt
    |-- README.md
    `-- static/
        |-- style.css
        |-- login.js
        |-- client/
        |   |-- index.html
        |   |-- app.html
        |   `-- client.js
        `-- host/
            |-- index.html
            |-- app.html
            `-- host.js

## 1. Install Requirements

Open a terminal in this project folder, then run:

    pip install -r requirements.txt

## 2. Start The Server

For local testing on one computer:

    python -m uvicorn server:app --host 127.0.0.1 --port 8000

For LAN testing with another device on the same Wi-Fi:

    python -m uvicorn server:app --host 0.0.0.0 --port 8000

Keep this terminal open while using the app.

## 3. Open The App

For local testing on one computer:

    http://127.0.0.1:8000/host/
    http://127.0.0.1:8000/client/

For LAN testing, replace 192.168.x.x with the server computer's local IP address:

    http://192.168.x.x:8000/host/
    http://192.168.x.x:8000/client/

Open the Host page first, then open the Client page.

## 4. Login

Both pages use the same simple login screen.

Use any name.

Use this password:

    12345679

After login, the page opens its app screen automatically.

## 5. Use The Host

1. Login on the Host page.
2. Click any fake contact.
3. The call screen opens.
4. Optional: click Turn On Camera or Turn On Mic for Host local preview.

The Host preview is local only. It is not sent to the Client.

## 6. Use The Client

1. Login on the Client page.
2. Click Turn On Camera and/or Turn On Mic.
3. Click Connect To Nearby Host.
4. The Host should receive the Client stream.
5. Click Close Call to stop the Client call.

## Stop The Server

Go back to the terminal and press:

    Ctrl + C

## Notes

Use 127.0.0.1 or localhost for same-computer testing because browsers allow camera access there.

For LAN testing, both devices must be on the same network. Some browsers may block camera access from a LAN IP unless HTTPS is used.
