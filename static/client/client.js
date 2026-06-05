const displayName = sessionStorage.getItem("displayName");

if (!displayName) {
    window.location.href = "./";
}

const userName = document.querySelector("#userName");
const statusText = document.querySelector("#status");
const localVideo = document.querySelector("#localVideo");
const cameraButton = document.querySelector("#cameraButton");
const micButton = document.querySelector("#micButton");
const connectButton = document.querySelector("#connectButton");
const closeCallButton = document.querySelector("#closeCallButton");
const logoutButton = document.querySelector("#logoutButton");

let socket = null;
let pc = null;
let localStream = new MediaStream();
let hasCamera = false;
let hasMic = false;
let isConnected = false;

userName.textContent = displayName;
startConnection();

function startConnection() {
    socket = new WebSocket(`ws://${location.host}/ws`);
    pc = new RTCPeerConnection({
        iceServers: [{ urls: "stun:stun.l.google.com:19302" }]
    });

    socket.onopen = () => {
        socket.send("sender");
        statusText.textContent = "Connected as client";
    };

    socket.onmessage = async (msg) => {
        const data = JSON.parse(msg.data);
        console.log("FROM HOST:", data);

        if (data.type === "answer") {
            await pc.setRemoteDescription(data.answer);
            statusText.textContent = "Connected to host";
        }

        if (data.type === "candidate") {
            await pc.addIceCandidate(data.candidate);
        }
    };

    pc.onicecandidate = (event) => {
        if (event.candidate) {
            socket.send(JSON.stringify({
                type: "candidate",
                candidate: event.candidate
            }));
        }
    };
}

async function addLocalTrack(kind) {
    const constraints = kind === "video"
        ? { video: true, audio: false }
        : { video: false, audio: true };

    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    const track = stream.getTracks()[0];

    localStream.addTrack(track);
    localVideo.srcObject = localStream;
    pc.addTrack(track, localStream);

    connectButton.disabled = false;
}

function stopLocalMedia() {
    localStream.getTracks().forEach((track) => track.stop());
    localStream = new MediaStream();
    localVideo.srcObject = null;
}

function closeCall() {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: "hangup" }));
        socket.close();
    }

    if (pc) {
        pc.close();
    }

    stopLocalMedia();

    hasCamera = false;
    hasMic = false;
    isConnected = false;

    cameraButton.disabled = false;
    micButton.disabled = false;
    connectButton.disabled = true;
    closeCallButton.disabled = true;
    statusText.textContent = "Call closed";

    startConnection();
}

cameraButton.addEventListener("click", async () => {
    if (hasCamera || isConnected) {
        return;
    }

    await addLocalTrack("video");
    hasCamera = true;
    cameraButton.disabled = true;
    statusText.textContent = "Camera is ready";
});

micButton.addEventListener("click", async () => {
    if (hasMic || isConnected) {
        return;
    }

    await addLocalTrack("audio");
    hasMic = true;
    micButton.disabled = true;
    statusText.textContent = "Microphone is ready";
});

connectButton.addEventListener("click", async () => {
    if (isConnected) {
        return;
    }

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);

    socket.send(JSON.stringify({
        type: "offer",
        offer
    }));

    isConnected = true;
    connectButton.disabled = true;
    cameraButton.disabled = true;
    micButton.disabled = true;
    closeCallButton.disabled = false;
    statusText.textContent = "Looking for nearby host";
});

closeCallButton.addEventListener("click", closeCall);

logoutButton.addEventListener("click", () => {
    sessionStorage.removeItem("displayName");
    window.location.href = "index.html";
});
