const displayName = sessionStorage.getItem("displayName");

if (!displayName) {
    window.location.href = "./";
}

const dashboardScreen = document.querySelector("#dashboardScreen");
const callScreen = document.querySelector("#callScreen");
const userName = document.querySelector("#userName");
const statusText = document.querySelector("#status");
const callStatus = document.querySelector("#callStatus");
const callTitle = document.querySelector("#callTitle");
const contactButtons = document.querySelectorAll(".contact-button");
const backButton = document.querySelector("#backButton");
const remoteVideo = document.querySelector("#remoteVideo");
const localPreview = document.querySelector("#localPreview");
const hostCameraButton = document.querySelector("#hostCameraButton");
const hostMicButton = document.querySelector("#hostMicButton");
const logoutButton = document.querySelector("#logoutButton");

let socket = null;
let pc = null;
let previewStream = new MediaStream();
let hasCamera = false;
let hasMic = false;

userName.textContent = displayName;
startConnection();

function startConnection() {
    socket = new WebSocket(`ws://${location.host}/ws`);
    resetPeerConnection();

    socket.onopen = () => {
        socket.send("host");
        statusText.textContent = "Connected as host";
    };

    socket.onmessage = async (msg) => {
        const data = JSON.parse(msg.data);
        console.log("FROM CLIENT:", data);

        if (data.type === "offer") {
            openCallScreen("Nearby Client");
            await pc.setRemoteDescription(data.offer);

            const answer = await pc.createAnswer();
            await pc.setLocalDescription(answer);

            socket.send(JSON.stringify({
                type: "answer",
                answer
            }));

            callStatus.textContent = "Answer sent to client";
        }

        if (data.type === "candidate") {
            await pc.addIceCandidate(data.candidate);
        }

        if (data.type === "hangup") {
            remoteVideo.srcObject = null;
            callStatus.textContent = "Client closed the call";
            resetPeerConnection();
        }
    };
}

function resetPeerConnection() {
    if (pc) {
        pc.close();
    }

    pc = new RTCPeerConnection({
        iceServers: [{ urls: "stun:stun.l.google.com:19302" }]
    });

    pc.onicecandidate = (event) => {
        if (event.candidate) {
            socket.send(JSON.stringify({
                type: "candidate",
                candidate: event.candidate
            }));
        }
    };

    pc.ontrack = (event) => {
        remoteVideo.srcObject = event.streams[0];
        callStatus.textContent = "Receiving client stream";
    };
}

function openCallScreen(contactName) {
    callTitle.textContent = `Call with ${contactName}`;
    dashboardScreen.classList.add("hidden");
    callScreen.classList.remove("hidden");
}

contactButtons.forEach((button) => {
    button.addEventListener("click", () => {
        openCallScreen(button.dataset.contact);
    });
});

backButton.addEventListener("click", () => {
    callScreen.classList.add("hidden");
    dashboardScreen.classList.remove("hidden");
});

logoutButton.addEventListener("click", () => {
    sessionStorage.removeItem("displayName");
    window.location.href = "index.html";
});

async function addPreviewTrack(kind) {
    const constraints = kind === "video"
        ? { video: true, audio: false }
        : { video: false, audio: true };

    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    const track = stream.getTracks()[0];

    previewStream.addTrack(track);
    localPreview.srcObject = previewStream;
}

hostCameraButton.addEventListener("click", async () => {
    if (hasCamera) {
        return;
    }

    await addPreviewTrack("video");
    hasCamera = true;
    hostCameraButton.disabled = true;
});

hostMicButton.addEventListener("click", async () => {
    if (hasMic) {
        return;
    }

    await addPreviewTrack("audio");
    hasMic = true;
    hostMicButton.disabled = true;
});
