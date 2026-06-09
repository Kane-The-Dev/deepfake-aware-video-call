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
const clientAvatarPlaceholder = document.querySelector("#clientAvatarPlaceholder");
const clientAvatarChar = document.querySelector("#clientAvatarChar");
const clientAvatarNameEl = document.querySelector("#clientAvatarName");
const roundTripAverage = document.querySelector("#roundTripAverage");
const lastRoundTripMs = document.querySelector("#lastRoundTripMs");
const samplesSent = document.querySelector("#samplesSent");

let socket = null;
let pc = null;
let localStream = new MediaStream();
let hasCamera = false;
let hasMic = false;
let isConnected = false;

let localVideoTrack = null;
let localAudioTrack = null;
let videoSender = null;
let audioSender = null;

// Initialize avatar with client name
if (clientAvatarChar) {
    clientAvatarChar.textContent = displayName ? displayName.charAt(0).toUpperCase() : "C";
}
if (clientAvatarNameEl) {
    clientAvatarNameEl.textContent = displayName || "Client";
}

userName.textContent = displayName;
startConnection();

// --- WebSocket + WebRTC setup ---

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

        if (data.type === "hangup") {
            closeCall();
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

// --- Helper: send a new offer to the host (used for renegotiation) ---

async function sendOffer() {
    try {
        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);
        socket.send(JSON.stringify({ type: "offer", offer }));
    } catch (err) {
        console.error("Error creating/sending offer:", err);
    }
}

// --- UI helpers ---

function showAvatar() {
    localVideo.classList.add("hidden");
    if (clientAvatarPlaceholder) clientAvatarPlaceholder.classList.remove("hidden");
}

function hideAvatar() {
    if (clientAvatarPlaceholder) clientAvatarPlaceholder.classList.add("hidden");
    localVideo.classList.remove("hidden");
}

function resetFrameMetrics() {
    if (roundTripAverage) {
        roundTripAverage.textContent = "0.00 ms";
    }
    if (lastRoundTripMs) {
        lastRoundTripMs.textContent = "0.00 ms";
    }
    if (samplesSent) {
        samplesSent.textContent = "0";
    }
}

// --- Stop all local media ---

function stopLocalMedia() {
    if (localVideoTrack) {
        localVideoTrack.stop();
        localVideoTrack = null;
    }
    if (localAudioTrack) {
        localAudioTrack.stop();
        localAudioTrack = null;
    }
    localStream = new MediaStream();
    localVideo.srcObject = null;
    videoSender = null;
    audioSender = null;

    hasCamera = false;
    hasMic = false;

    cameraButton.textContent = "Turn On Camera";
    micButton.textContent = "Turn On Mic";

    showAvatar();
    updateMuteIndicator(true);
}

// --- Close call ---

function closeCall() {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: "hangup" }));
        socket.close();
    }

    if (pc) {
        pc.close();
    }

    stopLocalMedia();
    resetFrameMetrics();
    isConnected = false;

    connectButton.disabled = false;
    closeCallButton.disabled = true;
    statusText.textContent = "Call closed";

    startConnection();
}

// --- Camera toggle ---

cameraButton.addEventListener("click", async () => {
    if (hasCamera) {
        // Turn OFF camera
        if (localVideoTrack) {
            localVideoTrack.stop();
            localStream.removeTrack(localVideoTrack);
            localVideoTrack = null;
        }
        // If connected, replace the track on the sender with null
        if (videoSender) {
            try { await videoSender.replaceTrack(null); } catch (e) { /* ignore */ }
        }

        if (isConnected && socket && socket.readyState === WebSocket.OPEN) {
            socket.send(JSON.stringify({ type: "camera-off" }));
        }

        hasCamera = false;
        cameraButton.textContent = "Turn On Camera";
        showAvatar();
        statusText.textContent = "Camera turned off";
    } else {
        // Turn ON camera
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
            localVideoTrack = stream.getVideoTracks()[0];
            localStream.addTrack(localVideoTrack);
            localVideo.srcObject = localStream;

            // If we already have a sender, just swap the track in (no renegotiation)
            if (videoSender) {
                await videoSender.replaceTrack(localVideoTrack);
            } else if (isConnected) {
                // First time adding video mid-call — need to add track and renegotiate
                videoSender = pc.addTrack(localVideoTrack, localStream);
                await sendOffer();
            }

            if (isConnected && socket && socket.readyState === WebSocket.OPEN) {
                socket.send(JSON.stringify({ type: "camera-on" }));
            }

            hasCamera = true;
            cameraButton.textContent = "Turn Off Camera";
            hideAvatar();
            statusText.textContent = "Camera is ready";
        } catch (err) {
            console.error("Error starting camera:", err);
            statusText.textContent = "Failed to access camera";
        }
    }
});

// --- Mic toggle ---

const muteIndicator = document.querySelector("#muteIndicator");

function updateMuteIndicator(isMuted) {
    if (muteIndicator) {
        if (isMuted) {
            muteIndicator.classList.add("muted");
        } else {
            muteIndicator.classList.remove("muted");
        }
    }
}

micButton.addEventListener("click", async () => {
    if (hasMic) {
        // Turn OFF mic
        if (localAudioTrack) {
            localAudioTrack.stop();
            localStream.removeTrack(localAudioTrack);
            localAudioTrack = null;
        }
        if (audioSender) {
            try { await audioSender.replaceTrack(null); } catch (e) { /* ignore */ }
        }

        if (isConnected && socket && socket.readyState === WebSocket.OPEN) {
            socket.send(JSON.stringify({ type: "mic-off" }));
        }

        hasMic = false;
        micButton.textContent = "Turn On Mic";
        statusText.textContent = "Microphone turned off";
        updateMuteIndicator(true);
    } else {
        // Turn ON mic
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ video: false, audio: true });
            localAudioTrack = stream.getAudioTracks()[0];
            localStream.addTrack(localAudioTrack);

            if (audioSender) {
                await audioSender.replaceTrack(localAudioTrack);
            } else if (isConnected) {
                audioSender = pc.addTrack(localAudioTrack, localStream);
                await sendOffer();
            }

            if (isConnected && socket && socket.readyState === WebSocket.OPEN) {
                socket.send(JSON.stringify({ type: "mic-on" }));
            }

            hasMic = true;
            micButton.textContent = "Turn Off Mic";
            statusText.textContent = "Microphone is ready";
            updateMuteIndicator(false);
        } catch (err) {
            console.error("Error starting mic:", err);
            statusText.textContent = "Failed to access microphone";
        }
    }
});

// --- Connect button ---

connectButton.addEventListener("click", async () => {
    if (isConnected) {
        return;
    }

    // Add whatever tracks we already have
    if (localVideoTrack) {
        videoSender = pc.addTrack(localVideoTrack, localStream);
    }
    if (localAudioTrack) {
        audioSender = pc.addTrack(localAudioTrack, localStream);
    }

    await sendOffer();

    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: hasCamera ? "camera-on" : "camera-off" }));
        socket.send(JSON.stringify({ type: hasMic ? "mic-on" : "mic-off" }));
    }

    isConnected = true;
    connectButton.disabled = true;
    closeCallButton.disabled = false;
    statusText.textContent = "Looking for nearby host";
});

// --- Close call button ---

closeCallButton.addEventListener("click", closeCall);

// --- Logout ---

logoutButton.addEventListener("click", () => {
    sessionStorage.removeItem("displayName");
    window.location.href = "index.html";
});