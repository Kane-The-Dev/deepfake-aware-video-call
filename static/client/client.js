const displayName = sessionStorage.getItem("displayName");

if (!displayName) {
    window.location.href = "./";
}

async function requestMediaAccess(constraints) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        prompt(
            "Media devices are blocked in insecure HTTP LAN contexts.\n\n" +
            "To allow access, copy the URL below, paste it in a new tab, add '" + window.location.origin + "' to the list, enable it, and relaunch Chrome:",
            "chrome://flags/#unsafely-treat-insecure-origin-as-secure"
        );
        throw new Error("InsecureContextError");
    }

    try {
        return await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
        if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
            alert("Permission to access " + (constraints.video ? "camera" : "microphone") + " was denied.\n\nPlease click the lock icon (site settings) in your browser address bar to allow access and try again.");
        } else {
            alert("Error accessing " + (constraints.video ? "camera" : "microphone") + ": " + err.message);
        }
        throw err;
    }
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

// Video loop controls
const loopVideo = document.querySelector("#loopVideo");
const uploadVideoButton = document.querySelector("#uploadVideoButton");
const openDeepLiveCamButton = document.querySelector("#openDeepLiveCamButton");
const videoUploadInput = document.querySelector("#videoUploadInput");
const modeToggleButton = document.querySelector("#modeToggleButton");
const videoStatusText = document.querySelector("#videoStatusText");
const deepLiveCamStatusText = document.querySelector("#deepLiveCamStatusText");

let socket = null;
let pc = null;
let localStream = new MediaStream();
let hasCamera = false;
let hasMic = false;
let isConnected = false;

let clientSamplesSent = 0;
const rttSamples = []; // Array to store { timestamp: number, rtt: number }

// Streaming mode state
let currentMode = "camera"; // "camera" or "video"
let cachedVideoUrl = null;

let localVideoTrack = null;
let localAudioTrack = null;
let videoSender = null;
let audioSender = null;

// Deep-Live-Cam state & elements
let isDeepLiveCamActive = false;
let isProcessingLoopRunning = false;
let inFlightFrame = false;
let lastFrameSentTime = 0;
let lastProcessedImg = null;
let dlcStatusResetTimer = null;

// Dedicated WebSocket used exclusively for talking to the DeepLiveCam wrapper
// process running on the Client PC. This traffic never goes through FastAPI.
let dlcSocket = null;
const DLC_WS_PORT = 9000;
const DLC_WS_URL = `ws://127.0.0.1:${DLC_WS_PORT}`;
const DLC_CONNECT_TIMEOUT_MS = 30000;
const DEFAULT_DLC_BUTTON_TEXT = "Connect to DeepLiveCam";

const rawVideoElement = document.createElement("video");
rawVideoElement.muted = true;
rawVideoElement.playsInline = true;
rawVideoElement.autoplay = true;
rawVideoElement.style.display = "none";
document.body.appendChild(rawVideoElement);

const processingCanvas = document.createElement("canvas");
const processingCtx = processingCanvas.getContext("2d");

const processedCanvas = document.createElement("canvas");
const processedCtx = processedCanvas.getContext("2d");

// Web Worker used as a background-safe interval timer for the Deep-Live-Cam
// processing loop. Unlike requestAnimationFrame or setTimeout on the main
// thread, Worker timers are NOT throttled when the tab is hidden, so the
// loop keeps running at ~30 fps even when the user switches to the host tab.
const _dlcWorkerSrc = `
let _iv = null;
onmessage = function(e) {
    if (e.data === 'start') {
        if (!_iv) _iv = setInterval(function() { postMessage('tick'); }, 33);
    } else if (e.data === 'stop') {
        clearInterval(_iv);
        _iv = null;
    }
};
`;
const dlcTimerWorker = new Worker(
    URL.createObjectURL(new Blob([_dlcWorkerSrc], { type: 'application/javascript' }))
);
dlcTimerWorker.onmessage = function() {
    if (isProcessingLoopRunning) processingLoop();
};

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
        console.log("FROM HOST/SERVER:", data);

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

function setDeepLiveCamIndicator(text, state = "idle") {
    if (dlcStatusResetTimer) {
        clearTimeout(dlcStatusResetTimer);
        dlcStatusResetTimer = null;
    }

    if (!deepLiveCamStatusText) return;

    deepLiveCamStatusText.textContent = text;
    deepLiveCamStatusText.classList.remove("connected", "error", "connecting");
    if (state !== "idle") {
        deepLiveCamStatusText.classList.add(state);
    }
}

function resetDeepLiveCamIndicatorSoon() {
    if (dlcStatusResetTimer) {
        clearTimeout(dlcStatusResetTimer);
    }

    dlcStatusResetTimer = setTimeout(() => {
        if (!isDeepLiveCamActive) {
            if (openDeepLiveCamButton) {
                openDeepLiveCamButton.textContent = DEFAULT_DLC_BUTTON_TEXT;
            }
            setDeepLiveCamIndicator("Not connected");
        }
    }, 5000);
}

// --- DeepLiveCam WebSocket connection ---
// run_deeplivecam_wrapper.py must already be running on the Client PC. Once
// connected, frames go browser -> wrapper websocket -> browser.

function connectDlcSocket() {
    return new Promise((resolve, reject) => {
        if (dlcSocket && (dlcSocket.readyState === WebSocket.OPEN || dlcSocket.readyState === WebSocket.CONNECTING)) {
            resolve();
            return;
        }

        dlcSocket = new WebSocket(DLC_WS_URL);
        let settled = false;

        const settleResolve = () => {
            if (!settled) {
                settled = true;
                resolve();
            }
        };

        const settleReject = (err) => {
            if (!settled) {
                settled = true;
                reject(err);
            }
        };

        dlcSocket.onopen = async () => {
            isDeepLiveCamActive = true;
            console.log("Deep-Live-Cam wrapper connected");
            if (openDeepLiveCamButton) {
                openDeepLiveCamButton.disabled = false;
                openDeepLiveCamButton.textContent = "Disconnect DeepLiveCam";
                openDeepLiveCamButton.classList.add("dlc-active");
            }
            setDeepLiveCamIndicator("Connected to DeepLiveCam", "connected");
            statusText.textContent = "DeepLiveCam connected";
            if (hasCamera) {
                await transitionCameraTrack();
            }
            settleResolve();
        };

        dlcSocket.onmessage = (msg) => {
            let data;
            try {
                data = JSON.parse(msg.data);
            } catch (err) {
                return;
            }

            if (data.type === "processed-frame") {
                const now = Date.now();
                if (data.frameId) {
                    const rtt = now - Number(data.frameId);
                    rttSamples.push({ timestamp: now, rtt });

                    // Keep only samples from the last 30 seconds
                    const limit = now - 30000;
                    while (rttSamples.length > 0 && rttSamples[0].timestamp < limit) {
                        rttSamples.shift();
                    }

                    // Calculate average RTT in the last 30 seconds
                    const sum = rttSamples.reduce((acc, s) => acc + s.rtt, 0);
                    const avg = rttSamples.length > 0 ? sum / rttSamples.length : 0;

                    if (lastRoundTripMs) {
                        lastRoundTripMs.textContent = `${rtt.toFixed(2)} ms`;
                    }
                    if (roundTripAverage) {
                        roundTripAverage.textContent = `${avg.toFixed(2)} ms`;
                    }
                }

                if (isDeepLiveCamActive && isProcessingLoopRunning) {
                    const img = new Image();
                    img.onload = () => {
                        lastProcessedImg = img;
                        inFlightFrame = false;
                    };
                    img.src = data.image;
                }
            }
        };

        dlcSocket.onerror = (err) => {
            console.error("Deep-Live-Cam wrapper connection error:", err);
            settleReject(err);
        };

        dlcSocket.onclose = async () => {
            const wasActive = isDeepLiveCamActive;
            isDeepLiveCamActive = false;
            dlcSocket = null;
            if (openDeepLiveCamButton) {
                openDeepLiveCamButton.disabled = false;
                openDeepLiveCamButton.textContent = DEFAULT_DLC_BUTTON_TEXT;
                openDeepLiveCamButton.classList.remove("dlc-active");
            }
            setDeepLiveCamIndicator("Not connected");
            statusText.textContent = "DeepLiveCam disconnected";
            if (wasActive && hasCamera) {
                await transitionCameraTrack();
            }
            if (!settled) {
                settleReject(new Error("Deep-Live-Cam websocket closed before connecting"));
            }
        };
    });
}

function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

async function connectDlcSocketWithRetry(timeoutMs = DLC_CONNECT_TIMEOUT_MS) {
    const startedAt = Date.now();
    let lastError = null;

    while (Date.now() - startedAt < timeoutMs) {
        try {
            await connectDlcSocket();
            return;
        } catch (err) {
            lastError = err;
            if (dlcSocket) {
                dlcSocket.onclose = null;
                dlcSocket.onerror = null;
                try { dlcSocket.close(); } catch (closeErr) { /* ignore */ }
                dlcSocket = null;
            }
            await delay(1000);
        }
    }

    throw lastError || new Error("Timed out connecting to Deep-Live-Cam");
}

async function connectDeepLiveCam() {
    if (!openDeepLiveCamButton) return;

    openDeepLiveCamButton.disabled = true;
    openDeepLiveCamButton.textContent = "Connecting...";
    setDeepLiveCamIndicator("Connecting...", "connecting");
    statusText.textContent = "Connecting to local Deep-Live-Cam...";

    try {
        await connectDlcSocketWithRetry();
    } catch (err) {
        console.error("Error connecting to Deep-Live-Cam:", err);
        isDeepLiveCamActive = false;
        openDeepLiveCamButton.disabled = false;
        openDeepLiveCamButton.textContent = "Unable to connect";
        openDeepLiveCamButton.classList.remove("dlc-active");
        setDeepLiveCamIndicator("Unable to connect", "error");
        resetDeepLiveCamIndicatorSoon();
        statusText.textContent = "Start run_deeplivecam_wrapper.py on this PC, then try again";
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
    clientSamplesSent = 0;
    rttSamples.length = 0;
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

// --- Streaming mode helper functions ---
function updateCameraButtonText() {
    cameraButton.textContent = hasCamera ? "Camera: On" : "Camera: Off";
    cameraButton.classList.toggle("btn-active", hasCamera);
}

async function acquireVideoTrack() {
    if (currentMode === "video") {
        if (!cachedVideoUrl) {
            throw new Error("No video file uploaded");
        }
        loopVideo.src = cachedVideoUrl;
        await loopVideo.play();
        const loopStream = (loopVideo.captureStream ? loopVideo.captureStream() : loopVideo.mozCaptureStream());
        let track = loopStream.getVideoTracks()[0];
        if (!track) {
            track = await new Promise((resolve) => {
                const checkTrack = () => {
                    const t = loopStream.getVideoTracks()[0];
                    if (t) {
                        resolve(t);
                    } else {
                        setTimeout(checkTrack, 50);
                    }
                };
                checkTrack();
            });
        }
        return track;
    } else {
        const stream = await requestMediaAccess({ video: true, audio: false });
        return stream.getVideoTracks()[0];
    }
}

function startProcessingLoop() {
    if (isProcessingLoopRunning) return;
    lastProcessedImg = null;
    inFlightFrame = false;
    isProcessingLoopRunning = true;
    dlcTimerWorker.postMessage('start');
}

function stopProcessingLoop() {
    isProcessingLoopRunning = false;
    inFlightFrame = false;
    lastProcessedImg = null;
    dlcTimerWorker.postMessage('stop');
}

function processingLoop() {
    if (!isProcessingLoopRunning || !isDeepLiveCamActive || !hasCamera) {
        stopProcessingLoop();
        return;
    }

    let sourceEl = (currentMode === "video") ? loopVideo : rawVideoElement;

    if (sourceEl.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && !sourceEl.paused) {
        // 1. Draw to processedCanvas
        if (lastProcessedImg) {
            processedCanvas.width = lastProcessedImg.width;
            processedCanvas.height = lastProcessedImg.height;
            processedCtx.drawImage(lastProcessedImg, 0, 0);
        } else {
            // Fallback before first processed frame is received
            const width = 640;
            const scale = width / sourceEl.videoWidth;
            processedCanvas.width = width;
            processedCanvas.height = sourceEl.videoHeight * scale;
            processedCtx.drawImage(sourceEl, 0, 0, processedCanvas.width, processedCanvas.height);
        }

        // 2. Check if we should send a new frame (with 1 second timeout)
        if (inFlightFrame && (Date.now() - lastFrameSentTime > 1000)) {
            console.warn("Deep-Live-Cam frame processing timeout, resetting inFlightFrame");
            inFlightFrame = false;
        }

        if (!inFlightFrame) {
            const width = 640;
            const scale = width / sourceEl.videoWidth;
            processingCanvas.width = width;
            processingCanvas.height = sourceEl.videoHeight * scale;
            processingCtx.drawImage(sourceEl, 0, 0, processingCanvas.width, processingCanvas.height);

            processingCanvas.toBlob((blob) => {
                if (!blob || !isProcessingLoopRunning || inFlightFrame) {
                    return;
                }

                const reader = new FileReader();
                reader.onloadend = () => {
                    if (dlcSocket && dlcSocket.readyState === WebSocket.OPEN && isDeepLiveCamActive && isProcessingLoopRunning && !inFlightFrame) {
                        inFlightFrame = true;
                        lastFrameSentTime = Date.now();
                        clientSamplesSent += 1;
                        if (samplesSent) {
                            samplesSent.textContent = clientSamplesSent;
                        }
                        dlcSocket.send(JSON.stringify({
                            type: "process-frame",
                            frameId: Date.now().toString(),
                            image: reader.result
                        }));
                    }
                };
                reader.readAsDataURL(blob);
            }, "image/jpeg", 0.75);
        }
    }
}

async function transitionCameraTrack() {
    stopProcessingLoop();

    const oldVideoTrack = localVideoTrack;
    const oldRawStream = rawVideoElement.srcObject;

    try {
        let newTrack = null;
        if (isDeepLiveCamActive) {
            let rawTrack;
            if (currentMode === "video") {
                if (!cachedVideoUrl) {
                    throw new Error("No video file uploaded");
                }
                loopVideo.src = cachedVideoUrl;
                await loopVideo.play();
                const loopStream = (loopVideo.captureStream ? loopVideo.captureStream() : loopVideo.mozCaptureStream());
                rawTrack = loopStream.getVideoTracks()[0];
            } else {
                const stream = await requestMediaAccess({ video: true, audio: false });
                rawTrack = stream.getVideoTracks()[0];
                rawVideoElement.srcObject = new MediaStream([rawTrack]);
                await rawVideoElement.play();
            }

            processedCanvas.width = 640;
            processedCanvas.height = 480;

            startProcessingLoop();

            const processedStream = processedCanvas.captureStream(30);
            newTrack = processedStream.getVideoTracks()[0];
        } else {
            if (currentMode === "video") {
                if (!cachedVideoUrl) {
                    throw new Error("No video file uploaded");
                }
                loopVideo.src = cachedVideoUrl;
                await loopVideo.play();
                const loopStream = (loopVideo.captureStream ? loopVideo.captureStream() : loopVideo.mozCaptureStream());
                newTrack = loopStream.getVideoTracks()[0];
            } else {
                const stream = await requestMediaAccess({ video: true, audio: false });
                newTrack = stream.getVideoTracks()[0];
            }
        }

        if (oldVideoTrack) {
            localStream.removeTrack(oldVideoTrack);
        }
        localVideoTrack = newTrack;
        localStream.addTrack(localVideoTrack);
        localVideo.srcObject = localStream;

        if (videoSender) {
            await videoSender.replaceTrack(localVideoTrack);
        } else if (isConnected) {
            videoSender = pc.addTrack(localVideoTrack, localStream);
            await sendOffer();
        }

        if (oldVideoTrack) {
            oldVideoTrack.stop();
        }
        if (oldRawStream) {
            oldRawStream.getTracks().forEach(t => t.stop());
        }
    } catch (err) {
        console.error("Error transitioning camera track:", err);
    }
}

function stopActiveVideoTrack() {
    if (localVideoTrack) {
        localVideoTrack.stop();
        localStream.removeTrack(localVideoTrack);
        localVideoTrack = null;
    }
    if (rawVideoElement.srcObject) {
        rawVideoElement.srcObject.getTracks().forEach(t => t.stop());
        rawVideoElement.srcObject = null;
    }
    loopVideo.pause();
}

// --- Stop all local media ---

function stopLocalMedia() {
    stopActiveVideoTrack();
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

    updateCameraButtonText();
    micButton.textContent = "Mic: Off";
    micButton.classList.remove("btn-active");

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

    connectButton.classList.remove("hidden");
    connectButton.disabled = false;
    closeCallButton.classList.add("hidden");
    closeCallButton.disabled = true;
    statusText.textContent = "Call closed";

    startConnection();
}

// --- Camera/Video source toggle ---

cameraButton.addEventListener("click", async () => {
    if (hasCamera) {
        // Turn OFF video source
        stopActiveVideoTrack();
        stopProcessingLoop();

        // If connected, replace the track on the sender with null
        if (videoSender) {
            try { await videoSender.replaceTrack(null); } catch (e) { /* ignore */ }
        }

        if (isConnected && socket && socket.readyState === WebSocket.OPEN) {
            socket.send(JSON.stringify({ type: "camera-off" }));
        }

        hasCamera = false;
        updateCameraButtonText();
        showAvatar();
        statusText.textContent = currentMode === "video" ? "Video stream stopped" : "Camera turned off";
    } else {
        // Turn ON video source
        try {
            hasCamera = true;
            await transitionCameraTrack();

            if (isConnected && socket && socket.readyState === WebSocket.OPEN) {
                socket.send(JSON.stringify({ type: "camera-on" }));
            }

            updateCameraButtonText();
            hideAvatar();
            statusText.textContent = currentMode === "video" ? "Streaming video loop" : "Camera is ready";
        } catch (err) {
            console.error("Error starting video source:", err);
            hasCamera = false;
            statusText.textContent = currentMode === "video" ? "Failed to start video stream" : "Failed to access camera";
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
        micButton.textContent = "Mic: Off";
        micButton.classList.remove("btn-active");
        statusText.textContent = "Microphone turned off";
        updateMuteIndicator(true);
    } else {
        // Turn ON mic
        try {
            const stream = await requestMediaAccess({ video: false, audio: true });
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
            micButton.textContent = "Mic: On";
            micButton.classList.add("btn-active");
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
    connectButton.classList.add("hidden");
    connectButton.disabled = true;
    closeCallButton.classList.remove("hidden");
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

// --- Open/Close Deep-Live-Cam ---
if (openDeepLiveCamButton) {
    openDeepLiveCamButton.addEventListener("click", async () => {
        openDeepLiveCamButton.disabled = true;

        if (isDeepLiveCamActive) {
            openDeepLiveCamButton.textContent = "Stopping...";
            if (dlcSocket) {
                dlcSocket.close();
            }
        } else {
            await connectDeepLiveCam();
        }
    });
}

// --- Video Upload Handling ---
uploadVideoButton.addEventListener("click", () => {
    videoUploadInput.click();
});

videoUploadInput.addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    // Cache the video file in memory (Object URL)
    if (cachedVideoUrl) {
        URL.revokeObjectURL(cachedVideoUrl);
    }
    cachedVideoUrl = URL.createObjectURL(file);
    loopVideo.src = cachedVideoUrl;
    loopVideo.load();

    // Enable the mode toggle button
    modeToggleButton.disabled = false;
    videoStatusText.textContent = `Video cached: ${file.name}`;

    // If the user is currently in video mode AND streaming, update the track instantly
    if (currentMode === "video" && hasCamera) {
        try {
            await transitionCameraTrack();
            statusText.textContent = "Streaming new video loop";
        } catch (err) {
            console.error("Error updating looping video:", err);
            statusText.textContent = "Failed to update video stream";
        }
    }
});

// --- Mode Toggle Handling ---
modeToggleButton.addEventListener("click", async () => {
    if (currentMode === "camera") {
        // Switch to Video mode
        currentMode = "video";
        modeToggleButton.textContent = "Mode: Video";
        modeToggleButton.classList.add("video-mode");
        updateCameraButtonText();

        if (hasCamera) {
            try {
                await transitionCameraTrack();
                statusText.textContent = "Switched to video loop stream";
            } catch (err) {
                console.error("Error swapping to video track:", err);
                statusText.textContent = "Failed to load video stream";
            }
        }
    } else {
        // Switch to Camera mode
        currentMode = "camera";
        modeToggleButton.textContent = "Mode: Camera";
        modeToggleButton.classList.remove("video-mode");
        updateCameraButtonText();

        if (hasCamera) {
            try {
                await transitionCameraTrack();
                statusText.textContent = "Switched to webcam stream";
            } catch (err) {
                console.error("Error swapping to webcam track:", err);
                statusText.textContent = "Failed to access camera";

                // If camera start fails, toggle camera state off
                hasCamera = false;
                updateCameraButtonText();
                showAvatar();
                if (videoSender) {
                    try { await videoSender.replaceTrack(null); } catch (e) { }
                }
                if (isConnected && socket && socket.readyState === WebSocket.OPEN) {
                    socket.send(JSON.stringify({ type: "camera-off" }));
                }
            }
        }
    }
});
