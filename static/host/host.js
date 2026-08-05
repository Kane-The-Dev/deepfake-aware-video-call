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

const dashboardScreen = document.querySelector("#dashboardScreen");
const callScreen = document.querySelector("#callScreen");
const userName = document.querySelector("#userName");
const statusText = document.querySelector("#status");
const callStatus = document.querySelector("#callStatus");
const callTitle = document.querySelector("#callTitle");
const contactCards = document.querySelectorAll(".contact-card");
const contactSearch = document.querySelector("#contactSearch");
const backButton = document.querySelector("#backButton");
const numpadDisplay = document.querySelector("#numpadDisplay");
const dialKeys = document.querySelectorAll(".numpad button");
const backspaceBtn = document.querySelector("#backspaceButton");
const dialButton = document.querySelector("#dialButton");
const tabContacts = document.querySelector("#tabContacts");
const tabNumpad = document.querySelector("#tabNumpad");
const contactsView = document.querySelector("#contactsView");
const numpadView = document.querySelector("#numpadView");
const leftPanelTitle = document.querySelector("#leftPanelTitle");
const searchWrapper = document.querySelector("#searchWrapper");
const remoteVideo = document.querySelector("#remoteVideo");
const localPreview = document.querySelector("#localPreview");
const hostCameraButton = document.querySelector("#hostCameraButton");
const hostMicButton = document.querySelector("#hostMicButton");
const logoutButton = document.querySelector("#logoutButton");
const callingPanel = document.querySelector("#callingPanel");
const callingContactName = document.querySelector("#callingContactName");
const callingAvatar = document.querySelector("#callingAvatar");
const closeCallPanelButton = document.querySelector("#closeCallPanelButton");
const remoteAvatarPlaceholder = document.querySelector("#remoteAvatarPlaceholder");
const remoteAvatarChar = document.querySelector("#remoteAvatarChar");
const remoteAvatarName = document.querySelector("#remoteAvatarName");
const sampledFps = document.querySelector("#sampledFps");
const averageProcessMs = document.querySelector("#averageProcessMs");
const faceDetectionRate = document.querySelector("#faceDetectionRate");
const averageDeepfakeScore = document.querySelector("#averageDeepfakeScore");

let currentCallingContact = null;
let localVideoTrack = null;
let localAudioTrack = null;
const preprocessSamples = []; // { timestamp, processingMs, faceDetected }
const predictionSamples = []; // valid model predictions only: { timestamp, deepfakeScore }
const sampledFrameTimes = [];
let latestFaceConfidence = 0;
let latestFaceDetected = null;
let displayedFaceDetected = false; // debounced value actually shown in the UI
let noFaceSince = null; // timestamp when latestFaceDetected first became false
const NO_FACE_DEBOUNCE_MS = 250;
let deepfakeThreshold = 0.49;
let isClientCameraOn = false;

let socket = null;
let pc = null;
let previewStream = new MediaStream();
let hasCamera = false;
let hasMic = false;
let hostFrameSampler = null;
let hostFrameSequence = 0;
let hostFrameSampleInFlight = false;
const hostSamplingCanvas = document.createElement("canvas");
const hostSamplingContext = hostSamplingCanvas.getContext("2d");

function setMediaButtonIcon(button, isOn, type) {
    const icon = button.querySelector("img");
    const label = isOn ? `Turn off ${type}` : `Turn on ${type}`;
    const iconName = type === "camera"
        ? (isOn ? "Cam icon.png" : "Cam off icon.png")
        : (isOn ? "Mic icon.png" : "Mic off icon.png");

    button.classList.toggle("active", isOn);
    button.setAttribute("aria-label", label);
    icon.src = `../resources/${iconName}`;
}

userName.textContent = displayName;
const hostAvatarChar = document.querySelector("#hostAvatarChar");
const hostAvatarName = document.querySelector("#hostAvatarName");
if (hostAvatarChar && hostAvatarName) {
    hostAvatarChar.textContent = displayName ? displayName.charAt(0).toUpperCase() : "H";
    hostAvatarName.textContent = displayName;
}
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
            callingPanel.classList.add("hidden");
            openCallScreen(currentCallingContact || "Nearby Client");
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

        if (data.type === "frame-result") {
            const receivedAt = performance.now();
            const processingMs = Number(data.processingMs || 0);
            const faceDetected = !!data.faceDetected;
            const deepfakeScore = Number(data.deepfakeScore);

            // Only treat the score as a prediction when the backend actually
            // ran the model on a newly accepted sequence. A missing score must
            // not be converted to zero because zero would look like a valid
            // prediction for the real class.
            const hasValidPrediction =
                data.inferenceDue === true &&
                data.sequenceAccepted === true &&
                data.modelLoaded === true &&
                data.modelStatus === "loaded" &&
                Number.isFinite(deepfakeScore);

            if (faceDetected) {
                noFaceSince = null;
            } else if (noFaceSince === null) {
                noFaceSince = receivedAt;
            }

            latestFaceDetected = faceDetected;
            latestFaceConfidence = faceDetected ? Number(data.faceDetected || 0) : 0;

            const receivedThreshold = Number(data.threshold);
            if (Number.isFinite(receivedThreshold)) {
                deepfakeThreshold = receivedThreshold;
            }

            preprocessSamples.push({
                timestamp: receivedAt,
                processingMs: processingMs,
                faceDetected: faceDetected
            });

            if (hasValidPrediction) {
                predictionSamples.push({
                    timestamp: receivedAt,
                    deepfakeScore: deepfakeScore
                });
            }

            refreshHostMetrics();

            hostFrameSampleInFlight = false;

            const modelFps = Number(data.modelFps);
            const intervalMs = Number.isFinite(modelFps) && modelFps > 0
                ? 1000 / modelFps
                : 1000 / 7.5;
            const capturedAt = Number(data.capturedAt);
            const elapsedMs = Number.isFinite(capturedAt)
                ? receivedAt - capturedAt
                : processingMs;

            scheduleHostFrameSample(Math.max(0, intervalMs - elapsedMs));
        }

        if (data.type === "hangup") {
            isClientCameraOn = false;
            remoteVideo.srcObject = null;
            remoteVideo.classList.add("hidden");
            if (remoteAvatarPlaceholder) remoteAvatarPlaceholder.classList.remove("hidden");
            callStatus.textContent = "Client closed the call";
            callingPanel.classList.add("hidden");
            currentCallingContact = null;
            stopHostFrameSampler();
            stopHostMedia();
            resetPeerConnection();
            resetPreprocessMetrics();
            const remoteMute = document.querySelector("#remoteMuteIndicator");
            if (remoteMute) remoteMute.classList.add("muted");
        }

        if (data.type === "camera-off") {
            isClientCameraOn = false;
            remoteVideo.classList.add("hidden");
            if (remoteAvatarPlaceholder) remoteAvatarPlaceholder.classList.remove("hidden");
        }

        if (data.type === "camera-on") {
            isClientCameraOn = true;
            remoteVideo.classList.remove("hidden");
            if (remoteAvatarPlaceholder) remoteAvatarPlaceholder.classList.add("hidden");
        }

        if (data.type === "mic-off") {
            const remoteMute = document.querySelector("#remoteMuteIndicator");
            if (remoteMute) remoteMute.classList.add("muted");
        }

        if (data.type === "mic-on") {
            const remoteMute = document.querySelector("#remoteMuteIndicator");
            if (remoteMute) remoteMute.classList.remove("muted");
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
        const stream = event.streams[0];
        remoteVideo.srcObject = stream;
        callStatus.textContent = "Receiving client stream";

        const handleVideoTrack = (track) => {
            if (track.kind === "video") {
                if (isClientCameraOn) {
                    remoteVideo.classList.remove("hidden");
                    if (remoteAvatarPlaceholder) remoteAvatarPlaceholder.classList.add("hidden");
                } else {
                    remoteVideo.classList.add("hidden");
                    if (remoteAvatarPlaceholder) remoteAvatarPlaceholder.classList.remove("hidden");
                }

                track.onmute = () => {
                    // Do not hide immediately on mute to prevent getting stuck hidden during track transition/packets drop.
                };

                track.onunmute = () => {
                    if (isClientCameraOn) {
                        remoteVideo.classList.remove("hidden");
                        if (remoteAvatarPlaceholder) remoteAvatarPlaceholder.classList.add("hidden");
                    }
                };
            }
        };

        // Listen for new tracks
        stream.getVideoTracks().forEach(handleVideoTrack);

        stream.onaddtrack = (e) => {
            handleVideoTrack(e.track);
        };

        stream.onremovetrack = (e) => {
            if (e.track.kind === "video" && stream.getVideoTracks().length === 0) {
                remoteVideo.classList.add("hidden");
                if (remoteAvatarPlaceholder) remoteAvatarPlaceholder.classList.remove("hidden");
            }
        };

        scheduleHostFrameSample(0);
    };
}

function openCallScreen(contactName) {
    callTitle.textContent = `Call with ${contactName}`;
    // Set the remote avatar to the contact name
    if (remoteAvatarChar) remoteAvatarChar.textContent = contactName ? contactName.charAt(0).toUpperCase() : "C";
    if (remoteAvatarName) remoteAvatarName.textContent = contactName;
    // Start with avatar visible (no video yet)
    remoteVideo.classList.add("hidden");
    if (remoteAvatarPlaceholder) remoteAvatarPlaceholder.classList.remove("hidden");
    dashboardScreen.classList.add("hidden");
    callScreen.classList.remove("hidden");
}

contactCards.forEach((card) => {
    // Click on card: print number to display and update chatbox
    card.addEventListener("click", () => {
        const number = card.dataset.number;
        if (numpadDisplay) {
            numpadDisplay.value = number;
        }

        const contact = card.dataset.contact;
        const phoneEl = card.querySelector(".contact-phone");
        const formattedNumber = phoneEl ? phoneEl.textContent : number;

        const chatContactName = document.querySelector("#chatContactName");
        const chatContactPhone = document.querySelector("#chatContactPhone");
        const chatContactAvatar = document.querySelector("#chatContactAvatar");
        const chatCallBtn = document.querySelector("#chatCallBtn");
        const chatMessages = document.querySelector("#chatMessages");

        if (chatContactName) chatContactName.textContent = contact;
        if (chatContactPhone) chatContactPhone.textContent = formattedNumber;
        if (chatContactAvatar) chatContactAvatar.textContent = contact ? contact.charAt(0).toUpperCase() : "?";
        if (chatCallBtn) chatCallBtn.title = `Call ${contact}`;
        if (chatMessages) {
            chatMessages.innerHTML = `<div class="chat-system-message" style="text-align: center; color: var(--text-sub); margin-top: 20px; font-style: italic;">Beginning of chat history with ${contact}</div>`;
        }
    });

    // Click on call button: call immediately
    const callBtn = card.querySelector(".contact-call-btn");
    if (callBtn) {
        callBtn.addEventListener("click", (event) => {
            event.stopPropagation(); // Prevent printing the number to the display
            const contact = card.dataset.contact;
            currentCallingContact = contact;

            callingContactName.textContent = contact;
            callingAvatar.textContent = contact ? contact.charAt(0).toUpperCase() : "?";

            callingPanel.classList.remove("hidden");
        });
    }
});

const chatCallBtn = document.querySelector("#chatCallBtn");
if (chatCallBtn) {
    chatCallBtn.addEventListener("click", () => {
        const contactNameEl = document.querySelector("#chatContactName");
        if (contactNameEl) {
            const contact = contactNameEl.textContent;
            currentCallingContact = contact;

            callingContactName.textContent = contact;
            callingAvatar.textContent = contact ? contact.charAt(0).toUpperCase() : "?";

            callingPanel.classList.remove("hidden");
        }
    });
}

// Tab swapping logic
if (tabContacts && tabNumpad && contactsView && numpadView && leftPanelTitle && searchWrapper) {
    tabContacts.addEventListener("click", () => {
        tabContacts.classList.add("tab-active");
        tabNumpad.classList.remove("tab-active");
        contactsView.classList.remove("hidden");
        numpadView.classList.add("hidden");
        searchWrapper.classList.remove("hidden");
        leftPanelTitle.textContent = "Contacts";
    });

    tabNumpad.addEventListener("click", () => {
        tabNumpad.classList.add("tab-active");
        tabContacts.classList.remove("tab-active");
        numpadView.classList.remove("hidden");
        contactsView.classList.add("hidden");
        searchWrapper.classList.add("hidden");
        leftPanelTitle.textContent = "Numpad";
    });
}

// Search input filtering
if (contactSearch) {
    contactSearch.addEventListener("input", () => {
        const query = contactSearch.value.toLowerCase().trim();
        contactCards.forEach((card) => {
            const name = (card.dataset.contact || "").toLowerCase();
            const number = (card.dataset.number || "").toLowerCase();
            if (name.includes(query) || number.includes(query)) {
                card.classList.remove("hidden");
            } else {
                card.classList.add("hidden");
            }
        });
    });
}

// Numpad key buttons click handling
dialKeys.forEach((key) => {
    key.addEventListener("click", () => {
        if (numpadDisplay) {
            numpadDisplay.value += key.textContent;
        }
    });
});

// Backspace button click handling
if (backspaceBtn) {
    backspaceBtn.addEventListener("click", () => {
        if (numpadDisplay) {
            numpadDisplay.value = numpadDisplay.value.slice(0, -1);
        }
    });
}

// Green call button under numpad
if (dialButton) {
    dialButton.addEventListener("click", () => {
        if (numpadDisplay) {
            const number = numpadDisplay.value.trim();
            if (number) {
                // Check if number exists in contact list
                let matchedContact = null;
                const cleanNumber = number.replace(/\D/g, "");
                for (const card of contactCards) {
                    const cardNum = (card.dataset.number || "").replace(/\D/g, "");
                    if (cardNum === cleanNumber) {
                        matchedContact = card.dataset.contact;
                        break;
                    }
                }

                if (matchedContact) {
                    currentCallingContact = matchedContact;
                    callingContactName.textContent = matchedContact;
                    callingAvatar.textContent = matchedContact ? matchedContact.charAt(0).toUpperCase() : "?";
                } else {
                    currentCallingContact = number;
                    callingContactName.textContent = number;
                    callingAvatar.textContent = "#";
                }
                callingPanel.classList.remove("hidden");
            }
        }
    });
}


closeCallPanelButton.addEventListener("click", () => {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: "hangup" }));
    }
    isClientCameraOn = false;
    remoteVideo.srcObject = null;
    remoteVideo.classList.add("hidden");
    if (remoteAvatarPlaceholder) remoteAvatarPlaceholder.classList.remove("hidden");
    stopHostFrameSampler();
    stopHostMedia();
    resetPeerConnection();
    callingPanel.classList.add("hidden");
    currentCallingContact = null;
    resetPreprocessMetrics();
});

backButton.addEventListener("click", () => {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: "hangup" }));
    }
    isClientCameraOn = false;
    remoteVideo.srcObject = null;
    remoteVideo.classList.add("hidden");
    if (remoteAvatarPlaceholder) remoteAvatarPlaceholder.classList.remove("hidden");
    stopHostFrameSampler();
    stopHostMedia();
    resetPeerConnection();
    callScreen.classList.add("hidden");
    dashboardScreen.classList.remove("hidden");
    currentCallingContact = null;
    resetPreprocessMetrics();
});

logoutButton.addEventListener("click", () => {
    sessionStorage.removeItem("displayName");
    window.location.href = "index.html";
});

function stopHostMedia() {
    if (localVideoTrack) {
        localVideoTrack.stop();
        localVideoTrack = null;
    }
    if (localAudioTrack) {
        localAudioTrack.stop();
        localAudioTrack = null;
    }
    previewStream = new MediaStream();
    localPreview.srcObject = null;
    hasCamera = false;
    hasMic = false;

    setMediaButtonIcon(hostCameraButton, false, "camera");
    setMediaButtonIcon(hostMicButton, false, "microphone");

    localPreview.classList.add("hidden");
    const placeholder = document.querySelector("#hostAvatarPlaceholder");
    if (placeholder) {
        placeholder.classList.remove("hidden");
    }

    const localMute = document.querySelector("#localMuteIndicator");
    if (localMute) localMute.classList.add("muted");
    const remoteMute = document.querySelector("#remoteMuteIndicator");
    if (remoteMute) remoteMute.classList.add("muted");
}

function resetPreprocessMetrics() {
    preprocessSamples.length = 0;
    predictionSamples.length = 0;
    sampledFrameTimes.length = 0;
    latestFaceDetected = null;
    displayedFaceDetected = false;
    noFaceSince = null;

    refreshHostMetrics();
}

function refreshHostMetrics() {
    const now = performance.now();
    const before = now - 10000;

    // Sampled FPS is instantaneous — the interval between the two most recent
    // sampled frames — not averaged over any window.
    let fps = 0;
    if (sampledFrameTimes.length >= 2) {
        const delta = sampledFrameTimes[sampledFrameTimes.length - 1] - sampledFrameTimes[sampledFrameTimes.length - 2];
        fps = delta > 0 ? 1000 / delta : 0;
    }
    // Keep the array from growing unbounded without turning fps into a windowed average.
    if (sampledFrameTimes.length > 2) {
        sampledFrameTimes.splice(0, sampledFrameTimes.length - 2);
    }

    while (preprocessSamples.length > 0 && preprocessSamples[0].timestamp < before) {
        preprocessSamples.shift();
    }
    while (predictionSamples.length > 0 && predictionSamples[0].timestamp < before) {
        predictionSamples.shift();
    }

    let totalProcessingMs = 0;
    for (const sample of preprocessSamples) {
        totalProcessingMs += sample.processingMs;
    }

    let totalDeepfakeScore = 0;
    for (const prediction of predictionSamples) {
        totalDeepfakeScore += prediction.deepfakeScore;
    }

    const count = preprocessSamples.length;
    const predictionCount = predictionSamples.length;
    const avgProcess = count > 0 ? totalProcessingMs / count : 0;
    const avgDeepfakeScore = predictionCount > 0
        ? totalDeepfakeScore / predictionCount
        : null;

    if (sampledFps) {
        sampledFps.textContent = `${fps.toFixed(1)} fps`;
    }
    if (averageProcessMs) {
        averageProcessMs.textContent = `${avgProcess.toFixed(2)} ms`;
    }
    if (faceDetectionRate) {
        // Debounced status: a face is reported as "lost" only after it has been
        // continuously undetected for NO_FACE_DEBOUNCE_MS, to avoid rapid flicker
        // between "Face detected" / "No face detected" on noisy frame results.
        if (latestFaceDetected) {
            displayedFaceDetected = true;
        } else if (noFaceSince !== null && performance.now() - noFaceSince >= NO_FACE_DEBOUNCE_MS) {
            displayedFaceDetected = false;
        }
        // else: still within the debounce window — keep showing the previous value.

        faceDetectionRate.textContent = displayedFaceDetected === false
            ? "No face detected"
            : "Face detected";
    }
    if (averageDeepfakeScore) {
        if (avgDeepfakeScore === null) {
            averageDeepfakeScore.textContent = "Collecting sequence...";
            averageDeepfakeScore.style.color = "";
        } else {
            averageDeepfakeScore.textContent = `${(avgDeepfakeScore * 100).toFixed(1)}%`;

            if (avgDeepfakeScore >= deepfakeThreshold) {
                averageDeepfakeScore.style.color = "#d83d3d"; // Red
            } else if (avgDeepfakeScore >= deepfakeThreshold - 0.2) {
                const t = (avgDeepfakeScore - (deepfakeThreshold - 0.2)) / 0.2;

                const green = { r: 0x35, g: 0xc6, b: 0x6a };
                const red   = { r: 0xd8, g: 0x3d, b: 0x3d };

                const r = Math.round(green.r + (red.r - green.r) * t);
                const g = Math.round(green.g + (red.g - green.g) * t);
                const b = Math.round(green.b + (red.b - green.b) * t);

                averageDeepfakeScore.style.color = `rgb(${r}, ${g}, ${b})`;
            } else {
                averageDeepfakeScore.style.color = "#35c66a"; // Green
            }
        }
    }
}

setInterval(refreshHostMetrics, 250);

function stopHostFrameSampler() {
    if (hostFrameSampler !== null) {
        clearTimeout(hostFrameSampler);
        hostFrameSampler = null;
    }

    hostFrameSampleInFlight = false;
}

function scheduleHostFrameSample(delayMs = 0) {
    if (!socket || socket.readyState !== WebSocket.OPEN) {
        return;
    }

    if (hostFrameSampler !== null) {
        clearTimeout(hostFrameSampler);
    }

    hostFrameSampler = window.setTimeout(() => {
        hostFrameSampler = null;
        sampleRemoteFrame();
    }, delayMs);
}

function sampleRemoteFrame() {
    if (hostFrameSampleInFlight) {
        return;
    }

    if (!socket || socket.readyState !== WebSocket.OPEN) {
        return;
    }

    if (!remoteVideo.srcObject || remoteVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
        scheduleHostFrameSample(200);
        return;
    }

    if (!hostSamplingContext) {
        return;
    }

    const { videoWidth, videoHeight } = remoteVideo;
    if (!videoWidth || !videoHeight) {
        scheduleHostFrameSample(200);
        return;
    }

    hostFrameSampleInFlight = true;
    const maxWidth = 640;
    const scale = Math.min(1, maxWidth / videoWidth);
    hostSamplingCanvas.width = Math.max(1, Math.round(videoWidth * scale));
    hostSamplingCanvas.height = Math.max(1, Math.round(videoHeight * scale));
    hostSamplingContext.drawImage(remoteVideo, 0, 0, hostSamplingCanvas.width, hostSamplingCanvas.height);

    hostSamplingCanvas.toBlob((blob) => {
        if (!blob) {
            hostFrameSampleInFlight = false;
            scheduleHostFrameSample(200);
            return;
        }

        const frameId = `${Date.now()}-${hostFrameSequence += 1}`;
        const capturedAt = performance.now();
        const reader = new FileReader();

        reader.onloadend = () => {
            if (socket && socket.readyState === WebSocket.OPEN) {
                sampledFrameTimes.push(capturedAt);
                refreshHostMetrics();
                socket.send(JSON.stringify({
                    type: "frame-sample",
                    frameId,
                    capturedAt,
                    image: reader.result,
                }));
            } else {
                hostFrameSampleInFlight = false;
            }
        };

        reader.readAsDataURL(blob);
    }, "image/jpeg", 0.72);
}

hostCameraButton.addEventListener("click", async () => {
    if (hasCamera) {
        if (localVideoTrack) {
            localVideoTrack.stop();
            previewStream.removeTrack(localVideoTrack);
            localVideoTrack = null;
        }
        hasCamera = false;
        setMediaButtonIcon(hostCameraButton, false, "camera");
        localPreview.classList.add("hidden");
        document.querySelector("#hostAvatarPlaceholder").classList.remove("hidden");
    } else {
        try {
            const stream = await requestMediaAccess({ video: true, audio: false });
            localVideoTrack = stream.getVideoTracks()[0];
            previewStream.addTrack(localVideoTrack);
            localPreview.srcObject = previewStream;
            hasCamera = true;
            setMediaButtonIcon(hostCameraButton, true, "camera");
            document.querySelector("#hostAvatarPlaceholder").classList.add("hidden");
            localPreview.classList.remove("hidden");
        } catch (err) {
            console.error("Error starting host camera:", err);
        }
    }
});

hostMicButton.addEventListener("click", async () => {
    const localMute = document.querySelector("#localMuteIndicator");
    if (hasMic) {
        if (localAudioTrack) {
            localAudioTrack.stop();
            previewStream.removeTrack(localAudioTrack);
            localAudioTrack = null;
        }
        hasMic = false;
        setMediaButtonIcon(hostMicButton, false, "microphone");
        if (localMute) localMute.classList.add("muted");
    } else {
        try {
            const stream = await requestMediaAccess({ video: false, audio: true });
            localAudioTrack = stream.getAudioTracks()[0];
            previewStream.addTrack(localAudioTrack);
            hasMic = true;
            setMediaButtonIcon(hostMicButton, true, "microphone");
            if (localMute) localMute.classList.remove("muted");
        } catch (err) {
            console.error("Error starting host mic:", err);
        }
    }
});
