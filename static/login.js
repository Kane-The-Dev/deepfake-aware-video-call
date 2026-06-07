const loginForm = document.querySelector("#loginForm");
const nameInput = document.querySelector("#nameInput");
const passwordInput = document.querySelector("#passwordInput");
const loginError = document.querySelector("#loginError");
const forgotPassword = document.querySelector("#forgotPassword");

loginForm.addEventListener("submit", (event) => {
    event.preventDefault();

    if (passwordInput.value !== "12345679") {
        loginError.textContent = "Wrong password.";
        return;
    }

    sessionStorage.setItem("displayName", nameInput.value);
    window.location.href = "app.html";
});

// Forgot password: reveal for 10 seconds then reset
if (forgotPassword) {
    let resetTimer = null;
    forgotPassword.style.cursor = "pointer";

    forgotPassword.addEventListener("click", () => {
        forgotPassword.textContent = "Password: 12345679";

        // Clear any existing timer before starting a new one
        if (resetTimer) clearTimeout(resetTimer);

        resetTimer = setTimeout(() => {
            forgotPassword.textContent = "Forgot password?";
            resetTimer = null;
        }, 10000);
    });
}
