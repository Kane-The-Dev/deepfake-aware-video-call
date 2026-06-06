const loginForm = document.querySelector("#loginForm");
const nameInput = document.querySelector("#nameInput");
const passwordInput = document.querySelector("#passwordInput");
const loginError = document.querySelector("#loginError");

loginForm.addEventListener("submit", (event) => {
    event.preventDefault();

    if (passwordInput.value !== "12345679") {
        loginError.textContent = "Wrong password.";
        return;
    }

    sessionStorage.setItem("displayName", nameInput.value);
    window.location.href = "app.html";
});
