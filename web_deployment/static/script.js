document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  const resultBox = document.getElementById("result");
  const btn = document.getElementById("predict-btn");

  // -------------------------------------------------------------------
  // 1. "Use my current location" -> fills longitude/latitude, then tries
  //    to estimate population/households via the backend /geo-lookup call.
  // -------------------------------------------------------------------
  const locBtn = document.getElementById("use-location-btn");
  const locStatus = document.getElementById("location-status");
  const lonInput = document.getElementById("longitude");
  const latInput = document.getElementById("latitude");
  const popInput = document.getElementById("population");
  const householdsInput = document.getElementById("households");
  const popHint = document.getElementById("population-hint");
  const householdsHint = document.getElementById("households-hint");

  locBtn.addEventListener("click", () => {
    if (!("geolocation" in navigator)) {
      locStatus.textContent = "Geolocation isn't supported by this browser.";
      return;
    }

    locStatus.textContent = "Getting your location...";
    locBtn.disabled = true;

    navigator.geolocation.getCurrentPosition(
      async (position) => {
        const lat = position.coords.latitude;
        const lon = position.coords.longitude;
        latInput.value = lat.toFixed(4);
        lonInput.value = lon.toFixed(4);
        locStatus.textContent = "Location found. Looking up area details...";

        try {
          const resp = await fetch("/geo-lookup", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ latitude: lat, longitude: lon }),
          });
          const data = await resp.json();

          if (data.in_california === false) {
            locStatus.textContent = "⚠️ This location is outside California — the model was trained on CA data only, so predictions here may not be reliable.";
          } else if (data.population_estimate) {
            popInput.value = data.population_estimate;
            popHint.textContent = "Auto-filled from US Census data — double-check before predicting.";
            if (data.households_estimate) {
              householdsInput.value = data.households_estimate;
              householdsHint.textContent = "Auto-filled (housing units) from US Census data — double-check.";
            }
            locStatus.textContent = data.address_hint
              ? `Location set (${data.address_hint}).`
              : "Location set.";
          } else {
            locStatus.textContent = "Location set. Couldn't find a population estimate for this exact spot — please fill population/households manually.";
          }
        } catch (err) {
          locStatus.textContent = "Location set, but the area lookup failed. Please fill the remaining fields manually.";
        } finally {
          locBtn.disabled = false;
        }
      },
      (error) => {
        locStatus.textContent = "Couldn't get your location: " + error.message;
        locBtn.disabled = false;
      }
    );
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const payload = {
      longitude: document.getElementById("longitude").value,
      latitude: document.getElementById("latitude").value,
      housing_median_age: document.getElementById("housing_median_age").value,
      total_rooms: document.getElementById("total_rooms").value,
      total_bedrooms: document.getElementById("total_bedrooms").value,
      population: document.getElementById("population").value,
      households: document.getElementById("households").value,
      median_income: document.getElementById("median_income").value,
      ocean_proximity: document.getElementById("ocean_proximity").value,
    };

    btn.disabled = true;
    btn.textContent = "Predicting...";
    resultBox.classList.add("hidden");

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        showResult(data.error || "Something went wrong.", false);
      } else {
        showResult(`Predicted House Price: ${data.prediction_formatted}`, true);
      }
    } catch (err) {
      showResult("Could not reach the server. Is main.py running?", false);
    } finally {
      btn.disabled = false;
      btn.textContent = "Predict Price";
    }
  });

  function showResult(message, isSuccess) {
    resultBox.textContent = message;
    resultBox.className = "result " + (isSuccess ? "success" : "error");
    resultBox.classList.remove("hidden");
    resultBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // -------------------------------------------------------------------
  // 2. AI help widget — answers "what do I fill here?" questions.
  // -------------------------------------------------------------------
  const aiToggleBtn = document.getElementById("ai-toggle-btn");
  const aiCloseBtn = document.getElementById("ai-close-btn");
  const aiPanel = document.getElementById("ai-panel");
  const aiMessages = document.getElementById("ai-messages");
  const aiForm = document.getElementById("ai-form");
  const aiInput = document.getElementById("ai-input");
  let lastFocusedField = "";

  aiToggleBtn.addEventListener("click", () => aiPanel.classList.toggle("hidden"));
  aiCloseBtn.addEventListener("click", () => aiPanel.classList.add("hidden"));

  document.querySelectorAll(".ask-ai-btn").forEach((btnEl) => {
    btnEl.addEventListener("click", () => {
      const field = btnEl.dataset.field;
      const question = btnEl.dataset.question;
      lastFocusedField = field;
      aiPanel.classList.remove("hidden");
      askAI(question, field);
    });
  });

  aiForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const question = aiInput.value.trim();
    if (!question) return;
    askAI(question, lastFocusedField);
    aiInput.value = "";
  });

  async function askAI(question, field) {
    addAiMessage(question, "user");
    const loadingEl = addAiMessage("Thinking...", "bot", true);

    try {
      const resp = await fetch("/ask-ai", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, field }),
      });
      const data = await resp.json();
      loadingEl.remove();

      if (!resp.ok) {
        addAiMessage(data.error || "Something went wrong.", "bot-error");
      } else {
        addAiMessage(data.answer, "bot");
      }
    } catch (err) {
      loadingEl.remove();
      addAiMessage("Couldn't reach the AI helper. Is the server running?", "bot-error");
    }
  }

  function addAiMessage(text, kind, isLoading) {
    const el = document.createElement("div");
    el.className = "ai-msg ai-msg-" + (kind === "user" ? "user" : kind === "bot-error" ? "error" : "bot");
    if (isLoading) el.classList.add("ai-loading");
    el.textContent = text;
    aiMessages.appendChild(el);
    aiMessages.scrollTop = aiMessages.scrollHeight;
    return el;
  }
});
