const apiUrlInput = document.querySelector("#apiUrl");
const imageInput = document.querySelector("#imageInput");
const imagePreview = document.querySelector("#imagePreview");
const previewText = document.querySelector("#previewText");
const predictButton = document.querySelector("#predictButton");
const resultList = document.querySelector("#resultList");
const latency = document.querySelector("#latency");
const healthDot = document.querySelector("#healthDot");
const healthText = document.querySelector("#healthText");

let selectedFile = null;
let previewUrl = null;

function apiBase() {
  return apiUrlInput.value.replace(/\/$/, "");
}

function setHealth(ok, text) {
  healthDot.className = `dot ${ok ? "good" : "bad"}`;
  healthText.textContent = text;
}

async function checkHealth() {
  try {
    // /health answers 503 when the model is missing, so read the body either way.
    const response = await fetch(`${apiBase()}/health`);
    const payload = await response.json();
    if (payload.model_loaded) {
      setHealth(true, `Model loaded (${payload.num_classes} classes)`);
    } else {
      setHealth(false, "Model missing");
    }
  } catch {
    setHealth(false, "API unavailable");
  }
}

function renderEmpty(text, error = false) {
  resultList.className = `result-list empty ${error ? "error" : ""}`;
  resultList.replaceChildren(document.createTextNode(text));
  latency.textContent = "";
}

function titleCase(value) {
  return value.replace(/\b\w/g, (char) => char.toUpperCase());
}

function resultItem(item) {
  const article = document.createElement("article");
  article.className = "result-item";

  const text = document.createElement("div");
  const title = document.createElement("p");
  title.className = "result-title";
  title.textContent = titleCase(item.disease);
  const meta = document.createElement("p");
  meta.className = "result-meta";
  meta.textContent = `${titleCase(item.crop)} - ${item.label_id}`;
  text.append(title, meta);

  const confidence = document.createElement("div");
  confidence.className = "confidence";
  confidence.textContent = `${Math.round(item.confidence * 100)}%`;

  article.append(text, confidence);
  return article;
}

function renderPredictions(payload) {
  resultList.className = "result-list";
  const total = payload.total_ms ?? payload.inference_ms;
  latency.textContent = `${payload.inference_ms} ms model / ${total} ms total`;
  // Built as nodes rather than an HTML string so label text is never parsed as markup.
  resultList.replaceChildren(...payload.predictions.map(resultItem));
}

function clearPreview() {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
}

imageInput.addEventListener("change", () => {
  selectedFile = imageInput.files[0] || null;
  predictButton.disabled = !selectedFile;
  clearPreview();

  if (!selectedFile) {
    imagePreview.removeAttribute("src");
    imagePreview.hidden = true;
    previewText.textContent = "No image selected";
    return;
  }

  previewUrl = URL.createObjectURL(selectedFile);
  imagePreview.src = previewUrl;
  imagePreview.hidden = false;
  previewText.textContent = "";
  renderEmpty("Ready");
});

predictButton.addEventListener("click", async () => {
  if (!selectedFile) return;
  predictButton.disabled = true;
  renderEmpty("Analyzing");

  const body = new FormData();
  body.append("file", selectedFile);

  try {
    const response = await fetch(`${apiBase()}/predict`, {
      method: "POST",
      body,
    });
    const payload = await response.json();
    if (!response.ok) {
      renderEmpty(payload.detail || `Prediction failed (${response.status})`, true);
    } else {
      renderPredictions(payload);
    }
  } catch {
    renderEmpty("API unavailable", true);
  } finally {
    predictButton.disabled = false;
    checkHealth();
  }
});

window.addEventListener("pagehide", clearPreview);
apiUrlInput.addEventListener("change", checkHealth);
checkHealth();
