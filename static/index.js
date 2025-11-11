const fileInput = document.getElementById("file-upload");
const preview = document.getElementById("preview");
const loader = document.getElementById("loader");
const resultCard = document.querySelector(".result-card");
const resultLabel = document.getElementById("result-label");
const confidenceFill = document.getElementById("confidence-fill");
const confidenceValue = document.getElementById("confidence-value");
const predictBtn = document.getElementById("predict-btn");

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  resultCard.hidden = true;
});

predictBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) return alert("Please select an image first.");

  loader.hidden = false;
  resultCard.hidden = true;

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    if (!res.ok) throw new Error("Server error");
    const json = await res.json();

    loader.hidden = true;
    resultCard.hidden = false;

    resultLabel.textContent = `Prediction: ${json.label}`;
    const prob = json.probability;
    confidenceFill.style.width = `${(prob * 100).toFixed(1)}%`;
    confidenceValue.textContent = `Tumor probability: ${(prob * 100).toFixed(2)}%`;

    // Color feedback
    if (prob > 0.7) confidenceFill.style.background = "linear-gradient(90deg,#e53935,#ef5350)";
    else if (prob > 0.4) confidenceFill.style.background = "linear-gradient(90deg,#fbc02d,#fdd835)";
    else confidenceFill.style.background = "linear-gradient(90deg,#4caf50,#81c784)";

  } catch (err) {
    loader.hidden = true;
    alert("Error: " + err.message);
  }
});
