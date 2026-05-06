// ═══════════════════════════════════════════════════════════════════════════════
// SpamShield AI — Frontend Application
// ═══════════════════════════════════════════════════════════════════════════════

const API = "";  // same origin

// ── State ────────────────────────────────────────────────────────────────────
let featureNames = [];
let metricsData  = null;

// Example spam-like values for filling the form
const EXAMPLE_SPAM = {
    word_freq_make:0.21, word_freq_address:0.28, word_freq_all:0.50, word_freq_3d:0,
    word_freq_our:0.14, word_freq_over:0.28, word_freq_remove:2.22, word_freq_internet:0.65,
    word_freq_order:0.90, word_freq_mail:0.43, word_freq_receive:0.19, word_freq_will:1.31,
    word_freq_people:0.05, word_freq_report:0.11, word_freq_addresses:0.05,
    word_freq_free:2.45, word_freq_business:1.36, word_freq_email:0.32, word_freq_you:1.88,
    word_freq_credit:1.42, word_freq_your:2.10, word_freq_font:0.10, word_freq_000:0.87,
    word_freq_money:1.85, word_freq_hp:0.02, word_freq_hpl:0, word_freq_george:0,
    word_freq_650:0.01, word_freq_lab:0, word_freq_labs:0, word_freq_telnet:0,
    word_freq_857:0, word_freq_data:0.07, word_freq_415:0, word_freq_85:0,
    word_freq_technology:0.06, word_freq_1999:0.11, word_freq_parts:0,
    word_freq_pm:0.01, word_freq_direct:0.32, word_freq_cs:0, word_freq_meeting:0,
    word_freq_original:0.08, word_freq_project:0, word_freq_re:0.05,
    word_freq_edu:0, word_freq_table:0, word_freq_conference:0,
    char_freq_semicolon:0.01, char_freq_parenthesis:0.07, char_freq_bracket:0.02,
    char_freq_exclamation:0.78, char_freq_dollar:0.41, char_freq_hash:0.06,
    capital_run_length_average:5.42, capital_run_length_longest:95, capital_run_length_total:354
};

// ── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    loadInfo();
    loadMetrics();
    setupNavigation();
    setupDropZone();
    setupButtons();
});

// ── Navigation ───────────────────────────────────────────────────────────────
function setupNavigation() {
    const dropdown = document.querySelector(".nav-dropdown");

    // Close dropdown after clicking a link (smooth UX)
    document.querySelectorAll(".nav-link").forEach(link => {
        link.addEventListener("click", () => {
            document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
            link.classList.add("active");
        });
    });

    // Scroll spy
    const sections = document.querySelectorAll(".section");
    const observer = new IntersectionObserver(entries => {
        entries.forEach(e => {
            if (e.isIntersecting) {
                const id = e.target.id;
                document.querySelectorAll(".nav-link").forEach(l => {
                    l.classList.toggle("active", l.getAttribute("data-section") === id);
                });
            }
        });
    }, { threshold: 0.3 });
    sections.forEach(s => observer.observe(s));
}

// ── Load Info (features) ─────────────────────────────────────────────────────
async function loadInfo() {
    try {
        const res = await fetch(`${API}/api/info`);
        const data = await res.json();
        featureNames = data.features;
        renderFeatureFields(featureNames);
    } catch (e) {
        console.error("Error loading info:", e);
        document.getElementById("features-grid").innerHTML =
            '<p class="loading-text">⚠️ Error cargando features. ¿Backend activo?</p>';
    }
}

function renderFeatureFields(features) {
    const grid = document.getElementById("features-grid");
    grid.innerHTML = "";
    features.forEach(f => {
        const div = document.createElement("div");
        div.className = "feature-field";
        const label = f.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
        div.innerHTML = `
            <label for="f-${f}" title="${f}">${label}</label>
            <input type="number" id="f-${f}" step="any" value="0" placeholder="0">
        `;
        grid.appendChild(div);
    });
}

// ── Load Metrics ─────────────────────────────────────────────────────────────
async function loadMetrics() {
    try {
        const res = await fetch(`${API}/api/metrics`);
        metricsData = await res.json();
        renderPerfSummary(metricsData);
        renderMetricsSection(metricsData);
    } catch (e) {
        console.error("Error loading metrics:", e);
        document.getElementById("perf-cards").innerHTML =
            '<p class="loading-text">⚠️ Conecta el backend para ver métricas.</p>';
        document.getElementById("metrics-grid").innerHTML =
            '<p class="loading-text">⚠️ Conecta el backend para ver métricas.</p>';
    }
}

function renderPerfSummary(data) {
    const container = document.getElementById("perf-cards");
    container.innerHTML = "";

    const models = [
        { key: "logistic_regression", name: "Regresión Logística", icon: "fa-chart-line" },
        { key: "neural_network", name: "Red Neuronal (MLP)", icon: "fa-network-wired" }
    ];

    models.forEach(m => {
        const d = data[m.key];
        if (!d) return;
        const f1 = d.f1 || d.f1_score || 0;
        const card = document.createElement("div");
        card.className = "perf-card glass-card";
        card.innerHTML = `
            <h4><i class="fas ${m.icon}"></i> ${m.name}</h4>
            <div class="perf-metric"><span>Accuracy</span><span>${(d.accuracy * 100).toFixed(1)}%</span></div>
            <div class="perf-metric"><span>Precision</span><span>${(d.precision * 100).toFixed(1)}%</span></div>
            <div class="perf-metric"><span>Recall</span><span>${(d.recall * 100).toFixed(1)}%</span></div>
            <div class="perf-metric"><span>F1 Score</span><span>${(f1 * 100).toFixed(1)}%</span></div>
        `;
        container.appendChild(card);
    });
}

function renderMetricsSection(data) {
    const grid = document.getElementById("metrics-grid");
    grid.innerHTML = "";

    const models = [
        { key: "logistic_regression", name: "Regresión Logística", icon: "fa-chart-line", color: "#a855f7" },
        { key: "neural_network", name: "Red Neuronal (MLP)", icon: "fa-network-wired", color: "#06b6d4" }
    ];

    models.forEach(m => {
        const d = data[m.key];
        if (!d) return;
        const f1 = d.f1 || d.f1_score || 0;
        const metrics = [
            { name: "Accuracy", val: d.accuracy },
            { name: "Precision", val: d.precision },
            { name: "Recall", val: d.recall },
            { name: "F1 Score", val: f1 }
        ];

        const card = document.createElement("div");
        card.className = "metric-card";
        let rows = metrics.map(mt => `
            <div class="metric-row">
                <span class="metric-name">${mt.name}</span>
                <div style="display:flex;align-items:center">
                    <span class="metric-value">${(mt.val * 100).toFixed(2)}%</span>
                    <div class="metric-bar"><div class="metric-bar-fill" style="width:${mt.val * 100}%"></div></div>
                </div>
            </div>
        `).join("");

        // Confusion Matrix
        let cmHtml = "";
        if (d.confusion_matrix) {
            const cm = d.confusion_matrix;
            cmHtml = `
                <div class="cm-container">
                    <p style="font-size:.85rem;color:var(--text-dim);margin-bottom:.5rem">Matriz de Confusión</p>
                    <table style="width:auto;margin:0 auto;text-align:center">
                        <tr><th></th><th style="color:var(--success)">Pred No Spam</th><th style="color:var(--danger)">Pred Spam</th></tr>
                        <tr><td style="font-weight:700;color:var(--success)">Real No Spam</td><td>${cm[0][0]}</td><td>${cm[0][1]}</td></tr>
                        <tr><td style="font-weight:700;color:var(--danger)">Real Spam</td><td>${cm[1][0]}</td><td>${cm[1][1]}</td></tr>
                    </table>
                </div>
            `;
        }

        card.innerHTML = `<h3><i class="fas ${m.icon}" style="color:${m.color}"></i> ${m.name}</h3>${rows}${cmHtml}`;
        grid.appendChild(card);
    });
}

// ── Buttons ──────────────────────────────────────────────────────────────────
function setupButtons() {
    document.getElementById("btn-predict").addEventListener("click", predictSingle);
    document.getElementById("btn-reset").addEventListener("click", resetForm);
    document.getElementById("btn-fill-example").addEventListener("click", fillExample);
    document.getElementById("btn-predict-batch").addEventListener("click", predictBatch);
}

function fillExample() {
    featureNames.forEach(f => {
        const input = document.getElementById(`f-${f}`);
        if (input) input.value = EXAMPLE_SPAM[f] ?? 0;
    });
}

function resetForm() {
    featureNames.forEach(f => {
        const input = document.getElementById(`f-${f}`);
        if (input) input.value = 0;
    });
    document.getElementById("result-panel").classList.add("hidden");
}

// ── Single Prediction ────────────────────────────────────────────────────────
async function predictSingle() {
    const btn = document.getElementById("btn-predict");
    btn.disabled = true;
    btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Procesando…';

    const model = document.getElementById("model-select-single").value;
    const features = {};
    featureNames.forEach(f => {
        features[f] = parseFloat(document.getElementById(`f-${f}`).value) || 0;
    });

    try {
        const res = await fetch(`${API}/api/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model, features })
        });
        const data = await res.json();

        if (data.error) {
            alert("Error: " + data.error);
            return;
        }

        renderResult(data);
    } catch (e) {
        alert("Error de conexión con el backend");
        console.error(e);
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-magnifying-glass"></i> Predecir';
    }
}

function renderResult(data) {
    const panel = document.getElementById("result-panel");
    const container = document.getElementById("prediction-result");
    panel.classList.remove("hidden");

    const isSpam = data.prediction === 1;
    const icon = isSpam ? "🚨" : "✅";
    const cls  = isSpam ? "result-spam" : "result-no-spam";
    const modelLabel = data.model === "neural_network" ? "Red Neuronal (MLP)" : "Regresión Logística";

    container.innerHTML = `
        <div class="result-label ${cls}">
            <span class="result-icon">${icon}</span>
            ${data.label}
        </div>
        <div class="prob-bar-container">
            <div class="prob-bar-label">
                <span>No Spam</span><span>${(data.probability_no_spam * 100).toFixed(1)}%</span>
            </div>
            <div class="prob-bar"><div class="prob-bar-fill no-spam" style="width:${data.probability_no_spam * 100}%"></div></div>
            <div class="prob-bar-label">
                <span>Spam</span><span>${(data.probability_spam * 100).toFixed(1)}%</span>
            </div>
            <div class="prob-bar"><div class="prob-bar-fill spam" style="width:${data.probability_spam * 100}%"></div></div>
        </div>
        <div class="result-model"><i class="fas fa-microchip"></i> Modelo: ${modelLabel}</div>
    `;

    panel.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ── Drop Zone ────────────────────────────────────────────────────────────────
function setupDropZone() {
    const zone  = document.getElementById("drop-zone");
    const input = document.getElementById("csv-file");
    const btn   = document.getElementById("btn-predict-batch");

    zone.addEventListener("click", () => input.click());
    zone.addEventListener("dragover", e => { e.preventDefault(); zone.classList.add("drag-over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", e => {
        e.preventDefault();
        zone.classList.remove("drag-over");
        if (e.dataTransfer.files.length) {
            input.files = e.dataTransfer.files;
            onFileSelected(e.dataTransfer.files[0]);
        }
    });
    input.addEventListener("change", () => {
        if (input.files.length) onFileSelected(input.files[0]);
    });

    function onFileSelected(file) {
        document.getElementById("file-name").textContent = `📄 ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        btn.disabled = false;
    }
}

// ── Batch Prediction ─────────────────────────────────────────────────────────
async function predictBatch() {
    const btn  = document.getElementById("btn-predict-batch");
    const file = document.getElementById("csv-file").files[0];
    if (!file) return;

    btn.disabled = true;
    btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Procesando…';

    const form = new FormData();
    form.append("file", file);
    form.append("model", document.getElementById("model-select-batch").value);

    try {
        const res  = await fetch(`${API}/api/predict-batch`, { method: "POST", body: form });
        const data = await res.json();

        if (data.error) { alert("Error: " + data.error); return; }

        renderBatchResults(data);
    } catch (e) {
        alert("Error de conexión");
        console.error(e);
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-bolt"></i> Predecir Lote';
    }
}

function renderBatchResults(data) {
    const container = document.getElementById("batch-results");
    container.classList.remove("hidden");

    // Table
    const tableDiv = document.getElementById("batch-table-container");
    let html = `<table><thead><tr>
        <th>#</th><th>Predicción</th><th>Prob. No Spam</th><th>Prob. Spam</th>
    </tr></thead><tbody>`;
    data.predictions.forEach(r => {
        const cls = r.prediction === 1 ? "color:var(--danger)" : "color:var(--success)";
        html += `<tr>
            <td>${r.index + 1}</td>
            <td style="${cls};font-weight:700">${r.label}</td>
            <td>${(r.probability_no_spam * 100).toFixed(1)}%</td>
            <td>${(r.probability_spam * 100).toFixed(1)}%</td>
        </tr>`;
    });
    html += "</tbody></table>";
    tableDiv.innerHTML = html;

    // Metrics
    const metricsPanel = document.getElementById("batch-metrics-panel");
    if (data.batch_metrics) {
        metricsPanel.classList.remove("hidden");
        const m = data.batch_metrics;
        document.getElementById("batch-metrics-content").innerHTML = `
            <div class="batch-metrics-grid">
                <div class="batch-metric-item"><div class="val">${(m.accuracy*100).toFixed(1)}%</div><div class="lbl">Accuracy</div></div>
                <div class="batch-metric-item"><div class="val">${(m.precision*100).toFixed(1)}%</div><div class="lbl">Precision</div></div>
                <div class="batch-metric-item"><div class="val">${(m.recall*100).toFixed(1)}%</div><div class="lbl">Recall</div></div>
                <div class="batch-metric-item"><div class="val">${(m.f1*100).toFixed(1)}%</div><div class="lbl">F1 Score</div></div>
            </div>
            ${m.cm_image ? `<div class="cm-container"><img src="${m.cm_image}?t=${Date.now()}" alt="Matriz de Confusión"></div>` : ""}
        `;
    } else {
        metricsPanel.classList.add("hidden");
    }

    container.scrollIntoView({ behavior: "smooth" });
}
