const element = (id) => document.getElementById(id);
const documents = element("documents");
const status = element("status");
const results = element("results");
const task = element("task");

let token = "";
let previousTurn = null;
let summaryTurn = null;
let selection = 0;
let previewUrl = "";
let previewPages = 0;
let previewPage = 1;
let previewRequest;
async function request(path, options = {}) {
  const headers = new Headers(options.headers);
  if (token) headers.set("Authorization", "Bearer " + token);
  const response = await fetch(path, { ...options, headers });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) throw new Error(data?.error || "Request failed (" + response.status + ").");
  return data;
}

function resetPreview() {
  previewRequest?.abort();
  const frame = element("pdf-preview");
  frame.removeAttribute("src");
  frame.hidden = true;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = "";
  previewPages = 0;
  previewPage = 1;
  element("open-pdf").removeAttribute("href");
  element("open-pdf").hidden = true;
  element("page-controls").hidden = true;
  element("preview-name").hidden = true;
  element("preview-status").hidden = false;
  element("preview-status").classList.remove("error");
  element("preview-status").textContent = "Select a document to preview it.";
}

function openPage(page) {
  if (!previewPages || !Number.isFinite(page)) return;
  previewPage = Math.min(previewPages, Math.max(1, Math.trunc(page)));
  element("preview-page").value = previewPage;
  element("previous-page").disabled = previewPage === 1;
  element("next-page").disabled = previewPage === previewPages;
  if (previewUrl) {
    const url = previewUrl + "#page=" + previewPage;
    element("pdf-preview").src = url;
    element("open-pdf").href = url;
  }
}

async function loadPreview(id, currentSelection) {
  const message = element("preview-status");
  message.textContent = "Loading PDF preview…";
  const controller = new AbortController();
  previewRequest = controller;
  try {
    const response = await fetch("/api/documents/" + id + "/download",
      { headers: { Authorization: "Bearer " + token }, signal: controller.signal });
    if (!response.ok) throw new Error("Unable to open the PDF (" + response.status + ").");
    const pdf = await response.blob();
    if (currentSelection !== selection) return;
    previewUrl = URL.createObjectURL(pdf);
    element("pdf-preview").hidden = false;
    element("open-pdf").hidden = false;
    element("page-controls").hidden = !previewPages;
    message.hidden = true;
    openPage(previewPage);
    if (!previewPages) {
      element("pdf-preview").src = previewUrl;
      element("open-pdf").href = previewUrl;
    }
  } catch (error) {
    if (currentSelection === selection && error.name !== "AbortError") {
      message.classList.add("error");
      message.textContent = error.message;
    }
  }
}

element("previous-page").addEventListener("click", () => openPage(previewPage - 1));
element("next-page").addEventListener("click", () => openPage(previewPage + 1));
element("preview-page").addEventListener("change", (event) => {
  openPage(event.target.valueAsNumber || previewPage);
});

async function loadDocuments(selected = documents.value) {
  const rows = await request("/api/documents");
  documents.replaceChildren(new Option("Choose a document", ""));
  for (const row of rows) documents.add(new Option(row.filename, row.id));
  documents.value = rows.some((row) => row.id === selected) ? selected : "";
  await showDocument();
}

async function showDocument() {
  selection += 1;
  previousTurn = null;
  summaryTurn = null;
  results.replaceChildren();
  results.setAttribute("aria-busy", "false");
  resetPreview();
  const id = documents.value;
  status.classList.remove("error");
  status.textContent = id ? "" : "Choose a PDF to get started.";
  const currentSelection = selection;
  const label = element("document-status");
  label.textContent = "";
  if (!id) return;
  try {
    const data = await request("/api/documents/" + id);
    if (currentSelection !== selection) return;
    element("preview-name").textContent = data.filename;
    element("preview-name").hidden = false;
    previewPages = data.pages.length;
    element("preview-page").max = previewPages;
    element("page-count").textContent = "of " + previewPages;
    loadPreview(id, currentSelection);
    const unavailable = data.pages.filter((page) => page.status !== "readable");
    label.textContent = [
      data.pages.length + " page(s)",
      unavailable.length
        ? "Text unavailable on " + unavailable.map((page) => "page " + page.number).join(", ")
        : "",
    ].filter(Boolean).join(". ");
    if (data.ocr_preview) {
      for (const page of unavailable) {
        const button = item("button", "Preview scan on page " + page.number, label);
        button.type = "button";
        button.addEventListener("click", async () => {
          button.disabled = true;
          try {
            const response = await request("/api/documents/" + id + "/pages/" + page.number);
            if (currentSelection !== selection) return;
            const title = response.ocr.status === "unverified" ? "Unverified OCR" : "Unreliable OCR";
            item("p", title + " · physical page " + page.number, label);
            item("pre", response.ocr.text || "No text was recognized.", label);
          } catch (error) {
            if (currentSelection === selection) item("p", error.message, label);
            button.disabled = false;
          }
        });
      }
    }
  } catch (error) {
    if (currentSelection === selection) {
      label.textContent = error.message;
      element("preview-status").textContent = "The selected document could not be opened.";
    }
  }
}

function item(tag, text, parent) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

function displayCitation(citation, parent, label) {
  const article = item("article", "", parent);
  if (label) item("strong", label, article);
  item("p", citation.excerpt, article);
  const button = item("button", "Inspect page " + citation.page, article);
  button.type = "button";
  button.className = "citation";
  button.setAttribute("aria-expanded", "false");
  const preview = item("pre", "", article);
  if (citation.passage_id.endsWith(":table")) preview.className = "table-preview";
  preview.hidden = true;
  button.addEventListener("click", async () => {
    if (!preview.hidden) {
      preview.hidden = true;
      button.setAttribute("aria-expanded", "false");
      return;
    }
    button.disabled = true;
    try {
      const target = await request(
        "/api/documents/" + citation.document_id + "/citations/" + encodeURIComponent(citation.passage_id)
      );
      preview.textContent = target.excerpt;
      if (documents.value === citation.document_id) openPage(target.page);
    } catch (error) {
      preview.textContent = error.message;
    } finally {
      preview.hidden = false;
      button.disabled = false;
      button.setAttribute("aria-expanded", "true");
    }
  });
}

function displayResult(data, results) {
  const labels = {
    supported_answer: "Verified answer",
    candidate_evidence: "Related excerpts",
    insufficient_evidence: "Insufficient evidence",
    clarification_required: "Clarification needed",
  };
  if (labels[data.status]) item("span", labels[data.status], results).className = "turn-status " + data.status;
  const evidence = data.citations || data.points || data.findings;
  if (data.message) item("p", data.message, results).className = "muted";
  if (data.unavailable_pages?.length) {
    item("p", "Unreadable pages: " + data.unavailable_pages.join(", "), results);
  }
  if (data.match_pages?.length) {
    for (const {page, count} of data.match_pages) {
      const matches = data.citations.filter((citation) => citation.page === page);
      const group = item("section", "", results);
      const countLabel = count === 1 ? "match" : "matches";
      item("h4", "Physical page " + page + " · " + count + " " + countLabel, group);
      for (const citation of matches) displayCitation(citation, group);
      if (count > matches.length) item("p", "Showing the first " + matches.length + " excerpts on this page.", group);
    }
    return;
  }
  if (data.sections) {
    for (const section of data.sections) {
      item("h4", section.title, results);
      for (const entry of section.entries) {
        const value = [entry.label, [entry.value, entry.unit === "-" ? null : entry.unit].filter(Boolean).join(" ")]
          .filter(Boolean).join(" · ");
        const card = item("section", "", results);
        if (entry.reference_ranges?.length) {
          item("strong", value, card);
          for (const range of entry.reference_ranges) item("p", "Printed reference range · " + range, card);
          displayCitation(entry.citation, card);
        } else {
          displayCitation(entry.citation, card, value);
        }
        for (const note of entry.notes || []) displayCitation(note.citation, card, note.text);
      }
    }
    if (data.truncated) item("p", "Showing up to 200 entries per section.", results);
  }
  if (data.explanations?.length) {
    item("h3", "Plain-language explanation (template)", results);
    for (const explanation of data.explanations) {
      displayCitation(explanation.citation, results, explanation.text);
    }
  }
  if (data.summary_items) {
    if (!data.summary_items.length) {
      item("p", "Not enough readable prose for a summary.", results);
    } else {
      item("h3", data.summary_mode === "detailed" ? "Detailed summary" : "Concise summary", results);
      const list = item("ol", "", results);
      for (const point of data.summary_items) {
        const entry = item("li", "", list);
        if (point.citations.length !== 1 || point.citations[0].excerpt !== point.text) {
          item("p", point.text, entry);
        }
        for (const citation of point.citations) displayCitation(citation, entry);
      }
    }
  } else if (data.definition_status === "defined") {
    item("h3", "Definition in the PDF", results);
    for (const definition of data.definitions) {
      displayCitation(definition.citation, results, definition.context);
    }
  } else if (evidence) {
    if (data.definition_status === "mentioned") item("h3", "Mentions in the PDF", results);
    if (data.table_cell) {
      const cell = data.table_cell;
      item("h3", "Table value from the PDF", results);
      item("p", data.answer + " · Physical page " + cell.page, results);
      item("p", "Row " + cell.row_label + " · Column " + cell.column_heading, results);
      for (const range of cell.reference_ranges || []) {
        item("p", "Reference range from the PDF · " + range, results);
      }
      for (const note of cell.footnotes) {
        item("p", "Footnote " + note.marker + " · Page " + note.page + " · " + note.text, results);
      }
    } else if (data.field_label) {
      item("p", data.field_label + " · " + data.answer, results);
    } else if (data.status === "insufficient_evidence" && data.retrieval && evidence.length) {
      item("h3", "Related excerpts", results);
    }
    if (!evidence.length && !data.message) item("p", "No supporting text was found.", results);
    const explained = new Set((data.explanations || []).map(
      (entry) => entry.citation.passage_id + ":" + entry.citation.excerpt
    ));
    for (const citation of evidence) {
      if (!explained.has(citation.passage_id + ":" + citation.excerpt)) displayCitation(citation, results);
    }
  }
  if (data.web_context) {
    item("h3", "External background · Wikipedia", results);
    const messages = {
      unavailable: "The Wikipedia provider is unavailable.",
      unsupported_topic: "This request does not match a configured public topic.",
      no_results: "Wikipedia returned no matching source.",
    };
    if (messages[data.web_context.status]) item("p", messages[data.web_context.status], results);
    for (const source of data.web_context.sources) {
      const entry = item("article", "", results);
      const link = item("a", source.title + " · " + source.provider, entry);
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      if (source.description) item("p", source.description, entry);
      if (source.excerpt) item("p", source.excerpt, entry);
    }
  }
  if (data.fields) {
    for (const [key, field] of Object.entries(data.fields)) {
      item("h3", key[0].toUpperCase() + key.slice(1), results);
      if (field.status === "missing") item("p", "Missing in readable text", results);
      for (const entry of field.values) displayCitation(entry.citation, results, entry.value);
    }
    if (data.suggestions.length) item("h3", "Suggestions", results);
    for (const suggestion of data.suggestions) {
      displayCitation(suggestion.citation, results, suggestion.message);
    }
  }
}

const queryLabels = {
  question: "Question",
  literal: "Word or phrase",
};
function updateTask() {
  const label = queryLabels[task.value];
  element("query-field").hidden = !label;
  element("query").required = Boolean(label);
  element("query-label").textContent = label || "Query";
  element("query").placeholder = task.value === "literal" ? "Enter the exact word or phrase."
    : "Ask about a fact, request a summary, or ask what a term means.";
  element("extraction-field").hidden = task.value !== "extract";
  element("external-field").hidden = task.value !== "question";
  element("external").checked = false;
  element("review").querySelector("button").textContent = ({
    question: "Ask question", literal: "Find matches", extract: "Extract data",
  })[task.value] || "Review";
}

task.addEventListener("change", updateTask);
documents.addEventListener("change", showDocument);

function uploadFile(file, progress, message) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/documents");
    xhr.setRequestHeader("Authorization", "Bearer " + token);
    xhr.setRequestHeader("Content-Type", "application/pdf");
    xhr.setRequestHeader("X-Filename", encodeURIComponent(file.name));
    xhr.responseType = "json";
    xhr.upload.addEventListener("progress", (event) => {
      if (!event.lengthComputable) return;
      const percent = Math.round(100 * event.loaded / event.total);
      progress.value = percent;
      message.textContent = "Uploading " + percent + "%";
    });
    xhr.upload.addEventListener("load", () => {
      progress.removeAttribute("value");
      message.textContent = "Reading PDF…";
    });
    xhr.addEventListener("load", () => {
      if (xhr.status === 201 && xhr.response) resolve(xhr.response);
      else reject(new Error(xhr.response?.error || "Upload failed (" + xhr.status + ")."));
    });
    xhr.addEventListener("error", () => reject(new Error("Upload interrupted. Check your connection and try again.")));
    xhr.send(file);
  });
}

element("upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = element("pdf").files[0];
  if (!file) return;
  const submit = event.currentTarget.querySelector("button");
  const message = element("upload-status");
  const progress = element("upload-progress");
  message.classList.remove("error");
  if (file.size > 20 * 1024 * 1024) {
    message.textContent = "Choose a PDF no larger than 20 MiB.";
    message.classList.add("error");
    return;
  }
  submit.disabled = true;
  progress.hidden = false;
  progress.value = 0;
  message.textContent = "Uploading…";
  try {
    const result = await uploadFile(file, progress, message);
    await loadDocuments(result.id);
    message.textContent = result.status === "readable" ? "PDF ready." : "PDF added. Check page availability.";
    element("pdf").value = "";
  } catch (error) {
    message.textContent = error.message;
    message.classList.add("error");
  } finally {
    submit.disabled = false;
    progress.hidden = true;
  }
});

element("review").addEventListener("submit", async (event) => {
  event.preventDefault();
  const id = documents.value;
  if (!id) {
    status.textContent = "Select a document before reviewing it.";
    return;
  }
  const submit = event.currentTarget.querySelector("button");
  submit.disabled = true;
  const currentSelection = selection;
  const requestedTask = task.value;
  const question = element("query").value;
  const heading = queryLabels[requestedTask] ? question : task.selectedOptions[0].textContent;
  status.classList.remove("error");
  status.textContent = "Reviewing…";
  results.setAttribute("aria-busy", "true");
  try {
    const data = await request("/api/documents/" + id + "/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task: requestedTask,
        query: question,
        document_type: element("document-type").value,
        external: element("external").checked,
        previous_turn: previousTurn,
        summary_turn: summaryTurn,
      }),
    });
    if (currentSelection === selection) {
      if (data.turn_id || data.followup !== "clarification") previousTurn = data.turn_id || null;
      if (data.summary_items) summaryTurn = data.turn_id || null;
      const turn = item("section", "", results);
      turn.className = "turn";
      item("h3", heading, turn);
      displayResult(data, turn);
      status.textContent = "";
      if (requestedTask === "question" && element("query").value === question) element("query").value = "";
    }
  } catch (error) {
    if (currentSelection === selection) {
      status.classList.add("error");
      status.textContent = error.message;
    }
  } finally {
    submit.disabled = false;
    results.setAttribute("aria-busy", "false");
  }
});

updateTask();
element("credentials").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  button.disabled = true;
  token = element("token").value.trim();
  try {
    await loadDocuments();
    element("token").value = "";
    element("sign-in").hidden = true;
    element("reviewer").hidden = false;
    element("sign-out").hidden = false;
  } catch (error) {
    element("login-status").textContent = error.message;
    token = "";
  } finally {
    button.disabled = false;
  }
});
element("sign-out").addEventListener("click", () => {
  token = "";
  resetPreview();
  location.reload();
});

