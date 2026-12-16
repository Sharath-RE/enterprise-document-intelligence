const element = (id) => document.getElementById(id);
const documents = element("documents");
const status = element("status");
const results = element("results");
const task = element("task");

let token = "";
let previousTurn = null;
let summaryTurn = null;
let selection = 0;
async function request(path, options = {}) {
  const headers = new Headers(options.headers);
  if (token) headers.set("Authorization", "Bearer " + token);
  const response = await fetch(path, { ...options, headers });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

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
  const id = documents.value;
  const currentSelection = selection;
  const label = element("document-status");
  label.textContent = "";
  if (!id) return;
  try {
    const data = await request("/api/documents/" + id);
    if (currentSelection !== selection) return;
    const unavailable = data.pages.filter((page) => page.status !== "readable");
    label.textContent = [
      data.pages.length + " page(s)",
      unavailable.length
        ? "Text unavailable on " + unavailable.map((page) => "page " + page.number).join(", ")
        : "",
    ].filter(Boolean).join(". ");
  } catch (error) {
    if (currentSelection === selection) label.textContent = error.message;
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
    } catch (error) {
      preview.textContent = error.message;
    } finally {
      preview.hidden = false;
      button.disabled = false;
      button.setAttribute("aria-expanded", "true");
    }
  });
}

function displayResult(data) {
  results.replaceChildren();
  const evidence = data.citations || data.points || data.findings;
  status.textContent = data.message || "Review complete.";
  if (data.unavailable_pages?.length) {
    item("p", "Unreadable pages: " + data.unavailable_pages.join(", "), results);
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
      for (const note of cell.footnotes) {
        item("p", "Footnote " + note.marker + " · Page " + note.page + " · " + note.text, results);
      }
    } else if (data.answer_method === "extractive") item("h3", "Answer from the PDF", results);
    else if (data.retrieval && evidence.length) item("h3", "Related excerpts", results);
    if (!evidence.length && !data.message) item("p", "No supporting text was found.", results);
    const explained = new Set((data.explanations || []).map(
      (entry) => entry.citation.passage_id + ":" + entry.citation.excerpt
    ));
    for (const citation of evidence) {
      if (!explained.has(citation.passage_id + ":" + citation.excerpt)) displayCitation(citation, results);
    }
  }
  if (data.web_context) {
    item("h3", "Web context", results);
    const messages = {
      unavailable: "The Wikipedia provider is unavailable.",
      unsupported_topic: "This term is outside the supported public topic list.",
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
  sentence: "Source sentence",
  definition: "Term",
};
function updateTask() {
  const label = queryLabels[task.value];
  element("query-field").hidden = !label;
  element("query").required = Boolean(label);
  element("query-label").textContent = label || "Query";
  element("count-field").hidden = task.value !== "summary";
  element("external-field").hidden = !["definition", "question"].includes(task.value);
  element("external").checked = false;
}

task.addEventListener("change", updateTask);
element("summary-mode").addEventListener("change", () => {
  element("count").value = element("summary-mode").value === "detailed" ? 10 : 5;
});
documents.addEventListener("change", () => {
  status.textContent = documents.value ? "" : "Choose a PDF to get started.";
  showDocument();
});

element("upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = element("pdf").files[0];
  if (!file) return;
  const submit = event.currentTarget.querySelector("button");
  submit.disabled = true;
  status.textContent = "Reading PDF…";
  try {
    const result = await request("/api/documents", {
      method: "POST",
      headers: { "Content-Type": "application/pdf", "X-Filename": encodeURIComponent(file.name) },
      body: file,
    });
    await loadDocuments(result.id);
    status.textContent = result.status === "readable" ? "PDF ready." : "PDF added. Check page availability.";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    submit.disabled = false;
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
  results.replaceChildren();
  const currentSelection = selection;
  status.textContent = "Reviewing…";
  try {
    const data = await request("/api/documents/" + id + "/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task: task.value,
        query: element("query").value,
        count: element("count").valueAsNumber,
        external: element("external").checked,
        mode: element("summary-mode").value,
        previous_turn: previousTurn,
        summary_turn: summaryTurn,
      }),
    });
    if (currentSelection === selection) {
      if (data.turn_id || data.followup !== "clarification") previousTurn = data.turn_id || null;
      if (data.summary_items) summaryTurn = data.turn_id || null;
      displayResult(data);
    }
  } catch (error) {
    if (currentSelection === selection) status.textContent = error.message;
  } finally {
    submit.disabled = false;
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
element("sign-out").addEventListener("click", () => location.reload());

