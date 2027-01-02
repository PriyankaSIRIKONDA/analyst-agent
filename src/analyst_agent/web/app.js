"use strict";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
let thread = null;
let demo = false;

// Everything from the server goes through textContent, never innerHTML: answers and rows come
// from a model and a database, and neither is trusted to be plain text.
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

function svg(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== null) node.textContent = text;
  return node;
}

const format = (v) =>
  typeof v === "number" ? v.toLocaleString(undefined, { maximumFractionDigits: 2 }) : String(v ?? "");
// years and ids should not become "2,024"
const label = (v) => String(v ?? "");

function hover(node, text) {
  const tip = $("tip");
  node.addEventListener("pointermove", (e) => {
    tip.textContent = text;
    tip.hidden = false;
    const left = Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = `${left}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
  node.addEventListener("pointerleave", () => { tip.hidden = true; });
}

// Drawn at the card's real width, so the text keeps its size on a phone.
const chartWidth = () => Math.max($("answers").clientWidth - 42, 260);

function bars(points) {
  const width = chartWidth(), row = 32, right = 90, left = Math.min(200, width * 0.38);
  const letters = Math.floor(left / 7.6);
  const height = points.length * row + 8;
  const max = Math.max(...points.map((p) => p.y));
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, class: "chart", role: "img",
    "aria-label": "Bar chart of the result; the table below holds the same values" });
  points.forEach((p, i) => {
    const y = i * row + 6, w = Math.max((p.y / max) * (width - left - right), 2);
    const name = p.x.length > letters ? p.x.slice(0, letters - 1) + "…" : p.x;
    root.append(svg("text", { x: left - 10, y: y + 15, "text-anchor": "end" }, name));
    const r = Math.min(4, w);
    root.append(svg("path", { class: "mark",
      d: `M${left},${y} h${w - r} a${r},${r} 0 0 1 ${r},${r} v${20 - 2 * r} a${r},${r} 0 0 1 ${-r},${r} h${r - w} z` }));
    root.append(svg("text", { x: left + w + 8, y: y + 15, class: "value" }, format(p.y)));
    const hit = svg("rect", { x: 0, y: y - 6, width, height: row, class: "hit" });
    hover(hit, `${p.x}: ${format(p.y)}`);
    root.append(hit);
  });
  root.append(svg("line", { x1: left, x2: left, y1: 0, y2: height, class: "axis" }));
  return root;
}

function line(points) {
  const width = chartWidth(), height = 240, left = 8, right = 80, top = 16, bottom = 34;
  const max = Math.max(...points.map((p) => p.y));
  const px = (i) => left + (i / (points.length - 1)) * (width - left - right);
  const py = (v) => top + (1 - v / max) * (height - top - bottom);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, class: "chart", role: "img",
    "aria-label": "Line chart of the result; the table below holds the same values" });
  root.append(svg("line", { x1: left, x2: width - right, y1: py(0), y2: py(0), class: "axis" }));
  root.append(svg("path", { class: "line",
    d: points.map((p, i) => `${i ? "L" : "M"}${px(i)},${py(p.y)}`).join(" ") }));
  const every = Math.ceil(points.length / Math.floor((width - left - right) / 84));
  points.forEach((p, i) => {
    if (i % every === 0) {
      root.append(svg("text", { x: px(i), y: height - 10,
        "text-anchor": i === 0 ? "start" : "middle" }, p.x));
    }
    if (points.length <= 24) {
      root.append(svg("circle", { cx: px(i), cy: py(p.y), r: 5, class: "dot" }));
    }
    const band = (width - left - right) / (points.length - 1);
    const hit = svg("rect", { x: px(i) - band / 2, y: 0, width: band, height, class: "hit" });
    hover(hit, `${p.x}: ${format(p.y)}`);
    root.append(hit);
  });
  const last = points[points.length - 1];
  root.append(svg("text", { x: px(points.length - 1) + 10, y: py(last.y) + 4, class: "value" },
    format(last.y)));
  return root;
}

// A chart only when the shape of the data asks for one: a label column and a number column.
function chart(columns, rows) {
  if (columns.length !== 2 || rows.length < 2) return null;
  if (!rows.every((r) => typeof r[1] === "number" && r[1] >= 0 && r[0] !== null)) return null;
  const points = rows.map((r) => ({ x: label(r[0]), y: r[1] }));
  if (!points.some((p) => p.y > 0)) return null;
  const isTime = points.every((p) => /^(19|20)\d\d(-\d\d){0,2}$/.test(p.x));
  if (isTime && points.length > 2) {
    return line([...points].sort((a, b) => a.x.localeCompare(b.x)));
  }
  return points.length <= 12 ? bars(points) : null;
}

function table(columns, rows) {
  const numeric = columns.map((_, i) => rows.every((r) => typeof r[i] === "number"));
  const head = el("tr", {}, ...columns.map((c, i) => el("th", numeric[i] ? { class: "num" } : {}, c)));
  const body = rows.map((r) => el("tr", {}, ...r.map((v, i) =>
    el("td", numeric[i] ? { class: "num" } : {}, /year|_id$|^id$/i.test(columns[i]) ? label(v) : format(v)))));
  return el("div", { class: "table" },
    el("table", {}, el("thead", {}, head), el("tbody", {}, ...body)));
}

function fold(title, node, open = false) {
  const box = el("details", {}, el("summary", {}, title), node);
  box.open = open;
  return box;
}

function show(question, data) {
  const card = el("article", {}, el("h2", {}, question),
    el("p", { class: "answer" }, data.answer.answer));
  if (data.unsupported_numbers.length) {
    card.append(el("p", { class: "warning" },
      `Check this answer: ${data.unsupported_numbers.join(", ")} is not in the data it was written from.`));
  }
  if (data.note) card.append(el("p", { class: "warning" }, data.note));
  if (data.rows.length) {
    const picture = chart(data.columns, data.rows);
    if (picture) card.append(picture);
    const count = `${data.rows.length}${data.truncated ? "+" : ""} row${data.rows.length > 1 ? "s" : ""}`;
    card.append(fold(`Data (${count})`, table(data.columns, data.rows)));
  }
  if (data.answer.sql) card.append(fold("SQL", el("pre", {}, data.answer.sql)));
  if (data.answer.citations.length) {
    card.append(fold(`Documents (${data.answer.citations.length})`,
      el("pre", {}, data.answer.citations.join("\n"))));
  }
  const cost = data.cost_usd === null ? "" : ` · $${data.cost_usd.toFixed(5)}`;
  card.append(el("p", { class: "meta" }, `${(data.latency_ms / 1000).toFixed(1)} s${cost}`));
  if (data.answer_id && !demo) card.append(rating(data.answer_id));
  $("answers").prepend(card);
}

// "Wrong" and "Not clear" are two questions: a wrong number needs another query, an unclear answer
// needs another way to show the same number.
function rating(id) {
  const box = el("div", { class: "rating", role: "group", "aria-label": "Did this help?" },
    el("span", {}, "Did this help?"));
  for (const [value, word] of [["helpful", "Yes"], ["wrong", "Wrong"], ["unclear", "Not clear"]]) {
    const button = el("button", { type: "button", class: "quiet", "aria-pressed": "false" }, word);
    button.addEventListener("click", async () => {
      const response = await fetch(`/answers/${id}/feedback`,
        { method: "POST", headers: headers(), body: JSON.stringify({ value }) }).catch(() => null);
      if (!response || !response.ok) {
        $("notice").textContent = "Your feedback could not be saved. Please try again.";
        return;
      }
      for (const other of box.querySelectorAll("button")) {
        other.setAttribute("aria-pressed", String(other === button));
      }
    });
    box.append(button);
  }
  return box;
}

// For admins: how many answers nobody had to ask again or called wrong.
async function loadQuality() {
  const data = await fetch("/quality", { headers: headers() }).then((r) => (r.ok ? r.json() : null));
  if (!data || !data.answers) return null;
  const headline = data.without_asking_again, labels = data.labels;
  const percent = (v) => `${Math.round(v * 100)}%`;
  const card = el("article", {}, el("h2", {}, `Answers of the last ${data.days} days`));
  card.append(el("p", { class: "answer" }, headline.of
    ? `${headline.count} of ${headline.of} answers show no sign of a problem (${percent(headline.share)}, `
      + `likely between ${percent(headline.interval[0])} and ${percent(headline.interval[1])}).`
    : "It is too early to say: every answer is less than 15 minutes old."));
  card.append(table(["What happened", "Answers"], [
    ["Used or marked as helpful", labels.success], ["Wrong, or no answer", labels.correctness_failure],
    ["Right, but not clear or not trusted", labels.trust_failure],
    ["No reaction", labels.unknown], ["Too early to say", labels.open]]));
  card.append(el("p", { class: "meta" }, data.note));
  if (data.failures.length) {
    card.append(fold(`Answers to look at (${data.failures.length})`, table(["Question", "Problem"],
      data.failures.map((f) => [f.question, f.label === "trust_failure" ? "Not clear" : "Wrong"]))));
  }
  return card;
}

// A query that needs a human: show it, then look for the decision until the answer is there.
function showWaiting(question, data) {
  const state = el("p", { class: "answer" }, "Waiting for a reviewer.");
  const card = el("article", {}, el("h2", {}, question), state,
    el("p", { class: "warning" }, data.reasons.join(" ")),
    fold("SQL", el("pre", {}, data.sql), true));
  $("answers").prepend(card);
  const look = async () => {
    const response = await fetch(`/approvals/${data.approval_id}`, { headers: headers() })
      .catch(() => null);
    const item = response && response.ok ? await response.json() : { status: "pending" };
    if (item.status === "approved" && item.result) {
      card.remove();
      show(question, item.result);
    } else if (item.status === "rejected") {
      state.textContent = "A reviewer rejected this query.";
    } else if (item.status === "expired") {
      state.textContent = "This request has expired. Ask the question again.";
    } else if (card.isConnected) {
      setTimeout(look, 5000);
    }
  };
  setTimeout(look, 5000);
}

async function loadReviews() {
  const who = await fetch("/me", { headers: headers() }).then((r) => (r.ok ? r.json() : null));
  $("reviews").replaceChildren();
  const limits = who ? Object.values(who.rows).map((v) => v.join(", ") || "nothing") : [];
  if (who && who.min_group_size) limits.push(`groups of at least ${who.min_group_size} people`);
  $("scope").textContent = limits.length ? `You see: ${limits.join("; ")}.` : "";
  if (who && who.admin) {
    const card = await loadQuality();
    if (card) $("reviews").append(card);
  }
  if (!who || !who.approve) return;
  const items = await fetch("/approvals?status=pending", { headers: headers() })
    .then((r) => (r.ok ? r.json() : []));
  const cards = [];
  for (const item of items.filter((i) => i.requester !== who.user)) {
    const card = el("article", {}, el("h2", {}, `${item.requester} asks for your review`),
      el("p", { class: "answer" }, item.question),
      el("p", { class: "warning" }, item.reasons.join(" ")), el("pre", {}, item.sql));
    const decide = (word, style) => {
      const button = el("button", { type: "button", class: style }, word);
      button.addEventListener("click", async () => {
        button.disabled = true;
        const response = await fetch(`/approvals/${item.id}/${word.toLowerCase()}`,
          { method: "POST", headers: headers() });
        if (response.ok) card.remove();
        else $("notice").textContent = reason(response.status, await response.json().catch(() => null));
      });
      return button;
    };
    card.append(el("div", { class: "actions" }, decide("Approve", ""), decide("Reject", "quiet")));
    cards.push(card);
  }
  $("reviews").append(...cards);
}

function headers() {
  const out = { "Content-Type": "application/json" };
  const key = $("key").value.trim();
  if (key) out["Authorization"] = `Bearer ${key}`;
  return out;
}

function reason(status, body) {
  const detail = body && body.detail;
  if (status === 401) return "This server needs an API key. Enter yours next to the button.";
  if (status === 429) return "You have reached the question limit. Please try again later.";
  if (detail && typeof detail === "object" && detail.error) return detail.error;
  return typeof detail === "string" ? detail : "Something went wrong. Please try again.";
}

async function ask(question) {
  $("send").disabled = true;
  $("notice").textContent = "Working on it…";
  try {
    const response = await fetch("/ask", { method: "POST", headers: headers(),
      body: JSON.stringify(thread ? { question, thread_id: thread } : { question }) });
    const body = await response.json().catch(() => null);
    if (!response.ok) {
      $("notice").textContent = reason(response.status, body);
      return;
    }
    thread = body.thread_id;
    $("new").hidden = false;
    $("notice").textContent = "";
    $("question").value = "";
    if (response.status === 202) showWaiting(question, body);
    else show(question, body);
  } catch {
    $("notice").textContent = "The server did not answer. Check your connection and try again.";
  } finally {
    $("send").disabled = false;
  }
}

$("ask").addEventListener("submit", (e) => {
  e.preventDefault();
  const question = $("question").value.trim();
  if (question) ask(question);
});
$("key").addEventListener("change", loadReviews);
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!$("send").disabled) $("ask").requestSubmit();
  }
});
$("new").addEventListener("click", () => {
  thread = null;
  $("answers").replaceChildren();
  $("new").hidden = true;
  $("question").focus();
});

fetch("/meta").then((r) => r.json()).then((meta) => {
  demo = meta.public_demo;
  if (!demo && !meta.needs_key) loadReviews(); // a local server without keys
  $("key-box").hidden = demo || !meta.needs_key;
  if (demo) $("intro").textContent += " This demo runs on an invented shop: 500 customers, 2,500 orders.";
  for (const text of meta.examples) {
    const button = el("button", { type: "button" }, text);
    button.addEventListener("click", () => { $("question").value = text; $("ask").requestSubmit(); });
    $("examples").append(button);
  }
}).catch(() => {});
