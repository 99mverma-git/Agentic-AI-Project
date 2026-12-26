// TelcoOne Support web UI. No build step: FastAPI serves this file as it is.
// All text from the API is added with textContent, never innerHTML, so
// neither a customer nor the LLM can inject HTML into the page.

const $ = (id) => document.getElementById(id);
const log = $("log"), scroll = $("scroll"), input = $("message"), picker = $("customer");

const AGENTS = {
  billing_agent: "Billing agent",
  network_agent: "Network agent",
  faq_agent: "FAQ agent",
  ticket_agent: "Ticket agent",
};
const ROUTE_AGENT = { billing: "billing_agent", network: "network_agent", faq: "faq_agent", ticket: "ticket_agent" };
const APPROVAL_QUESTION = "I have prepared this complaint ticket. Shall I raise it?";

let customerId = null;
let sessionId = null;
let busy = false;        // a request is running
let ticketOpen = false;  // a draft is waiting for the customer's decision

// ---------------------------------------------------------------- helpers
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c != null));
  return node;
}

async function api(path, { body, ...params } = {}) {
  const query = new URLSearchParams(params).toString();
  let response;
  try {
    response = await fetch(path + (query ? `?${query}` : ""), body && {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Can't reach the support service. Check that it is running.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : "Something went wrong. Please try again.";
    throw Object.assign(new Error(detail), { status: response.status });
  }
  return data;
}

const store = {   // localStorage can be blocked; the chat still works without it
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* ignore */ } },
};

const rupees = (n) => `Rs ${n.toLocaleString("en-IN", { minimumFractionDigits: n % 1 ? 2 : 0, maximumFractionDigits: 2 })}`;
const monthName = (ym) => new Date(`${ym}-01T00:00`).toLocaleDateString("en-IN", { month: "long" });
const dayName = (d) => new Date(`${d}T00:00`).toLocaleDateString("en-IN", { day: "numeric", month: "short" });
const dateTime = (s) => new Date(s.replace(" ", "T")).toLocaleString("en-IN",
  { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" }).replace(/\s(?=[ap]m)/i, "\u00a0");
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);

// The small part of Markdown that LLMs use in chat: bold, code, lists, headings.
function inline(text) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/).filter(Boolean).map((part) => {
    if (/^\*\*[^*]+\*\*$/.test(part)) return el("strong", { textContent: part.slice(2, -2) });
    if (/^`[^`]+`$/.test(part)) return el("code", { textContent: part.slice(1, -1) });
    return part;
  });
}

function richText(text) {
  const box = el("div", { className: "text" });
  let list = null, paragraph = null;
  for (const line of text.split("\n")) {
    const bullet = line.match(/^\s*[-*•]\s+(.*)/);
    const number = line.match(/^\s*(\d+)[.)]\s+(.*)/);
    if (bullet || number) {
      const tag = bullet ? "UL" : "OL";
      if (list?.tagName !== tag) {
        list = el(tag.toLowerCase());
        if (number) list.start = Number(number[1]);
        box.append(list);
      }
      list.append(el("li", {}, ...inline(bullet ? bullet[1] : number[2])));
      paragraph = null;
    } else if (!line.trim()) {
      paragraph = null;             // a blank line does not end a list: LLMs often put one between items
    } else {
      const heading = line.match(/^#{1,6}\s+(.*)/);
      list = null;
      if (paragraph && !heading) {
        paragraph.append(el("br"), ...inline(line));
      } else {
        const p = el("p", {}, ...(heading ? [el("strong", {}, ...inline(heading[1]))] : inline(line)));
        box.append(p);
        paragraph = heading ? null : p;
      }
    }
  }
  return box;
}

// ---------------------------------------------------------------- conversation
function add(node) {
  for (const old of log.querySelectorAll(".intro, .next")) old.remove();
  log.append(node);
  scroll.scrollTop = scroll.scrollHeight;
  return node;
}

const addCustomer = (text) => add(el("div", { className: "msg customer" },
  el("span", { className: "sr", textContent: "You: " }), text));

function addAgent(agent, text, sources = []) {
  const names = sources.map((s) => capital(s.replace(/\.md$/, "").replaceAll("_", " ")));
  add(el("div", { className: "msg" },
    el("p", { className: "agent-name", textContent: AGENTS[agent] ?? "Support assistant" }),
    richText(text),
    names.length ? el("p", { className: "sources", textContent: `Policies checked: ${names.join(", ")}` }) : null));
}

function addWaiting() {
  const label = el("span", { textContent: "Working on it…" });
  const node = add(el("div", { className: "waiting" },
    el("span", { className: "bars", ariaHidden: "true" }, el("i"), el("i"), el("i")), label));
  const timer = setTimeout(() => { label.textContent = "Still working. A local model can take a minute."; }, 12000);
  return () => { clearTimeout(timer); node.remove(); };
}

function addProblem(text, action, onAction) {
  const button = el("button", { type: "button", className: "btn quiet", textContent: action });
  const node = add(el("div", { className: "problem" }, el("span", { textContent: text }), button));
  button.onclick = () => { if (!busy) { node.remove(); onAction(); } };
}

const starterList = (texts) => el("div", { className: "starters" }, ...texts.map((text) =>
  el("button", { type: "button", textContent: text, onclick: () => send(text) })));

// Next questions under the latest reply. add() removes them when the chat moves on.
function addSuggestions(texts = []) {
  if (!texts.length) return;
  add(el("section", { className: "next" }, el("p", { textContent: "You can ask next" }), starterList(texts)));
}

function addIntro(account) {
  const [bill, previous] = account.bills;
  const starters = [
    bill && previous && bill.total > previous.total ? "Why is my bill so high this month?" : "Explain my latest bill",
    "No internet since morning",
    "How long do refunds take?",
    bill?.vas > 0 ? "Raise a complaint about the caller tune charge"
      : bill?.roaming > 0 ? "Raise a complaint about the roaming charge"
      : "Raise a complaint about slow data",
  ];
  log.replaceChildren(el("section", { className: "intro" },
    el("h2", { textContent: `Hello ${account.customer.name.split(" ")[0]}, how can we help?` }),
    el("p", { textContent: "Ask about your bill, the network, or our policies. If you need to complain, the assistant drafts a ticket and you decide whether to raise it." }),
    starterList(starters)));
}

function addTicket(draft) {
  ticketOpen = true;
  const title = el("h3", { textContent: "Complaint ticket", tabIndex: -1 });
  const state = el("span", { textContent: "Draft, not raised yet" });
  const summary = el("textarea", { value: draft.summary, maxLength: 2000 });
  const raise = el("button", { type: "button", className: "btn primary", textContent: "Raise ticket" });
  const discard = el("button", { type: "button", className: "btn quiet", textContent: "Discard draft" });
  const field = el("label", {}, "What we'll send to the support team. You can edit it.", summary);
  const actions = el("div", { className: "actions" }, raise, discard);
  const fact = (name, value) => el("div", {}, el("dt", { textContent: name }), el("dd", { textContent: value }));
  const card = el("section", { className: "ticket", ariaLabel: "Complaint ticket draft" },
    el("header", {}, title, state),
    el("div", { className: "body" },
      el("dl", { className: "facts" }, fact("Category", capital(draft.category)), fact("Priority", draft.priority)),
      field, actions));

  summary.oninput = () => { raise.disabled = !summary.value.trim(); };

  async function decide(approved) {
    if (busy) return;
    const text = summary.value.trim();
    for (const control of [summary, raise, discard]) control.disabled = true;
    setBusy(true);
    const stopWaiting = addWaiting();
    try {
      const reply = await api("/chat/approve", { body: {
        customer_id: customerId, session_id: sessionId, approved,
        summary: approved && text !== draft.summary ? text : null,
      } });
      stopWaiting();
      ticketOpen = false;
      card.classList.add("done");
      card.ariaLabel = "Complaint ticket";
      state.textContent = reply.ticket_id ? `Raised as TKT-${reply.ticket_id}` : "Discarded";
      field.replaceWith(el("p", { className: "summary", textContent: approved ? text : draft.summary }));
      actions.remove();
      addAgent("ticket_agent", reply.answer);
      addSuggestions(reply.suggestions);
      if (reply.ticket_id) loadAccount().catch(() => {});   // the ticket exists even if the panel can't refresh
    } catch (error) {
      stopWaiting();
      for (const control of [summary, raise, discard]) control.disabled = false;
      if (error.status === 409) addProblem("This ticket was already handled, maybe in another tab.", "Reload chat", openSession);
      else addProblem(error.message, "Reload chat", openSession);
    }
    setBusy(false);
    if (!ticketOpen) input.focus();
  }
  raise.onclick = () => decide(true);
  discard.onclick = () => decide(false);

  add(card);
  title.focus({ preventScroll: true });
}

async function send(text) {
  if (busy || ticketOpen) return;
  addCustomer(text);
  await request(text);
}

async function request(text) {
  setBusy(true);
  const stopWaiting = addWaiting();
  try {
    const reply = await api("/chat", { body: { customer_id: customerId, session_id: sessionId, message: text } });
    stopWaiting();
    addAgent(ROUTE_AGENT[reply.route], reply.answer, reply.sources);
    if (reply.status === "awaiting_approval") addTicket(reply.ticket);
    else addSuggestions(reply.suggestions);
  } catch (error) {
    stopWaiting();
    if (error.status === 409) addProblem("A ticket is waiting for your decision in this chat.", "Show ticket", openSession);
    else addProblem(error.message, "Try again", () => request(text));
  }
  setBusy(false);
  if (!ticketOpen) input.focus();
}

function setBusy(value) {
  busy = value;
  picker.disabled = $("new-chat").disabled = busy;
  $("send").disabled = busy || ticketOpen;
  input.disabled = ticketOpen;
  $("hold").hidden = !ticketOpen;
  scroll.scrollTop = scroll.scrollHeight;   // the hint above changes the height of the chat area
}

// ---------------------------------------------------------------- account panel
async function loadAccount() {
  const [account, tickets] = await Promise.all([
    api("/account", { customer_id: customerId }), api("/tickets", { customer_id: customerId })]);
  const { customer, bills: [bill, previous], usage, outages } = account;
  const small = (text) => el("p", { className: "small", textContent: text });
  const section = (title, ...children) => el("section", {}, el("h2", { textContent: title }), ...children);
  const parts = [el("section", { className: "who" },
    el("strong", { textContent: customer.name }),
    small(`${customer.customer_id}, ${customer.city}`),
    small(`${customer.plan_name}, ${rupees(customer.plan_price)} a month`))];

  for (const o of outages) {
    const late = new Date(o.eta.replace(" ", "T")) < new Date();
    parts.push(el("section", { className: "outage" },
      el("h2", { textContent: `Outage in ${o.area}, ${o.city}` }),
      el("p", { textContent: o.issue }),
      small(`${late ? "Fix was expected by" : "Fix expected by"} ${dateTime(o.eta)}`)));
  }

  if (bill) {
    const lines = [["Plan", "plan_charge"], ["Extra data", "extra_data"], ["Roaming", "roaming"],
      ["Add-on services", "vas"], ["GST", "tax"]].filter(([, key]) => bill[key] > 0);
    const change = previous ? bill.total - previous.total : 0;
    parts.push(section(`${monthName(bill.month)} bill`,
      el("p", { className: "total", textContent: rupees(bill.total) }),
      small(bill.status === "PAID" ? "Paid" : `Unpaid, due ${dayName(bill.due_date)}`),
      change ? small(`${rupees(Math.abs(change))} ${change > 0 ? "more" : "less"} than ${monthName(previous.month)}`) : null,
      el("dl", { className: "lines" }, ...lines.map(([name, key]) =>
        el("div", { className: previous && key !== "tax" && bill[key] > previous[key] ? "new" : "" },
          el("dt", { textContent: name }), el("dd", { textContent: rupees(bill[key]) }))))));
  }

  if (usage) {
    const { data_gb: used, data_limit_gb: limit } = usage;
    const unlimited = limit >= 999;                    // how the demo data marks unlimited plans
    const over = used - limit;
    const scale = Math.max(used, limit);
    const meter = unlimited ? null : el("div", { className: "meter", ariaHidden: "true" });
    if (meter) {
      if (over > 0) {
        const extra = el("i", { className: "over" });
        extra.style.width = "100%";
        meter.append(extra);
      }
      const within = el("i");
      within.style.width = `${(Math.min(used, limit) / scale) * 100}%`;
      meter.append(within);
    }
    parts.push(section(`Data used in ${monthName(usage.month)}`, meter,
      el("p", { textContent: unlimited ? `${used} GB on an unlimited plan` : `${used} GB used, ${limit} GB included` }),
      over > 0 ? small(`${over} GB over your limit`) : null));
  }

  parts.push(section("My tickets", tickets.length
    ? el("ul", { className: "tickets" }, ...tickets.map((t) => el("li", {},
        el("strong", { textContent: `TKT-${t.ticket_id}` }), ` ${capital(t.status.toLowerCase())}, ${t.priority}`,
        el("p", { textContent: t.summary }))))
    : small("No tickets yet. Ask the assistant to raise a complaint.")));

  $("account").replaceChildren(...parts);
  return account;
}

// ---------------------------------------------------------------- sessions
function newSession() {
  // Not crypto.randomUUID(): browsers hide it on plain http:// addresses other than localhost.
  const bytes = crypto.getRandomValues(new Uint8Array(12));
  sessionId = `web-${Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("")}`;
  store.set(`session:${customerId}`, sessionId);
}

// Load the customer's current chat from the server, including a ticket still waiting for a decision.
async function openSession() {
  ticketOpen = false;
  setBusy(true);
  log.replaceChildren();
  try {
    const where = { customer_id: customerId, session_id: sessionId };
    const [account, history, pending, suggestions] = await Promise.all([
      loadAccount(), api("/history", where), api("/chat/pending", where),
      api("/chat/suggestions", where)]);
    if (!history.length) addIntro(account);
    for (const m of history) m.role === "customer" ? addCustomer(m.content) : addAgent(m.role, m.content);
    const last = history.at(-1);
    if (pending.ticket) {
      addAgent("ticket_agent", APPROVAL_QUESTION);
      addTicket(pending.ticket);
    } else if (last?.role === "customer") {
      addProblem("This message did not get a reply.", "Ask again", () => request(last.content));
    } else {
      addSuggestions(suggestions);
    }
  } catch (error) {
    log.replaceChildren();
    addProblem(error.message, "Try again", openSession);
  }
  setBusy(false);
}

function openCustomer(id) {
  customerId = id;
  store.set("customer", id);
  sessionId = store.get(`session:${id}`);
  if (!sessionId) newSession();
  return openSession();
}

async function start() {
  try {
    const customers = await api("/customers");
    picker.replaceChildren(...customers.map((c) =>
      el("option", { value: c.customer_id, textContent: `${c.name} (${c.customer_id})` })));
    const saved = store.get("customer");
    picker.value = customers.some((c) => c.customer_id === saved) ? saved : customers[0].customer_id;
    await openCustomer(picker.value);
  } catch (error) {
    log.replaceChildren();
    addProblem(error.message, "Try again", start);
  }
}

// ---------------------------------------------------------------- theme
// index.html sets the first theme before the page is drawn.
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("theme").ariaLabel = $("theme").title = `Switch to ${theme === "dark" ? "light" : "dark"} theme`;
}
setTheme(document.documentElement.dataset.theme);
$("theme").addEventListener("click", () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  store.set("theme", theme);
  setTheme(theme);
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (event) => {
  if (!store.get("theme")) setTheme(event.matches ? "dark" : "light");
});

// ---------------------------------------------------------------- events
function fitInput() {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
}
input.addEventListener("input", fitInput);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});
$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text || busy || ticketOpen || !customerId) return;
  input.value = "";
  fitInput();
  send(text);
});
picker.addEventListener("change", () => openCustomer(picker.value));
$("new-chat").addEventListener("click", () => {
  if (!customerId) return;
  newSession();
  openSession().then(() => input.focus());
});
for (const button of document.querySelectorAll("[data-show]")) {
  button.addEventListener("click", () => {
    document.body.dataset.view = button.dataset.show;
    for (const b of document.querySelectorAll("[data-show]")) b.ariaPressed = String(b === button);
  });
}

start();
