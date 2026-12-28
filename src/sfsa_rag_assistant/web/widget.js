/*
 * SFSA Assistant chat UI. Served by the API itself and shown in an iframe on
 * the wiki, so every call below is same-origin and carries the member's wiki
 * login cookie. Rules this file keeps:
 *   - text from the server is only ever set as plain text, never as HTML;
 *   - a link is rendered only if it is https and on an allow-listed host;
 *   - nothing is stored in the browser: the conversation lives in memory only.
 */
(function () {
  "use strict";

  var logEl = document.getElementById("log");
  var form = document.getElementById("form");
  var input = document.getElementById("q");
  var sendBtn = document.getElementById("send");
  var statusEl = document.getElementById("status");
  var noticeEl = document.getElementById("notice");
  var whoEl = document.getElementById("who");

  var turns = [];            // [{role, content}], last few sent along for context
  var citationHosts = [];
  var busy = false;
  var blocked = false;       // not logged in / service down: form stays locked
  var timer = null;
  var lastQuestionEl = null; // the question being answered, to scroll back to

  function lock(locked) {
    input.disabled = locked;
    sendBtn.disabled = locked;
  }

  function notice(text) {
    noticeEl.textContent = text;
    noticeEl.hidden = !text;
  }

  function block(text) {
    blocked = true;
    lock(true);
    notice(text);
  }

  function needLogin() {
    block("Please log in to the SFSA wiki, then reopen this assistant.");
  }

  function unavailable() {
    block("The assistant is unavailable right now. Please try again shortly.");
  }

  function linkFor(source) {
    if (!source.url) { return null; }
    try {
      var u = new URL(source.url);
      var ok = u.protocol === "https:" &&
        (source.kind === "web" || citationHosts.indexOf(u.hostname) !== -1);
      if (!ok) { return null; }
      var a = document.createElement("a");
      a.href = u.href;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = source.label;
      return a;
    } catch (e) {
      return null;
    }
  }

  // *Italic* inside a piece of text: single asterisks hugging words, not "2*3" or a lone "*".
  // (No regex lookbehind: older Safari cannot parse it, and the whole script would fail.)
  function appendItalic(parent, text) {
    var re = /(^|[^\w*])\*([^\s*](?:[^*\n]*[^\s*])?)\*(?![\w*])/g;
    var last = 0, m;
    while ((m = re.exec(text)) !== null) {
      var at = m.index + m[1].length;
      if (at > last) { parent.appendChild(document.createTextNode(text.slice(last, at))); }
      var em = document.createElement("em");
      em.textContent = m[2];
      parent.appendChild(em);
      last = re.lastIndex;
    }
    if (last < text.length) { parent.appendChild(document.createTextNode(text.slice(last))); }
  }

  // Bold (**text**) and italic (*text*) inside a line, as text nodes, <strong> and <em> only.
  function appendInline(parent, text) {
    var parts = text.split(/\*\*(?=\S)([^*]+?)\*\*/);
    parts.forEach(function (part, i) {
      if (!part) { return; }
      if (i % 2) {
        var strong = document.createElement("strong");
        appendItalic(strong, part);
        parent.appendChild(strong);
      } else {
        appendItalic(parent, part);
      }
    });
  }

  function element(tag, className) {
    var el = document.createElement(tag);
    if (className) { el.className = className; }
    return el;
  }

  // Answers come with light Markdown: headings, bullet and numbered lists, bold, tables.
  // As plain text they show up as stray #, * and | characters. Everything is built
  // from text nodes: nothing from the server is ever parsed as HTML.
  function renderAnswer(bubble, text) {
    var lines = text.replace(/\r\n?/g, "\n").split("\n");
    var list = null, listTag = null, table = null, para = null;

    function close() { list = null; listTag = null; table = null; para = null; }

    lines.forEach(function (raw) {
      var line = raw.trim();
      var m;
      if (!line) { close(); return; }
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(line)) { close(); bubble.appendChild(element("hr")); return; }
      if ((m = line.match(/^#{1,6}\s+(.*)$/)) || (m = line.match(/^\*\*([^*]+)\*\*:?$/))) {
        close();
        var heading = element("p", "h");
        appendInline(heading, m[1].replace(/\*\*/g, ""));
        bubble.appendChild(heading);
        return;
      }
      if (/^\|.*\|$/.test(line)) {
        para = null; list = null;
        if (/^\|[\s:|-]+\|$/.test(line)) { return; }          // the |---|---| separator row
        if (!table) { table = element("table"); bubble.appendChild(table); }
        var row = element("tr");
        line.slice(1, -1).split("|").forEach(function (cell) {
          var td = element(table.rows.length ? "td" : "th");
          appendInline(td, cell.trim());
          row.appendChild(td);
        });
        table.appendChild(row);
        return;
      }
      var bullet = raw.match(/^(\s*)[*\-\u2022]\s+(.*)$/);
      var number = raw.match(/^(\s*)(\d+)[.)]\s+(.*)$/);
      if (bullet || number) {
        var tag = bullet ? "ul" : "ol";
        var indent = (bullet || number)[1];
        var itemText = bullet ? bullet[2] : number[3];
        para = null; table = null;
        if (!list || listTag !== tag) {
          list = element(tag); listTag = tag; bubble.appendChild(list);
          // Items split by blank lines arrive as separate lists: keep the model's numbering
          if (number && parseInt(number[2], 10) > 1) { list.start = parseInt(number[2], 10); }
        }
        var li = element("li", indent.length >= 2 ? "sub" : "");
        appendInline(li, itemText);
        list.appendChild(li);
        return;
      }
      if (list && /^\s{2,}/.test(raw) && list.lastChild) {   // a wrapped list item
        appendInline(list.lastChild, " " + line);
        return;
      }
      list = null; table = null;
      if (!para) { para = element("p"); bubble.appendChild(para); } else { para.appendChild(document.createTextNode(" ")); }
      appendInline(para, line);
    });
  }

  function addMessage(kind, text, sources) {
    var wrap = document.createElement("div");
    wrap.className = "msg " + kind;
    var bubble = document.createElement("div");
    bubble.className = "bubble";
    if (kind === "assistant") {
      bubble.className += " rich";
      renderAnswer(bubble, text);
    } else {
      bubble.textContent = text;
    }
    wrap.appendChild(bubble);

    if (sources && sources.length) {
      var box = document.createElement("div");
      box.className = "sources";
      box.appendChild(document.createTextNode("Sources: "));
      sources.forEach(function (s, i) {
        if (i > 0) { box.appendChild(document.createTextNode(", ")); }
        box.appendChild(linkFor(s) || document.createTextNode(s.label));
      });
      wrap.appendChild(box);
    }
    logEl.appendChild(wrap);
    if (kind === "user") { lastQuestionEl = wrap; }
    if (kind === "assistant" && lastQuestionEl) {
      // Put the question at the top, so a long answer is read from its start.
      logEl.scrollTop += lastQuestionEl.getBoundingClientRect().top - logEl.getBoundingClientRect().top;
    } else {
      logEl.scrollTop = logEl.scrollHeight;
    }
  }

  function startStatus() {
    var seconds = 0;
    statusEl.textContent = "Thinking… (answers can take up to a minute or two)";
    timer = setInterval(function () {
      seconds += 1;
      statusEl.textContent = "Thinking… " + seconds + "s";
    }, 1000);
  }

  function stopStatus() {
    if (timer) { clearInterval(timer); timer = null; }
    statusEl.textContent = "";
  }

  function finish() {
    busy = false;
    stopStatus();
    if (!blocked) { lock(false); input.focus(); }
  }

  function send(question) {
    return fetch("/chat", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: question, conversation_history: turns.slice(-10) })
    }).then(function (r) {
      if (r.status === 200) {
        return r.json().then(function (d) {
          addMessage("assistant", d.response, d.sources);
          turns.push({ role: "user", content: question });
          turns.push({ role: "assistant", content: d.response });
          turns = turns.slice(-10);
        });
      }
      if (r.status === 401) { needLogin(); return null; }
      return r.json().catch(function () { return {}; }).then(function (d) {
        addMessage("error", typeof d.detail === "string" ? d.detail : "Something went wrong. Please try again.");
      });
    }).catch(function () {
      addMessage("error", "Couldn't reach the assistant. Check your connection and try again.");
    });
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    if (busy || blocked) { return; }
    var question = input.value.trim();
    if (!question) { return; }
    busy = true;
    lock(true);
    input.value = "";
    addMessage("user", question);
    startStatus();
    send(question).then(finish, finish);
  });

  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      form.requestSubmit ? form.requestSubmit() : sendBtn.click();
    }
  });

  fetch("/session", { credentials: "same-origin" }).then(function (r) {
    if (r.status === 401) { needLogin(); return; }
    if (r.status !== 200) { unavailable(); return; }
    return r.json().then(function (s) {
      whoEl.textContent = s.user;
      citationHosts = s.citation_hosts || [];
      if (s.max_question_chars) { input.maxLength = s.max_question_chars; }
      lock(false);
      input.focus();
    });
  }).catch(unavailable);
})();
