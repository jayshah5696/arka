const $ = (s) => document.querySelector(s),
  panel = $("section"),
  alertBox = $("[role=alert]");
const token = location.hash.slice(1) || sessionStorage.arka;
if (token) {
  sessionStorage.arka = token;
  history.replaceState(null, "", "/");
}
let state,
  timer,
  dirty = false,
  revision = 0;
const esc = (v) =>
  String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const options = (values, current) =>
  values
    .map((v) => `<option ${v === current ? "selected" : ""}>${esc(v)}</option>`)
    .join("");
const money = (v) => (v == null ? "N/A" : "$" + Number(v).toFixed(5));
const badge = (s, ok = s === "completed" || s === "resumed") =>
  `<span class="tag ${ok ? "" : "bad"}">${esc(s)}</span>`;
const detail = (title, data) =>
  `<details><summary>${esc(title)}</summary><pre>${esc(JSON.stringify(data, null, 2))}</pre></details>`;
const table = (headers, rows) =>
  `<div class="box"><table><thead><tr>${headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((col) => `<td>${col}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
function error(message) {
  alertBox.textContent = message;
  alertBox.hidden = !message;
  if (message) alertBox.scrollIntoView({ block: "nearest" });
}
window.onunhandledrejection = (e) =>
  error(e.reason?.message ?? String(e.reason));
async function api(action, data = {}, signal) {
  const res = await fetch("/" + action, {
    method: "POST",
    signal,
    headers: {
      Authorization: "Bearer " + token,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(data),
  });
  if (res.status === 403)
    throw Error("Open the private link printed by arka view.");
  const result = await res.json();
  if (!res.ok) throw Error(result);
  return result;
}
async function refresh() {
  state = await api("state");
  $("#root").textContent = state.root;
  $("#live").textContent =
    state.active && state.code === null ? "Console • Running" : "Console";
}
function page(tab, title, context = "Workspace") {
  clearTimeout(timer);
  revision++;
  dirty = false;
  error(state.warnings.join("\n"));
  $("h1").textContent = title;
  $("#context").textContent = context;
  document
    .querySelectorAll("nav button")
    .forEach((b) => b.classList.toggle("selected", b.id === tab));
  $("#create").hidden = tab === "configs";
}
function leave() {
  return !dirty || confirm("Discard unsaved YAML changes?");
}
window.onbeforeunload = (e) => {
  if (dirty || activeDraft) {
    e.preventDefault();
    e.returnValue = true;
  }
};
const dropped = (r) =>
  r.stage_yields.reduce((sum, s) => sum + s.dropped_count, 0);
function metrics(data) {
  return (
    '<div class="metrics">' +
    Object.entries(data)
      .map(([k, v]) => `<div><small>${esc(k)}</small><b>${esc(v)}</b></div>`)
      .join("") +
    "</div>"
  );
}
function runs() {
  page("runs", "Runs");
  const list = state.runs;
  panel.innerHTML =
    metrics({
      "Saved runs": list.length,
      Completed: list.filter((r) => r.status === "completed").length,
      Failed: list.filter((r) => r.status === "failed").length,
      Configs: state.configs.length,
    }) +
    `<div class="bar"><h2>Experiment history</h2><div class="row"><input type="search" placeholder="Filter runs" aria-label="Filter runs"><button id="reload">Refresh</button></div></div><article></article>`;
  const render = () => {
    const filtered = list.filter((r) =>
      r.run_id.toLowerCase().includes($("input").value.toLowerCase()),
    );
    $("article").innerHTML = filtered.length
      ? table(
          [
            "Run",
            "Status",
            "Stages",
            "Final rows",
            "Drops",
            "Cost",
            "Recorded",
          ],
          filtered.map((r) => [
            `<button class="link">${esc(r.run_id)}</button>`,
            badge(r.status),
            r.stage_yields.length,
            esc(r.final_count),
            dropped(r),
            money(r.cost_usd),
            esc(new Date(r.timestamp).toLocaleString()),
          ]),
        )
      : `<div class="box pad">${list.length ? "No matching runs." : "Open Configurations to choose a YAML file or create your first config."}</div>`;
    document
      .querySelectorAll("article button")
      .forEach((b, i) => (b.onclick = () => inspect(filtered[i])));
  };
  $("input").oninput = render;
  $("#reload").onclick = async () => {
    await refresh();
    runs();
  };
  render();
}
function inspect(r) {
  page("runs", r.run_id, "Run details");
  const stages = r.stage_yields;
  panel.innerHTML =
    `<div class="bar"><button id="back">← All runs</button>${badge(r.status)}</div>` +
    metrics({
      "Final rows": r.final_count,
      Drops: dropped(r),
      Cost: money(r.cost_usd),
      Diversity: r.diversity_score?.toFixed(3) ?? "N/A",
    }) +
    (r.error ? `<pre>${esc(r.error.message)}</pre>` : "") +
    table(
      ["Pipeline stage", "Status", "In", "Out", "Dropped", "Cost"],
      stages.map((s, i) => [
        `<button class="link" data-index="${i}">${esc(s.stage)}</button>`,
        badge(s.status),
        s.count_in,
        `<meter min="0" max="${Math.max(1, s.count_out + s.dropped_count)}" value="${s.count_out}"></meter> ${s.count_out}`,
        `<button class="link" data-index="${i}" data-drop>${s.dropped_count}</button>`,
        money(s.cost_usd),
      ]),
    ) +
    "<article></article>" +
    detail("Run report and export paths", r);
  $("#back").onclick = runs;
  document
    .querySelectorAll("[data-index]")
    .forEach(
      (b) =>
        (b.onclick = () =>
          explore(
            r,
            stages[b.dataset.index],
            b.hasAttribute("data-drop") ? "dropped" : "data",
          )),
    );
  if (stages.length) explore(r, stages.at(-1), "data");
}
function renderPayload(p) {
  const msg = (role, value) =>
    value == null
      ? ""
      : `<div class="msg"><small>${esc(role)}</small><p>${esc(value)}</p></div>`;
  if (p.text != null)
    return msg(
      [
        p.doc_id,
        "pages " + p.page_start + " to " + p.page_end,
        "chunk " + p.chunk_idx,
      ].join(" · "),
      p.text,
    );
  return (
    msg("System", p.system) +
    (p.turns || []).map((t) => msg(t.role, t.content)).join("") +
    msg("User", p.instruction) +
    msg("Reasoning", p.reasoning) +
    msg("Assistant", p.response)
  );
}
function explore(r, s, kind) {
  const reasons = Object.keys(s.drop_reasons || {});
  $("article").innerHTML =
    `<div class="bar"><h2>${esc(s.stage)}</h2><div class="row"><button id="kept">Kept · ${s.count_out}</button><button id="dropped">Dropped · ${s.dropped_count}</button></div></div>
 <div class="bar"><input type="search" aria-label="Search records" placeholder="Search text or record ID"><select aria-label="Reason" ${kind === "data" ? "hidden" : ""}><option value="">All reasons</option>${options(reasons)}</select><span id="count"></span><button id="prev">Previous</button><button id="next">Next</button></div><div class="grid"><div class="box list"></div><div id="record" class="box pad"></div></div>`;
  $("#kept").onclick = () => explore(r, s, "data");
  $("#dropped").onclick = () => explore(r, s, "dropped");
  $(kind === "data" ? "#kept" : "#dropped").className = "selected";
  async function load(offset = 0) {
    const current = ++revision;
    const { rows, total, missing } = await api("records", {
      run: r.run_id,
      stage: s.stage,
      kind,
      query: $("input").value,
      reason: $("select").value,
      offset,
    });
    if (current !== revision) return;
    $("#count").textContent = total
      ? `${offset + 1} to ${offset + rows.length} of ${total}`
      : "0 rows";
    $("#prev").disabled = !offset;
    $("#next").disabled = offset + 25 >= total;
    $("#prev").onclick = () => load(offset - 25);
    $("#next").onclick = () => load(offset + 25);
    $(".list").innerHTML = rows
      .map(
        (row) =>
          `<button class="item"><small>${esc(row.drop_reason || row.id.slice(0, 12))}</small><span>${esc(JSON.parse(row.payload_json).instruction || JSON.parse(row.payload_json).text || row.id)}</span></button>`,
      )
      .join("");
    $("#record").textContent = missing
      ? "No record file saved for this selection."
      : "No matching records.";
    document.querySelectorAll(".item").forEach(
      (b, i) =>
        (b.onclick = () => {
          document
            .querySelectorAll(".item")
            .forEach((el) => el.classList.toggle("selected", el === b));
          const row = rows[i],
            p = JSON.parse(row.payload_json);
          const msg = (label, value) =>
            value
              ? `<div class="msg"><small>${esc(label)}</small><p>${esc(value)}</p></div>`
              : "";
          $("#record").innerHTML =
            (row.drop_reason
              ? badge(row.drop_reason, false) + msg("Detail", row.drop_detail)
              : "") +
            renderPayload(p) +
            ["stage_events", "scores", "source", "lineage", "payload"]
              .map((k) =>
                detail(
                  k === "stage_events" ? "Stage history" : k,
                  JSON.parse(row[k + "_json"]),
                ),
              )
              .join("") +
            detail("Record", row);
        }),
    );
    $(".item")?.click();
  }
  let delay;
  $("input").oninput = () => {
    clearTimeout(delay);
    const n = revision;
    delay = setTimeout(() => {
      if (n === revision) load();
    }, 240);
  };
  $("select").onchange = () => load();
  load();
}
function flatten(value, path = "", result = new Map()) {
  if (value && typeof value === "object" && Object.keys(value).length) {
    for (const [key, child] of Object.entries(value)) {
      flatten(child, path ? path + "." + key : key, result);
    }
  } else result.set(path, JSON.stringify(value));
  return result;
}
function compare() {
  page("compare", "Compare runs");
  if (state.runs.length < 2) {
    panel.textContent = "Save two runs to compare their outcomes.";
    return;
  }
  const ids = state.runs.map((r) => r.run_id);
  panel.innerHTML = `<div class="row"><label>Baseline<select>${options(ids, ids[1])}</select></label><label>Candidate<select>${options(ids)}</select></label></div><article></article>`;
  const selectors = panel.querySelectorAll("select");
  async function render(offset = 0) {
    const current = ++revision;
    const pair = Array.from(selectors, (s) => state.runs[s.selectedIndex]);
    const [baseline, candidate] = pair.map((r) => r.run_id);
    const names = new Set(
      pair.flatMap((r) => r.stage_yields.map((s) => s.stage)),
    );
    const row = (label, get, format = String) => {
      const values = pair.map(get);
      const numeric = values.every((v) => typeof v === "number");
      const delta = numeric ? Number((values[1] - values[0]).toFixed(6)) : 0;
      return [
        esc(label),
        ...values.map((v) => (v == null ? "N/A" : esc(format(v)))),
        numeric ? (delta > 0 ? "+" : "") + delta : "",
      ];
    };
    const rows = [
      row("Status", (r) => r.status),
      row("Final rows", (r) => r.final_count),
      row("Drops", dropped),
      row("Cost USD", (r) => r.cost_usd, money),
      row("Diversity", (r) => r.diversity_score),
    ];
    for (const n of names) {
      const stage = (r) => r.stage_yields.find((s) => s.stage === n);
      rows.push(
        row(n + " kept", (r) => stage(r)?.count_out),
        row(n + " dropped", (r) => stage(r)?.dropped_count),
      );
    }
    $("article").innerHTML =
      table(["Metric", baseline, candidate, "Delta"], rows) +
      '<div id="changes">Comparing records…</div>' +
      pair.map((r) => detail(r.run_id, r)).join("");
    let result;
    try {
      result = await api("compare", { baseline, candidate, offset });
    } catch (e) {
      if (current === revision) $("#changes").textContent = e.message;
      return;
    }
    if (current !== revision) return;
    const changes = $("#changes");
    const plans = result.plans;
    changes.innerHTML = "";
    if (plans.includes(null))
      changes.textContent = "Missing saved configuration.";
    else {
      const diff = (label, get) => {
        const [a, b] = plans.map((p) => flatten(get(p)));
        const keys = [...new Set([...a.keys(), ...b.keys()])].filter(
          (k) => a.get(k) !== b.get(k),
        );
        return keys.length
          ? table(
              [label, baseline, candidate],
              keys.map((k) => [
                esc(k),
                esc(a.get(k) ?? "Absent"),
                esc(b.get(k) ?? "Absent"),
              ]),
            )
          : `<p>${label} · none</p>`;
      };
      changes.innerHTML =
        diff("Changed settings", (p) => p.settings) +
        (plans.every((p) => p.inputs)
          ? diff("Changed input hashes", (p) => p.inputs)
          : "<p>Input hashes unavailable for legacy runs.</p>");
    }
    if (!result.gained) {
      changes.insertAdjacentHTML(
        "beforeend",
        "<p>Two completed runs with saved final stages are needed to compare records.</p>",
      );
      return;
    }
    function group(name, records) {
      return `<div class="box pad"><h3>${name} · ${records.total}</h3>${records.rows
        .map((r) => {
          const p = JSON.parse(r.payload_json);
          return `<details><summary>${esc((p.instruction || p.text || r.id).slice(0, 120))}</summary>${renderPayload(p)}<code>${esc(r.id)}</code></details>`;
        })
        .join("")}</div>`;
    }
    changes.insertAdjacentHTML(
      "beforeend",
      `<h2>Final stage records</h2><p>Compared by content hash, counting duplicate copies.</p><div class="row"><button id="prev" ${offset ? "" : "disabled"}>Previous</button> Page ${offset / 20 + 1} <button id="next" ${offset + 20 >= Math.max(result.lost.total, result.gained.total) ? "disabled" : ""}>Next</button></div><div class="grid diff">${group("Lost", result.lost)}${group("Gained", result.gained)}</div>`,
    );
    $("#prev").onclick = () => render(offset - 20);
    $("#next").onclick = () => render(offset + 20);
  }
  selectors.forEach((s) => (s.onchange = () => render()));
  render();
}
const starter = `version: "2"
pipeline:
  - id: source
    config:
      type: seed_source
      path: ./seeds.jsonl
  - id: deduplicate
    config:
      type: exact
output:
  format: chatml
  path: ./output/dataset.jsonl
`;
let activeDraft;
window.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s" && $("#save")) {
    e.preventDefault();
    $("#save").click();
  }
});
async function configs(name = "", retained = null) {
  if (
    activeDraft &&
    !retained &&
    !confirm("Discard the unsaved pipeline from your last run?")
  )
    return;
  const request = ++revision;
  let content = retained?.content ?? starter;
  let readError = "";
  if (name && !retained) {
    try {
      content = await api("read", { name });
    } catch (e) {
      if (request !== revision) return;
      readError = `Cannot open ${name}. ${e.message}`;
      if ($("#builder")) {
        error(readError);
        return;
      }
      name = "";
    }
  }
  if (request !== revision) return;
  page("configs", "Pipeline builder");
  activeDraft = null;
  panel.innerHTML = `<div class="bar"><select aria-label="Saved configs"><option value="">New local pipeline</option>${options(state.configs, name)}</select><button id="new">+ New config</button></div>
 <div class="box pad"><div class="bar"><div class="row"><button id="visual">Builder</button><button id="raw">YAML</button></div><div class="row"><button id="validate">Validate</button><button id="preview">Dry run</button></div></div>
 <div id="builder"></div><textarea hidden spellcheck="false" aria-label="Pipeline YAML"></textarea>
 <div class="row"><button id="save">Save</button><input aria-label="Filename" placeholder="experiment.yaml"><button id="saveAs">Save as</button><span id="saved" role="status"></span></div></div>
 <div class="grid editor">
 <div><div class="box pad"><h2>Execution</h2><p id="target"></p><label>Run ID<input id="id" placeholder="run-id"></label><label><input type="checkbox" id="resume"> Resume from checkpoints</label><button class="primary" id="launch">Run pipeline</button></div><div class="box pad"><h2>Checks</h2><p id="result">Validate your YAML or preview the stage order and output path.</p><pre hidden></pre></div></div></div>`;
  const editor = $("textarea"),
    file = $("[aria-label=Filename]"),
    select = $("select");
  editor.value = retained?.text ?? content;
  file.value = retained?.file ?? (name ? "" : "experiment.yaml");
  $("#id").value =
    (name || "experiment").split(".")[0] +
    "-" +
    Date.now().toString().slice(-6);
  let builder,
    modified = false;
  function update() {
    dirty = modified || editor.value !== content;
    $("#saved").textContent = dirty
      ? "Unsaved changes"
      : name
        ? "Saved"
        : "New draft";
    $("#save").disabled = !!name && !dirty;
    $("#saveAs").hidden = !name;
    file.placeholder = name ? "New filename.yaml" : "experiment.yaml";
    $("#target").textContent =
      dirty || !name ? "Run the draft without writing a config file." : name;
    $("#launch").textContent = dirty || !name ? "Run draft" : "Run pipeline";
    $("pre").hidden = true;
    $("#result").textContent = "Validate or preview before execution.";
  }
  editor.oninput = update;
  function mode(visual) {
    editor.hidden = visual;
    $("#builder").hidden = !visual;
    $("#visual").classList.toggle("selected", visual);
    $("#raw").classList.toggle("selected", !visual);
  }
  let initial;
  async function serialize() {
    if (modified) {
      const version = sequence;
      if (!builder.valid()) throw Error("Check the highlighted field.");
      const text = await api("yaml", {
        draft: builder.draft,
        original: editor.value,
      });
      if (!editor.isConnected || version !== sequence)
        throw Error("Pipeline changed. Try again.");
      editor.value = text;
      initial = JSON.stringify(builder.draft);
      modified = false;
      update();
    }
    return editor.value;
  }
  let sequence = 0;
  $("#raw").onclick = async () => {
    const version = sequence;
    try {
      await serialize();
    } catch (e) {
      if (!editor.isConnected || version !== sequence) return;
      if (
        !confirm(
          `${e.message}\n\nDiscard visual changes since the last YAML snapshot and open that YAML?`,
        )
      )
        return;
      sequence++;
      modified = false;
      update();
    }
    error("");
    mode(false);
    builder = null;
  };
  $("#visual").onclick = async () => {
    if (builder) return;
    const text = editor.value;
    try {
      const data = await api("builder", { content: text });
      if (!editor.isConnected || text !== editor.value) return;
      error(readError);
      readError = "";
      mode(true);
      initial = JSON.stringify(data.draft);
      builder = pipelineBuilder(data, () => {
        sequence++;
        modified =
          JSON.stringify(data.draft) !== initial || !!$("#builder :invalid");
        update();
      });
    } catch (e) {
      mode(false);
      error(e.message);
    }
  };
  $("#visual").click();
  update();
  select.onchange = () => {
    const choice = select.value;
    select.value = name;
    if (leave()) configs(choice);
  };
  $("#new").onclick = () => {
    if (leave()) configs();
  };
  async function save(overwrite) {
    error("");
    const saved = overwrite ? name : file.value.trim();
    if (!saved) {
      file.focus();
      error("Enter a YAML filename.");
      return;
    }
    const text = await serialize();
    if (overwrite && !confirm("Replace " + name + " with these changes?"))
      return;
    await api("save", {
      name: saved,
      content: text,
      original: overwrite ? content : null,
    });
    await refresh();
    if (!editor.isConnected) return;
    if (overwrite) {
      content = text;
      update();
      return;
    }
    if (!modified && editor.value === text) configs(saved);
  }
  $("#save").onclick = () => save(!!name);
  $("#saveAs").onclick = () => save(false);
  async function check(preview) {
    error("");
    const text = await serialize();
    $("#result").textContent = "Checking…";
    $("#result").scrollIntoView({ block: "nearest" });
    const result = await api("check", { content: text, preview });
    if (!editor.isConnected || modified || editor.value !== text) return;
    $("#result").innerHTML = badge(
      result.ok
        ? preview
          ? "Preview ready"
          : "Valid configuration"
        : "Check failed",
      result.ok,
    );
    $("pre").hidden = false;
    $("pre").textContent = result.log;
  }
  $("#validate").onclick = () => check(false);
  $("#preview").onclick = () => check(true);
  $("#launch").onclick = async () => {
    const text = await serialize(),
      draft = dirty || !name;
    const run = $("#id").value,
      resume = $("#resume").checked;
    if (
      !confirm(
        `${resume ? "Resume" : "Run"} ${run} using ${draft ? "the unsaved draft" : name}? Trusted configs can call paid providers and replace files at the configured output path.`,
      )
    )
      return;
    await api("launch", { name, run, resume, content: text, draft });
    await refresh();
    if (!editor.isConnected || modified || editor.value !== text) return;
    if (draft) activeDraft = { name, content, text, file: file.value };
    live();
  };
}
function live() {
  page("live", "Console");
  if (!state.active) {
    panel.textContent = "Launch a pipeline to stream CLI output here.";
    return;
  }
  const n = revision,
    generation = state.generation;
  panel.innerHTML = `<div class="bar"><h2>${esc(state.active)}</h2><div id="job"></div></div><pre></pre>`;
  const job = $("#job"),
    log = panel.querySelector("pre");
  log.textContent = state.log;
  log.scrollTop = log.scrollHeight;
  function done(code) {
    job.innerHTML = badge("Exit " + code, code === 0);
    const report = state.runs.find((r) => r.run_id === state.active);
    if (report) {
      panel.insertAdjacentHTML(
        "beforeend",
        '<button id="inspect">Inspect run →</button>',
      );
      $("#inspect").onclick = () => inspect(report);
    }
  }
  if (state.code !== null) return done(state.code);
  job.innerHTML = '<button id="stop">Interrupt</button>';
  $("#stop").onclick = async () => {
    if (confirm("Interrupt the current pipeline?"))
      await api("stop", { generation });
  };
  let offset = state.offset;
  async function poll() {
    const next = await api("console", { offset, generation });
    if (n !== revision) return;
    if (next.log) {
      const follow = log.scrollHeight - log.scrollTop - log.clientHeight < 4;
      log.append(document.createTextNode(next.log));
      if (follow) log.scrollTop = log.scrollHeight;
    }
    offset = next.offset;
    if (next.code === null || next.more) {
      timer = setTimeout(poll, next.more ? 0 : 900);
    } else {
      await refresh();
      if (n === revision && state.generation === generation) done(next.code);
    }
  }
  timer = setTimeout(poll, 900);
}
async function start() {
  await refresh();
  for (const [id, fn] of Object.entries({
    runs,
    compare,
    live,
    configs: () =>
      activeDraft
        ? configs(activeDraft.name, activeDraft)
        : configs(state.configs[0]),
    create: () => configs(),
  })) {
    $("#" + id).onclick = async () => {
      if (leave()) {
        await refresh();
        fn();
      }
    };
  }
  runs();
}
start();
