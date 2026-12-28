function mountPreview({
  draft,
  stage,
  c,
  stages,
  current,
  settings,
  preview,
  label,
  config,
  getRun,
  setRun,
}) {
  const choices = state.runs.filter((r) =>
    r.stage_yields.some((s) => s.status !== "failed"),
  );
  const inputName = stages[current - 1]?.id;
  const preferred =
    choices.find((r) => r.run_id === getRun()) ||
    choices.find((r) =>
      r.stage_yields.some(
        (s, i) =>
          s.stage === stage.id && r.stage_yields[i - 1]?.stage === inputName,
      ),
    ) ||
    choices.find((r) => r.stage_yields.some((s) => s.stage === inputName));
  preview.innerHTML = "<h2>Stage preview</h2>";
  if (!choices.length) {
    preview.insertAdjacentHTML(
      "beforeend",
      "<p>Run a pipeline first to preview saved records.</p>",
    );
    return;
  }
  const downstream = stages
    .slice(current + 1)
    .map((s) => s.id || label(config(s).type));
  preview.insertAdjacentHTML(
    "beforeend",
    `<div class="sources"><label>Saved run<select id="sampleRun">${options(
      choices.map((r) => r.run_id),
      preferred?.run_id,
    )}</select></label><label>Input from<select id="sampleSource"></select></label></div><div class="outcome" aria-live="polite"></div><p>Downstream if changed · ${esc([...downstream, "Export"].join(" → "))}</p>`,
  );
  const run = $("#sampleRun"),
    source = $("#sampleSource"),
    out = preview.querySelector(".outcome");
  let ticket = 0,
    delay,
    controller;
  function schedule() {
    const n = ++ticket;
    clearTimeout(delay);
    controller?.abort();
    if (c.backend && c.backend !== "heuristic") {
      out.textContent = "Live preview requires the heuristic backend.";
      return;
    }
    if (!source.value) {
      out.textContent = "Choose the saved stage whose output you want to test.";
      return;
    }
    if (settings.querySelector(":invalid")) {
      out.textContent = "Check the selected stage's settings.";
      return;
    }
    out.textContent = "Checking saved records…";
    async function request() {
      if (!out.isConnected || ticket !== n) return;
      controller = new AbortController();
      try {
        const result = await api(
          "preview",
          {
            run: run.value,
            source: source.value,
            stage: stage.id || "",
            config: c,
            upstream: { ...draft, pipeline: stages.slice(0, current) },
          },
          controller.signal,
        );
        if (ticket === n && out.isConnected) showPreview(out, result, c);
      } catch (e) {
        if (ticket !== n || !out.isConnected) return;
        if (e.message.startsWith("Another preview is running"))
          delay = setTimeout(request, 500);
        else out.textContent = e.message;
      }
    }
    delay = setTimeout(request, 300);
  }
  run.onchange = () => {
    const names = choices[run.selectedIndex].stage_yields
      .filter((s) => s.status !== "failed")
      .map((s) => s.stage);
    source.innerHTML =
      '<option value="">Choose stage</option>' + options(names, inputName);
    schedule();
  };
  run.addEventListener("change", () => setRun(run.value));
  source.onchange = schedule;
  settings.oninput = schedule;
  const onChange = () => {
    if (out.isConnected) schedule();
    else settings.removeEventListener("form-update", onChange);
  };
  settings.addEventListener("form-update", onChange);
  run.onchange();
}

function previewDiagnostic(rows, c) {
  if (c.type !== "length") {
    const reasons = new Map();
    for (const row of rows)
      if (row.reason)
        reasons.set(row.reason, (reasons.get(row.reason) || 0) + 1);
    const names = {
      exact: "Exact duplicates",
      near: "Similar instructions",
      canary: "Canary matches",
      sentence_variance: "Sentence variance",
      language: "Instruction language",
      repetition: "Repetition",
    };
    return `<small>${names[c.type]}</small><p>${Array.from(reasons, ([reason, n]) => esc(reason) + " · " + n).join("<br>") || "No rejected rows"}</p>`;
  }
  return ["instruction", "response"]
    .map((key) => {
      const sizes = rows
        .filter((r) => typeof r.payload[key] === "string")
        .map((r) => Array.from(r.payload[key]).length);
      if (!sizes.length) return "";
      sizes.sort((a, b) => a - b);
      const min = c["min_" + key + "_chars"] ?? 10,
        max =
          c["max_" + key + "_chars"] ?? (key === "instruction" ? 4096 : 16384);
      const low = sizes.filter((n) => n < min).length,
        high = sizes.filter((n) => n >= min && n > max).length;
      const counts = [low, sizes.length - low - high, high];
      const bars = counts
        .map((count, i) => {
          const h = (count / sizes.length) * 32;
          return `<rect x="${i * 96 + 8}" width="80" y="${49 - h}" height="${h}" fill="${i === 1 ? "#087657" : "#bb5536"}"/><text x="${i * 96 + 48}" y="${44 - h}">${count}</text><text x="${i * 96 + 48}" y="63">${["Short", "In range", "Long"][i]}</text>`;
        })
        .join("");
      return `<small>${key} · ${esc(min)} to ${esc(max)} chars</small><svg viewBox="0 0 288 68" text-anchor="middle" font-size="11" role="img" aria-label="${key} character counts: ${low} short, ${counts[1]} in range, ${high} long">${bars}</svg>`;
    })
    .join("");
}

function showPreview(out, { rows, total, baseline, warning }, c) {
  const kept = rows.filter((r) => !r.reason),
    dropped = rows.filter((r) => r.reason);
  const changed = rows.filter((r) => !!r.before !== !!r.reason),
    lost = changed.filter((r) => r.reason).length;
  const prior = rows.filter((r) => !r.before).length;
  const groups = { Changed: changed, Dropped: dropped, Kept: kept };
  out.innerHTML = `${warning ? '<p class="stale">' + esc(warning) + "</p>" : ""}<p>${rows.length < total ? "First " + rows.length + " of " + total : "All " + total} saved rows · upstream edits excluded</p>
  <div class="yield"><b>${prior} → ${kept.length}</b> kept vs. ${baseline ? "saved settings" : "unfiltered input"}</div>
  <p>${lost} newly dropped · ${changed.length - lost} restored</p>
  ${previewDiagnostic(rows, c)}
  <div class="row">${Object.entries(groups)
    .map(([name, list]) => `<button>${name} ${list.length}</button>`)
    .join("")}</div><div class="samples"></div>`;
  const buttons = out.querySelectorAll("button");
  buttons.forEach(
    (button, i) =>
      (button.onclick = () => {
        buttons.forEach((b) => b.classList.toggle("selected", b === button));
        const samples = out.querySelector(".samples");
        samples.replaceChildren();
        for (const row of Object.values(groups)[i]) {
          const example = document.createElement("details");
          const summary = document.createElement("summary");
          summary.textContent = (
            row.payload.instruction ||
            row.payload.text ||
            row.id
          ).slice(0, 100);
          example.append(summary);
          example.ontoggle = () => {
            if (!example.open || example.children.length > 1) return;
            const representative =
              row.detail?.startsWith("duplicate_of=") &&
              kept.find(
                (r) => r.id === row.detail.slice("duplicate_of=".length),
              );
            const lengths =
              c.type === "length" &&
              row.payload.instruction != null &&
              row.payload.response != null
                ? `<p>Characters · instruction ${Array.from(row.payload.instruction).length} · response ${Array.from(row.payload.response).length}</p>`
                : "";
            example.insertAdjacentHTML(
              "beforeend",
              badge(row.reason || "Kept", !row.reason) +
                lengths +
                `<p>${esc(row.detail)}</p><p>Before · ${esc(row.before || "Kept")} ${esc(row.before_detail)}</p>` +
                renderPayload(row.payload) +
                (representative
                  ? "<h3>Kept representative</h3>" +
                    renderPayload(representative.payload)
                  : ""),
            );
          };
          samples.append(example);
        }
        if (samples.firstChild) samples.firstChild.open = true;
        else samples.textContent = "No examples in this group.";
      }),
  );
  buttons[changed.length ? 0 : dropped.length ? 1 : 2].click();
}
