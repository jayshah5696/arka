// The ordered list is the execution order. Keep omitted fields out of saved YAML.
function pipelineBuilder(
  { draft, schemas, output, defs, rootSchema, model, previewTypes },
  changed,
) {
  const stages = draft.pipeline,
    named = draft.version === "2";
  const config = (s) => (named ? s.config : s);
  const title = (t) =>
    t.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
  const names = {
    exact: "Remove exact duplicates",
    near: "Remove near duplicates",
    seed_source: "Load seed data",
    pdf_source: "Read PDF",
    length: "Filter by length",
    canary: "Block canary phrases",
    prompt_based_generator: "Generate from prompts",
  };
  const label = (t) => (Object.hasOwn(names, t) ? names[t] : title(t));
  let current = 0,
    drag;
  const root = $("#builder");
  root.innerHTML = `<div class="flow"><div class="bar"><h2>Pipeline</h2><button id="add">+ Add stage</button></div><div id="steps"></div></div><div class="settings"></div>`;
  const settings = $(".settings");
  const preview = document.createElement("section");
  preview.className = "stage-preview";
  root.append(preview);
  let selectedRun;
  function clearPreview() {
    preview.replaceChildren();
    settings.oninput = null;
  }
  const fields = formFields(settings, defs, changed, drawSteps);
  function valid() {
    const bad = settings.querySelector(":invalid");
    if (bad) {
      bad.reportValidity();
      return false;
    }
    return true;
  }
  function select(i) {
    if (
      (settings.querySelector("[data-map-entry]:invalid") ||
        [...settings.querySelectorAll("textarea")].some(
          (f) => f.validity.customError,
        )) &&
      !valid()
    )
      return;
    current = i;
    draw();
  }
  function move(from, to) {
    if (!valid() || from === to) return;
    stages.splice(to, 0, stages.splice(from, 1)[0]);
    changed();
    select(to);
  }
  function drawSteps() {
    const steps = $("#steps");
    steps.replaceChildren();
    function step(index, name, sub, marker) {
      const b = document.createElement("button");
      b.className = "node" + (index === current ? " selected" : "");
      b.innerHTML = `<b>${marker}</b><span>${esc(name)}<code>${esc(sub)}</code></span>`;
      b.onclick = () => select(index);
      if (typeof index === "number") {
        b.draggable = true;
        b.ondragstart = (e) => {
          drag = index;
          e.dataTransfer.setData("text/plain", String(index));
        };
        b.ondragend = () => {
          drag = undefined;
        };
        b.ondragover = (e) => e.preventDefault();
        b.ondrop = (e) => {
          e.preventDefault();
          if (drag !== undefined) move(drag, index);
        };
      }
      steps.append(b);
    }
    step(
      "setup",
      "Models & execution",
      draft.default_model || draft.llm?.model || "Local settings",
      "⚙",
    );
    stages.forEach((s, i) =>
      step(
        i,
        label(config(s).type),
        [
          ...new Set([s.id, config(s).path || config(s).type].filter(Boolean)),
        ].join(" · "),
        i + 1,
      ),
    );
    step(
      "out",
      "Export " + (draft.output.format || "").toUpperCase(),
      draft.output.path,
      "↗",
    );
  }
  function catalog() {
    clearPreview();
    settings.innerHTML =
      '<h2>Add a stage</h2><p>Choose a step to insert after the selected stage.</p><input type="search" aria-label="Find stage" placeholder="Search stages"><div class="catalog"></div>';
    const search = settings.querySelector("input");
    search.oninput = () => {
      const list = $(".catalog");
      list.replaceChildren();
      for (const type of Object.keys(schemas)) {
        if (
          !(label(type) + " " + type)
            .toLowerCase()
            .includes(search.value.toLowerCase())
        )
          continue;
        const button = document.createElement("button");
        button.innerHTML = `${esc(label(type))}<code>${esc(type)}</code>`;
        button.onclick = () => {
          let id = type,
            n = 2;
          while (stages.some((s) => s.id === id)) id = type + "_" + n++;
          const i = type.endsWith("_source")
            ? 0
            : typeof current === "number"
              ? current + 1
              : stages.length;
          stages.splice(i, 0, named ? { id, config: { type } } : { type });
          changed();
          select(i);
        };
        list.append(button);
      }
      if (!list.children.length) list.textContent = "No matching stages.";
    };
    search.oninput();
    search.focus();
  }
  $("#add").onclick = () => {
    if (valid()) catalog();
  };
  function draw() {
    clearPreview();
    drawSteps();
    settings.replaceChildren();
    if (current === "out" || (!stages.length && current === 0)) {
      settings.innerHTML =
        "<h2>Dataset output</h2><p>Choose the training format and export path.</p>";
      fields(draft.output, output);
      return;
    }
    if (current === "setup") {
      settings.innerHTML =
        "<h2>Models & execution</h2><p>Reference credentials with environment variables, for example ${ARKA_API_KEY}.</p>";
      if (named) {
        const models = Object.keys(draft.models || {});
        if (models.length)
          fields(draft, {
            properties: { default_model: { enum: models } },
            required: ["default_model"],
          });
        const modelName = (initial, action, apply) => {
          const row = document.createElement("div");
          row.className = "row";
          const input = document.createElement("input");
          input.value = initial;
          input.placeholder = "Model name";
          input.setAttribute(
            "aria-label",
            initial ? "Rename " + initial : "New model name",
          );
          const b = document.createElement("button");
          b.textContent = action;
          b.onclick = () => {
            const name = input.value.trim();
            if (
              !/^[a-zA-Z][\w-]*$/.test(name) ||
              Object.hasOwn(draft.models || {}, name)
            ) {
              error("Choose a unique model name, starting with a letter.");
              return;
            }
            error("");
            apply(name);
            changed();
            draw();
          };
          row.append(input, b);
          settings.append(row);
          return row;
        };
        modelName("", "+ Add model", (name) => {
          draft.models ??= {};
          draft.models[name] = {
            provider: "openai",
            base_url: "https://api.openai.com/v1",
            api_key: "${ARKA_API_KEY}",
          };
          draft.default_model ??= name;
        });
        for (const id of models) {
          const row = modelName(id, "Rename", (name) => {
            draft.models[name] = draft.models[id];
            delete draft.models[id];
            if (draft.default_model === id) draft.default_model = name;
            for (const stage of stages)
              if (stage.model === id) stage.model = name;
          });
          const remove = document.createElement("button");
          remove.textContent = "Remove";
          remove.onclick = () => {
            if (stages.some((s) => s.model === id)) {
              error("Clear this model's stage overrides first.");
              return;
            }
            if (!confirm("Remove " + id + " from the draft?")) return;
            delete draft.models[id];
            if (draft.default_model === id) {
              const other = Object.keys(draft.models)[0];
              if (other) draft.default_model = other;
              else delete draft.default_model;
            }
            changed();
            draw();
          };
          row.append(remove);
          fields(draft.models[id], model);
        }
      }
      fields(
        draft,
        { properties: rootSchema },
        Object.keys(rootSchema).filter(
          (key) =>
            ![
              "version",
              "models",
              "default_model",
              "pipeline",
              "output",
            ].includes(key),
        ),
      );
      return;
    }
    const stage = stages[current],
      c = config(stage),
      schema = schemas[c.type];
    settings.innerHTML = `<small>Stage ${current + 1} of ${stages.length}</small><h2>${esc(label(c.type))}</h2>
 <div class="row"><button id="up" ${current === 0 ? "disabled" : ""}>↑ Move up</button><button id="down" ${current === stages.length - 1 ? "disabled" : ""}>↓ Move down</button><button id="remove">Remove</button></div>`;
    $("#up").onclick = () => move(current, current - 1);
    $("#down").onclick = () => move(current, current + 1);
    $("#remove").onclick = () => {
      stages.splice(current, 1);
      changed();
      current = Math.min(current, stages.length - 1);
      if (current < 0) current = "out";
      draw();
    };
    if (named) {
      const props = { id: { type: "string", title: "Stage ID" } };
      if (draft.models && Object.keys(draft.models).length)
        props.model = {
          enum: Object.keys(draft.models),
          title: "Model override",
        };
      fields(stage, { properties: props, required: ["id"] });
    }
    fields(c, schema);
    if (previewTypes.includes(c.type)) {
      mountPreview({
        draft,
        stage,
        c,
        stages,
        current,
        settings,
        preview,
        label,
        config,
        getRun: () => selectedRun,
        setRun: (v) => (selectedRun = v),
      });
    }
    if (c.type === "exact")
      settings.insertAdjacentHTML(
        "beforeend",
        "<p>Keep one copy of each distinct record. No thresholds required.</p>",
      );
  }
  draw();
  return { draft, valid };
}
