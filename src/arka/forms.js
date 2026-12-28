// Build controls from the same schema as the CLI. Omitted values stay omitted.
function formFields(settings, defs, changed, drawSteps) {
  const resolve = (spec) =>
    spec.$ref ? defs[spec.$ref.split("/").at(-1)] : spec;
  const title = (k) =>
    k.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
  function button(parent, text, fn) {
    const b = document.createElement("button");
    b.textContent = text;
    b.onclick = () => {
      b.dispatchEvent(new Event("nested-edit", { bubbles: true }));
      fn();
      changed();
      settings.dispatchEvent(new Event("form-update"));
    };
    parent.append(b);
  }
  function fields(
    target,
    schema,
    keys = Object.keys(schema.properties),
    parent = settings,
  ) {
    for (const key of keys) {
      if (key === "type" && schema.properties.type.const === target.type)
        continue;
      const prop = schema.properties[key],
        variants = (prop.anyOf || prop.oneOf || [prop])
          .filter((s) => s.type !== "null")
          .map(resolve);
      const host = document.createElement("div");
      parent.append(host);
      const required = schema.required?.includes(key);
      const name = (prop.title || title(key)) + (required ? " *" : "");
      const matches = (s) =>
        s.const !== undefined
          ? s.const === target[key]
          : s.type === "array"
            ? Array.isArray(target[key])
            : typeof target[key] === s.type;
      function render(spec = variants.find(matches) || variants[0]) {
        host.replaceChildren();
        const value = target[key];
        if (variants.length > 1) {
          const picker = document.createElement("select");
          picker.setAttribute("aria-label", name + " mode");
          variants.forEach((s) =>
            picker.add(
              new Option(
                s.const ??
                  (s.type === "array" ? "Custom list" : s.title || s.type),
                variants.indexOf(s),
              ),
            ),
          );
          picker.selectedIndex = variants.indexOf(spec);
          picker.oninput = () => {
            const next = variants[picker.selectedIndex];
            target[key] =
              next.const ??
              next.default ??
              (next.type === "array" ? [] : next.type === "object" ? {} : "");
            render(next);
            changed();
          };
          host.append(picker);
          if (spec.const !== undefined) {
            const h = document.createElement("p");
            h.textContent = name;
            host.prepend(h);
            return;
          }
        }
        if (spec.properties) {
          const group = document.createElement("details");
          group.open = !!required || value != null;
          const summary = document.createElement("summary");
          summary.textContent =
            name + (value == null && !required ? " · default" : "");
          group.append(summary);
          host.append(group);
          if (!required && value == null) {
            button(group, "Configure " + title(key), () => {
              target[key] = {};
              render(spec);
            });
            return;
          }
          const obj = value ?? {};
          if (value == null) {
            const attach = () => (target[key] = obj);
            group.addEventListener("input", attach);
            group.addEventListener("nested-edit", attach);
          }
          fields(obj, spec, undefined, group);
          if (!required)
            button(group, "Reset " + title(key), () => {
              delete target[key];
              render(spec);
            });
          return;
        }
        if (
          spec.type === "object" &&
          typeof spec.additionalProperties === "object"
        ) {
          const group = document.createElement("details");
          const summary = document.createElement("summary");
          summary.textContent = name;
          group.append(summary);
          host.append(group);
          group.open = !!value || !!required;
          const map = value ?? {};
          const entrySchema = spec.additionalProperties;
          const nullable = entrySchema.anyOf?.some((s) => s.type === "null");
          for (const k of Object.keys(map)) {
            fields(
              map,
              {
                properties: { [k]: entrySchema },
                required: nullable ? [] : [k],
                mapEntry: true,
              },
              [k],
              group,
            );
            button(group, "Remove " + k, () => {
              delete map[k];
              if (!Object.keys(map).length && !required) delete target[key];
              render(spec);
            });
          }
          const entry = document.createElement("input");
          entry.placeholder = spec.propertyNames?.enum?.join(" / ") || "Key";
          entry.setAttribute("aria-label", "New " + name + " key");
          group.append(entry);
          button(group, "Add key", () => {
            const k = entry.value.trim();
            if (
              !k ||
              k in map ||
              (spec.propertyNames?.enum &&
                !spec.propertyNames.enum.map(String).includes(k))
            ) {
              error("Choose a unique valid key for " + name);
              return;
            }
            const kind = resolve(entrySchema).type;
            map[k] = kind === "array" ? [] : kind === "object" ? {} : null;
            target[key] = map;
            render(spec);
          });
          return;
        }
        const item = spec.items && resolve(spec.items);
        if (spec.type === "array" && item?.properties) {
          const group = document.createElement("details"),
            summary = document.createElement("summary");
          summary.textContent = name;
          group.append(summary);
          group.open = !!value || !!required;
          host.append(group);
          const rows = value ?? [];
          rows.forEach((obj, i) => {
            fields(obj, item, undefined, group);
            button(group, "Remove item " + (i + 1), () => {
              rows.splice(i, 1);
              if (!rows.length && !required) delete target[key];
              render(spec);
            });
          });
          button(group, "Add item", () => {
            rows.push({});
            target[key] = rows;
            render(spec);
          });
          return;
        }
        const choices =
          spec.enum || (spec.type === "boolean" ? [true, false] : null);
        const lines =
          spec.type === "array" &&
          item?.type === "string" &&
          (value == null ||
            (Array.isArray(value) &&
              value.every((v) => typeof v === "string" && !v.includes("\n"))));
        const complex =
          !lines && !choices && ["array", "object"].includes(spec.type);
        const multiline =
          lines ||
          complex ||
          /prompt|template/.test(key) ||
          String(value ?? prop.default).includes("\n");
        const label = document.createElement("label");
        label.textContent =
          name + (lines ? " (one per line)" : complex ? " (JSON array)" : "");
        const field = document.createElement(
          choices ? "select" : multiline ? "textarea" : "input",
        );
        if (choices) {
          field.add(
            new Option(
              prop.default == null ? "Choose…" : "Default: " + prop.default,
              "",
            ),
          );
          for (const choice of choices) field.add(new Option(choice, choice));
        } else if (
          ["integer", "number"].includes(spec.type) &&
          !String(value).includes("$")
        ) {
          field.type = "number";
          field.step = spec.type === "integer" ? "1" : "any";
          if (spec.minimum != null) field.min = spec.minimum;
          if (spec.maximum != null) field.max = spec.maximum;
        } else if (
          key === "api_key" &&
          value &&
          !String(value).startsWith("${")
        )
          field.type = "password";
        field.required = !!required;
        if (schema.mapEntry) field.dataset.mapEntry = "";
        field.placeholder =
          prop.default != null
            ? "Default: " +
              (complex ? JSON.stringify(prop.default) : prop.default)
            : schema.mapEntry
              ? ""
              : key;
        field.value =
          value == null
            ? ""
            : lines
              ? value.join("\n")
              : complex
                ? JSON.stringify(value, null, 2)
                : value;
        if (multiline)
          field.rows = Math.min(
            12,
            Math.max(3, field.value.split("\n").length),
          );
        field.oninput = () => {
          const text = field.value;
          field.setCustomValidity("");
          if (!text && schema.mapEntry) target[key] = lines ? [] : null;
          else if (!text) delete target[key];
          else if (lines) target[key] = text.split("\n").filter(Boolean);
          else if (complex) {
            try {
              target[key] = JSON.parse(text);
            } catch {
              field.setCustomValidity("Enter valid JSON");
              changed();
              return;
            }
          } else
            target[key] = choices
              ? choices.find((c) => String(c) === text)
              : field.type === "number"
                ? Number(text)
                : text;
          if (
            key === "id" ||
            key === "path" ||
            key === "model" ||
            key === "format" ||
            key === "default_model"
          )
            drawSteps();
          changed();
        };
        label.append(field);
        host.append(label);
        if (prop.description || item?.enum || complex) {
          const help = document.createElement("p");
          help.textContent =
            prop.description ||
            item?.enum?.join(", ") ||
            "Items: " + (item?.type || JSON.stringify(spec.items ?? spec));
          host.append(help);
        }
      }
      render();
    }
  }
  return fields;
}
