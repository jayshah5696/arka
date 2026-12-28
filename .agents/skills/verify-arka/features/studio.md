# Local workspace

Run `uv run pytest tests/unit/test_studio*.py`. This includes the installed CLI, HTTP access controls, draft execution, interruption, shutdown and config round trips. Build the wheel with `uv build`. Check that it includes `studio.html`, `studio.css`, `builder.css`, `studio.js`, `forms.js`, `preview.js` and `builder.js`.

Use a fresh project and the installed CLI.

```sh
project=$(mktemp -d)
cp -r examples/seeds examples/00-local-chat.yaml "$project/"
cat examples/seeds/00-chat.jsonl examples/seeds/08-privacy-seeds.jsonl examples/seeds/08-privacy-seeds.jsonl > "$project/seeds.jsonl"
arka_bin="$PWD/.venv/bin/arka"
(cd "$project" && "$arka_bin" --config - --dry-run < 00-local-chat.yaml)
uv run arka --config "$project/00-local-chat.yaml" --run-id local-chat
uv run arka view --no-open --project "$project"
```

Open the private link in a local browser. Keep the token out of screenshots and logs.

Run `uv run pytest tests/unit/test_studio_records.py -k offline` to verify that a missing provider key still permits freshness checks. Changing the seed contents must flag stale input. An unresolved seed path must show unverified input.

Copy `examples/09-decision-models.yaml` into the test project. Under `type: seed_gate`, add `domains: {math: null}`. Open **Seed gate**, leave the stage and return. Enter a value for Math and clear it. Switch stages again and check that YAML still contains `math: null`. Do not run this config.

Create `.pre-commit-config.yaml` and a file named `broken.yaml` containing invalid UTF-8 in the project root. Reload the workspace. Check that the saved config list omits the dotfile. Select `broken.yaml` and expect a visible read error. Check that you can still edit the previous draft and open a valid config.

In a disposable draft, add an artifact filter group and enter two lines. Add a numeric repetition threshold, enter a value, then clear it. Check that the blank field does not show the key as a default and that preview waits for a number. Switch to YAML after adding a language filter with `en` and `no`. Both values must remain strings. Try duplicate stage IDs and confirm you can still open YAML to correct them. Discard this draft.

1. Choose **New config**. Validate and preview the default YAML. Check that neither action creates another run.
2. Save as `experiment.yaml`. Launch `clean-chat` and check the console for exit code 0.
3. Open the run. Check that deduplication keeps three records and drops two. Filter dropped records by `exact_duplicate` and search for `Python`. Expect one result with a duplicate reference.
4. Compare both runs. Check the source and output paths against the two configs.
5. Resume `clean-chat` with the saved config. Check that both stages report resumed.
6. Open **New config**. Add **Filter by length** after the source and move it below deduplication. Set the minimum response length to 40. Change the export path to `output/length.jsonl`. Validate, save as `length.yaml` and run. Expect two kept records and one `response_too_short` rejection at the last stage.
7. Reopen the length filter. Choose the run from step 6 and the output of deduplication. Lower the minimum to 23. Expect three kept records and the invitation under **Changed**. Raise it to 60. Expect one kept record and the Python reply newly dropped. Check that the original run still has two final records.
8. Set a separate output path and choose **Run draft** with a fresh run ID. Check that one record survives and `length.yaml` still specifies 40. Compare with step 6 and inspect the removed Python reply.
9. Return to **Configurations** and save the change with Ctrl+S or Cmd+S. Confirm the update. Check that `length.yaml` now specifies 60. Use **Save as** to create a separate copy and verify both files exist. Keep screenshots and reports as evidence and stop the test server when done.
