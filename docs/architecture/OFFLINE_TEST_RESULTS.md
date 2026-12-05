# AES-04 offline validation

No live API was called and no experiment was run in this task.

## Focused regression suite

Command, from the product directory:

```bash
python3 -m unittest test_app test_live_adapter -v
```

Result: **30 tests passed**. This includes product rendering/API checks, AES source and segmentation identity, fixed-context and end-to-end fake-provider paths, conditional verifier scheduling, request/cost controls, provenance, replay integrity, same-origin challenge behavior, and one-use confirmation. Provider exchanges in live-path tests use fake HTTPS openers.

The two local HTTP tests bind an ephemeral `127.0.0.1` port. They passed when run with loopback permission; no external network calls were enabled.

## Executable UI rendering regressions

Command, from the product directory:

```bash
node test_ui_rendering.js
```

Result: **4/4 Node.js tests passed**. The tests load the two saved `result.json` smoke records, execute the actual browser rendering functions in a DOM test double, check every static DOM ID referenced by the render code, verify the end-to-end filter container exists, confirm the fixed-context AES evidence panel is restored, validate stage/status text, and exercise skipped/completed/failed verifier messaging. The original run artifacts are read-only inputs.

Full captured output is in `ui-rendering-tests.log`; the Python suite output is in `targeted-tests.log`.

## UI integrity checks

- HTML parser: PASS; 91 unique element IDs, no duplicates.
- Extracted inline JavaScript: `node --check` PASS.
- `git diff --check`: PASS.
- AES view labels and filters are covered by `test_aes_ui_uses_action_filters_and_truthful_verifier_states`.

No browser screenshot was captured in this environment; the browser surface was unavailable. Existing screenshots remain explicitly labeled as pre-AES historical captures.

## Scope of changes

AES-04 changes are limited to the product UI, UI tests, product documentation and checksums. No AES research module, prompt, model setting, request contract, authorization control, or historical run artifact was modified.
