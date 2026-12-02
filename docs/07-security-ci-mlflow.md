# Step 7: Security review, CI/CD and MLflow

A project isn't finished when it works on your laptop. This step makes sure it
**stays** correct and safe as it changes:

| Tool | Question it answers |
|---|---|
| **ruff** | Is the code clean, with no likely bugs? |
| **Bandit** | Does *our* code contain risky security patterns? |
| **pip-audit** | Do the *libraries* we pin have known vulnerabilities? |
| **gitleaks** | Did anyone commit a password or API key? |
| **Trivy** | Does the Docker image contain vulnerable system packages? |
| **GitHub Actions** | Run all of the above, plus every test, on every push, automatically |
| **Dependabot** | Tell us when a library has an update (including security fixes) |
| **MLflow** | Record every training run, so results are comparable and reproducible |

---

## 1. Files

| File | Job |
|---|---|
| `.github/workflows/ci.yml` | The CI pipeline: lint, test, security, docker |
| `.github/dependabot.yml` | Weekly dependency update pull requests |
| `security/accepted-vulns.txt` | Vulnerabilities we assessed and accepted, with reasons |
| `ruff.toml` | Linter rules |
| `eurostay/tracking.py` | Optional MLflow logging, used by both training scripts |
| `tests/test_tracking.py` | 3 tests, including a real MLflow round trip |

---

## 2. Bandit: security problems in our own code

Bandit read 2,536 lines of code and found **4 issues**. All 4 were **fixed, none silenced**:

| Finding | Why it matters | Fix |
|---|---|---|
| `assert` used for the train/test leakage check | Python **removes** `assert` statements when run with `-O`: the safety check could silently disappear | Explicit `if ... raise RuntimeError` |
| Hugging Face model loaded **without a pinned revision** (2×) | If the model on the Hub were changed or tampered with, we'd load the new version unnoticed (**supply-chain risk**) | Pinned exact commit hashes; also pinned the embedding model (Bandit didn't flag it) and the Docker download |
| `try: ... except Exception: pass` | Hides *every* error, not just the expected one | Check whether the collection exists instead |

Result: **0 issues, with no `# nosec` exceptions.**

Pinning the embedding model has a second benefit: a vector index must always be
searched with **the same model that built it**. Pinning guarantees that.

---

## 3. pip-audit: vulnerabilities in our libraries

The first audit found known vulnerabilities in 6 pinned packages. The process:

**1. Read what each vulnerability actually is.** Counting them isn't enough.
**2. Judge exposure for *this* project:**

| Package | What the issues are about | Exposure here | Decision |
|---|---|---|---|
| **starlette** 0.41.3 (7) | Web request handling: Host-header and URL injection, form parsing | **Real.** The API faces users | **Upgraded** fastapi 0.115.4 → 0.165.0, starlette → 1.10.0 |
| **sentence-transformers** 3.2.1 (1) | Code execution when loading a malicious model | Low, but a fix exists | **Upgraded** → 5.7.0 |
| **pytest** 8.3.4 (1) | Test tool | Not deployed | **Upgraded** → 9.2.0 |
| **chromadb** 1.0.15 (4) | All in ChromaDB's **network server** mode (auth, tenants) | **Not exposed.** We embed it; no server, no port | Accepted. **No fix exists** yet |
| **torch** 2.4.1 (21), **transformers** 4.45.2 (26) | Mostly loading **untrusted** models, crashes or ReDoS in specific functions we don't use, and the `Trainer` class | **Low, not zero.** Two pinned, trusted models, offline | Accepted for now. Fix needs **transformers 5**, a major upgrade |

**3. Verify each upgrade before trusting it.** In a separate folder (so the main
Python setup was untouched):
- `sentence-transformers` 6.x would have pulled in transformers 5. A dry run found that **5.7.0
  is fixed and works with transformers 4.45**.
- **Embeddings are identical** before and after the upgrade (difference 0.0), so the
  57,791-snippet index stays valid. Without this check, search quality could have
  silently degraded.
- **The full test suite passed**, and the real API returned identical results
  (same €389.15 price, same hotels).

**4. Add defence in depth.** The Starlette issues were about the `Host` header, so the API now
also uses **`TrustedHostMiddleware`**: requests for host names that aren't ours get a 400 (tested).

**5. Make CI strict but honest.** `security/accepted-vulns.txt` lists the 51 accepted
ids **with the reasoning**. CI ignores exactly those, so **any new vulnerability fails
the build**. Re-review at least every 3 months.

> An "accepted risk" without written reasoning is just an ignored warning.
> Writing it down is what makes it a decision.

---

## 4. CI with GitHub Actions

`.github/workflows/ci.yml` runs on every push to `main` and every pull request:

```
 push ─┬─► lint      ruff
       ├─► test      CPU PyTorch + all dependencies → pytest (50 tests)
       ├─► security  Bandit → pip-audit (with accepted list) → gitleaks (full history)
       └─► docker    (after lint + test pass) build API + web images → Trivy scan
```

| Design choice | Why |
|---|---|
| `permissions: contents: read` | Least privilege: CI can read code, nothing else |
| `concurrency: cancel-in-progress` | A newer push cancels the outdated run, saving time |
| Pinned tool versions (`ruff==0.12.4`, `bandit==1.9.4`...) | CI gives the same result as your laptop |
| CPU-only PyTorch | ~200 MB instead of ~2 GB, so CI is faster |
| Hugging Face cache | The pinned embedding model downloads once, not on every run |
| `HF_HUB_OFFLINE: "0"` in CI only | The project runs offline by default; CI must download the model the first time |
| Tests use small synthetic data | No Kaggle download or credentials needed in CI |
| gitleaks with `fetch-depth: 0` | Scans the **whole history**: a secret deleted later is still in old commits |
| Trivy `exit-code: "0"` at first | Report only, until the image's baseline is reviewed; then switch to `"1"` |
| `docker` job `needs: [lint, test]` | Don't spend time building images for broken code |

**Dependabot** opens weekly pull requests for library updates and monthly ones
for GitHub Actions versions. CI tests each one automatically.

**Status: written and checked, not yet run.** The YAML parses, the job structure is
as intended, and the pip-audit and Bandit commands were run locally exactly as CI
runs them. It runs for real once the project is pushed to GitHub. Expect to fix
small issues on the first run; that's normal for any new pipeline.

---

## 5. MLflow experiment tracking

**MLflow** records every training run: **parameters** (settings), **metrics**
(results), **tags** and **artifacts** (reports, charts, model metadata). Its web UI then
compares runs side by side.

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
python -m eurostay.ml.train
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
```

Design:
- **Optional:** off unless `MLFLOW_TRACKING_URI` is set, so the project works without MLflow.
- **One helper** (`log_run`) used by both the price model and the review classifier.
- Nested results are flattened: `{"test": {"mae_eur": 71}}` → metric `test.mae_eur`.

**Verified for real:** a quick training run on the real Airbnb data logged 12
metrics, 8 parameters and 6 artifacts to a temporary MLflow store.

**Two problems found by running it rather than only writing it:**
1. **MLflow 3 rejects the classic `./mlruns` folder store** and requires a database
   such as SQLite. My first version followed the old approach and failed; it now uses `sqlite:///mlflow.db`.
2. **A metric-name collision:** "Gradient boosting (default settings)" and "Gradient
   boosting (tuned)" were both shortened to `cv.Gradient_boosting`, so one silently
   overwrote the other. Names are now built from the full label (`cv_mae.gradient_boosting_tuned`).

---

## 6. ruff

The linter found 21 issues. 8 were fixed automatically (modern syntax, a pointless
f-string, `zip()` without `strict`). The 5 that mattered were fixed by hand: 4× missing
`raise ... from None` (otherwise users would see two confusing tracebacks instead of one
clear message) and 1 old-style `isinstance`. The line limit was set at 132 characters.
**Result: all checks passed.**

---

## 7. What you can say in an interview

> "I added CI with GitHub Actions: ruff, 50 tests, Bandit, pip-audit, gitleaks,
> and Docker builds with a Trivy scan. Bandit found four issues, including a safety
> check written as an `assert` that Python strips with `-O`, and unpinned model downloads,
> which I fixed by pinning commit hashes. pip-audit found vulnerable dependencies:
> I read each advisory, upgraded the web-facing stack after verifying that the
> embeddings were bit-identical and all tests passed, and documented the remaining
> risks with reasoning. CI fails on any new vulnerability. Experiments are tracked in
> MLflow, where running it for real caught a metric-name collision."

---

## 8. Update (2026-12-02): the big upgrade

The accepted torch and transformers risks are now **fixed**, not just documented.

**1. A clean project environment.** Everything was installed into a new `.venv` inside
the project instead of the main Python, which had conflicting TensorFlow, torchvision and
protobuf versions. Side effect: none of the earlier workarounds were needed in it.

**2. The upgrade:** torch 2.4.1 → **2.15.0**, transformers 4.45.2 → **5.25.0**,
sentence-transformers → **6.3.0**, numpy 1.26 → **2.2**.

**3. Verified before trusting it:**

| Check | Before | After |
|---|---|---|
| Saved price model (created under numpy 1, loaded under numpy 2) | €389.15 | €389.15 |
| Saved review classifier | p_bad 0.996 | 0.996 |
| Embeddings (search index compatibility) | — | max difference 9e-8, so the index stays valid |
| DistilBERT on transformers 5 | 0.986 | 0.986 |
| Tests | 49 + 1 skipped | **50 passed** (MLflow test runs too) |

**4. A deeper audit found what the old one missed.** The CI audit used `--no-deps`, so it
only checked libraries *we* list. Auditing **every installed package** found:
- **pillow** 10.4.0, an image library pulled in by matplotlib and Streamlit: **53** issues
  (crafted image files), held back by the old Streamlit version
- **streamlit** 1.39.0 (2) and **requests** 2.32.3 (2)

All three were upgraded (streamlit 1.68.0, pillow 13.0.0, requests 2.34.2) and pinned in the new
`requirements-web.txt`; the web app was re-tested in the browser with identical results.
**CI now also audits the complete installed environment** after the tests run.

**Result:** of 6 + 3 packages with known issues, only **chromadb** remains (4 issues, server mode only,
no fix exists). The accepted list went from 51 ids to 4.

> Lesson: an audit is only as good as what it can see. Indirect dependencies are
> part of the attack surface too.

## 9. Recommended next steps

1. **Push to GitHub** and let CI run for the first time; fix whatever the first run finds.
2. ~~Upgrade to transformers 5 and torch~~: done, see section 8.
3. **Install Docker Desktop** and run `docker compose up -d --build api web`.
4. Pin GitHub Actions to commit hashes instead of version tags (stronger supply-chain protection).
5. Optionally deploy the web app (e.g. Hugging Face Spaces) for a live demo link on your CV.
