# Uploading the repository to GitHub

## Recommended first publication mode

Use a **private** repository while the manuscript is under active preparation or
review. Change visibility later when the authors are ready.

## Browser + Git workflow

1. On GitHub, create an empty repository named `GME-QS`.
2. Do **not** initialize it with a README, license, or `.gitignore`.
3. In Terminal, from the repository root, run:

```bash
git init
git add .
git status
git commit -m "Initial GME-QS reproducible release"
git branch -M main
git remote add origin https://github.com/<USER_OR_ORG>/GME-QS.git
git push -u origin main
```

## Optional GitHub CLI workflow

```bash
gh auth login
gh repo create GME-QS --private --source=. --remote=origin --push
```

Change `--private` to `--public` only after the license and publication plan are
settled.

## Create a version tag

```bash
git tag -a v1.0.1 -m "GME-QS reproducible release v1.0.1"
git push origin v1.0.1
```

Then create a GitHub Release from tag `v1.0.1` and attach the reproducible ZIP if
desired.
