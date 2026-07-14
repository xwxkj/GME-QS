# Public-release checklist

- [ ] Select and add an explicit software license.
- [ ] Decide whether the repository should remain private until manuscript
      submission, acceptance, or publication.
- [ ] Confirm the public author names in `CITATION.cff`.
- [ ] Confirm that no third-party PDFs, licensed datasets, credentials, or
      private email addresses are present.
- [ ] Run `./RUN_GME_QS_ON_MAC.sh --smoke`.
- [ ] Run `./RUN_GME_QS_ON_MAC.sh --verify`.
- [ ] Inspect all files under `figures/` and `results/`.
- [ ] Push the `main` branch.
- [ ] Create and push tag `v1.0.1`.
- [ ] Add the article DOI to `CITATION.cff` after publication.
